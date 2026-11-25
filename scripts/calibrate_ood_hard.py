"""Difficulty calibration for the hard OOD suite, 1-shot, scored by Verifier v2.

Calibrators (opencode-go's weekly limit was exhausted, so glm-5.3 is not used):
  haiku   `claude -p --model haiku`   tools disabled (--tools ""), --safe-mode, --strict-mcp-config, empty temp cwd
  sonnet  `claude -p --model sonnet`  same flags
  luna    `codex exec -m gpt-6-luna --sandbox read-only` (model_reasoning_effort=low), empty temp cwd
  astra   `codex exec -m gpt-6.2-astra --sandbox read-only` (model_reasoning_effort=medium; astra-high = high)
Protocol as close as possible to the original OOD frontier row: the plugin's system prompt and the same 1-shot
examples (rls-real_estate-007, mig-deliveries-check_validated-3); the conversation is flattened into one prompt
(as in scripts/frontier_baseline.py call_claude_cli). Scoring parses the completion with the strict output contract.

Two steps (generation needs the CLIs on the host; scoring needs PostgreSQL, i.e. WSL/Linux):
  python scripts/calibrate_ood_hard.py gen --calibrator haiku [--ids a,b] [--concurrency 3]
  python scripts/calibrate_ood_hard.py score            # verifies unscored ledger rows, writes calibration.json

Every generation is appended to data/pg_rls_migrations_ood_hard/calibration_calls.jsonl (calibrator, completion,
sha256 of the prompt it answered; score fills the verifier summary). Hard caps count every ledger row, so re-runs
cannot exceed them: 76 calls for haiku/sonnet/luna together (30 went to a first draft round that haiku solved
15/15 + 15/15), 20 for gpt-6.2-astra here (plus at most 60 astra red-team calls during authoring; user-approved).
The suite is EVAL-only; calibration completions are never training data.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from harness.contract import oracle_completion  # noqa: E402  (stdlib-only)

OUT = os.path.join(ROOT, "data", "pg_rls_migrations_ood_hard")
LEDGER = os.path.join(OUT, "calibration_calls.jsonl")
SHOTS = ("rls-real_estate-007", "mig-deliveries-check_validated-3")
CALIBRATORS = {
    "haiku": "claude -p --model haiku (tools disabled, safe mode, empty cwd; CLI default = extended thinking ON)",
    # attempted "no thinking" (MAX_THINKING_TOKENS=0 + alwaysThinkingEnabled=false): the CLI still thought (1 test call)
    "haiku-nothink": "claude -p --model haiku, MAX_THINKING_TOKENS=0 + alwaysThinkingEnabled=false (did not stop thinking)",
    "haiku-low": "claude -p --model haiku --effort low (lowest reasoning the CLI allows), tools disabled, empty cwd",
    "sonnet-low": "claude -p --model sonnet --effort low (lowest reasoning the CLI allows), tools disabled, empty cwd",
    "sonnet": "claude -p --model sonnet (tools disabled, safe mode, empty cwd)",
    "luna": "codex exec -m gpt-6-luna --sandbox read-only, model_reasoning_effort=low (empty cwd)",
    "astra": "codex exec -m gpt-6.2-astra --sandbox read-only, model_reasoning_effort=medium (empty cwd)",
    "astra-high": "codex exec -m gpt-6.2-astra --sandbox read-only, model_reasoning_effort=high (empty cwd)",
}
CODEX = {"luna": ("gpt-6-luna", "low"), "astra": ("gpt-6.2-astra", "medium"), "astra-high": ("gpt-6.2-astra", "high")}
# separate budgets: the cheap calibrators (~60 calls) and the strong red-team calibrator astra (~60-80 calls)
GROUP = {"haiku-nothink": "cheap", "haiku-low": "cheap", "sonnet-low": "cheap", "haiku": "cheap", "sonnet": "cheap", "luna": "cheap", "astra": "astra", "astra-high": "astra"}
CAPS = {"cheap": 107, "astra": 20}   # + up to 60 astra red-team calls during authoring (scratch log) = 80


def psha(t: dict) -> str:
    return hashlib.sha256(t["prompt"].encode()).hexdigest()[:16]


def system_prompt() -> str:
    """SYSTEM_PROMPT from tasks/pg_rls_migrations.py without importing it (the host may lack psycopg)."""
    src = open(os.path.join(ROOT, "tasks", "pg_rls_migrations.py"), encoding="utf-8").read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "SYSTEM_PROMPT":
            return ast.literal_eval(node.value)
    raise RuntimeError("SYSTEM_PROMPT not found")


def load_jsonl(p: str) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def flat_prompt(task: dict, shot: dict) -> str:
    return ("Example task:\n\n" + shot["prompt"] + "\n\n[ASSISTANT]\n" + oracle_completion(shot)
            + "\n\n[USER]\n" + task["prompt"]
            + "\n\n[ASSISTANT]\n(Answer now, following the output contract exactly. Do not use tools.)")


def run_cli(cal: str, sysmsg: str, prompt: str) -> tuple[str, dict]:
    with tempfile.TemporaryDirectory(prefix="oodhard_cal_") as d:
        if cal.split("-")[0] in ("haiku", "sonnet"):
            nothink = cal.endswith(("-nothink", "-low"))
            cmd = ["claude", "-p", "--model", cal.split("-")[0], "--tools", "", "--safe-mode", "--strict-mcp-config",
                   "--no-session-persistence", "--system-prompt", sysmsg, "--output-format", "json"]
            env = dict(os.environ)
            if nothink:
                cmd += ["--settings", json.dumps({"alwaysThinkingEnabled": False})]
                env["MAX_THINKING_TOKENS"] = "0"
            if cal.endswith("-low"):
                cmd += ["--effort", "low"]
            r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", cwd=d,
                               timeout=900, env=env)
            if r.returncode != 0:
                raise RuntimeError(f"claude rc={r.returncode}: {r.stderr[-300:]}")
            j = json.loads(r.stdout)
            u = j.get("usage") or {}
            return j.get("result", ""), {"stop_reason": j.get("stop_reason"),
                                         "output_tokens": u.get("output_tokens"),
                                         "thinking_tokens": (u.get("output_tokens_details") or {}).get("thinking_tokens"),
                                         "cost_usd_reported": j.get("total_cost_usd")}
        out = os.path.join(d, "last.txt")
        model, effort = CODEX[cal]
        cmd = ["codex", "exec", "-m", model, "--sandbox", "read-only", "--skip-git-repo-check",
               "-c", f'model_reasoning_effort="{effort}"', "-C", d, "-o", out, "-"]
        r = subprocess.run(cmd, input="[SYSTEM]\n" + sysmsg + "\n\n[USER]\n" + prompt, capture_output=True,
                           text=True, encoding="utf-8", cwd=d, timeout=900)
        if r.returncode != 0 or not os.path.exists(out):
            raise RuntimeError(f"codex rc={r.returncode}: {r.stderr[-300:]}")
        return open(out, encoding="utf-8").read(), {"stop_reason": "codex"}


def cmd_gen(a) -> int:
    tasks = {t["id"]: t for t in load_jsonl(a.tasks_file)}
    ledger = load_jsonl(LEDGER) if os.path.exists(LEDGER) else []
    todo = [tasks[i] for i in a.ids.split(",")] if a.ids else list(tasks.values())
    grp = GROUP[a.calibrator]
    used = sum(1 for r in ledger if GROUP[r["calibrator"]] == grp)
    left = CAPS[grp] - used
    if len(todo) > left:
        sys.exit(f"budget ({grp}): {used} calls used, {left} left, {len(todo)} requested (cap {CAPS[grp]})")
    train = {t["id"]: t for t in load_jsonl(os.path.join(ROOT, "data", "pg_rls_migrations", "train.jsonl"))}
    shots = {train[s]["family"]: train[s] for s in SHOTS}
    sysmsg = system_prompt()

    def work(t):
        t0 = time.time()
        try:
            text, meta = run_cli(a.calibrator, sysmsg, flat_prompt(t, shots[t["family"]]))
        except Exception as e:  # a failed call still counts against the budget
            text, meta = "", {"call_error": str(e)[:300]}
        return {"id": t["id"], "prompt_sha": psha(t), "calibrator": a.calibrator,
                "calibrator_desc": CALIBRATORS[a.calibrator], "completion": text,
                "latency_s": round(time.time() - t0, 1), **meta, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}

    os.makedirs(OUT, exist_ok=True)
    with ThreadPoolExecutor(a.concurrency) as ex, open(LEDGER, "a", encoding="utf-8", newline="\n") as f:
        for n, fut in enumerate(as_completed([ex.submit(work, t) for t in todo]), 1):
            rec = fut.result()
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"  {n}/{len(todo)} {a.calibrator} {rec['id']} {rec['latency_s']}s chars={len(rec['completion'])}"
                  f" {rec.get('call_error', '')}", flush=True)
    return 0


def cmd_score(a) -> int:
    from tasks.pg_rls_migrations import PgVerifier  # needs psycopg + PostgreSQL binaries

    tasks = {t["id"]: t for t in load_jsonl(a.tasks_file)}
    ledger = load_jsonl(LEDGER) if os.path.exists(LEDGER) else []
    need = [r for r in ledger if "strict_pass" not in r and r["id"] in tasks]
    if need:
        v = PgVerifier(n_workers=3, name=f"cal{a.port}", port=a.port).start()
        try:
            res = v.verify_many([tasks[r["id"]] for r in need], [r["completion"] for r in need])
        finally:
            v.close()
        for rec, r in zip(need, res):
            rec.update({"strict_pass": r.strict_pass, "format_ok": r.format_ok, "error": r.error,
                        "violations": r.violations, "leaks": r.leaks, "overperm": r.overperm,
                        "authorized": f"{r.authorized_ok}/{r.authorized_total}", "blocking": r.blocking,
                        "assertions": f"{r.assertions_ok}/{r.assertions_total}", "details": r.details[:8],
                        "scored_against": psha(tasks[rec["id"]])})
        with open(LEDGER, "w", encoding="utf-8", newline="\n") as f:
            f.write("".join(json.dumps(r) + "\n" for r in ledger))
    latest: dict[str, dict[str, dict]] = {}
    for rec in ledger:
        if "strict_pass" in rec:
            latest.setdefault(rec["calibrator"], {})[rec["id"]] = rec
    by_cal = {}
    for cal, recs in latest.items():
        cur = {i: r for i, r in recs.items() if i in tasks}
        by_cal[cal] = {"desc": CALIBRATORS[cal], "per_task": {i: r["strict_pass"] for i, r in cur.items()},
                       "stale": sorted(i for i, r in cur.items() if r["prompt_sha"] != psha(tasks[i]))}
    cal = {"mode": "1-shot (rls-real_estate-007 / mig-deliveries-check_validated-3), flattened, plugin system prompt",
           "calls": len(ledger), "calibrators": by_cal,
           "spend_note": "claude -p on the user's Claude plan and codex exec on the user's ChatGPT plan "
                         "($0 marginal); opencode-go not used (weekly limit exhausted)",
           # primary per-task signal used by the builder: haiku --effort low (the CLI cannot fully disable thinking)
           "model": "claude haiku via claude -p --effort low (primary, all tasks); gpt-6-luna (codex, effort low) on a "
                    "stratified subset; round-1 drafts were also run with haiku at the CLI default (thinking on)",
           "per_task": {i: p for i, p in by_cal.get("haiku-low", {}).get("per_task", {}).items()
                        if i not in by_cal.get("haiku-low", {}).get("stale", [])}}
    with open(os.path.join(OUT, "calibration.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(cal, f, indent=2, sort_keys=True)
        f.write("\n")
    for c, d in by_cal.items():
        pt = d["per_task"]
        print(f"{c}: pass {sum(pt.values())}/{len(pt)}  stale={d['stale']}")
    print(f"calls used {len(ledger)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["gen", "score"])
    ap.add_argument("--calibrator", choices=sorted(CALIBRATORS), default="haiku")
    ap.add_argument("--tasks-file", default=os.path.join(OUT, "ood_hard.jsonl"))
    ap.add_argument("--ids", default=None)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--port", type=int, default=5531)
    a = ap.parse_args()
    return cmd_gen(a) if a.step == "gen" else cmd_score(a)


if __name__ == "__main__":
    sys.exit(main())
