"""Row 2 of the eval ladder: PROMPTED FRONTIER BASELINE (1-shot), at $0 marginal cost.

Generates completions for a split with either
  * opencode-go (the user's subscription; OpenAI-compatible), or
  * the `claude -p` CLI on the user's plan (fallback),
then score them with:  python eval_ladder.py --completions <out.jsonl> --label "frontier-1shot (<model>)"

1-shot = one fixed train example of the same family (its reference patch in the
output contract) placed before the test prompt. Same system prompt as the
small models. Results are resumable: ids already in --out are skipped.

Secrets: the opencode key is read from $OPENCODE_API_KEY (or from --env-file,
e.g. D:\\dev\\research\\.env). It is never written anywhere.
Cost guard: every opencode response's billing block is checked; if a call is
billed to anything other than the Go subscription the run stops (unless
--allow-paid), so marginal spend stays $0.

  python scripts/frontier_baseline.py --split test --provider opencode --model glm-5.3 --limit 2 --out runs/frontier_dry.jsonl
  python scripts/frontier_baseline.py --split test --provider claude-cli --out runs/frontier_claude.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from harness.contract import oracle_completion  # noqa: E402
from tasks.registry import get_plugin  # noqa: E402

OPENCODE_GO = "https://opencode.ai/inference/go/openai/v1"
USER_AGENT = "rlvr-bench/0.1"


def load_env_file(path: str) -> None:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def one_shot_messages(plugin, task: dict, shots: dict) -> list[dict]:
    ex = shots[task["family"]]
    sys_msg, user = plugin.build_messages(ex)
    _, test_user = plugin.build_messages(task)
    return [sys_msg,
            {"role": "user", "content": "Example task:\n\n" + user["content"]},
            {"role": "assistant", "content": oracle_completion(ex)},
            {"role": "user", "content": test_user["content"]}]


def call_opencode(messages, model: str, session: str, max_tokens: int, allow_paid: bool,
                  thinking: bool = False) -> tuple[str, dict]:
    key = os.environ.get("OPENCODE_API_KEY")
    if not key:
        raise SystemExit("OPENCODE_API_KEY not set (use --env-file)")
    payload = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
    if not thinking:  # GLM-style reasoning models otherwise spend the whole budget on hidden reasoning
        payload["thinking"] = {"type": "disabled"}
    body = json.dumps(payload).encode()
    req = urllib.request.Request(f"{OPENCODE_GO}/chat/completions", data=body, method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
        "x-opencode-session": session, "User-Agent": USER_AGENT})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:   # reasoning calls can run > 5 min
                d = json.loads(resp.read())
            break
        except (TimeoutError, ConnectionError, urllib.error.URLError) as e:
            if isinstance(e, urllib.error.HTTPError):
                pass  # handled below
            elif attempt < 4:
                time.sleep(10 * (attempt + 1))
                continue
            else:
                raise RuntimeError(f"network: {e}") from None
            msg = e.read().decode(errors="replace")[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {e.code}: {msg}") from None
        except urllib.error.HTTPError as e:  # unreachable (HTTPError is a URLError); kept for clarity
            msg = e.read().decode(errors="replace")[:300]
            if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(5 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {e.code}: {msg}") from None
    usage = d.get("usage") or {}
    billing = usage.get("opencode") or {}
    src = billing.get("billing_source")
    if src not in (None, "go") and not allow_paid:
        raise SystemExit(f"call billed to {src!r} (list_cost={billing.get('list_cost')}); stopping to keep $0 spend")
    choice = d["choices"][0]
    text = choice["message"].get("content") or ""
    return text, {"billing_source": src, "list_cost": billing.get("list_cost"), "finish_reason": choice.get("finish_reason"),
                  "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                  "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                  "reasoning_chars": len(choice["message"].get("reasoning_content") or "")}


def call_claude_cli(messages, model: str | None) -> tuple[str, dict]:
    # Flatten the 1-shot conversation into a single prompt for `claude -p`.
    parts = [f"[SYSTEM]\n{messages[0]['content']}"]
    for m in messages[1:]:
        parts.append(f"[{m['role'].upper()}]\n{m['content']}")
    parts.append("[ASSISTANT]\n(Answer now, following the output contract exactly. Do not use tools.)")
    cmd = ["claude", "-p", "--output-format", "json", "--max-turns", "1"]
    if model:
        cmd += ["--model", model]
    r = subprocess.run(cmd, input="\n\n".join(parts), capture_output=True, text=True, timeout=600,
                       encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"claude -p rc={r.returncode}: {r.stderr[-300:]}")
    d = json.loads(r.stdout)
    return d.get("result", ""), {"billing_source": "claude-plan", "cost_usd_reported": d.get("total_cost_usd")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pg_rls_migrations")
    ap.add_argument("--split", default="test")
    ap.add_argument("--provider", choices=["opencode", "claude-cli"], default="opencode")
    ap.add_argument("--model", default="glm-5.3")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=4096, help="reasoning models need >= ~2048")
    ap.add_argument("--thinking", action="store_true", help="leave provider reasoning on (default: disabled)")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--allow-paid", action="store_true")
    ap.add_argument("--tasks-file", default=None, help="score tasks from this JSONL instead of --split")
    ap.add_argument("--shot-ids", default=None, help="comma list 'rls_id,migration_id' of train tasks for the 1-shot")
    a = ap.parse_args(argv)
    if a.env_file:
        load_env_file(a.env_file)

    plugin = get_plugin(a.task)
    if a.tasks_file:
        with open(a.tasks_file, encoding="utf-8") as f:
            tasks = [json.loads(l) for l in f if l.strip()]
    else:
        tasks = plugin.load_split(a.split)
    if a.limit:
        tasks = tasks[: a.limit]
    train = plugin.load_split("train")
    shots = {}
    wanted = set(a.shot_ids.split(",")) if a.shot_ids else set()
    for t in train:
        if (not wanted or t["id"] in wanted) and t["family"] not in shots:
            shots[t["family"]] = t
    missing = {t["family"] for t in tasks} - set(shots)
    if missing:
        raise SystemExit(f"no 1-shot example for families {missing}")

    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            done = {json.loads(l)["id"] for l in f if l.strip()}
    todo = [t for t in tasks if t["id"] not in done]
    session = f"rlvr-frontier-{uuid.uuid4().hex[:12]}"
    label = f"frontier-1shot ({a.provider}:{a.model if a.provider == 'opencode' else (a.model or 'default')}{'+thinking' if a.thinking else ''})"
    print(f"{label}: {len(todo)} to generate ({len(done)} already done); shots={ {k: v['id'] for k, v in shots.items()} }",
          flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    def work(t):
        msgs = one_shot_messages(plugin, t, shots)
        t0 = time.time()
        if a.provider == "opencode":
            text, meta = call_opencode(msgs, a.model, session, a.max_tokens, a.allow_paid, a.thinking)
        else:
            text, meta = call_claude_cli(msgs, a.model if a.model != "glm-5.3" else None)
        return {"id": t["id"], "completion": text, "latency_s": time.time() - t0, "label": label,
                "shot_ids": {k: v["id"] for k, v in shots.items()}, **meta}

    n = 0
    from concurrent.futures import as_completed
    with ThreadPoolExecutor(a.concurrency) as ex, open(a.out, "a", encoding="utf-8") as f:
        # write as each call finishes (one 20-minute reasoning call must not hold back the others)
        for fut in as_completed([ex.submit(work, t) for t in todo]):
            rec = fut.result()
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n += 1
            warn = "  EMPTY COMPLETION" if not rec["completion"].strip() else ""
            print(f"  {n}/{len(todo)} {rec['id']} {rec['latency_s']:.1f}s billing={rec.get('billing_source')}"
                  f" finish={rec.get('finish_reason')}{warn}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
