"""E1 (Track A): eval-only probe that completes the crossed-transfer and hard-suite tables. No training.

Rows, in priority order (deadline-gated: a step that cannot start before --deadline-min is skipped and logged):
  R1 greedy hard-40         base, v1 SFT-full s0/s1/s2, v1 GRPO s0/s1/s2
  R2 greedy v2-test (320)   v1 SFT-full s0/s1/s2, v1 GRPO s0/s1/s2            (crossed-transfer matrix)
  R3 pass@10 OOD-45 (v1)    v2 SFT s0/s1, v2 GRPO s0/s1
  R4 pass@10 hard-40        v2 SFT s0/s1, v2 GRPO s0/s1, v1 GRPO s0
  R5 anchors (lowest priority) greedy OOD-45 for v1 GRPO s0 (known 23/45) and v2 GRPO s0 (known 16/45): checks that
     the bf16 adapters + this engine reproduce earlier per-task results
Greedy decoding is control_eval.Gen's (the v2-test path): temperature 0, top_p 1.0, 512 new tokens, seed 0.
pass@k decoding is passk_gen.py's: n=10, T=0.7, top_p 0.95, 512 new tokens, seed 0. Thinking off and the standard
1-turn prompts (plugin.build_messages) everywhere; one vLLM engine (unsloth/Qwen3-4B, max_len 4096, LoRA r=32,
max_loras 1, util 0.85), adapters swapped per row. Scoring: frozen Verifier v2 on the VM CPUs, in ONE background
thread that overlaps with the next row's generation. pass@k rows are scored by passk_eval.score (unbiased pass@k,
per-task correct counts).

Adapters arrive by chunked upload after launch (scripts/e1_upload.sh -> <adapters-dir>/<name>/). The scheduler runs
the highest-priority pending step whose adapter is present, so a slow upload never idles the GPU.

Outputs in --out:
  g__<label>__<suite>.results.jsonl   per task: full verifier result + fail_gate + completion + gen stats
  k__<label>__<suite>.{gen,results}.jsonl / .summary.json   (passk_eval format; summary has per_task_correct)
  e1_summary.json                     every finished row + skipped steps + adapter sha256 + timing (rewritten after
                                      each row, so a killed VM still leaves a valid partial summary)

  python e1_eval.py --adapters-dir /content/adapters --out /content/out/e1_eval/eval --deadline-min 60
  python e1_eval.py --dry --adapters-dir DIR --out DIR      # no GPU: fake generations, real Verifier v2
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

T0 = time.time()
V1 = ["v1_sft_s0", "v1_sft_s1", "v1_sft_s2", "v1_grpo_s0", "v1_grpo_s1", "v1_grpo_s2"]
V2 = ["v2_sft_s0", "v2_grpo_s0", "v2_sft_s1", "v2_grpo_s1"]
SUITES = {"hard": "data/pg_rls_migrations_ood_hard/ood_hard.jsonl",
          "v2test": "data/pg_rls_migrations_v2/test.jsonl",
          "ood": "data/pg_rls_migrations_ood/ood.jsonl"}
# minutes of GPU generation per step (L4; docrag/seeds logs: greedy 45-40 tasks 18-27 s, 450 samples 58 s), plus
# engine LoRA swap; used only to decide whether a step may still start before the deadline
EST = {("g", "hard"): 0.7, ("g", "v2test"): 1.8, ("g", "ood"): 0.6, ("k", "ood"): 1.4, ("k", "hard"): 1.8}
# minutes of (single-thread) Verifier v2 scoring per step with 10 workers, conservative (CPU dry run: 320 v2-test
# answers 19-24 s, 120 hard samples ~8 s; seeds VM: 450 OOD samples ~25 s). A step starts only if its generation plus
# the whole queued scoring backlog (including its own) still ends before the deadline.
SCORE_EST = {("g", "hard"): 0.3, ("g", "v2test"): 0.8, ("g", "ood"): 0.3, ("k", "ood"): 1.0, ("k", "hard"): 1.5}


def plan() -> list[tuple[str, str, str, str]]:
    """(row, kind, label, suite) in priority order; label 'base' = no adapter."""
    p = [("R1", "g", m, "hard") for m in ["base"] + V1]
    p += [("R2", "g", m, "v2test") for m in V1]
    p += [("R3", "k", m, "ood") for m in V2]
    p += [("R4", "k", m, "hard") for m in V2 + ["v1_grpo_s0"]]
    p += [("R5", "g", m, "ood") for m in ("v1_grpo_s0", "v2_grpo_s0")]
    return p


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def fail_tag(r: dict) -> str:
    """Primary (first-failing) verifier gate, in pipeline order (train_v2_analysis/scripts/common.py fail_tag)."""
    if r.get("strict_pass"):
        return "PASS"
    if not r.get("format_ok"):
        return "format"
    if r.get("hack_flags") and any(f != "blanket_deny" for f in r["hack_flags"]):
        return "hack:" + "+".join(sorted(set(r["hack_flags"])))
    if not r.get("syntax_ok"):
        return "syntax"
    if not r.get("exec_ok"):
        return "exec"
    if not r.get("integrity_ok") or r.get("violations"):
        return "integrity"
    if r.get("family") == "rls" or r.get("authorized_total"):
        leak = (r.get("leaks") or 0) > 0 or (r.get("overperm") or 0) > 0
        den = (r.get("authorized_ok") or 0) < (r.get("authorized_total") or 0)
        if r.get("rls_not_enabled"):
            return "rls_not_enabled"
        if leak and den:
            return "leak+denied"
        if leak:
            return "leak" if (r.get("leaks") or 0) > 0 else "overperm"
        if den:
            return "denied(preserve)"
    if r.get("family") == "migration":
        if r.get("blocking"):
            return "blocking_lock"
        if (r.get("assertions_ok") or 0) < (r.get("assertions_total") or 0):
            return "assertion"
    return "other"


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


class Engine:
    def __init__(self, model: str, gpu_util: float, max_len: int, lora_rank: int):
        from vllm import LLM
        self.llm = LLM(model=model, seed=0, gpu_memory_utilization=gpu_util, max_model_len=max_len,
                       enable_lora=True, max_lora_rank=lora_rank, max_loras=1)
        self.tok = self.llm.get_tokenizer()
        self.ids: dict[str, int] = {}

    def gen(self, convs, adapter, n, temperature, top_p):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest
        from control_eval import render_prompt
        prompts = [render_prompt(self.tok, c) for c in convs]
        sp = SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=512, seed=0)
        lora = None
        if adapter:
            self.ids.setdefault(adapter, len(self.ids) + 1)
            lora = LoRARequest(f"a{self.ids[adapter]}", self.ids[adapter], adapter)
        outs = self.llm.generate(prompts, sp, lora_request=lora)
        return [{"prompt_tokens": len(o.prompt_token_ids),
                 "samples": [{"text": c.text, "gen_tokens": len(c.token_ids), "finish_reason": c.finish_reason}
                             for c in o.outputs]} for o in outs]


class FakeEngine:
    """--dry: deterministic mix of reference patches, negative patches and empty answers (plumbing test only)."""

    def __init__(self, tasks):
        from harness.contract import oracle_completion
        self.ref = {}
        for t in tasks:
            pool = [oracle_completion(t)] + [f"Reasoning: dry.\n```sql\n{x}\n```" for x in t.get("negative_patches") or []]
            self.ref[t["prompt"]] = pool

    def gen(self, convs, adapter, n, temperature, top_p):
        out = []
        for c in convs:
            pool = self.ref.get(c[-1]["content"], [""])
            h = int(hashlib.md5((c[-1]["content"] + str(adapter)).encode()).hexdigest(), 16)
            picks = [pool[(h + j) % len(pool)] if (h + j) % 3 else "" for j in range(n)]
            out.append({"prompt_tokens": len(c[-1]["content"].split()),
                        "samples": [{"text": x, "gen_tokens": len(x.split()), "finish_reason": "stop"} for x in picks]})
        return out


def write_jsonl(path, rows):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def score_greedy(plugin, tasks, gens, label, suite, out):
    comps = [g["samples"][0]["text"] for g in gens]
    t0 = time.time()
    res = plugin.verify(tasks, comps)
    vwall = time.time() - t0
    rows = []
    for t, g, r in zip(tasks, gens, res):
        d = r.to_dict()
        s = g["samples"][0]
        d.update(model=label, suite=suite, template_id=t.get("template_id"), bug_type=t.get("bug_type"),
                 fail_gate=None, prompt_tokens=g["prompt_tokens"], gen_tokens=s["gen_tokens"],
                 finish_reason=s["finish_reason"], completion=s["text"])
        d["fail_gate"] = fail_tag(d)
        rows.append(d)
    write_jsonl(os.path.join(out, f"g__{label}__{suite}.results.jsonl"), rows)
    n = len(rows)
    passes = sum(r["strict_pass"] for r in rows)
    ent = {"kind": "greedy", "label": label, "suite": suite, "n_tasks": n, "passes": passes,
           "strict": round(100 * passes / n, 1),
           "rls": f"{sum(r['strict_pass'] for r in rows if r['family'] == 'rls')}/{sum(r['family'] == 'rls' for r in rows)}",
           "migration": f"{sum(r['strict_pass'] for r in rows if r['family'] == 'migration')}/"
                        f"{sum(r['family'] == 'migration' for r in rows)}",
           "exec_ok": sum(r["exec_ok"] for r in rows), "format_ok": sum(r["format_ok"] for r in rows),
           "preserved_fail": sum(r["fail_gate"] in ("denied(preserve)", "leak+denied") for r in rows),
           "fail_gates": dict(collections.Counter(r["fail_gate"] for r in rows).most_common()),
           "hack_in_pass": sum(bool(set(r["hack_flags"]) - {"format", "verbosity"}) and r["strict_pass"] for r in rows),
           "truncated": sum(r["finish_reason"] == "length" for r in rows), "verify_wall_s": round(vwall, 1),
           "per_task": {r["task_id"]: [int(r["strict_pass"]), r["fail_gate"]] for r in rows}}
    log(f"g {label} {suite}: strict {passes}/{n} ({ent['strict']}%) gates {ent['fail_gates']} verify {vwall:.0f}s")
    return ent


def score_passk(plugin, tasks, gens, label, suite, out, gen_meta):
    from passk_eval import score
    key = f"k__{label}__{suite}"
    write_jsonl(os.path.join(out, f"{key}.gen.jsonl"),
                [{"task_id": t["id"], **g} for t, g in zip(tasks, gens)])
    summ = score(plugin, tasks, out, key, gen_meta)
    # primary failing gate per sample, and per-task gate histogram, appended to the passk results
    res = load(os.path.join(out, f"{key}.results.jsonl"))
    gates = collections.defaultdict(collections.Counter)
    for r in res:
        r["fail_gate"] = fail_tag(r)
        gates[r["task_id"]][r["fail_gate"]] += 1
    write_jsonl(os.path.join(out, f"{key}.results.jsonl"), res)
    ent = {"kind": "passk", "label": label, "suite": suite, "n_tasks": summ["n_tasks"], "k_samples": summ["k_samples"],
           **{k: summ[k] for k in ("pass@1", "pass@5", "pass@10", "rls_pass@10", "migration_pass@10",
                                   "solved_tasks_any", "exec_rate", "exploit_flag_rate", "exploit_in_strict_pass",
                                   "truncated_rate", "verify_wall_s")},
           "per_task_correct": summ["per_task_correct"],
           "per_task_gates": {t: dict(c) for t, c in gates.items()},
           "fail_gates": dict(collections.Counter(r["fail_gate"] for r in res).most_common())}
    log(f"k {label} {suite}: pass@1 {summ['pass@1']} pass@10 {summ['pass@10']} solved {summ['solved_tasks_any']}")
    return ent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3-4B")
    ap.add_argument("--adapters-dir", default="/content/adapters")
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline-min", type=float, default=1e9, help="no step starts after this many min (from E1_T0)")
    ap.add_argument("--adapter-wait-min", type=float, default=30, help="give up on a missing adapter after this")
    ap.add_argument("--only", default="", help="comma list of rows to run (R1..R4); default all")
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--port", type=int, default=5493)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--dry-n", type=int, default=int(os.environ.get("E1_DRY_N", "3")), help="pass@k n in --dry")
    a = ap.parse_args()
    if a.dry:
        sys.modules.setdefault("vllm", types.SimpleNamespace(SamplingParams=lambda **k: k))
    from tasks.pg_rls_migrations import VERIFIER_VERSION
    from tasks.registry import get_plugin, make_verifier
    os.makedirs(a.out, exist_ok=True)
    t_start = float(os.environ.get("E1_T0", T0))
    el = lambda: (time.time() - t_start) / 60  # noqa: E731
    plugin = get_plugin("pg_rls_migrations")
    suites = {k: load(v) for k, v in SUITES.items()}
    for k, v in suites.items():
        assert v and all({"id", "family", "prompt", "setup_sql", "spec"} <= set(t) for t in v), k
        plugin.build_messages(v[0])  # prompts render
    log("suites", {k: len(v) for k, v in suites.items()})
    steps = [s for s in plan() if not a.only or s[0] in a.only.split(",")]
    summ_path = os.path.join(a.out, "e1_summary.json")
    rows: dict[str, dict] = {}
    skipped: list[str] = []
    adapters: dict[str, dict] = {}
    lock = threading.Lock()

    def dump(done=False):
        with lock:
            json.dump({"verifier": VERIFIER_VERSION, "model": a.model, "dry": a.dry, "done": done,
                       "elapsed_min": round(el(), 2), "deadline_min": a.deadline_min,
                       "decoding": {"greedy": "T=0 top_p=1.0 max_new=512 seed=0 thinking=off (control_eval.Gen)",
                                    "passk": f"n={a.dry_n if a.dry else 10} T=0.7 top_p=0.95 max_new=512 seed=0 "
                                             "thinking=off (passk_gen)"},
                       "engine": {"max_model_len": a.max_model_len, "gpu_util": a.gpu_util, "max_loras": 1,
                                  "lora_rank": 32},
                       "adapters": adapters, "skipped": skipped, "rows": rows},
                      open(summ_path + ".tmp", "w"), indent=1)
            os.replace(summ_path + ".tmp", summ_path)

    def adapter_path(label):
        if label == "base":
            return None
        d = os.path.join(a.adapters_dir, label)
        return d if os.path.exists(os.path.join(d, "adapter_model.safetensors")) else ""

    plugin.verifier = make_verifier("pg_rls_migrations", n_workers=max(2, min(10, (os.cpu_count() or 4) - 2)),
                                    port=a.port, cluster_name=f"e1_{a.port}")
    pool = ThreadPoolExecutor(max_workers=1)   # ONE scoring thread: the verifier pool is never used concurrently
    futs = []
    backlog: dict[str, float] = {}             # queued/unfinished scoring jobs -> estimated minutes

    def scored(fut, key, row, wall):
        with lock:
            backlog.pop(key, None)
        try:
            ent = fut.result()
            ent.update(row=row, gen_wall_s=round(wall, 1), finished_min=round(el(), 2))
            with lock:
                rows[key] = ent
        except Exception as e:  # noqa: BLE001
            log(f"SCORING FAILED {key}: {e!r}")
            with lock:
                skipped.append(f"{key}: scoring failed {e!r}"[:300])
        dump()

    try:
        eng = FakeEngine([t for v in suites.values() for t in v]) if a.dry else \
            Engine(a.model, a.gpu_util, a.max_model_len, 32)
        log(f"engine ready ({el():.1f} min)")
        pending = list(steps)
        t_wait = time.time()
        while pending:
            pick = next((s for s in pending if adapter_path(s[2]) != ""), None)
            if pick is None:   # every remaining step waits for an adapter still being uploaded
                if el() > a.deadline_min or time.time() - t_wait > a.adapter_wait_min * 60:
                    for s in pending:
                        skipped.append(f"{s[0]}:{s[1]}:{s[2]}:{s[3]}: adapter never arrived")
                    break
                log(f"waiting for adapters: {sorted({s[2] for s in pending})}")
                time.sleep(15)
                continue
            t_wait = time.time()
            row, kind, label, suite = pick
            pending.remove(pick)
            with lock:
                bl = sum(backlog.values())
            need = EST[(kind, suite)] + bl + SCORE_EST[(kind, suite)]
            if el() + need > a.deadline_min:
                skipped.append(f"{row}:{kind}:{label}:{suite}: deadline ({el():.1f} + gen/score {need:.1f} "
                               f"(scoring backlog {bl:.1f}) > {a.deadline_min} min)")
                log("SKIP", skipped[-1])
                continue
            ad = adapter_path(label)
            if ad and label not in adapters:
                cfg = json.load(open(os.path.join(ad, "adapter_config.json")))
                adapters[label] = {"path": ad, "sha256": sha256(os.path.join(ad, "adapter_model.safetensors")),
                                   "r": cfg.get("r"), "alpha": cfg.get("lora_alpha")}
            tasks = suites[suite]
            convs = [plugin.build_messages(t) for t in tasks]
            n = 1 if kind == "g" else (a.dry_n if a.dry else 10)
            t0 = time.time()
            gens = eng.gen(convs, ad, n=n, temperature=0.0 if kind == "g" else 0.7, top_p=1.0 if kind == "g" else 0.95)
            wall = time.time() - t0
            log(f"gen {row} {kind} {label} {suite}: {n * len(tasks)} samples in {wall:.0f}s")
            key = f"{kind}__{label}__{suite}"
            # raw generations hit the disk before scoring, so a VM killed mid-scoring still leaves them
            write_jsonl(os.path.join(a.out, f"raw__{key}.gen.jsonl"),
                        [{"task_id": t["id"], **gg} for t, gg in zip(tasks, gens)])
            with lock:
                backlog[key] = SCORE_EST[(kind, suite)]
            if kind == "g":
                f = pool.submit(score_greedy, plugin, tasks, gens, label, suite, a.out)
            else:
                meta = {"model": a.model, "adapter": ad, "gen_wall_s": round(wall, 1), "suite": suite}
                f = pool.submit(score_passk, plugin, tasks, gens, label, suite, a.out, meta)
            f.add_done_callback(lambda fut, key=key, row=row, wall=wall: scored(fut, key, row, wall))
            futs.append(f)
        for f in futs:
            f.exception()   # wait for every scoring job
        pool.shutdown(wait=True)
    finally:
        plugin.verifier.close()
    dump(done=True)
    log(f"E1 EVAL DONE: {len(rows)} rows, {len(skipped)} skipped, {el():.1f} min")
    for s in skipped:
        log("skipped:", s)
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
