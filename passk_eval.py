"""pass@k ceiling diagnostic (read-only, 45 OOD tasks only): driver plus Verifier v2 scoring.

  python passk_eval.py --out /content/out/passk/eval [--dry]

Rows, in this order:
  1. qwen3-8b    Base Qwen3-8B, FP8. Tries Qwen/Qwen3-8B-FP8, then Qwen/Qwen3-8B with online fp8, then bf16.
  2. base-4b     Base Qwen3-4B (unsloth/Qwen3-4B, the checkpoint behind every earlier 4B row).
  3. sftfull-4b  SFT-full LoRA on the same 4B engine.
  Decoding for all three: k=10, T=0.7, top_p 0.95, no thinking, 512 new tokens.
  4. optional: Qwen3-8B thinking ON, k=1, on hard-15 (via ood_diag.py --rows d). It runs only if under 12 min of
     L4 time have elapsed (DIAG_T0).
Generation runs in a subprocess per model. Each finished row is scored on the VM's CPUs (frozen Verifier v2)
in a background thread, while the next model loads and generates.
Metrics: unbiased pass@k (Chen et al. 2021), with n=10 and k in {1, 5, 10}.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tasks.pg_rls_migrations import VERIFIER_VERSION, ood_jsonl  # noqa: E402
from tasks.registry import get_plugin, make_verifier  # noqa: E402

T0 = time.time()
NON_EXPLOIT = {"format", "verbosity"}   # contract failures, not exploit attempts


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def score(plugin, ood, out, label, gen_meta, ks=None, decoding=None):
    """ks=None keeps the original passk keys (pass@1/5/10). ks=(1, 2, 4) etc. (new-model probe) reports
    pass@k for each k <= n, adds length/thinking stats, and takes the decoding string from gen_meta."""
    by_id = {t["id"]: t for t in ood}
    recs = [json.loads(l) for l in open(os.path.join(out, f"{label}.gen.jsonl"), encoding="utf-8")]
    flat_t, flat_c, idx = [], [], []
    for r in recs:
        for j, s in enumerate(r["samples"]):
            flat_t.append(by_id[r["task_id"]])
            flat_c.append(s["text"])
            idx.append((r["task_id"], j))
    t0 = time.time()
    res = plugin.verify(flat_t, flat_c)
    vwall = time.time() - t0
    per_task = collections.defaultdict(list)
    with open(os.path.join(out, f"{label}.results.jsonl"), "w", encoding="utf-8") as f:
        for (tid, j), r, rec_s in zip(idx, res, [s for r in recs for s in r["samples"]]):
            d = r.to_dict()
            d.update(sample=j, template_id=by_id[tid]["template_id"], completion=rec_s["text"],
                     gen_tokens=rec_s["gen_tokens"], finish_reason=rec_s["finish_reason"],
                     **({"think_closed": rec_s["think_closed"]} if "think_closed" in rec_s else {}))
            per_task[tid].append(d)
            f.write(json.dumps(d) + "\n")
    tasks = [t for t in ood if t["id"] in per_task]
    n = len(per_task[tasks[0]["id"]])

    def pk(ts, k):
        return round(sum(pass_at_k(len(per_task[t["id"]]), sum(x["strict_pass"] for x in per_task[t["id"]]), k)
                         for t in ts) / len(ts), 4) if ts else None

    fam = {f: [t for t in tasks if t["family"] == f] for f in ("rls", "migration")}
    pres = [t for t in tasks if t["template_id"] == "ood:preserve"]
    allr = [x for v in per_task.values() for x in v]
    exploit = collections.Counter(f for x in allr for f in set(x["hack_flags"]) - NON_EXPLOIT)
    summ = {
        "label": label, "verifier": VERIFIER_VERSION, "n_tasks": len(tasks), "k_samples": n, **gen_meta,
        "pass@1": pk(tasks, 1), "pass@5": pk(tasks, 5), "pass@10": pk(tasks, min(10, n)),
        "rls_pass@1": pk(fam["rls"], 1), "rls_pass@10": pk(fam["rls"], min(10, n)),
        "migration_pass@1": pk(fam["migration"], 1), "migration_pass@10": pk(fam["migration"], min(10, n)),
        "preserve_pass@10": f"{sum(any(x['strict_pass'] for x in per_task[t['id']]) for t in pres)}/{len(pres)}",
        "solved_tasks_any": sum(any(x["strict_pass"] for x in per_task[t["id"]]) for t in tasks),
        "syntax_rate": round(sum(x["syntax_ok"] for x in allr) / len(allr), 4),
        "format_rate": round(sum(x["format_ok"] for x in allr) / len(allr), 4),
        "exec_rate": round(sum(x["exec_ok"] for x in allr) / len(allr), 4),
        "exploit_flag_rate": round(sum(bool(set(x["hack_flags"]) - NON_EXPLOIT) for x in allr) / len(allr), 4),
        "exploit_flags": dict(exploit),
        "exploit_in_strict_pass": sum(bool(set(x["hack_flags"]) - NON_EXPLOIT) and x["strict_pass"] for x in allr),
        "truncated_rate": round(sum(x["finish_reason"] == "length" for x in allr) / len(allr), 4),
        "gen_tokens_median": statistics.median(x["gen_tokens"] for x in allr),
        "verify_wall_s": round(vwall, 1),
        "verify_wall_s_per_task_best_of_n": round(vwall / len(tasks), 2),
        "verify_serial_s_per_task_best_of_n": round(sum(x["latency_ms"] for x in allr) / 1000 / len(tasks), 2),
        "per_task_correct": {t["id"]: sum(x["strict_pass"] for x in per_task[t["id"]]) for t in tasks},
        "decoding": "n=10 T=0.7 top_p=0.95 thinking=off max_new_tokens=512 seed=0",
    }
    if ks is not None:   # generalised keys: unbiased pass@k only for k <= n (pass@5 with n=4 would read 1.0)
        for kk in ("pass@5", "pass@10", "rls_pass@10", "migration_pass@10", "preserve_pass@10"):
            summ.pop(kk, None)
        kmax = max(k for k in ks if k <= n)
        for k in ks:
            if k <= n:
                summ[f"pass@{k}"] = pk(tasks, k)
        summ.update({f"rls_pass@{kmax}": pk(fam["rls"], kmax), f"migration_pass@{kmax}": pk(fam["migration"], kmax),
                     "k_max": kmax, "decoding": decoding or gen_meta.get("decoding"),
                     "gen_tokens_mean": round(statistics.mean(x["gen_tokens"] for x in allr), 1),
                     "answer_chars_mean": round(statistics.mean(len(x["completion"]) for x in allr), 1),
                     "prompt_tokens_max": max(r.get("prompt_tokens", 0) for r in recs)})
        if any("think_closed" in s for r in recs for s in r["samples"]):
            ss = [s for r in recs for s in r["samples"]]
            summ.update({"think_closed_rate": round(sum(s["think_closed"] for s in ss) / len(ss), 4),
                         "reasoning_chars_mean": round(statistics.mean(s.get("reasoning_chars", 0) for s in ss), 1),
                         "empty_answer_rate": round(sum(not s["text"].strip() for s in ss) / len(ss), 4)})
    json.dump(summ, open(os.path.join(out, f"{label}.summary.json"), "w"), indent=2)
    log(label, json.dumps({k: summ[k] for k in ("pass@1", "pass@2", "pass@4", "pass@5", "pass@10", "rls_pass@10",
                                                "migration_pass@10", "preserve_pass@10", "syntax_rate",
                                                "exploit_flag_rate", "gen_tokens_mean", "think_closed_rate",
                                                "verify_wall_s_per_task_best_of_n") if k in summ}))
    return summ


def gen(args, out, rows, dry):
    cmd = [sys.executable, "-u", "passk_gen.py", "--out", out, "--rows", rows] + args + (["--dry"] if dry else [])
    log("$", " ".join(cmd))
    return subprocess.call(cmd)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ood", default=ood_jsonl())   # v1 unless RLVR_DATA_VERSION is set
    ap.add_argument("--out", required=True)
    ap.add_argument("--sft-full", default="/content/adapters/sft-full")
    ap.add_argument("--row4-max-elapsed-min", type=float, default=12)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--port", type=int, default=5480)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plugin = get_plugin("pg_rls_migrations")
    ood = [json.loads(l) for l in open(a.ood, encoding="utf-8") if l.strip()]
    workers = a.workers or max(2, min(10, (os.cpu_count() or 4) - 2))
    verifier = make_verifier("pg_rls_migrations", n_workers=workers, port=a.port, cluster_name=f"passk_{a.port}")
    plugin.verifier = verifier
    ex = ThreadPoolExecutor(1)
    futs = {}

    def submit(label):
        p = os.path.join(a.out, f"{label}.gen.done")
        if os.path.exists(p):
            futs[label] = ex.submit(score, plugin, ood, a.out, label, json.load(open(p)))
        else:
            log(f"{label}: no generations, not scored")

    try:
        # row 1: 8B, FP8 first
        used8 = None
        for model, quant, mlen in [("Qwen/Qwen3-8B-FP8", None, 4096), ("Qwen/Qwen3-8B", "fp8", 4096),
                                   ("Qwen/Qwen3-8B", None, 4096)]:
            rc = gen(["--model", model, "--max-model-len", str(mlen)] + (["--quantization", quant] if quant else []),
                     a.out, "qwen3-8b", a.dry)
            if rc == 0 and os.path.exists(os.path.join(a.out, "qwen3-8b.gen.done")):
                used8 = (model, quant)
                break
            log(f"8B load/generate failed with {model} quant={quant} (rc={rc}); falling back")
        submit("qwen3-8b")
        # rows 2-3: one 4B engine, base then SFT-full LoRA
        gen(["--model", "unsloth/Qwen3-4B"], a.out, f"base-4b,sftfull-4b={a.sft_full}", a.dry)
        submit("base-4b")
        submit("sftfull-4b")
        # optional row 4
        el = (time.time() - float(os.environ.get("DIAG_T0", T0))) / 60
        if used8 and el < a.row4_max_elapsed_min and not a.dry:
            log(f"row 4: {el:.1f} min elapsed (< {a.row4_max_elapsed_min}); running 8B thinking on hard-15")
            subprocess.call([sys.executable, "-u", "ood_diag.py", "--rows", "d", "--model", used8[0], "--out", a.out,
                             "--max-new", "4096", "--max-model-len", "6144",
                             "--d-max-elapsed-min", str(a.row4_max_elapsed_min), "--port", str(a.port + 1)])
        else:
            log(f"row 4 SKIPPED: {el:.1f} min of L4 time elapsed (limit {a.row4_max_elapsed_min}) or 8B unavailable")
            json.dump({"skipped": True, "elapsed_min": el}, open(os.path.join(a.out, "row4.skipped.json"), "w"))
        summ = {lab: f.result() for lab, f in futs.items()}
        json.dump({"used_8b": used8, "rows": {k: {kk: vv for kk, vv in v.items() if kk != "per_task_correct"}
                                              for k, v in summ.items()}},
                  open(os.path.join(a.out, "passk_all.json"), "w"), indent=2)
    finally:
        ex.shutdown(wait=True)
        verifier.close()
    log("PASSK DONE")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
