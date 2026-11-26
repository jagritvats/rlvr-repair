"""New-model base pass@k probe (eval only): Qwen3.5-9B and Granite-4.2-8B vs the earlier Qwen3 rows.

  python newmodel_eval.py --out /content/out/newmodel/eval --deadline-min 38 [--dry]

Same 1-turn prompts (plugin.build_messages), same decoding as the earlier passk probe (T=0.7, top_p 0.95,
seed per pass), frozen Verifier v2. Rows in priority order (deadline-gated; lower rows are skipped and logged):
  1. thinking OFF, 512 new tokens, n=10:  {qwen35, granite42} x {OOD-45, hard-40}
  2. thinking ON, 4096 new tokens, n=4:   {granite42, qwen35} x OOD-45   (reasoning stripped: think_strip.py)
  3. thinking ON, n=4:                     qwen35 x hard-40
Thinking-on truncation autofix (passk_gen.py, AUTOFIX): before each thinking-on generate group, a pilot of
1 sample x 12 tasks at the 4096 cap; if > 30% of pilot samples hit the cap or leave </think> unclosed, the
group runs at 8192 new tokens with k 4 -> 2 (k 1 if 2 does not fit the deadline). A row still > 30% truncated
is flagged TRUNCATION-BOUND (lower_bound in its summary). Every pass prints a `[gen] TRUNC` line to train.log.
Engine stages (one subprocess each, so GPU memory is released between models):
  A qwen35   max_len 4096: off-ood, off-hard (one shared generate call)
  B granite  max_len 10240: off-ood, off-hard, then on-ood as 2 passes of n=2 (pass 2 only if it fits),
             on-ood keeps QWEN_ON_RESERVE minutes free so qwen35 on-ood (row 2) still fits afterwards
  C qwen35   max_len 10240: on-ood (n=4 in one pass), then on-hard (row 3)
max_len 10240 = longest prompt (1,485 tokens, CPU check) + 8192, loaded up front so the autofix never reloads an
engine; it only caps one sequence (the KV pool is set by gpu_util: >50k tokens for both models in FP8).
Precision: FP8 for both, like the earlier Qwen3-8B row (Qwen/Qwen3-8B-FP8): Granite uses IBM's official
ibm-granite/granite-4.2-8b-fp8 checkpoint; Qwen3.5-9B (no official FP8 at 9B) uses vLLM online fp8, text only.
bf16 would leave ~2 GB of KV/state cache on a 24 GB L4. Fallback chains below (a failed load tries the next).
Each finished stage is scored on the VM's CPUs in a background thread while the next stage generates.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from passk_eval import score  # noqa: E402
from tasks.registry import get_plugin, make_verifier  # noqa: E402

T0 = float(os.environ.get("NEWMODEL_T0", time.time()))
OOD = "data/pg_rls_migrations_ood/ood.jsonl"
HARD = "data/pg_rls_migrations_ood_hard/ood_hard.jsonl"
QWEN_ON_RESERVE = 9.0      # min: qwen35 reload (cached weights + compile cache) + pilot + on-ood generation
THINK_LEN = 10240          # thinking-on stages: max prompt 1,485 + autofix cap 8192
AUTOFIX = {"pilot_tasks": 12, "threshold": 0.30, "max_new_fix": 8192, "k_fix": 2, "pilot_est_min": 2.0,
           "est_scale_kfix": 1.3}
LOAD_EST = 2.5             # min: engine load + compile when weights are already on disk

ENGINES = {
    "qwen35": [
        {"model": "Qwen/Qwen3.5-9B", "quant": "fp8", "kw": {"language_model_only": True}},
        # only when the previous attempt failed on the language_model_only kwarg itself (older/newer vLLM)
        {"model": "Qwen/Qwen3.5-9B", "quant": "fp8", "kw": {"limit_mm_per_prompt": {"image": 0, "video": 0}},
         "if_prev_log_has": r"(?i)(unexpected keyword|unrecognized|unknown|invalid|no attribute|error)[^\n]*language_model_only"},
        {"model": "Qwen/Qwen3.5-9B", "quant": None, "kw": {"language_model_only": True}, "gpu_util": 0.94},
    ],
    "granite42": [
        {"model": "ibm-granite/granite-4.2-8b-fp8", "quant": None, "kw": {}},
        {"model": "ibm-granite/granite-4.2-8b", "quant": "fp8", "kw": {}},
        {"model": "ibm-granite/granite-4.2-8b", "quant": None, "kw": {}, "gpu_util": 0.94},
    ],
}


def job(label, tasks, thinking, k, max_new, est, passes=1, reserve=0.0):
    return {"label": label, "tasks": tasks, "thinking": thinking, "k": k, "max_new": max_new, "passes": passes,
            "est_min": est, "reserve_min": reserve, **({"autofix": dict(AUTOFIX)} if thinking else {})}


STAGES = [
    ("A", "qwen35", 4096, [job("qwen35-off-ood", OOD, False, 10, 512, 2),
                           job("qwen35-off-hard", HARD, False, 10, 512, 2)]),
    ("B", "granite42", THINK_LEN, [job("granite42-off-ood", OOD, False, 10, 512, 2),
                              job("granite42-off-hard", HARD, False, 10, 512, 2),
                              job("granite42-on-ood", OOD, True, 4, 4096, 5, passes=2, reserve=QWEN_ON_RESERVE)]),
    ("C", "qwen35", THINK_LEN, [job("qwen35-on-ood", OOD, True, 4, 4096, 4),
                           job("qwen35-on-hard", HARD, True, 4, 4096, 4)]),
]


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def run_gen(cfg, max_len, jobs_path, out, deadline, dry):
    """-> (rc, last log lines). Output is echoed to our stdout (train.log) and kept for the fallback decision."""
    cmd = [sys.executable, "-u", "passk_gen.py", "--model", cfg["model"], "--jobs", jobs_path,
           "--out", out, "--max-model-len", str(max_len), "--gpu-util", str(cfg.get("gpu_util", 0.90)),
           "--llm-kw", json.dumps(cfg["kw"]), "--deadline-epoch", str(deadline)]
    if cfg["quant"]:
        cmd += ["--quantization", cfg["quant"]]
    if dry:
        cmd.append("--dry")
    log("$", " ".join(cmd))
    p = subprocess.Popen(cmd, start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         errors="replace")
    tail = collections.deque(maxlen=400)

    def pump():
        for line in p.stdout:
            print(line, end="", flush=True)
            tail.append(line)
    th = threading.Thread(target=pump, daemon=True)
    th.start()
    try:   # watchdog: a generate() still running 1 min past the deadline is killed (finished rows are kept)
        rc = p.wait(timeout=max(30.0, deadline + 60 - time.time()))
    except subprocess.TimeoutExpired:
        log(f"watchdog: {cfg['model']} still running past the deadline; killing its process group")
        os.killpg(p.pid, signal.SIGKILL)
        rc = p.wait()
    th.join(timeout=10)
    return rc, "".join(tail)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline-min", type=float, default=38.0, help="minutes from NEWMODEL_T0 (phase start)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--port", type=int, default=5490)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    deadline = T0 + a.deadline_min * 60
    log(f"deadline in {(deadline - time.time()) / 60:.1f} min")
    plugin = get_plugin("pg_rls_migrations")
    suites = {p: [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()] for p in (OOD, HARD)}
    workers = a.workers or max(2, min(10, (os.cpu_count() or 4) - 2))
    verifier = make_verifier("pg_rls_migrations", n_workers=workers, port=a.port, cluster_name=f"newmodel_{a.port}")
    plugin.verifier = verifier
    ex = ThreadPoolExecutor(1)
    futs, stages_meta, working = {}, [], {}

    def submit(j):
        p = os.path.join(a.out, f"{j['label']}.gen.done")
        if not os.path.exists(p):
            return
        meta = json.load(open(p))
        ks = (1, 5, 10) if not j["thinking"] else (1, 2, 4)
        futs[j["label"]] = ex.submit(score, plugin, suites[j["tasks"]], a.out, j["label"], meta, ks)

    try:
        for name, eng, max_len, jobs in STAGES:
            t_st = time.time()
            need = LOAD_EST + min(j["est_min"] + j["reserve_min"] for j in jobs)
            left = (deadline - time.time()) / 60
            if left < need and not a.dry:
                log(f"stage {name} ({eng}) SKIPPED: {left:.1f} min left < {need:.1f}")
                for j in jobs:
                    json.dump({"label": j["label"], "skipped": True, "reason": "stage deadline",
                               "min_to_deadline": round(left, 2)},
                              open(os.path.join(a.out, f"{j['label']}.skipped.json"), "w"))
                stages_meta.append({"stage": name, "engine": eng, "skipped": True, "min_left": round(left, 2)})
                continue
            jp = os.path.join(a.out, f"jobs_{name}.json")
            json.dump(jobs, open(jp, "w"), indent=1)
            cfgs = ENGINES[eng]
            order = ([working[eng]] if eng in working else []) + [i for i in range(len(cfgs)) if i != working.get(eng)]
            used, rcs, prev_log = None, [], ""
            for ci in order:
                need_txt = cfgs[ci].get("if_prev_log_has")
                if need_txt and not re.search(need_txt, prev_log):
                    continue
                rc, prev_log = run_gen(cfgs[ci], max_len, jp, a.out, deadline, a.dry)
                rcs.append((ci, rc))
                produced = [j for j in jobs if os.path.exists(os.path.join(a.out, f"{j['label']}.gen.done"))
                            or os.path.exists(os.path.join(a.out, f"{j['label']}.skipped.json"))]
                if produced:
                    used = ci
                    working[eng] = ci
                    break
                log(f"stage {name}: {cfgs[ci]['model']} quant={cfgs[ci]['quant']} kw={cfgs[ci]['kw']} produced "
                    f"nothing (rc={rc}); trying the next engine config")
                if time.time() > deadline - 60 * (LOAD_EST + 2):
                    log(f"stage {name}: no time for another engine config")
                    break
            for j in jobs:
                submit(j)
            stages_meta.append({"stage": name, "engine": eng, "config": cfgs[used] if used is not None else None,
                                "attempts": rcs, "wall_s": round(time.time() - t_st, 1),
                                "done": [j["label"] for j in jobs
                                         if os.path.exists(os.path.join(a.out, f"{j['label']}.gen.done"))]})
            log(f"stage {name} finished in {(time.time() - t_st) / 60:.1f} min: {stages_meta[-1]['done']}")
        summ = {}
        for lab, f in futs.items():
            try:
                summ[lab] = f.result()
            except Exception as e:  # noqa: BLE001  (one bad row must not lose the others)
                log(f"scoring {lab} failed: {e!r}")
        skipped = sorted(fn[:-len(".skipped.json")] for fn in os.listdir(a.out) if fn.endswith(".skipped.json"))
        json.dump({"stages": stages_meta, "skipped": skipped, "deadline_min": a.deadline_min,
                   "elapsed_min": round((time.time() - T0) / 60, 2),
                   "rows": {k: {kk: vv for kk, vv in v.items() if kk != "per_task_correct"} for k, v in summ.items()}},
                  open(os.path.join(a.out, "newmodels_all.json"), "w"), indent=2)
        log(f"scored {sorted(summ)}; skipped {skipped}")
    finally:
        ex.shutdown(wait=True)
        verifier.close()
    log("NEWMODEL DONE")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
