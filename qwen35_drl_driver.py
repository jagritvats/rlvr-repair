"""Orchestrator for Gated Decoupled Iterative DPO+RPO on Qwen3.5-9B (1x L4, ~2.8-3.2 CU).

  python qwen35_drl_driver.py --init-adapter /content/adapters/ep1 --out /content/out/qwen35_drl \
      --deadline-min 76 [--dry]

Pipeline (each stage in its own subprocess so GPU memory is 100% freed between vLLM & bf16 LoRA):
  1. r1_rollout:  ep1 OOD-45 pass@10 baseline + k=8 train rollouts (2,744 samples) + pair mining
  2. r1_update:   bf16 LoRA DPO+RPO (beta=0.1 to base, alpha=0.15) -> drl_r1
  3. r2_rollout:  drl_r1 greedy (val/id/ood/hard) + OOD-45 pass@10 + k=8 train rollouts + pair mining
  4. r2_update:   bf16 LoRA DPO+RPO (if deadline permits) -> drl_r2
  5. final_eval:  drl_r2 greedy (val/id/ood/hard) + OOD-45 & Hard-40 pass@10

Pre-registered gate:
  PASS if best DRL round achieves (OOD-45 greedy >= 60.0%) OR
  (OOD-45 RLS pass@10 >= 75.0% AND OOD-45 greedy >= 55.0%).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PYTHONUNBUFFERED", "1")

T0 = float(os.environ.get("QWEN35DRL_T0", time.time()))
MODEL_ID = os.environ.get("QWEN35DRL_MODEL", "Qwen/Qwen3.5-9B")


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def run_sub(cmd: list[str], tag: str) -> int:
    log(f"=== {tag}: {' '.join(cmd)} ===")
    t0 = time.time()
    rc = subprocess.call(cmd)
    log(f"=== {tag} rc={rc} in {(time.time() - t0)/60:.1f}m ===")
    return rc


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_vs(res_a_path: str, res_b_path: str) -> dict | None:
    if not (os.path.exists(res_a_path) and os.path.exists(res_b_path)):
        return None
    a = {r["task_id"]: bool(r["strict_pass"]) for r in map(json.loads, open(res_a_path, encoding="utf-8"))}
    b = {r["task_id"]: bool(r["strict_pass"]) for r in map(json.loads, open(res_b_path, encoding="utf-8"))}
    ids = sorted(set(a) & set(b))
    b_only = sum(b[i] and not a[i] for i in ids)
    a_only = sum(a[i] and not b[i] for i in ids)
    return {"n": len(ids), "gained": b_only, "lost": a_only,
            "delta_pp": round(100.0 * (b_only - a_only) / max(1, len(ids)), 1),
            "mcnemar_p": round(exact_mcnemar_p(b_only, a_only), 4)}


def write_report(out_dir: str, data: dict) -> None:
    lines = [
        "# RESULTS_QWEN35_DRL: Qwen3.5-9B Decoupled Iterative DPO+RPO (1x L4)",
        "",
        f"- Model: `{MODEL_ID}` | Init: `ep1` (`bf16` LoRA `r=16`) | KL anchor: **base Qwen3.5-9B** (`beta={data['beta']}`, `rpo_alpha={data['rpo_alpha']}`)",
        f"- Total VM elapsed: **{data['elapsed_min']:.1f} min** | Gate verdict: **{data['gate']['verdict']}** ({data['gate']['detail']})",
        "",
        "## 1. Greedy Execution Progression (thinking off, 512 tokens, Verifier v2)",
        "",
        "| Model | Val-40 | ID Test-86 | **OOD-45** (RLS / Mig) | **Hard-40** | OOD Syntax | Exploits in pass |",
        "|---|---|---|---|---|---|---|",
        "| ref: Qwen3.5-9B untrained (pass@1, T=0.7) | — | — | **27.6%** | 1.8% | 75.8% | 0 |",
        "| ref: Qwen3.5-9B SFT `ep1` (start) | 87.5% (35/40) | 86.0% (74/86) | **44.4%** (44.8 / 43.8) | 0.0% (0/40) | 100.0% | 0 |",
        "| ref: Qwen3.5-9B SFT `ep3_5` (val-sel SFT) | 95.0% (38/40) | 90.7% (78/86) | **48.9%** (41.4 / 62.5) | 2.5% (1/40) | 95.6% | 0 |",
        "| ref: Best 4B GRPO (3-seed mean) | — | 91.9% | **48.1%** | ~0% | — | 0 |",
    ]
    for lab in ("drl_r1", "drl_r2"):
        g = (data["rounds"].get(lab) or {}).get("greedy") or {}
        if not g:
            continue
        v, idt, ood, hd = g.get("val", {}), g.get("id", {}), g.get("ood", {}), g.get("hard", {})
        lines.append(
            f"| **{lab}** | {v.get('strict','-')}% ({v.get('n_strict','-')}/{v.get('n','-')}) | "
            f"{idt.get('strict','-')}% ({idt.get('n_strict','-')}/{idt.get('n','-')}) | "
            f"**{ood.get('strict','-')}%** ({ood.get('rls_strict','-')}/{ood.get('mig_strict','-')}) | "
            f"**{hd.get('strict','-')}%** ({hd.get('n_strict','-')}/{hd.get('n','-')}) | "
            f"{ood.get('syntax_rate','-')}% | {ood.get('exploits_in_pass', 0)} |"
        )

    lines += [
        "",
        "## 2. Coverage & RLS-Preservation Check (`pass@10`, T=0.7, 512 tokens)",
        "",
        "| Model | Suite | pass@1 | pass@5 | **pass@10** | **RLS p@10** | Mig p@10 | Solved | Syntax | Trunc | Exploits in pass |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
        "| ref: Qwen3.5-9B untrained | OOD-45 | 27.6 | 58.9 | **68.9** | **82.8** | 43.8 | 31/45 | 75.8% | 6.2% | 0 |",
        "| ref: Qwen3.5-9B SFT `ep3_5` | OOD-45 | 46.9 | 63.1 | **66.7** | 62.1 | 75.0 | 30/45 | 94.2% | 0.0% | 0 |",
    ]
    pct = lambda v: f"{100.0 * v:.1f}" if isinstance(v, (int, float)) else "-"  # noqa: E731
    for lab in ("ep1", "drl_r1", "drl_r2"):
        pk = (data["rounds"].get(lab) or {}).get("passk") or {}
        for sp in ("ood", "hard"):
            if sp not in pk:
                continue
            s = pk[sp]
            lines.append(
                f"| **{lab}** | {s.get('suite', sp)} | {pct(s.get('pass@1'))} | {pct(s.get('pass@5'))} | "
                f"**{pct(s.get('pass@10'))}** | **{pct(s.get('rls_pass@10'))}** | {pct(s.get('migration_pass@10'))} | "
                f"{s.get('solved_tasks_any','-')}/{s.get('n_tasks','-')} | {pct(s.get('syntax_rate'))}% | "
                f"{pct(s.get('truncated_rate'))}% | {s.get('exploit_in_strict_pass', 0)} |"
            )

    lines += ["", "## 3. Rollout & Update Diagnostics"]
    for rn in ("r1", "r2"):
        rs = (data.get("rollout_stats") or {}).get(rn)
        us = (data.get("update_stats") or {}).get(rn)
        if rs:
            lines.append(f"- **{rn} rollout:** `{rs}`")
        if us:
            sl = us.get("step_logs") or []
            brief = {k: us.get(k) for k in ("n_pairs", "steps_done", "train_wall_min")}
            if sl:
                brief["first_step"] = {k: sl[0][k] for k in ("total_loss", "margin", "acc", "w_delta", "l_delta")}
                brief["last_step"] = {k: sl[-1][k] for k in ("total_loss", "margin", "acc", "w_delta", "l_delta")}
            lines.append(f"- **{rn} update:** `{brief}`")

    with open(os.path.join(out_dir, "RESULTS_QWEN35_DRL.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--init-adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline-min", type=float, default=76.0)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--rpo-alpha", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-steps", type=int, default=55)
    ap.add_argument("--preseeded-r1", default=None, help="dir with pre-mined pairs.jsonl + rollout_summary.json to skip r1_rollout")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    deadline = T0 + a.deadline_min * 60.0
    dry_f = ["--dry"] if a.dry else []
    py = sys.executable

    left_min = lambda: (deadline - time.time()) / 60.0  # noqa: E731
    rounds_out: dict = {}
    rollout_stats: dict = {}
    update_stats: dict = {}

    # --- Round 1: ep1 OOD pass@10 + train rollouts -> drl_r1 (or reuse pre-mined r1 pairs!) ---
    r1_dir = os.path.join(a.out, "r1")
    os.makedirs(r1_dir, exist_ok=True)
    if a.preseeded_r1 and os.path.exists(os.path.join(a.preseeded_r1, "pairs.jsonl")):
        import shutil
        shutil.copy2(os.path.join(a.preseeded_r1, "pairs.jsonl"), os.path.join(r1_dir, "pairs.jsonl"))
        rs_p = os.path.join(a.preseeded_r1, "rollout_summary.json")
        if os.path.exists(rs_p):
            shutil.copy2(rs_p, os.path.join(r1_dir, "rollout_summary.json"))
            r1_sum = json.load(open(rs_p, encoding="utf-8"))
        else:
            r1_sum = {"passk": {}, "rollout": {"reused_pairs": True}}
        log(f"reusing pre-mined Round 1 pairs from {a.preseeded_r1} (skipping r1_rollout)")
    else:
        rc = run_sub([py, "-u", "qwen35_drl_rollout.py", "--model", a.model, "--adapter", a.init_adapter,
                      "--label", "ep1", "--out", r1_dir, "--round", "1", "--k", str(a.k),
                      "--eval-passk", "ood", "--port", "5494"] + dry_f, "r1_rollout")
        if rc != 0:
            raise SystemExit(rc)
        r1_sum = json.load(open(os.path.join(r1_dir, "rollout_summary.json"), encoding="utf-8"))
    rounds_out["ep1"] = {"passk": r1_sum.get("passk")}
    rollout_stats["r1"] = r1_sum.get("rollout")

    drl_r1_ad = os.path.join(a.out, "drl_r1")
    rc = run_sub([py, "-u", "qwen35_drl_update.py", "--model", a.model, "--init-adapter", a.init_adapter,
                  "--pairs", os.path.join(r1_dir, "pairs.jsonl"), "--out-adapter", drl_r1_ad,
                  "--metrics", os.path.join(r1_dir, "update_metrics.json"),
                  "--beta", str(a.beta), "--rpo-alpha", str(a.rpo_alpha), "--lr", str(a.lr),
                  "--max-steps", str(a.max_steps), "--wall-clock-min", f"{min(16.0, max(5.0, left_min() - 12.0)):.1f}"] + dry_f,
                 "r1_update")
    if rc != 0:
        raise SystemExit(rc)
    update_stats["r1"] = json.load(open(os.path.join(r1_dir, "update_metrics.json"), encoding="utf-8"))

    # --- Round 2: eval drl_r1 (greedy + OOD pass@10) + rollouts if enough time for R2 update + final eval ---
    do_r2 = a.dry or left_min() >= 28.0
    r2_dir = os.path.join(a.out, "r2")
    r2_cmd = [py, "-u", "qwen35_drl_rollout.py", "--model", a.model, "--adapter", drl_r1_ad,
              "--label", "drl_r1", "--out", r2_dir, "--round", "2", "--k", str(a.k),
              "--eval-greedy", "--eval-passk", "ood" if do_r2 else "ood,hard", "--port", "5495"] + dry_f
    if not do_r2:
        r2_cmd.append("--eval-only")
        log(f"skipping Round 2 training ({left_min():.1f}m left < 28m); evaluating drl_r1 on all suites")
    rc = run_sub(r2_cmd, "r2_rollout_eval")
    if rc != 0:
        raise SystemExit(rc)
    r2_sum = json.load(open(os.path.join(r2_dir, "rollout_summary.json"), encoding="utf-8"))
    rounds_out["drl_r1"] = {"greedy": r2_sum.get("greedy"), "passk": r2_sum.get("passk")}
    if r2_sum.get("rollout"):
        rollout_stats["r2"] = r2_sum.get("rollout")

    if do_r2 and (a.dry or left_min() >= 15.0):
        drl_r2_ad = os.path.join(a.out, "drl_r2")
        rc = run_sub([py, "-u", "qwen35_drl_update.py", "--model", a.model, "--init-adapter", drl_r1_ad,
                      "--pairs", os.path.join(r2_dir, "pairs.jsonl"), "--out-adapter", drl_r2_ad,
                      "--metrics", os.path.join(r2_dir, "update_metrics.json"),
                      "--beta", str(a.beta), "--rpo-alpha", str(a.rpo_alpha),
                      "--lr", f"{a.lr * 0.7:.7f}", "--max-steps", str(a.max_steps), "--seed", "3408",
                      "--wall-clock-min", f"{min(14.0, max(5.0, left_min() - 10.0)):.1f}"] + dry_f,
                     "r2_update")
        if rc != 0:
            raise SystemExit(rc)
        update_stats["r2"] = json.load(open(os.path.join(r2_dir, "update_metrics.json"), encoding="utf-8"))

        fe_dir = os.path.join(a.out, "final_eval")
        pk_arg = "ood,hard" if (a.dry or left_min() >= 8.0) else "ood"
        rc = run_sub([py, "-u", "qwen35_drl_rollout.py", "--model", a.model, "--adapter", drl_r2_ad,
                      "--label", "drl_r2", "--out", fe_dir, "--round", "3",
                      "--eval-greedy", "--eval-passk", pk_arg, "--eval-only", "--port", "5496"] + dry_f,
                     "final_eval")
        if rc != 0:
            raise SystemExit(rc)
        fe_sum = json.load(open(os.path.join(fe_dir, "rollout_summary.json"), encoding="utf-8"))
        rounds_out["drl_r2"] = {"greedy": fe_sum.get("greedy"), "passk": fe_sum.get("passk")}

    # Evaluate pre-registered gate across drl_r1 and drl_r2 (best by val-40 greedy!)
    cands = [k for k in ("drl_r1", "drl_r2") if (rounds_out.get(k) or {}).get("greedy")]
    best_lab = max(cands, key=lambda k: (rounds_out[k]["greedy"]["val"]["strict"],
                                         rounds_out[k]["greedy"]["ood"]["strict"]))
    b_ood = rounds_out[best_lab]["greedy"]["ood"]["strict"]
    b_rls_p10 = 100.0 * (rounds_out[best_lab]["passk"].get("ood") or {}).get("rls_pass@10", 0.0)
    gate_pass = (b_ood >= 60.0) or (b_rls_p10 >= 75.0 and b_ood >= 55.0)
    gate = {
        "verdict": "PASS" if gate_pass else "FAIL",
        "selected_round": best_lab,
        "ood_greedy": b_ood,
        "ood_rls_pass10": round(b_rls_p10, 1),
        "rule": "OOD-45 greedy >= 60.0% OR (OOD RLS pass@10 >= 75.0% AND OOD-45 greedy >= 55.0%)",
        "detail": f"best={best_lab}: OOD greedy={b_ood}%, OOD RLS p@10={b_rls_p10:.1f}%",
    }

    elapsed_min = round((time.time() - T0) / 60.0, 2)
    all_data = {"model": a.model, "beta": a.beta, "rpo_alpha": a.rpo_alpha, "lr": a.lr,
                "elapsed_min": elapsed_min, "gate": gate, "rounds": rounds_out,
                "rollout_stats": rollout_stats, "update_stats": update_stats}
    json.dump(all_data, open(os.path.join(a.out, "drl_all.json"), "w"), indent=2)
    write_report(a.out, all_data)
    log(f"QWEN35_DRL DONE in {elapsed_min}m; GATE={gate['verdict']} ({gate['detail']})")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
