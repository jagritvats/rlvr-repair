"""Data v2 retraining evals in ONE vLLM engine per call (RUNBOOK_TRAIN_V2.md; phase `trainv2` of
scripts/colab_gpu_job.py). Same engine settings and scoring as control_eval.py (greedy, 512 tokens, thinking off,
LoRA r=32, max_len 4096, frozen Verifier v2).

  --stage select   pre-registered checkpoint selection for SFT-full-v2: every <run-dir>/sft/checkpoint-* and the
                   final <run-dir>/sft-full-v2 decoded on the v2 val split; highest strict pass wins, ties go to the
                   LATER checkpoint. Writes gate.json (the stop rule for GRPO), then evaluates base (TRAINV2_EVAL_BASE,
                   default 1) and the selected adapter on every suite in the same engine.
  --stage eval     one adapter (--adapter, --label) on every suite.
  --stage summary  collects <out>/*.summary.json into trainv2_summary.{json,md} (strict pass per row x suite).
Suites: id_v2_test (data v2 test, 320), ood_v1 (frozen 45), ood_v11 (45, clarified wording), hard (the hard OOD suite,
if data/pg_rls_migrations_ood_hard/ood_hard.jsonl is present), v1_test (frozen v1 test, 86, for comparability).
--dry: oracle completions instead of generation (CPU plumbing check).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from control_eval import Gen, log, score_row  # noqa: E402
from tasks.registry import get_plugin, make_verifier  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
HARD = os.path.join(ROOT, "data", "pg_rls_migrations_ood_hard", "ood_hard.jsonl")


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def suites(plugin, hard: str) -> dict[str, list[dict]]:
    s = {"id_v2_test": plugin.load_split("test"),
         "ood_v1": load(os.path.join(ROOT, "data", "pg_rls_migrations_ood", "ood.jsonl")),
         "ood_v11": load(os.path.join(ROOT, "data", "pg_rls_migrations_ood_v1.1", "ood.jsonl")),
         "v1_test": load(os.path.join(ROOT, "data", "pg_rls_migrations", "test.jsonl"))}
    if os.path.exists(hard):
        s["hard"] = [t for t in load(hard) if {"family", "setup_sql", "spec"} <= set(t)]
    else:
        log(f"hard suite {hard} not present: skipped (copy it in before bundling, see RUNBOOK_TRAIN_V2.md)")
    return s


def eval_all(gen, plugin, label: str, adapter: str | None, out: str, hard: str) -> dict:
    res = {}
    for name, tasks in suites(plugin, hard).items():
        comps, lat = gen(plugin, tasks, adapter)
        rep = score_row(out, plugin, f"{label}__{name}", tasks, [c[0] for c in comps], lat,
                        {"suite": name, "adapter": adapter})
        res[name] = rep["overall"]["strict_pass"]["rate"]
    return res


def summary(out: str) -> None:
    rows: dict[str, dict] = {}
    for p in sorted(glob.glob(os.path.join(out, "*__*.summary.json"))):
        rep = json.load(open(p, encoding="utf-8"))
        label, suite = os.path.basename(p)[:-len(".summary.json")].split("__", 1)
        o = rep["overall"]
        rows.setdefault(label, {})[suite] = {k: o[k]["rate"] for k in ("strict_pass", "format_ok") if k in o} | {
            "n": o["strict_pass"]["n"], "ci95": o["strict_pass"]["ci95"]}
    gate = json.load(open(os.path.join(out, "gate.json"))) if os.path.exists(os.path.join(out, "gate.json")) else None
    json.dump({"rows": rows, "gate": gate}, open(os.path.join(out, "trainv2_summary.json"), "w"), indent=2)
    suites_ = ["id_v2_test", "ood_v1", "ood_v11", "hard", "v1_test"]
    lines = ["| row | " + " | ".join(suites_) + " |", "|---|" + "---|" * len(suites_)]
    for label, d in rows.items():
        cells = []
        for s in suites_:
            v = d.get(s)
            cells.append("-" if not v or v["strict_pass"] is None else f"{100 * v['strict_pass']:.1f} (n={v['n']})")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    open(os.path.join(out, "trainv2_summary.md"), "w").write("\n".join(lines) + "\n")
    log("\n" + "\n".join(lines))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["select", "eval", "summary"], required=True)
    ap.add_argument("--model", default="unsloth/Qwen3-4B")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data-version", default="v2")
    ap.add_argument("--hard", default=HARD)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--port", type=int, default=5486)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.stage == "summary":
        summary(a.out)
        return 0
    plugin = get_plugin("pg_rls_migrations", data_version=a.data_version)
    workers = max(2, min(8, (os.cpu_count() or 4) - 2))
    plugin.verifier = make_verifier("pg_rls_migrations", n_workers=workers, port=a.port, cluster_name=f"tv2_{a.port}")
    gen = Gen(a.model, a.dry, a.gpu_util, a.lora_rank)
    try:
        if a.stage == "select":
            val = plugin.load_split("val")
            cands = sorted(glob.glob(os.path.join(a.run_dir, "sft", "checkpoint-*")),
                           key=lambda p: int(p.rsplit("-", 1)[-1]))
            cands = [c for c in cands if os.path.exists(os.path.join(c, "adapter_model.safetensors"))]
            cands.append(os.path.join(a.run_dir, "sft-full-v2"))
            scores = []
            for i, c in enumerate(cands):
                comps, lat = gen(plugin, val, c)
                rep = score_row(a.out, plugin, f"sftv2_val_{os.path.basename(c)}", val, [x[0] for x in comps], lat,
                                {"split": "val", "adapter": c})
                o = rep["overall"]
                scores.append((o["strict_pass"]["rate"], i, c, o["format_ok"]["rate"]))
            best = max(scores)
            sel = best[2]
            keep = os.path.join(a.run_dir, "sft-full-v2-selected")
            if "/checkpoint-" in sel.replace("\\", "/") and not a.dry:
                shutil.copytree(sel, keep, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("optimizer.pt", "scheduler.pt", "rng_state*"))
                sel = keep
            g_val = float(os.environ.get("TRAINV2_GATE_VAL", "0.5"))
            g_fmt = float(os.environ.get("TRAINV2_GATE_FORMAT", "0.95"))
            gate = {"rule": "max val strict pass; ties -> later checkpoint", "selected": sel, "selected_from": best[2],
                    "val_strict": best[0], "val_format_ok": best[3], "thresholds": {"val_strict": g_val, "format": g_fmt},
                    "pass": best[0] >= g_val and best[3] >= g_fmt,
                    "scores": [{"adapter": c, "val_strict": s, "format_ok": f} for s, _, c, f in scores]}
            json.dump(gate, open(os.path.join(a.out, "gate.json"), "w"), indent=2)
            log(f"selected {sel} (val strict {best[0]:.3f}, format {best[3]:.3f}); gate pass={gate['pass']}")
            if os.environ.get("TRAINV2_EVAL_BASE", "1") == "1":
                eval_all(gen, plugin, "base", None, a.out, a.hard)
            eval_all(gen, plugin, "sft_full_v2", sel, a.out, a.hard)
        else:
            eval_all(gen, plugin, a.label or re.sub(r"\W+", "_", os.path.basename(a.adapter)), a.adapter, a.out, a.hard)
    finally:
        plugin.verifier.close()
    log(f"TRAINV2 EVAL {a.stage} DONE")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
