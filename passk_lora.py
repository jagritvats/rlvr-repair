"""pass@10 on the 45 OOD tasks for one LoRA on the 4B engine, with passk_eval.py's exact decoding and scoring.

  python passk_lora.py --adapter /content/out/grpofull/grpofull-final --label grpofull-4b --out DIR [--dry]

Generation: passk_gen.py (n=10, T=0.7, top_p 0.95, thinking off, 512 new tokens, seed 0), in its own process.
Scoring: passk_eval.score (frozen Verifier v2, unbiased pass@k for k in {1, 5, 10}). Directly comparable with
results/passk/sftfull-4b.summary.json (same decoding, same seed, same engine settings).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from passk_eval import gen, log, score  # noqa: E402
from tasks.registry import get_plugin, make_verifier  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3-4B")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--label", default="grpofull-4b")
    ap.add_argument("--ood", default="data/pg_rls_migrations_ood/ood.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=5484)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rc = gen(["--model", a.model], a.out, f"{a.label}={a.adapter}", a.dry)
    done = os.path.join(a.out, f"{a.label}.gen.done")
    if rc != 0 or not os.path.exists(done):
        log(f"generation failed rc={rc}")
        return 1
    plugin = get_plugin("pg_rls_migrations")
    ood = [json.loads(l) for l in open(a.ood, encoding="utf-8") if l.strip()]
    plugin.verifier = make_verifier("pg_rls_migrations", n_workers=max(2, min(10, (os.cpu_count() or 4) - 2)),
                                    port=a.port, cluster_name=f"passkl_{a.port}")
    try:
        score(plugin, ood, a.out, a.label, json.load(open(done)))
    finally:
        plugin.verifier.close()
    log("PASSK LORA DONE")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
