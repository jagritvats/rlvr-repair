"""Turn-2 pilot, step 3: 2-turn execution-feedback eval (greedy, thinking off, 512 tokens/turn) of the pilot
adapter and of SFT-full, in one engine, on the 45 OOD tasks and the 86 ID test tasks. Same protocol as
ood_diag Row C, so SFT-full here re-measures Row C in the same session (paired comparison).

  python pilot_eval.py --pilot /content/out/pilot/grpo2t-final --out /content/out/pilot/eval
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ood_diag import Engine, log, run_two_turn  # noqa: E402
from tasks.pg_rls_migrations import ood_jsonl  # noqa: E402
from tasks.registry import get_plugin, make_verifier  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3-4B")
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--sft-full", default="/content/adapters/sft-full")
    ap.add_argument("--ood", default=ood_jsonl())   # v1 unless RLVR_DATA_VERSION is set
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=5481)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plugin = get_plugin("pg_rls_migrations")
    ood = [json.loads(l) for l in open(a.ood, encoding="utf-8") if l.strip()]
    test = plugin.load_split("test")
    plugin.verifier = make_verifier("pg_rls_migrations", n_workers=max(2, min(8, (os.cpu_count() or 4) - 2)),
                                    port=a.port, cluster_name=f"peval_{a.port}")
    try:
        eng = Engine(a.model, 32, 4096, 0.85)
        for name, ad in (("pilot", a.pilot), ("sftfull", a.sft_full)):
            run_two_turn(eng, plugin, ood, f"{name}_ood_2turn", a.out, ad)
            run_two_turn(eng, plugin, test, f"{name}_id_2turn", a.out, ad)
    finally:
        plugin.verifier.close()
    log("PILOT EVAL DONE")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
