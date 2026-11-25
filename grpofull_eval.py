"""Track A fix 2, eval: single-turn GRPO-from-SFT-full vs SFT-full, same protocol as the L4 SFT-full numbers.

  python grpofull_eval.py --grpo /content/out/grpofull/grpofull-final --out /content/out/grpofull/eval [--dry]

Uses pilot_eval.py's path exactly: one vLLM engine (unsloth/Qwen3-4B, LoRA r=32, max_len 4096, util 0.85),
ood_diag.run_two_turn (turn 1 = greedy, thinking off, 512 tokens; the field t1_strict is the 1-turn result),
frozen Verifier v2, on the 45 OOD tasks and the 86 ID test tasks (v1 data). Turn 2 (execution feedback) comes
for free from the same call and is reported as a secondary number. SFT-full is re-measured in the same engine
as a determinism check against results/pilot/sftfull_*_2turn.results.jsonl.
--dry: CPU-only plumbing check; a fake engine answers with reference / negative patches (real verifier).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class FakeEngine:
    """Dry-run stand-in for ood_diag.Engine: reference patch for even tasks, first negative for odd ones."""

    def __init__(self, tasks):
        self.by_prompt = {}
        for i, t in enumerate(tasks):
            negs = t.get("negative_patches") or []
            sql = t["reference_patch"] if (i % 2 == 0 or not negs) else negs[0]
            self.by_prompt[t["_key"]] = f"Reasoning: dry run.\n```sql\n{sql}\n```"

    def chat(self, convs, think, sp, adapter=None):
        outs = []
        for c in convs:
            key = next(m["content"] for m in c if m["role"] == "user")
            outs.append((self.by_prompt.get(key, "no answer"), 1, "stop", 1))
        return outs, 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3-4B")
    ap.add_argument("--grpo", required=True)
    ap.add_argument("--sft-full", default="/content/adapters/sft-full")
    ap.add_argument("--ood", default="data/pg_rls_migrations_ood/ood.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=5482)
    ap.add_argument("--skip-sftfull", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.dry:   # run_two_turn imports vllm.SamplingParams; give it a stub
        sys.modules["vllm"] = types.SimpleNamespace(SamplingParams=lambda **kw: kw)
    from ood_diag import Engine, log, run_two_turn
    from tasks.registry import get_plugin, make_verifier

    os.makedirs(a.out, exist_ok=True)
    plugin = get_plugin("pg_rls_migrations")
    ood = [json.loads(l) for l in open(a.ood, encoding="utf-8") if l.strip()]
    test = plugin.load_split("test")
    plugin.verifier = make_verifier("pg_rls_migrations", n_workers=max(2, min(8, (os.cpu_count() or 4) - 2)),
                                    port=a.port, cluster_name=f"gfeval_{a.port}")
    try:
        if a.dry:
            for t in ood + test:
                t["_key"] = next(m["content"] for m in plugin.build_messages(t) if m["role"] == "user")
            eng = FakeEngine(ood + test)
        else:
            eng = Engine(a.model, 32, 4096, 0.85)
        rows = [("grpofull", a.grpo)] + ([] if a.skip_sftfull else [("sftfull", a.sft_full)])
        for name, ad in rows:
            run_two_turn(eng, plugin, ood, f"{name}_ood_2turn", a.out, ad)
            run_two_turn(eng, plugin, test, f"{name}_id_2turn", a.out, ad)
    finally:
        plugin.verifier.close()
    log("GRPOFULL EVAL DONE")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
