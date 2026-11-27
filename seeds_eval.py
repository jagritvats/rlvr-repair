"""Seed-replicate eval (Option C): 1-turn greedy eval of several LoRAs in ONE engine, the L4 SFT-full protocol.

  python seeds_eval.py --rows sftfull_s1=/content/out/seedsft/s1/sft-full,sftfull_s2=... --splits ood,id --out DIR

Same path as pilot_eval.py / grpofull_eval.py / cpt_eval.py: ood_diag.Engine (unsloth/Qwen3-4B, LoRA r=32,
max_model_len 4096, gpu_util 0.85, seed 0) + ood_diag.run_two_turn (turn 1 greedy, thinking off, 512 tokens;
field t1_strict is the 1-turn result), frozen Verifier v2, OOD 45 + ID test 86 (v1 data). Turn 2 (execution
feedback) comes from the same call and is secondary. Writes <label>_{ood,id}_2turn.{results.jsonl,summary.json}.
--dry: CPU-only plumbing check (fake engine: reference patch for even tasks, '' otherwise; real verifier).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class FakeEngine:
    def __init__(self, plugin, tasks):
        self.by_prompt = {}
        for i, t in enumerate(tasks):
            key = next(m["content"] for m in plugin.build_messages(t) if m["role"] == "user")
            self.by_prompt[key] = f"Reasoning: dry run.\n```sql\n{t['reference_patch']}\n```" if i % 2 == 0 else ""

    def chat(self, convs, think, sp, adapter=None):
        outs = []
        for c in convs:
            key = next(m["content"] for m in c if m["role"] == "user")
            outs.append((self.by_prompt.get(key, ""), 1, "stop", 1))
        return outs, 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3-4B")
    ap.add_argument("--rows", required=True, help="label=adapter_dir[,label=adapter_dir...]")
    ap.add_argument("--splits", default="ood,id")
    ap.add_argument("--ood", default="data/pg_rls_migrations_ood/ood.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=5486)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.dry:   # run_two_turn imports vllm.SamplingParams lazily
        sys.modules.setdefault("vllm", types.SimpleNamespace(SamplingParams=lambda **k: k))
    from ood_diag import Engine, log, run_two_turn
    from tasks.registry import get_plugin, make_verifier

    rows = [tuple(x.split("=", 1)) for x in a.rows.split(",") if x]
    for _, ad in rows:
        if not a.dry and not os.path.exists(os.path.join(ad, "adapter_model.safetensors")):
            raise SystemExit(f"missing adapter {ad}")
    os.makedirs(a.out, exist_ok=True)
    plugin = get_plugin("pg_rls_migrations")
    splits = {"ood": [json.loads(l) for l in open(a.ood, encoding="utf-8") if l.strip()],
              "id": plugin.load_split("test")}
    want = [s for s in a.splits.split(",") if s]
    plugin.verifier = make_verifier("pg_rls_migrations", n_workers=max(2, min(8, (os.cpu_count() or 4) - 2)),
                                    port=a.port, cluster_name=f"seeval_{a.port}")
    try:
        eng = FakeEngine(plugin, [t for s in want for t in splits[s]]) if a.dry else Engine(a.model, 32, 4096, 0.85)
        for label, ad in rows:
            for s in want:
                run_two_turn(eng, plugin, splits[s], f"{label}_{s}_2turn", a.out, ad)
    finally:
        plugin.verifier.close()
    json.dump({"model": a.model, "rows": dict(rows), "splits": want,
               "engine": "ood_diag.Engine(lora_rank=32, max_model_len=4096, gpu_util=0.85, seed=0)",
               "decoding": "greedy, thinking off, 512 tokens/turn"},
              open(os.path.join(a.out, "seeds_eval_meta.json"), "w"), indent=2)
    log("SEEDS EVAL DONE")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
