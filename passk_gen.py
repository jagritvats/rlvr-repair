"""pass@k ceiling diagnostic, generation half: k samples per OOD task for one model (optionally base + LoRA rows
from the same engine). It runs as its own process, so the GPU is fully released before the next model loads.

  python passk_gen.py --model Qwen/Qwen3-8B-FP8 --rows qwen3-8b --out DIR
  python passk_gen.py --model unsloth/Qwen3-4B --rows base-4b,sftfull-4b=/content/adapters/sft-full --out DIR

Each row writes DIR/{label}.gen.jsonl, one line per task:
  {task_id, samples: [{text, gen_tokens, finish_reason}], prompt_tokens}
followed by DIR/{label}.gen.done holding the generation wall time.
Decoding: n=K, temperature 0.7, top_p 0.95, thinking off, max_new_tokens 512, seed 0. Prompts are the standard
1-turn task messages (plugin.build_messages), the same ones every earlier row used.
--dry writes fake samples taken from the reference and negative patches (no GPU).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tasks.pg_rls_migrations import ood_jsonl  # noqa: E402
from tasks.registry import get_plugin  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--rows", required=True, help="label[=adapter_path],...")
    ap.add_argument("--ood", default=ood_jsonl())   # v1 unless RLVR_DATA_VERSION is set
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.88)
    ap.add_argument("--adapter-wait-min", type=float, default=12)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plugin = get_plugin("pg_rls_migrations")
    ood = [json.loads(l) for l in open(a.ood, encoding="utf-8") if l.strip()]
    rows = [(r.split("=", 1) + [None])[:2] for r in a.rows.split(",")]
    need_lora = any(ad for _, ad in rows)

    if not a.dry:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
        kw = dict(model=a.model, seed=0, gpu_memory_utilization=a.gpu_util, max_model_len=a.max_model_len)
        if a.quantization:
            kw["quantization"] = a.quantization
        if need_lora:
            kw.update(enable_lora=True, max_lora_rank=32, max_loras=1)
        t_load = time.time()
        llm = LLM(**kw)
        print(f"[gen] loaded {a.model} quant={a.quantization} in {time.time() - t_load:.0f}s", flush=True)
        tok = llm.get_tokenizer()
        prompts = [tok.apply_chat_template(plugin.build_messages(t), tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False) for t in ood]
        sp = SamplingParams(n=a.k, temperature=0.7, top_p=0.95, max_tokens=512, seed=0)

    for i, (label, adapter) in enumerate(rows):
        if adapter and not a.dry:
            t0 = time.time()
            while not os.path.exists(os.path.join(adapter, "adapter_model.safetensors")):
                if time.time() - t0 > a.adapter_wait_min * 60:
                    print(f"[gen] {label}: adapter {adapter} never arrived; row skipped", flush=True)
                    adapter = "MISSING"
                    break
                print(f"[gen] waiting for {adapter}", flush=True)
                time.sleep(10)
            if adapter == "MISSING":
                continue
        t0 = time.time()
        if a.dry:
            recs = []
            for t in ood:
                negs = t.get("negative_patches") or []
                pool = [t["reference_patch"]] + negs
                recs.append({"task_id": t["id"], "prompt_tokens": 0, "samples": [
                    {"text": f"Reasoning: dry.\n```sql\n{pool[j % len(pool)]}\n```", "gen_tokens": 1,
                     "finish_reason": "stop"} for j in range(a.k)]})
        else:
            lora = LoRARequest(f"a{i + 1}", i + 1, adapter) if adapter else None
            outs = llm.generate(prompts, sp, lora_request=lora)
            recs = [{"task_id": t["id"], "prompt_tokens": len(o.prompt_token_ids),
                     "samples": [{"text": c.text, "gen_tokens": len(c.token_ids), "finish_reason": c.finish_reason}
                                 for c in o.outputs]} for t, o in zip(ood, outs)]
        wall = time.time() - t0
        with open(os.path.join(a.out, f"{label}.gen.jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        json.dump({"label": label, "model": a.model, "quantization": a.quantization, "adapter": adapter,
                   "gen_wall_s": wall, "n_samples": sum(len(r["samples"]) for r in recs)},
                  open(os.path.join(a.out, f"{label}.gen.done"), "w"))
        print(f"[gen] {label}: {sum(len(r['samples']) for r in recs)} samples in {wall:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
