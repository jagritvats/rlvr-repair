"""Cast a LoRA adapter's weights to bf16 in place (lossless for the bf16 vLLM eval / 4-bit QLoRA GRPO init).

  python scripts/lora_bf16.py DIR [DIR ...]      # DIR holds adapter_model.safetensors + adapter_config.json

Writes adapter_model.safetensors.bf16tmp, checks every key/shape and that max |fp32 - bf16| is within bf16
rounding, then atomically replaces the original. Prints one JSON line per adapter.
"""
from __future__ import annotations

import json
import os
import sys

import torch
from safetensors.torch import load_file, save_file


def convert(d: str) -> dict:
    src = os.path.join(d, "adapter_model.safetensors")
    sd = load_file(src)
    before = os.path.getsize(src)
    if all(v.dtype == torch.bfloat16 for v in sd.values()):
        return {"dir": d, "already_bf16": True, "bytes": before}
    out = {k: v.to(torch.bfloat16).contiguous() for k, v in sd.items()}
    tmp = src + ".bf16tmp"
    save_file(out, tmp, metadata={"format": "pt"})
    back = load_file(tmp)
    assert set(back) == set(sd) and all(back[k].shape == sd[k].shape for k in sd)
    rel = max(float(((back[k].float() - sd[k].float()).abs().max()) / (sd[k].float().abs().max() + 1e-12)) for k in sd)
    assert rel < 1e-2, rel
    os.replace(tmp, src)
    return {"dir": d, "tensors": len(sd), "bytes_fp32": before, "bytes_bf16": os.path.getsize(src),
            "max_rel_err": rel}


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(json.dumps(convert(d)), flush=True)
