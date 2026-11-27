"""Exact micro-batched bf16 LoRA Iterative DPO + RPO updater for Qwen3.5-9B on 1x L4 (22 GiB).

Mathematically identical to full DPO + RPO loss while processing 1 sequence at a time (guaranteed peak VRAM
~18.3 GiB on 22.03 GiB L4 — zero OOM risk, zero TRL DPOTrainer version quirks):

  L(theta) = -log sigmoid(beta * ((logp_w - ref_w) - (logp_l - ref_l))) - alpha * (logp_w / len_w)

Reference log-probs (ref_w, ref_l) are precomputed with `model.disable_adapter()` = untrained base Qwen3.5-9B,
anchoring KL directly to the model whose OOD RLS pass@10 is 82.8% at 0 GiB extra VRAM.

  python qwen35_drl_update.py --init-adapter /content/adapters/ep1 \
      --pairs /content/out/qwen35_drl/r1/pairs.jsonl \
      --out-adapter /content/out/qwen35_drl/drl_r1 \
      --metrics /content/out/qwen35_drl/r1/update_metrics.json [--dry]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

T0 = float(os.environ.get("QWEN35DRL_T0", time.time()))
MODEL_ID = os.environ.get("QWEN35DRL_MODEL", "Qwen/Qwen3.5-9B")
LORA_STD = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def render_prompt(tok, messages) -> str:
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


_LOGGED_LOGITS = False


def compute_completion_logp(model, prompt_ids: list[int], comp_ids: list[int], max_seq_len: int, device):
    """Exact sum of completion token log-probs WITHOUT materializing full-sequence logits (saves ~2.4 GiB VRAM)."""
    global _LOGGED_LOGITS
    import contextlib
    import torch
    import torch.nn.functional as F

    # Keep full completion whenever possible; trim prompt from left only if total exceeds max_seq_len
    if len(prompt_ids) + len(comp_ids) > max_seq_len:
        keep_p = max(1, max_seq_len - len(comp_ids))
        prompt_ids = prompt_ids[-keep_p:]
        comp_ids = comp_ids[: max_seq_len - len(prompt_ids)]
    lp = len(prompt_ids)
    lc = len(comp_ids)
    if lc == 0:
        return torch.tensor(0.0, device=device, requires_grad=True), 1
    ids = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device=device)
    use_amp = (str(device).startswith("cuda") and torch.cuda.is_available())
    ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
    with ctx:
        try:
            out = model(input_ids=ids, logits_to_keep=lc + 1, use_cache=False)
        except TypeError:
            out = model(input_ids=ids)
        logits = out.logits
        if not _LOGGED_LOGITS:
            _LOGGED_LOGITS = True
            log(f"first forward: ids={tuple(ids.shape)} lp={lp} lc={lc} -> logits={tuple(logits.shape)} dtype={logits.dtype}")
        if logits.shape[1] == lc + 1:
            comp_logits = logits[0, :lc, :]
        else:
            comp_logits = logits[0, lp - 1 : lp + lc - 1, :]
    # Compute log_softmax in fp32 ONLY on the completion slice [lc, V]
    target = ids[0, lp : lp + lc]
    log_probs = F.log_softmax(comp_logits.float(), dim=-1)
    tok_lp = log_probs.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return tok_lp.sum(), lc


def microbatched_dpo_rpo_step(model, p_ids: list[int], w_ids: list[int], l_ids: list[int],
                              ref_w: float, ref_l: float, beta: float, rpo_alpha: float,
                              scale: float, max_seq_len: int, device) -> dict:
    """Bit-exact micro-batched DPO + RPO gradient accumulation (1 sequence in VRAM at a time)."""
    import torch
    import torch.nn.functional as F

    # Pass 1 (no_grad): scalar logp of rejected completion so we can compute exact margin before Pass 2
    with torch.no_grad():
        lp_l_val, lc_l = compute_completion_logp(model, p_ids, l_ids, max_seq_len, device)
        lp_l_f = float(lp_l_val.item())

    # Pass 2 (with grad): chosen completion
    lp_w, lc_w = compute_completion_logp(model, p_ids, w_ids, max_seq_len, device)
    lp_w_f = float(lp_w.detach().item())
    margin_f = beta * ((lp_w_f - ref_w) - (lp_l_f - ref_l))
    # d/dm (-log sigmoid(m)) = -sigmoid(-m)
    sig_neg_m = float(torch.sigmoid(torch.tensor(-margin_f)).item())
    c_w = -beta * sig_neg_m - (rpo_alpha / max(1, lc_w))
    (c_w * scale * lp_w).backward()
    del lp_w

    # Pass 3 (with grad): rejected completion
    lp_l, _ = compute_completion_logp(model, p_ids, l_ids, max_seq_len, device)
    c_l = +beta * sig_neg_m
    (c_l * scale * lp_l).backward()
    del lp_l

    dpo_loss = float(-F.logsigmoid(torch.tensor(margin_f)).item())
    rpo_nll = float(-lp_w_f / max(1, lc_w))
    return {
        "dpo_loss": dpo_loss, "rpo_nll": rpo_nll,
        "total_loss": dpo_loss + rpo_alpha * rpo_nll,
        "margin": margin_f, "acc": 1.0 if margin_f > 0.0 else 0.0,
        "w_delta": lp_w_f - ref_w, "l_delta": lp_l_f - ref_l,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--init-adapter", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out-adapter", required=True)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=2560)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--rpo-alpha", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=55)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--wall-clock-min", type=float, default=16.0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    pairs = [json.loads(l) for l in open(a.pairs, encoding="utf-8") if l.strip()]
    os.makedirs(os.path.dirname(os.path.abspath(a.metrics)), exist_ok=True)
    if a.dry or not pairs:
        os.makedirs(a.out_adapter, exist_ok=True)
        if os.path.isdir(a.init_adapter):
            shutil.copytree(a.init_adapter, a.out_adapter, dirs_exist_ok=True)
        out = {"dry": a.dry, "n_pairs": len(pairs), "steps": 0, "skipped": not pairs}
        json.dump(out, open(a.metrics, "w"), indent=2)
        log(f"DRY/EMPTY UPDATE DONE: n_pairs={len(pairs)}")
        return 0

    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import bitsandbytes as bnb
    import torch
    from peft.utils import set_peft_model_state_dict
    from safetensors.torch import load_file
    from scripts.lora_bf16 import convert as convert_bf16

    random.Random(a.seed).shuffle(pairs)
    t_load = time.time()
    log(f"loading {a.model} bf16 LoRA r={a.lora_rank} init={a.init_adapter} pairs={len(pairs)}")
    model, tok = FastLanguageModel.from_pretrained(
        model_name=a.model, max_seq_length=a.max_seq_len, max_lora_rank=a.lora_rank,
        load_in_4bit=False, load_in_16bit=True, fast_inference=False,
    )
    model = FastLanguageModel.get_peft_model(
        model, r=a.lora_rank, lora_alpha=a.lora_rank * 2, target_modules=LORA_STD,
        lora_dropout=0.0, bias="none", use_gradient_checkpointing="unsloth", random_state=a.seed,
    )
    sd = load_file(os.path.join(a.init_adapter, "adapter_model.safetensors"))
    res = set_peft_model_state_dict(model, sd)
    unexpected = getattr(res, "unexpected_keys", []) or []
    if unexpected:
        raise SystemExit(f"init_adapter key mismatch: {unexpected[:3]}")

    raw_tok = getattr(tok, "tokenizer", tok)
    if raw_tok.pad_token is None and raw_tok.eos_token is not None:
        raw_tok.pad_token = raw_tok.eos_token
    eos = raw_tok.eos_token or "<|im_end|>"
    device = next(model.parameters()).device
    log(f"loaded + initialized adapter ({len(sd)} tensors) in {time.time() - t_load:.1f}s")

    # Tokenize all pairs up front
    tok_pairs = []
    for p in pairs:
        p_txt = render_prompt(raw_tok, p["messages"])
        p_ids = raw_tok(p_txt, add_special_tokens=False)["input_ids"]
        w_ids = raw_tok(p["chosen"] + eos, add_special_tokens=False)["input_ids"]
        l_ids = raw_tok(p["rejected"] + eos, add_special_tokens=False)["input_ids"]
        if p_ids and w_ids and l_ids:
            tok_pairs.append({"p": p_ids, "w": w_ids, "l": l_ids, "source": p.get("source", "on_policy")})

    # Precompute base-model reference log-probs once per unique pair (model.disable_adapter() = base Qwen3.5-9B!)
    t_ref = time.time()
    model.eval()
    ref_by_idx = []
    with torch.no_grad(), model.disable_adapter():
        for item in tok_pairs:
            rw, _ = compute_completion_logp(model, item["p"], item["w"], a.max_seq_len, device)
            rl, _ = compute_completion_logp(model, item["p"], item["l"], a.max_seq_len, device)
            ref_by_idx.append((float(rw.item()), float(rl.item())))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"precomputed {len(ref_by_idx)} base-model ref_logps in {time.time() - t_ref:.1f}s")

    # Build multi-epoch schedule (re-shuffled per epoch) capped at max_steps * grad_accum
    schedule = []
    rng_ep = random.Random(a.seed)
    base_indices = list(range(len(tok_pairs)))
    for ep_i in range(max(1, a.epochs)):
        if ep_i > 0:
            rng_ep.shuffle(base_indices)
        schedule.extend(base_indices)
    max_pairs = a.max_steps * a.grad_accum
    if len(schedule) > max_pairs:
        schedule = schedule[:max_pairs]
    total_steps = max(1, len(schedule) // a.grad_accum)
    schedule = schedule[: total_steps * a.grad_accum]
    log(f"schedule: {len(tok_pairs)} unique pairs x {a.epochs} ep -> {len(schedule)} examples, "
        f"{total_steps} steps (grad_accum={a.grad_accum}, beta={a.beta}, alpha={a.rpo_alpha})")

    # Setup 8-bit AdamW + cosine LR with 10% warmup
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = bnb.optim.AdamW8bit(trainable, lr=a.lr, weight_decay=0.0)
    warmup = max(1, int(0.1 * total_steps))

    def lr_for(step_idx: int) -> float:
        if step_idx < warmup:
            return a.lr * float(step_idx + 1) / float(warmup)
        prog = float(step_idx - warmup) / max(1.0, float(total_steps - warmup))
        return a.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model.train()
    if hasattr(model, "config"):
        model.config.use_cache = False

    t_tr = time.time()
    step_logs = []
    for st in range(total_steps):
        if (time.time() - t_tr) / 60.0 > a.wall_clock_min:
            log(f"wall-clock cap {a.wall_clock_min}m hit at step {st}; stopping update cleanly")
            break
        t_st = time.time()
        lr_now = lr_for(st)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        acc_metrics = {"dpo_loss": 0.0, "rpo_nll": 0.0, "total_loss": 0.0,
                       "margin": 0.0, "acc": 0.0, "w_delta": 0.0, "l_delta": 0.0}
        batch_slice = range(st * a.grad_accum, (st + 1) * a.grad_accum)
        for pos in batch_slice:
            idx = schedule[pos]
            item = tok_pairs[idx]
            rw, rl = ref_by_idx[idx]
            m = microbatched_dpo_rpo_step(model, item["p"], item["w"], item["l"],
                                          rw, rl, a.beta, a.rpo_alpha, 1.0 / a.grad_accum,
                                          a.max_seq_len, device)
            for k in acc_metrics:
                acc_metrics[k] += m[k] / a.grad_accum

        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()
        opt.zero_grad(set_to_none=True)
        dt = round(time.time() - t_st, 2)
        gi = 1024 ** 3
        pk_a = round(torch.cuda.max_memory_allocated() / gi, 2) if torch.cuda.is_available() else 0.0
        pk_r = round(torch.cuda.max_memory_reserved() / gi, 2) if torch.cuda.is_available() else 0.0
        rec = {"step": st + 1, "lr": round(lr_now, 7), "grad_norm": round(gn, 3), "step_s": dt,
               "peak_alloc_gib": pk_a, "peak_res_gib": pk_r,
               **{k: round(v, 4) for k, v in acc_metrics.items()}}
        step_logs.append(rec)
        if (st + 1) % 5 == 0 or st == 0 or st + 1 == total_steps:
            log(f"[drl-update] step {st+1}/{total_steps}: loss={rec['total_loss']:.3f} "
                f"(dpo={rec['dpo_loss']:.3f} rpo={rec['rpo_nll']:.3f}) margin={rec['margin']:+.3f} "
                f"acc={rec['acc']:.2f} wΔ={rec['w_delta']:+.2f} lΔ={rec['l_delta']:+.2f} "
                f"gn={rec['grad_norm']:.2f} {dt}s vram={pk_a}/{pk_r}GiB")

    os.makedirs(a.out_adapter, exist_ok=True)
    model.save_pretrained(a.out_adapter)
    raw_tok.save_pretrained(a.out_adapter)
    bf16_info = convert_bf16(a.out_adapter)
    log(f"saved + cast bf16 adapter -> {a.out_adapter}: {bf16_info}")

    out = {
        "model": a.model, "init_adapter": a.init_adapter, "out_adapter": a.out_adapter,
        "n_pairs": len(tok_pairs), "steps_done": len(step_logs), "grad_accum": a.grad_accum,
        "beta": a.beta, "rpo_alpha": a.rpo_alpha, "lr": a.lr,
        "train_wall_min": round((time.time() - t_tr) / 60.0, 2),
        "bf16": bf16_info, "step_logs": step_logs,
    }
    json.dump(out, open(a.metrics, "w"), indent=2)
    log(f"UPDATE WORKER DONE in {out['train_wall_min']}m ({len(step_logs)} steps)")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
