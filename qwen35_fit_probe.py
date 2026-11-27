"""Qwen3.5-9B L4 training fit & speed probe (SFT + GRPO memory and throughput check).

Orchestrator runs each sub-probe in an isolated subprocess (clean CUDA context,
per-subprobe timeout, overall deadline) and writes `<out>/fit_summary.json` and
`<out>/RESULTS_QWEN35_FIT.md`:

  python qwen35_fit_probe.py --out /content/out/qwen35_fit/probe --deadline-min 18 [--dry]

Sub-probes (priority order, deadline-gated):
  1. sft_bf16           bf16 LoRA (r=16, batch=1 x grad_accum=8, max_seq_len=2560, 5 steps,
                        longest real pg_rls_migrations train tasks first -> true peak VRAM)
  2. grpo_bf16_novllm   bf16 LoRA + use_vllm=False (G=4, batch=4 x accum=2, 3 steps, real PG16
                        verifier, init from sft_bf16 adapter; retries batch=2 on OOM)
  3. grpo_bf16_vllm     bf16 LoRA + use_vllm=True (UNSLOTH_VLLM_STANDBY=1, gpu_util=0.80,
                        G=4, batch=4 x accum=2, 3 steps, real PG16 verifier)
  4. grpo_fp8_vllm      fp8 LoRA + use_vllm=True (tests whether FP8 + vLLM standby works on
                        L4 cc 8.9 for Qwen3.5-9B, avoiding the Phase-2 Marlin bug)
  5. grpo_fp8_novllm    conditional: runs only if both vLLM GRPO probes fail (or sft_bf16 fails)
  6. sft_fp8            conditional: runs only if sft_bf16 OOMs/fails
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

T0 = float(os.environ.get("QWEN35FIT_T0", time.time()))
MODEL_ID = os.environ.get("QWEN35FIT_MODEL", "Qwen/Qwen3.5-9B")
CU_PER_HR = 2.33  # measured L4 rate on this account
LORA_STD = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
# Qwen3.5 Gated DeltaNet linear_attn projection names (included only if present on the model)
LORA_GDN = ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "in_proj_qkvz", "in_proj_ba", "out_proj"]


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def render_prompt(tok, messages) -> str:
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def gpu_mem() -> dict:
    import torch
    if not torch.cuda.is_available():
        return {"alloc_gib": 0.0, "reserved_gib": 0.0, "peak_alloc_gib": 0.0,
                "peak_reserved_gib": 0.0, "total_gib": 0.0}
    gi = 1024 ** 3
    return {
        "alloc_gib": round(torch.cuda.memory_allocated() / gi, 3),
        "reserved_gib": round(torch.cuda.memory_reserved() / gi, 3),
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / gi, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / gi, 3),
        "total_gib": round(torch.cuda.get_device_properties(0).total_memory / gi, 3),
    }


def load_qwen35(model_id: str, quant: str, fast_inference: bool, max_seq_len: int,
                lora_rank: int, gpu_util: float, init_adapter: str | None = None):
    """Load Qwen3.5-9B with Unsloth, trying FastLanguageModel first and FastVisionModel fallback."""
    import torch
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel

    try:
        from unsloth import FastVisionModel
    except Exception:  # noqa: BLE001
        FastVisionModel = None

    if quant == "bf16":
        qkw = dict(load_in_4bit=False, load_in_16bit=True)
    elif quant == "fp8":
        qkw = dict(load_in_fp8=True, load_in_4bit=False)
    elif quant == "4bit":
        qkw = dict(load_in_4bit=True)
    else:
        raise ValueError(f"unknown quant {quant}")

    loaders = [("FastLanguageModel", FastLanguageModel)]
    if FastVisionModel is not None:
        loaders.append(("FastVisionModel", FastVisionModel))

    model = tok = loader_used = None
    load_errors = []
    t_load = time.time()
    for lname, cls in loaders:
        base = dict(model_name=model_id, max_seq_length=max_seq_len, max_lora_rank=lora_rank,
                    fast_inference=fast_inference, **qkw)
        if fast_inference:
            base["gpu_memory_utilization"] = gpu_util
        # Filter kwargs if a loader signature doesn't accept one (and doesn't have **kwargs)
        sig = inspect.signature(cls.from_pretrained)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if not has_varkw:
            base = {k: v for k, v in base.items() if k in sig.parameters}
        try:
            log(f"trying {lname}.from_pretrained({model_id}, quant={quant}, fast_inference={fast_inference}, "
                f"max_seq_len={max_seq_len}, gpu_util={gpu_util if fast_inference else None})")
            model, tok = cls.from_pretrained(**base)
            loader_used = lname
            break
        except Exception as e:  # noqa: BLE001
            err = f"{lname}: {type(e).__name__}: {str(e)[:400]}"
            log("  load failed:", err)
            load_errors.append(err)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if model is None:
        raise RuntimeError("all loaders failed: " + " | ".join(load_errors))

    load_s = round(time.time() - t_load, 2)
    mem_after_load = gpu_mem()
    log(f"loaded via {loader_used} in {load_s}s; model={type(model).__name__} tok={type(tok).__name__} "
        f"vram_alloc={mem_after_load['alloc_gib']}GiB reserved={mem_after_load['reserved_gib']}GiB")

    # Inspect linear leaf names in language model (exclude vision tower & lm_head)
    import torch.nn as nn
    lang_leaves = set()
    vision_params = 0
    total_params = 0
    for name, p in model.named_parameters():
        n = p.numel()
        total_params += n
        if any(k in name for k in ("visual.", "vision_tower.", "vision_model.")):
            vision_params += n
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) or "Linear" in type(mod).__name__:
            if any(k in name for k in ("visual.", "vision_tower.", "vision_model.", "lm_head")):
                continue
            lang_leaves.add(name.rsplit(".", 1)[-1])

    std_present = [x for x in LORA_STD if x in lang_leaves]
    gdn_present = [x for x in LORA_GDN if x in lang_leaves]
    targets = std_present if std_present else LORA_STD
    log(f"linear leaves (lang): {sorted(lang_leaves)}; std_present={std_present} gdn_present={gdn_present}; "
        f"params total={total_params/1e9:.2f}B vision={vision_params/1e9:.3f}B")

    # Attach LoRA (using standard LORA_STD first to match train_rlvr.py; report GDN availability too)
    cls = FastLanguageModel if loader_used == "FastLanguageModel" else FastVisionModel
    peft_kw = dict(r=lora_rank, lora_alpha=lora_rank * 2, target_modules=targets,
                   lora_dropout=0.0, bias="none", use_gradient_checkpointing="unsloth", random_state=3407)
    if loader_used == "FastVisionModel":
        sig = inspect.signature(cls.get_peft_model)
        for k, v in (("finetune_vision_layers", False), ("finetune_language_layers", True),
                     ("finetune_attention_modules", True), ("finetune_mlp_modules", True)):
            if k in sig.parameters:
                peft_kw[k] = v
    model = cls.get_peft_model(model, **peft_kw)

    if init_adapter and os.path.exists(os.path.join(init_adapter, "adapter_model.safetensors")):
        from peft.utils import set_peft_model_state_dict
        from safetensors.torch import load_file
        sd = load_file(os.path.join(init_adapter, "adapter_model.safetensors"))
        res = set_peft_model_state_dict(model, sd)
        unexpected = getattr(res, "unexpected_keys", []) or []
        if unexpected:
            raise RuntimeError(f"init_adapter mismatch: {len(unexpected)} unexpected keys e.g. {unexpected[:3]}")
        log(f"loaded init_adapter {init_adapter} ({len(sd)} tensors)")

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mem_after_peft = gpu_mem()
    meta = {
        "loader": loader_used,
        "load_errors": load_errors,
        "model_cls": type(model).__name__,
        "tok_cls": type(tok).__name__,
        "load_s": load_s,
        "total_params_b": round(total_params / 1e9, 3),
        "vision_params_b": round(vision_params / 1e9, 3),
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "lang_linear_leaves": sorted(lang_leaves),
        "lora_targets_used": targets,
        "gdn_leaves_present": gdn_present,
        "vram_after_load": mem_after_load,
        "vram_after_peft": mem_after_peft,
    }
    return model, tok, meta


def run_subprobe_sft(a, quant: str, name: str) -> dict:
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from harness.contract import oracle_completion
    from tasks.registry import get_plugin
    from train_rlvr import build_config

    res = {"name": name, "stage": "sft", "model": a.model, "quant": quant, "use_vllm": False,
           "lora_rank": a.lora_rank, "max_seq_len": a.sft_max_seq_len,
           "batch": a.sft_batch, "grad_accum": a.sft_grad_accum, "max_steps": a.sft_steps, "ok": False}
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        model, tok, meta = load_qwen35(a.model, quant, fast_inference=False,
                                       max_seq_len=a.sft_max_seq_len, lora_rank=a.lora_rank, gpu_util=0.80)
        res.update(meta)
        raw_tok = getattr(tok, "tokenizer", tok)
        if raw_tok.pad_token is None and raw_tok.eos_token is not None:
            raw_tok.pad_token = raw_tok.eos_token
        eos = raw_tok.eos_token or "<|im_end|>"

        plugin = get_plugin("pg_rls_migrations")
        train = plugin.load_split("train")
        rows_all = []
        tok_lens = []
        for t in train:
            p_txt = render_prompt(raw_tok, plugin.build_messages(t))
            c_txt = oracle_completion(t) + eos
            n_p = len(raw_tok(p_txt, add_special_tokens=False)["input_ids"])
            n_c = len(raw_tok(c_txt, add_special_tokens=False)["input_ids"])
            tok_lens.append((n_p + n_c, n_p, n_c))
            rows_all.append({"prompt": p_txt, "completion": c_txt, "_tot": n_p + n_c})

        tok_lens.sort(reverse=True)
        res["train_tok_stats"] = {
            "n_train": len(train),
            "max_total": tok_lens[0][0],
            "p95_total": tok_lens[max(0, int(0.05 * len(tok_lens)))][0],
            "median_total": tok_lens[len(tok_lens) // 2][0],
            "max_prompt": max(x[1] for x in tok_lens),
            "max_comp": max(x[2] for x in tok_lens),
            "pct_within_seq_len": round(100.0 * sum(1 for x in tok_lens if x[0] <= a.sft_max_seq_len) / len(tok_lens), 1),
        }
        log("train token stats:", res["train_tok_stats"])

        # Put longest examples first so step 0/1 hits true worst-case peak VRAM
        eff = a.sft_batch * a.sft_grad_accum
        n_need = max(eff * (a.sft_steps + 1), 48)
        rows_sorted = sorted(rows_all, key=lambda r: r["_tot"], reverse=True)[:n_need]
        ds = Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in rows_sorted])

        step_times: list[float] = []
        losses: list[float] = []

        class TimingCB(TrainerCallback):
            def __init__(self):
                self.t_step = None

            def on_step_begin(self, args, state, control, **kw):
                self.t_step = time.time()

            def on_step_end(self, args, state, control, **kw):
                if self.t_step is not None:
                    dt = round(time.time() - self.t_step, 2)
                    step_times.append(dt)
                    m = gpu_mem()
                    log(f"[{name}] step {state.global_step}: {dt}s peak_alloc={m['peak_alloc_gib']}GiB "
                        f"peak_res={m['peak_reserved_gib']}GiB")

            def on_log(self, args, state, control, logs=None, **kw):
                if logs and "loss" in logs:
                    losses.append(round(float(logs["loss"]), 4))

        out_dir = os.path.join(a.out, f"tmp_{name}")
        cfg = build_config(SFTConfig, dict(
            output_dir=out_dir, per_device_train_batch_size=a.sft_batch,
            gradient_accumulation_steps=a.sft_grad_accum, max_steps=a.sft_steps,
            learning_rate=2e-4, lr_scheduler_type="cosine", warmup_steps=1, logging_steps=1,
            save_strategy="no", bf16=True, optim="adamw_8bit", seed=3407, report_to="none",
            max_length=a.sft_max_seq_len, max_seq_length=a.sft_max_seq_len,
            completion_only_loss=True, dataset_num_proc=1, packing=False,
        ), critical={"output_dir", "completion_only_loss"})

        trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=raw_tok,
                             callbacks=[TimingCB()])
        t_tr = time.time()
        trainer.train()
        res["train_wall_s"] = round(time.time() - t_tr, 2)
        res["step_times_s"] = step_times
        res["steady_step_s"] = round(statistics.median(step_times[1:]) if len(step_times) > 1 else step_times[0], 2)
        res["losses"] = losses
        res["vram_peak"] = gpu_mem()

        # Save adapter for downstream GRPO init_adapter test + measure disk size
        ad_dir = os.path.join(a.out, f"{name}_adapter")
        model.save_pretrained(ad_dir)
        raw_tok.save_pretrained(ad_dir)
        sf = os.path.join(ad_dir, "adapter_model.safetensors")
        res["adapter_mb"] = round(os.path.getsize(sf) / 1e6, 2) if os.path.exists(sf) else None

        # Extrapolate full SFT-full: 343 tasks * 3.5 epochs = 1200.5 examples -> ~150 steps at eff_batch=8
        full_steps = int(round(343 * 3.5 / eff))
        est_min = round(res["steady_step_s"] * full_steps / 60.0 + 3.0, 1)
        res["extrapolation"] = {
            "sft_full_steps": full_steps,
            "est_min": est_min,
            "est_cu": round(est_min / 60.0 * CU_PER_HR, 2),
        }
        res["ok"] = True
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {str(e)[:800]}"
        res["traceback_tail"] = traceback.format_exc()[-1500:]
        res["vram_peak"] = gpu_mem()
        log(f"[{name}] FAILED: {res['error']}")
    return res


def run_subprobe_grpo(a, quant: str, use_vllm: bool, name: str, batch: int, grad_accum: int) -> dict:
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer
    from tasks.registry import get_plugin, make_verifier
    from train_rlvr import build_config

    res = {"name": name, "stage": "grpo", "model": a.model, "quant": quant, "use_vllm": use_vllm,
           "lora_rank": a.lora_rank, "max_seq_len": a.grpo_max_seq_len,
           "max_prompt_len": a.max_prompt_len, "max_completion_len": a.max_completion_len,
           "num_generations": a.num_generations, "batch": batch, "grad_accum": grad_accum,
           "max_steps": a.grpo_steps, "gpu_util": a.gpu_util if use_vllm else None, "ok": False}
    verifier = None
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        init_ad = os.path.join(a.out, "sft_bf16_adapter")
        if not os.path.exists(os.path.join(init_ad, "adapter_model.safetensors")):
            init_ad = None
        res["init_adapter_used"] = bool(init_ad)

        model, tok, meta = load_qwen35(a.model, quant, fast_inference=use_vllm,
                                       max_seq_len=a.grpo_max_seq_len, lora_rank=a.lora_rank,
                                       gpu_util=a.gpu_util, init_adapter=init_ad)
        res.update(meta)
        raw_tok = getattr(tok, "tokenizer", tok)
        if raw_tok.pad_token is None and raw_tok.eos_token is not None:
            raw_tok.pad_token = raw_tok.eos_token

        plugin = get_plugin("pg_rls_migrations")
        workers = max(2, min(6, (os.cpu_count() or 4) - 2))
        verifier = make_verifier("pg_rls_migrations", n_workers=workers, port=a.port, cluster_name=f"fit_{a.port}")
        plugin.verifier = verifier
        tasks = plugin.load_split("train")

        # Select mix of realistic prompts (including some longer ones) within max_prompt_len
        items = []
        for i, t in enumerate(tasks):
            p_txt = render_prompt(raw_tok, plugin.build_messages(t))
            n = len(raw_tok(p_txt, add_special_tokens=False)["input_ids"])
            if n <= a.max_prompt_len:
                items.append((n, p_txt, i))
        # Take top-16 longest + 16 median-length prompts so memory & speed reflect realistic distribution
        items.sort(key=lambda x: x[0], reverse=True)
        mid = len(items) // 2
        chosen = items[:16] + items[mid:mid + 16]
        ds = Dataset.from_dict({"prompt": [x[1] for x in chosen], "task_idx": [x[2] for x in chosen]})

        reward_stats = []
        comp_lens = []

        def rlvr_reward(prompts=None, completions=None, task_idx=None, completion_ids=None, **kw):
            texts = [c if isinstance(c, str) else c[0]["content"] for c in completions]
            batch_tasks = [tasks[int(i)] for i in task_idx]
            results = plugin.verify(batch_tasks, texts)
            scores = []
            for j, r in enumerate(results):
                s, _ = plugin.reward(r)
                scores.append(float(s))
                if completion_ids is not None:
                    comp_lens.append(len(completion_ids[j]))
            std = round(statistics.pstdev(scores), 4) if len(scores) > 1 else 0.0
            strict = round(sum(1 for r in results if r.strict_pass) / max(1, len(results)), 3)
            reward_stats.append({"mean": round(sum(scores) / max(1, len(scores)), 3), "std": std,
                                 "strict": strict, "n": len(scores)})
            return scores

        step_times: list[float] = []

        class TimingCB(TrainerCallback):
            def __init__(self):
                self.t_step = None

            def on_step_begin(self, args, state, control, **kw):
                self.t_step = time.time()

            def on_step_end(self, args, state, control, **kw):
                if self.t_step is not None:
                    dt = round(time.time() - self.t_step, 2)
                    step_times.append(dt)
                    m = gpu_mem()
                    last_r = reward_stats[-1] if reward_stats else {}
                    log(f"[{name}] step {state.global_step}: {dt}s peak_alloc={m['peak_alloc_gib']}GiB "
                        f"peak_res={m['peak_reserved_gib']}GiB reward={last_r}")

        out_dir = os.path.join(a.out, f"tmp_{name}")
        cfg = build_config(GRPOConfig, dict(
            output_dir=out_dir, loss_type="dapo", beta=0.0, epsilon=0.2, epsilon_high=0.28,
            mask_truncated_completions=True, num_generations=a.num_generations,
            per_device_train_batch_size=batch, gradient_accumulation_steps=grad_accum,
            max_prompt_length=a.max_prompt_len, max_completion_length=a.max_completion_len,
            temperature=1.0, top_p=1.0, learning_rate=1e-5, lr_scheduler_type="constant_with_warmup",
            warmup_steps=1, max_grad_norm=1.0, weight_decay=0.0, optim="adamw_8bit", bf16=True,
            max_steps=a.grpo_steps, logging_steps=1, save_strategy="no", seed=3407,
            report_to="none", use_vllm=use_vllm, log_completions=False, num_iterations=1,
            shuffle_dataset=False,
        ), critical={"loss_type", "beta", "num_generations", "max_completion_length"})

        trainer = GRPOTrainer(model=model, processing_class=raw_tok, reward_funcs=[rlvr_reward],
                              args=cfg, train_dataset=ds, callbacks=[TimingCB()])
        t_tr = time.time()
        trainer.train()
        res["train_wall_s"] = round(time.time() - t_tr, 2)
        res["step_times_s"] = step_times
        res["steady_step_s"] = round(statistics.median(step_times[1:]) if len(step_times) > 1 else step_times[0], 2)
        res["reward_stats"] = reward_stats
        res["mean_comp_tokens"] = round(sum(comp_lens) / len(comp_lens), 1) if comp_lens else None
        res["vram_peak"] = gpu_mem()

        # Extrapolate to our standard 4B GRPO campaign: 200 steps x 32 completions/step (= 6400 completions)
        probe_cps = batch * grad_accum
        scale_to_32 = 32.0 / probe_cps
        sec_per_32 = res["steady_step_s"] * scale_to_32
        min_150 = round(sec_per_32 * 150 / 60.0 + 10.0, 1)
        min_200 = round(sec_per_32 * 200 / 60.0 + 10.0, 1)
        res["extrapolation"] = {
            "probe_completions_per_step": probe_cps,
            "est_sec_per_32comp_step": round(sec_per_32, 1),
            "grpo_150steps_min": min_150,
            "grpo_150steps_cu": round(min_150 / 60.0 * CU_PER_HR, 2),
            "grpo_200steps_min": min_200,
            "grpo_200steps_cu": round(min_200 / 60.0 * CU_PER_HR, 2),
        }
        res["ok"] = True
    except Exception as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {str(e)[:800]}"
        res["traceback_tail"] = traceback.format_exc()[-1500:]
        res["vram_peak"] = gpu_mem()
        log(f"[{name}] FAILED: {res['error']}")
    finally:
        if verifier is not None:
            try:
                verifier.close()
            except Exception:  # noqa: BLE001
                pass
    return res


def run_dry_subprobe(spec: dict, out_dir: str) -> dict:
    """CPU-only dry-run stand-in: verifies dataset + verifier + report plumbing with zero GPU."""
    from harness.contract import oracle_completion
    from tasks.registry import get_plugin, make_verifier
    plugin = get_plugin("pg_rls_migrations")
    train = plugin.load_split("train")
    if spec["stage"] == "grpo":
        v = make_verifier("pg_rls_migrations", n_workers=2, port=5495, cluster_name="fit_dry")
        try:
            plugin.verifier = v
            r = plugin.verify([train[0]], [oracle_completion(train[0])])
            assert r[0].strict_pass, "dry-run oracle failed"
        finally:
            v.close()
    return {
        "name": spec["name"], "stage": spec["stage"], "model": MODEL_ID, "quant": spec["quant"],
        "use_vllm": spec.get("use_vllm", False), "ok": True, "dry": True,
        "loader": "FastLanguageModel", "load_s": 1.0, "steady_step_s": 10.0,
        "vram_peak": {"peak_alloc_gib": 18.0, "peak_reserved_gib": 19.5, "total_gib": 22.03},
        "extrapolation": {"est_min": 25.0, "est_cu": 0.97} if spec["stage"] == "sft"
        else {"est_sec_per_32comp_step": 40.0, "grpo_200steps_min": 143.3, "grpo_200steps_cu": 5.56},
    }


def run_child(spec: dict, a, deadline: float) -> dict:
    out_json = os.path.join(a.out, f"{spec['name']}.json")
    if a.dry:
        r = run_dry_subprobe(spec, a.out)
        json.dump(r, open(out_json, "w"), indent=2)
        return r
    left_s = max(30.0, deadline - time.time())
    timeout_s = min(spec["timeout_s"], left_s)
    cmd = [sys.executable, "-u", __file__, "--subprobe", spec["name"], "--out", a.out,
           "--model", a.model, "--quant", spec["quant"], "--lora-rank", str(a.lora_rank),
           "--sft-steps", str(a.sft_steps), "--grpo-steps", str(a.grpo_steps),
           "--sft-batch", str(a.sft_batch), "--sft-grad-accum", str(a.sft_grad_accum),
           "--grpo-batch", str(spec.get("batch", a.grpo_batch)),
           "--grpo-grad-accum", str(spec.get("grad_accum", a.grpo_grad_accum)),
           "--num-generations", str(a.num_generations),
           "--sft-max-seq-len", str(a.sft_max_seq_len),
           "--grpo-max-seq-len", str(a.grpo_max_seq_len),
           "--max-prompt-len", str(a.max_prompt_len),
           "--max-completion-len", str(a.max_completion_len),
           "--gpu-util", str(a.gpu_util), "--port", str(spec["port"])]
    if spec.get("use_vllm"):
        cmd.append("--use-vllm")
    log(f"=== subprobe {spec['name']} (timeout {timeout_s:.0f}s) ===")
    p = subprocess.Popen(cmd, start_new_session=True)
    timed_out = False
    try:
        rc = p.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        log(f"[{spec['name']}] TIMEOUT after {timeout_s:.0f}s; killing process group")
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        rc = p.wait()
    if os.path.exists(out_json):
        r = json.load(open(out_json, encoding="utf-8"))
        r["rc"] = rc
        if timed_out:
            r["timed_out"] = True
        json.dump(r, open(out_json, "w"), indent=2)
        return r
    r = {"name": spec["name"], "stage": spec["stage"], "quant": spec["quant"],
         "use_vllm": spec.get("use_vllm", False), "ok": False, "rc": rc, "timed_out": timed_out,
         "error": f"subprocess exited rc={rc} without writing json (likely SIGKILL/OOM or timeout)"}
    json.dump(r, open(out_json, "w"), indent=2)
    return r


def write_report(out_dir: str, results: list[dict], elapsed_min: float) -> None:
    lines = [
        "# RESULTS_QWEN35_FIT: Qwen3.5-9B L4 (22 GiB) SFT + GRPO Memory & Speed Probe",
        "",
        f"- Model: `{MODEL_ID}` | Elapsed on VM: **{elapsed_min:.1f} min** | L4 planning rate: {CU_PER_HR} CU/hr",
        "",
        "| Sub-probe | Stage | Quant | vLLM | Status | Loader | Load (s) | Steady s/step | Peak Alloc / Res (GiB) | Extrapolated Full Run | Notes |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        vp = r.get("vram_peak") or {}
        mem = f"{vp.get('peak_alloc_gib', '-')}/{vp.get('peak_reserved_gib', '-')} of {vp.get('total_gib', '-')}"
        ex = r.get("extrapolation") or {}
        if r.get("stage") == "sft" and ex:
            ext = f"SFT-full ({ex.get('sft_full_steps', '?')} st): {ex.get('est_min', '?')}m / {ex.get('est_cu', '?')} CU"
        elif r.get("stage") == "grpo" and ex:
            ext = (f"32c/st={ex.get('est_sec_per_32comp_step', '?')}s; "
                   f"200st: {ex.get('grpo_200steps_min', '?')}m / {ex.get('grpo_200steps_cu', '?')} CU")
        else:
            ext = "-"
        status = "PASS" if r.get("ok") else ("SKIPPED" if r.get("skipped") else "FAIL")
        note = ""
        if r.get("ok"):
            if r.get("stage") == "sft":
                note = f"losses={r.get('losses')} adapter={r.get('adapter_mb')}MB"
            else:
                note = f"comp_tok={r.get('mean_comp_tokens')} init_ad={r.get('init_adapter_used')}"
        else:
            note = (r.get("error") or r.get("reason") or "")[:120].replace("|", "/")
        lines.append(f"| {r['name']} | {r.get('stage','')} | {r.get('quant','')} | {r.get('use_vllm', False)} | "
                     f"**{status}** | {r.get('loader','-')} | {r.get('load_s','-')} | {r.get('steady_step_s','-')} | "
                     f"{mem} | {ext} | {note} |")

    sft0 = next((r for r in results if r.get("lang_linear_leaves")), None)
    if sft0:
        lines += [
            "",
            "## Model Inspection",
            f"- Params: total={sft0.get('total_params_b')}B, vision={sft0.get('vision_params_b')}B, "
            f"trainable LoRA={sft0.get('trainable_params_m')}M (r={sft0.get('lora_rank')})",
            f"- Language linear leaf names: `{sft0.get('lang_linear_leaves')}`",
            f"- LoRA targets used: `{sft0.get('lora_targets_used')}` | GDN leaves present: `{sft0.get('gdn_leaves_present')}`",
            f"- Train split token lengths (Qwen3.5 tokenizer): `{sft0.get('train_tok_stats')}`",
        ]
    with open(os.path.join(out_dir, "RESULTS_QWEN35_FIT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--deadline-min", type=float, default=18.0)
    ap.add_argument("--dry", action="store_true")
    # Sub-probe worker args
    ap.add_argument("--subprobe", default=None)
    ap.add_argument("--quant", default="bf16")
    ap.add_argument("--use-vllm", action="store_true")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--sft-steps", type=int, default=5)
    ap.add_argument("--grpo-steps", type=int, default=3)
    ap.add_argument("--sft-batch", type=int, default=1)
    ap.add_argument("--sft-grad-accum", type=int, default=8)
    ap.add_argument("--grpo-batch", type=int, default=4)
    ap.add_argument("--grpo-grad-accum", type=int, default=2)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--sft-max-seq-len", type=int, default=2560)
    ap.add_argument("--grpo-max-seq-len", type=int, default=2176)
    ap.add_argument("--max-prompt-len", type=int, default=1600)
    ap.add_argument("--max-completion-len", type=int, default=512)
    ap.add_argument("--gpu-util", type=float, default=0.80)
    ap.add_argument("--port", type=int, default=5490)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # Worker mode (single isolated sub-probe)
    if a.subprobe:
        out_json = os.path.join(a.out, f"{a.subprobe}.json")
        if a.subprobe.startswith("sft_"):
            r = run_subprobe_sft(a, a.quant, a.subprobe)
        else:
            r = run_subprobe_grpo(a, a.quant, a.use_vllm, a.subprobe, a.grpo_batch, a.grpo_grad_accum)
        json.dump(r, open(out_json, "w"), indent=2)
        return 0 if r.get("ok") else 1

    # Orchestrator mode
    deadline = T0 + a.deadline_min * 60
    log(f"qwen35_fit_probe start: model={a.model} deadline_in={(deadline - time.time())/60:.1f}m dry={a.dry}")

    results: list[dict] = []

    def try_spec(spec: dict, min_left_min: float = 2.0) -> dict:
        left_min = (deadline - time.time()) / 60.0
        if left_min < min_left_min and not a.dry:
            r = {"name": spec["name"], "stage": spec["stage"], "quant": spec["quant"],
                 "use_vllm": spec.get("use_vllm", False), "ok": False, "skipped": True,
                 "reason": f"deadline ({left_min:.1f}m left < {min_left_min}m)"}
            results.append(r)
            log(f"SKIPPED {spec['name']}: {r['reason']}")
            return r
        r = run_child(spec, a, deadline)
        results.append(r)
        return r

    # 1. SFT bf16 (Unsloth recommended, no 4-bit)
    r_sft = try_spec({"name": "sft_bf16", "stage": "sft", "quant": "bf16",
                      "use_vllm": False, "timeout_s": 300, "port": 5490}, min_left_min=2.0)

    # 1b. If SFT bf16 failed, check SFT fp8 so we know whether fp8 works on L4
    if not r_sft.get("ok"):
        try_spec({"name": "sft_fp8", "stage": "sft", "quant": "fp8",
                  "use_vllm": False, "timeout_s": 240, "port": 5491}, min_left_min=2.0)

    # 2. GRPO bf16 without vLLM (fast startup, no vLLM KV pool overhead)
    r_g_nv = try_spec({"name": "grpo_bf16_novllm", "stage": "grpo", "quant": "bf16",
                       "use_vllm": False, "batch": 4, "grad_accum": 2,
                       "timeout_s": 300, "port": 5492}, min_left_min=2.0)
    if not r_g_nv.get("ok") and not r_g_nv.get("skipped") and "OutOfMemory" in str(r_g_nv.get("error", "")):
        r_g_nv = try_spec({"name": "grpo_bf16_novllm_b2", "stage": "grpo", "quant": "bf16",
                           "use_vllm": False, "batch": 2, "grad_accum": 4,
                           "timeout_s": 240, "port": 5493}, min_left_min=2.0)

    # 3. GRPO bf16 WITH vLLM standby
    r_g_v = try_spec({"name": "grpo_bf16_vllm", "stage": "grpo", "quant": "bf16",
                      "use_vllm": True, "batch": 4, "grad_accum": 2,
                      "timeout_s": 420, "port": 5494}, min_left_min=2.5)

    # 4. GRPO fp8 WITH vLLM standby (high-value comparison if bf16 vLLM OOMed or was slow)
    r_g_fp8_v = try_spec({"name": "grpo_fp8_vllm", "stage": "grpo", "quant": "fp8",
                          "use_vllm": True, "batch": 4, "grad_accum": 2,
                          "timeout_s": 360, "port": 5495}, min_left_min=2.5)

    # 5. Conditional: GRPO fp8 without vLLM only if both vLLM GRPO probes failed
    if not r_g_v.get("ok") and not r_g_fp8_v.get("ok"):
        try_spec({"name": "grpo_fp8_novllm", "stage": "grpo", "quant": "fp8",
                  "use_vllm": False, "batch": 4, "grad_accum": 2,
                  "timeout_s": 240, "port": 5496}, min_left_min=2.0)

    # Clean up temporary probe adapter weights so tarball stays <1 MB and downloads instantaneously
    for fn in os.listdir(a.out):
        p = os.path.join(a.out, fn)
        if os.path.isdir(p) and (fn.endswith("_adapter") or fn.startswith("tmp_")):
            shutil.rmtree(p, ignore_errors=True)

    elapsed_min = round((time.time() - T0) / 60.0, 2)
    summary = {"model": a.model, "elapsed_min": elapsed_min, "results": results}
    json.dump(summary, open(os.path.join(a.out, "fit_summary.json"), "w"), indent=2)
    write_report(a.out, results, elapsed_min)
    log(f"QWEN35_FIT DONE in {elapsed_min} min; passed={[r['name'] for r in results if r.get('ok')]}")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
