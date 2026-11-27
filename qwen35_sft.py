"""Qwen3.5-9B bf16 LoRA SFT-full with live half-epoch validation overfit monitor & milestone checkpoints.

  python qwen35_sft.py --out /content/out/qwen35_sft [--dry]

Matches our 4B SFT-full recipe (343 train tasks x 3.5 epochs = 150 steps at eff_batch 8, cosine lr 2e-4,
completion_only_loss=True, adamw_8bit), adapted for Qwen/Qwen3.5-9B in pure bf16 LoRA (r=16, peak ~18.45 GiB
on 22 GiB L4; proven in RESULTS_QWEN35_FIT.md).

Overfit monitor:
  - Evaluates completion-only val loss on the 40-task val split every 21 steps (~0.5 epoch) with
    prediction_loss_only=True & batch=1 (zero logit caching, <15s per eval).
  - Logs `[overfit-monitor]` lines and writes `<out>/overfit_curve.jsonl` + `<out>/overfit_summary.json`.
  - Saves lightweight LoRA-only checkpoints at epoch milestones: ep1 (step 43), ep2 (step 86),
    ep3 (step 129), and ep3_5 (final step 150) under `<out>/ckpts/<name>/`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from harness.contract import oracle_completion  # noqa: E402
from tasks.registry import get_plugin  # noqa: E402

T0 = float(os.environ.get("QWEN35SFT_T0", time.time()))
MODEL_ID = os.environ.get("QWEN35SFT_MODEL", "Qwen/Qwen3.5-9B")
LORA_STD = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
MILESTONES = {43: "ep1", 86: "ep2", 129: "ep3"}


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def render_prompt(tok, messages) -> str:
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def run_dry(a) -> int:
    plugin = get_plugin("pg_rls_migrations")
    tr = plugin.load_split("train")
    val = plugin.load_split("val")
    ck_root = os.path.join(a.out, "ckpts")
    for name in ("ep1", "ep2", "ep3", "ep3_5"):
        d = os.path.join(ck_root, name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "adapter_model.safetensors"), "wb") as f:
            f.write(b"dry")
        with open(os.path.join(d, "adapter_config.json"), "w", encoding="utf-8") as f:
            json.dump({"r": a.lora_rank, "dry": True}, f)
    curve = [
        {"step": 21, "epoch": 0.49, "train_loss": 0.42, "val_loss": 0.45, "gap": 0.03, "is_best": True},
        {"step": 43, "epoch": 1.00, "train_loss": 0.25, "val_loss": 0.31, "gap": 0.06, "is_best": True},
        {"step": 86, "epoch": 2.00, "train_loss": 0.11, "val_loss": 0.24, "gap": 0.13, "is_best": True},
        {"step": 129, "epoch": 3.00, "train_loss": 0.04, "val_loss": 0.27, "gap": 0.23, "is_best": False},
        {"step": 150, "epoch": 3.50, "train_loss": 0.02, "val_loss": 0.31, "gap": 0.29, "is_best": False},
    ]
    with open(os.path.join(a.out, "overfit_curve.jsonl"), "w", encoding="utf-8") as f:
        for r in curve:
            f.write(json.dumps(r) + "\n")
    json.dump({"model": a.model, "dry": True, "n_train": len(tr), "n_val": len(val),
               "best_val_loss_point": curve[2], "overfit_detected": True,
               "checkpoints": ["ep1", "ep2", "ep3", "ep3_5"], "curve": curve},
              open(os.path.join(a.out, "overfit_summary.json"), "w"), indent=2)
    log(f"DRY SFT DONE: train={len(tr)} val={len(val)} ckpts=ep1,ep2,ep3,ep3_5")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=2560)
    ap.add_argument("--epochs", type=float, default=3.5)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--eval-steps", type=int, default=21)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--wall-clock-min", type=float, default=44.0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.dry:
        return run_dry(a)

    # Import unsloth BEFORE trl/transformers/peft so all Unsloth patches apply cleanly
    import unsloth  # noqa: F401
    from unsloth import FastLanguageModel
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from train_rlvr import build_config

    t_load = time.time()
    log(f"loading {a.model} bf16 LoRA r={a.lora_rank} max_seq_len={a.max_seq_len}")
    model, tok = FastLanguageModel.from_pretrained(
        model_name=a.model, max_seq_length=a.max_seq_len, max_lora_rank=a.lora_rank,
        load_in_4bit=False, load_in_16bit=True, fast_inference=False,
    )
    model = FastLanguageModel.get_peft_model(
        model, r=a.lora_rank, lora_alpha=a.lora_rank * 2, target_modules=LORA_STD,
        lora_dropout=0.0, bias="none", use_gradient_checkpointing="unsloth", random_state=a.seed,
    )
    raw_tok = getattr(tok, "tokenizer", tok)
    if raw_tok.pad_token is None and raw_tok.eos_token is not None:
        raw_tok.pad_token = raw_tok.eos_token
    eos = raw_tok.eos_token or "<|im_end|>"
    log(f"loaded in {time.time() - t_load:.1f}s; tok={type(tok).__name__} -> raw={type(raw_tok).__name__}")

    plugin = get_plugin("pg_rls_migrations")
    train_tasks = plugin.load_split("train")
    val_tasks = plugin.load_split("val")
    rng = random.Random(a.seed)
    rng.shuffle(train_tasks)

    def make_ds(tasks):
        return Dataset.from_list([
            {"prompt": render_prompt(raw_tok, plugin.build_messages(t)),
             "completion": oracle_completion(t) + eos}
            for t in tasks
        ])

    train_ds = make_ds(train_tasks)
    val_ds = make_ds(val_tasks)
    log(f"datasets: train={len(train_ds)} val={len(val_ds)} eff_batch={a.batch * a.grad_accum}")

    ck_root = os.path.join(a.out, "ckpts")
    os.makedirs(ck_root, exist_ok=True)
    curve_path = os.path.join(a.out, "overfit_curve.jsonl")
    train_log_path = os.path.join(a.out, "train_metrics.jsonl")
    saved_ckpts: list[str] = []
    curve: list[dict] = []

    class EpochOverfitMonitor(TrainerCallback):
        def __init__(self):
            self.last_train_loss: float | None = None
            self.best_val_loss: float = float("inf")
            self.best_point: dict | None = None
            self.worse_streak: int = 0
            self.overfit_detected: bool = False
            self.t_train_start = time.time()

        def on_log(self, args, state, control, logs=None, **kw):
            if not logs:
                return
            rec = {"t": round(time.time() - T0, 1), "step": state.global_step,
                   "epoch": round(float(state.epoch or 0.0), 3),
                   **{k: round(float(v), 5) for k, v in logs.items() if isinstance(v, (int, float))}}
            with open(train_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if "loss" in logs:
                self.last_train_loss = float(logs["loss"])
            if "eval_loss" in logs:
                vl = float(logs["eval_loss"])
                tl = self.last_train_loss
                gap = round(vl - tl, 4) if tl is not None else None
                is_best = vl < self.best_val_loss
                if is_best:
                    self.best_val_loss = vl
                    self.worse_streak = 0
                else:
                    self.worse_streak += 1
                    if self.worse_streak >= 2:
                        self.overfit_detected = True
                pt = {
                    "t": round(time.time() - T0, 1),
                    "step": state.global_step,
                    "epoch": round(float(state.epoch or 0.0), 3),
                    "train_loss": round(tl, 4) if tl is not None else None,
                    "val_loss": round(vl, 4),
                    "gap": gap,
                    "val_tok_acc": round(float(logs["eval_mean_token_accuracy"]), 4)
                    if "eval_mean_token_accuracy" in logs else None,
                    "is_best": is_best,
                    "worse_streak": self.worse_streak,
                }
                if is_best:
                    self.best_point = pt
                curve.append(pt)
                with open(curve_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(pt) + "\n")
                flag = " [OVERFIT-ONSET]" if self.worse_streak >= 2 else (" [BEST]" if is_best else "")
                log(f"[overfit-monitor] ep={pt['epoch']:.2f} step={pt['step']} "
                    f"train_loss={pt['train_loss']} val_loss={pt['val_loss']} gap={pt['gap']} "
                    f"val_acc={pt['val_tok_acc']}{flag}")

        def on_step_end(self, args, state, control, **kw):
            st = state.global_step
            if st in MILESTONES:
                name = MILESTONES[st]
                dst = os.path.join(ck_root, name)
                model.save_pretrained(dst)
                raw_tok.save_pretrained(dst)
                saved_ckpts.append(name)
                log(f"saved milestone checkpoint {name} at step {st} (ep {state.epoch:.2f}) -> {dst}")
            if (time.time() - self.t_train_start) / 60.0 > a.wall_clock_min:
                log(f"wall-clock limit {a.wall_clock_min}m reached at step {st}; stopping cleanly")
                control.should_training_stop = True
            return control

    mon = EpochOverfitMonitor()
    cfg = build_config(SFTConfig, dict(
        output_dir=os.path.join(a.out, "trainer_tmp"),
        per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
        per_device_eval_batch_size=1, prediction_loss_only=True,
        num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=5, logging_steps=5,
        eval_strategy="steps", eval_steps=a.eval_steps,
        save_strategy="no", bf16=True, optim="adamw_8bit",
        seed=a.seed, report_to="none",
        max_length=a.max_seq_len, max_seq_length=a.max_seq_len,
        completion_only_loss=True, dataset_num_proc=1, packing=False,
    ), critical={"output_dir", "completion_only_loss"})

    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=val_ds,
                         processing_class=raw_tok, callbacks=[mon])
    # Baseline pre-training val loss (epoch 0.0) so the curve starts from untrained Qwen3.5-9B
    log("running epoch-0 baseline val_loss eval...")
    e0 = trainer.evaluate()
    e0_pt = {"t": round(time.time() - T0, 1), "step": 0, "epoch": 0.0, "train_loss": None,
             "val_loss": round(float(e0["eval_loss"]), 4), "gap": None,
             "val_tok_acc": round(float(e0["eval_mean_token_accuracy"]), 4)
             if "eval_mean_token_accuracy" in e0 else None,
             "is_best": True, "worse_streak": 0}
    mon.best_val_loss = e0_pt["val_loss"]
    mon.best_point = e0_pt
    curve.append(e0_pt)
    with open(curve_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(e0_pt) + "\n")
    log(f"[overfit-monitor] ep=0.00 step=0 val_loss={e0_pt['val_loss']} val_acc={e0_pt['val_tok_acc']}")

    t_tr = time.time()
    trainer.train()
    # Final end-of-training val_loss eval (ep 3.5)
    ef = trainer.evaluate()
    ef_vl = round(float(ef["eval_loss"]), 4)
    ef_tl = round(mon.last_train_loss, 4) if mon.last_train_loss is not None else None
    ef_pt = {"t": round(time.time() - T0, 1), "step": trainer.state.global_step,
             "epoch": round(float(trainer.state.epoch or a.epochs), 3),
             "train_loss": ef_tl, "val_loss": ef_vl,
             "gap": round(ef_vl - ef_tl, 4) if ef_tl is not None else None,
             "val_tok_acc": round(float(ef["eval_mean_token_accuracy"]), 4)
             if "eval_mean_token_accuracy" in ef else None,
             "is_best": ef_vl < mon.best_val_loss, "worse_streak": mon.worse_streak}
    if ef_pt["is_best"]:
        mon.best_point = ef_pt
    curve.append(ef_pt)
    with open(curve_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(ef_pt) + "\n")
    log(f"[overfit-monitor] ep={ef_pt['epoch']:.2f} step={ef_pt['step']} "
        f"train_loss={ef_tl} val_loss={ef_vl} gap={ef_pt['gap']} val_acc={ef_pt['val_tok_acc']}")

    final_dst = os.path.join(ck_root, "ep3_5")
    model.save_pretrained(final_dst)
    raw_tok.save_pretrained(final_dst)
    saved_ckpts.append("ep3_5")
    log(f"saved final checkpoint ep3_5 at step {trainer.state.global_step} -> {final_dst}")

    gi = 1024 ** 3
    peak_alloc = round(torch.cuda.max_memory_allocated() / gi, 3) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / gi, 3) if torch.cuda.is_available() else 0.0
    summary = {
        "model": a.model, "quant": "bf16", "lora_rank": a.lora_rank, "epochs": a.epochs,
        "global_steps": trainer.state.global_step, "train_wall_min": round((time.time() - t_tr) / 60.0, 2),
        "peak_alloc_gib": peak_alloc, "peak_reserved_gib": peak_res,
        "n_train": len(train_tasks), "n_val": len(val_tasks),
        "best_val_loss_point": mon.best_point, "overfit_detected": mon.overfit_detected,
        "checkpoints": saved_ckpts, "curve": curve,
    }
    json.dump(summary, open(os.path.join(a.out, "overfit_summary.json"), "w"), indent=2)
    log(f"SFT DONE in {summary['train_wall_min']}m; peak={peak_alloc}/{peak_res} GiB; "
        f"best_val_loss={mon.best_point}; overfit_detected={mon.overfit_detected}")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
