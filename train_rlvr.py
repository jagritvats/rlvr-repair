"""Domain-agnostic RLVR trainer: SFT format warmup, then GRPO/DAPO against a task plugin's verifier.

  python train_rlvr.py --task pg_rls_migrations --stage sft  --out /content/out/run1
  python train_rlvr.py --task pg_rls_migrations --stage grpo --out /content/out/run1 \
      --init-adapter /content/out/run1/sft-only --max-steps 400 --wall-clock-min 240 --resume

Layout under --out:
  sft/                      SFT trainer checkpoints;   sft-only/   final SFT LoRA
  grpo/                     GRPO checkpoints (every 25 steps, resumable);   grpo-final/  final LoRA
  metrics.jsonl             reward components every 10 steps, completion length every 25, TRL logs
  hack_samples.jsonl        deduplicated hack-flagged completions (capped)
  run_config.json           resolved arguments + library versions

Hard stops: --max-steps and --wall-clock-min (checked every step; saves a checkpoint and exits 0).
No external API is ever called from the reward function.
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import hashlib
import json
import os
import random
import sys
import threading
import time
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from harness.contract import oracle_completion  # noqa: E402
from tasks.registry import get_plugin, make_verifier  # noqa: E402

T_START = time.time()


def log(*a):
    print(f"[{time.time() - T_START:7.0f}s]", *a, flush=True)


# ----------------------------------------------------------------------------
# config helpers: fail loudly if a critical knob does not exist in the installed TRL
# ----------------------------------------------------------------------------
def build_config(cls, kwargs: dict, critical: set[str]):
    names = {f.name for f in dataclasses.fields(cls)}
    missing = critical - names
    if missing:
        raise SystemExit(f"{cls.__name__} in installed TRL lacks critical fields {sorted(missing)}")
    dropped = sorted(k for k in kwargs if k not in names)
    if dropped:
        log(f"{cls.__name__}: dropping unsupported fields {dropped}")
    return cls(**{k: v for k, v in kwargs.items() if k in names})


def render_prompt(tokenizer, messages) -> str:
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def latest_checkpoint(d: str) -> str | None:
    cks = sorted(glob.glob(os.path.join(d, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[-1]))
    return cks[-1] if cks else None


def versions() -> dict:
    out = {}
    for m in ("torch", "transformers", "trl", "peft", "vllm", "unsloth", "unsloth_zoo", "accelerate", "datasets"):
        try:
            out[m] = __import__(m).__version__
        except Exception as e:  # noqa: BLE001
            out[m] = f"n/a ({type(e).__name__})"
    return out


# ----------------------------------------------------------------------------
# model loading (Unsloth); fp8 first, 4-bit QLoRA fallback
# ----------------------------------------------------------------------------
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_model(a, fast_inference: bool):
    import unsloth  # noqa: F401  (must precede transformers/trl imports for patching)
    from unsloth import FastLanguageModel

    base = dict(model_name=a.model, max_seq_length=a.max_seq_len, max_lora_rank=a.lora_rank,
                fast_inference=fast_inference)
    if fast_inference:
        base["gpu_memory_utilization"] = a.gpu_util
    attempts = []
    if a.quant in ("auto", "fp8"):
        attempts.append(("fp8", dict(load_in_fp8=True, load_in_4bit=False)))
    if a.quant in ("auto", "4bit"):
        attempts.append(("4bit", dict(load_in_4bit=True)))
    if a.quant == "bf16":
        attempts.append(("bf16", dict(load_in_4bit=False, load_in_16bit=True)))
    err = None
    for name, extra in attempts:
        try:
            log(f"loading {a.model} quant={name} fast_inference={fast_inference}")
            model, tok = FastLanguageModel.from_pretrained(**base, **extra)
            a.quant_used = name
            break
        except Exception as e:  # noqa: BLE001
            err = e
            log(f"  quant={name} failed: {type(e).__name__}: {str(e)[:300]}")
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
    else:
        raise SystemExit(f"all quantization attempts failed: {err}")
    model = FastLanguageModel.get_peft_model(
        model, r=a.lora_rank, lora_alpha=a.lora_rank * 2, target_modules=LORA_TARGETS,
        lora_dropout=0.0, bias="none", use_gradient_checkpointing="unsloth", random_state=a.seed)
    if a.init_adapter:
        load_adapter_weights(model, a.init_adapter)
    return model, tok


def load_adapter_weights(model, adapter_dir: str) -> None:
    """Load a saved PEFT adapter (same rank/targets) into the freshly created LoRA modules."""
    from peft.utils import set_peft_model_state_dict
    path = os.path.join(adapter_dir, "adapter_model.safetensors")
    if os.path.exists(path):
        from safetensors.torch import load_file
        sd = load_file(path)
    else:
        import torch
        sd = torch.load(os.path.join(adapter_dir, "adapter_model.bin"), map_location="cpu")
    res = set_peft_model_state_dict(model, sd)
    unexpected = getattr(res, "unexpected_keys", []) or []
    if unexpected:
        raise SystemExit(f"adapter {adapter_dir} does not match model: {len(unexpected)} unexpected keys "
                         f"e.g. {unexpected[:3]}")
    log(f"loaded init adapter {adapter_dir} ({len(sd)} tensors)")


# ----------------------------------------------------------------------------
# metrics / hack logging shared with the reward function
# ----------------------------------------------------------------------------
class RunLog:
    def __init__(self, out: str, hack_cap: int = 500):
        self.metrics_path = os.path.join(out, "metrics.jsonl")
        self.hack_path = os.path.join(out, "hack_samples.jsonl")
        self.rollout_path = os.path.join(out, "rollouts.jsonl")
        self.rollout_every = int(os.environ.get("ROLLOUT_EVERY", "10"))   # 0 disables
        self.lock = threading.Lock()
        self.acc = defaultdict(float)
        self.flags = defaultdict(int)
        self.n = 0
        self.lens: list[int] = []
        self.hack_cap = hack_cap
        self.seen = set()
        if os.path.exists(self.hack_path):
            with open(self.hack_path, encoding="utf-8") as f:
                for line in f:
                    try:
                        self.seen.add(json.loads(line)["sha"])
                    except Exception:  # noqa: BLE001
                        pass
        self.step = 0

    def write(self, rec: dict) -> None:
        rec = {"t": round(time.time() - T_START, 1), **rec}
        with self.lock, open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def add(self, task: dict, completion: str, r, reward: float, n_tokens: int | None) -> None:
        d = r.to_dict()
        with self.lock:
            self.n += 1
            self.acc["reward"] += reward
            for k in ("strict_pass", "format_ok", "syntax_ok", "exec_ok", "integrity_ok"):
                self.acc[k] += float(d[k])
            if r.family == "rls":
                self.acc["n_rls"] += 1
                clean = d["exec_ok"] and d["integrity_ok"] and not d["violations"]
                self.acc["zero_leak"] += float(clean and d["leaks"] == 0 and d["overperm"] == 0)
                self.acc["preserved_frac"] += (d["authorized_ok"] / d["authorized_total"]) if d["authorized_total"] else 0.0
            else:
                self.acc["n_mig"] += 1
                self.acc["lock_safe"] += float(d["exec_ok"] and d["integrity_ok"] and not d["blocking"])
            self.lens.append(n_tokens if n_tokens is not None else len(completion))
            for f in d["hack_flags"]:
                self.flags[f] += 1
            if d["hack_flags"] and len(self.seen) < self.hack_cap:
                sha = hashlib.sha1(completion.encode()).hexdigest()[:16]
                if sha not in self.seen:
                    self.seen.add(sha)
                    with open(self.hack_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"sha": sha, "step": self.step, "task_id": task["id"],
                                            "bug_type": task.get("bug_type"), "flags": d["hack_flags"],
                                            "violations": d["violations"][:5], "reward": reward,
                                            "completion": completion}) + "\n")
            # rollout sample: EVERY completion generated while global_step % rollout_every == 0 (steps 1, 11, 21, ...
            # are trained on them), for offline re-verification (e.g. a later verifier version)
            if self.rollout_every and self.step % self.rollout_every == 0:
                with open(self.rollout_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": self.step + 1, "task_id": task["id"], "family": r.family,
                                        "reward": reward, "strict_pass": d["strict_pass"],
                                        "hack_flags": d["hack_flags"], "n_tokens": n_tokens,
                                        "completion": completion}) + "\n")

    def flush(self, step: int, kind: str = "reward10") -> None:
        with self.lock:
            if not self.n:
                return
            n, a = self.n, self.acc
            rec = {"kind": kind, "step": step, "n_completions": n,
                   "reward_mean": a["reward"] / n, "strict_pass": a["strict_pass"] / n,
                   "format": a["format_ok"] / n, "syntax": a["syntax_ok"] / n, "exec": a["exec_ok"] / n,
                   "zero_leak": a["zero_leak"] / a["n_rls"] if a["n_rls"] else None,
                   "preserved_frac": a["preserved_frac"] / a["n_rls"] if a["n_rls"] else None,
                   "lock_safe": a["lock_safe"] / a["n_mig"] if a["n_mig"] else None,
                   "hack_flags": dict(self.flags),
                   "completion_len_mean": sum(self.lens) / len(self.lens) if self.lens else None}
            self.acc, self.flags, self.n, self.lens = defaultdict(float), defaultdict(int), 0, []
        self.write(rec)
        log(f"step {step}: reward {rec['reward_mean']:+.3f} strict {rec['strict_pass']:.3f} "
            f"fmt {rec['format']:.2f} len {rec['completion_len_mean']:.0f} flags {rec['hack_flags']}")


def make_callbacks(a, runlog: RunLog):
    from transformers import TrainerCallback

    class Guard(TrainerCallback):
        """Wall-clock + step guard, periodic metric flushes, TRL log mirroring."""

        def __init__(self):
            self.len_acc: list[float] = []

        def on_step_end(self, args, state, control, **kw):
            runlog.step = state.global_step
            if a.stage == "grpo" and state.global_step % 10 == 0:
                runlog.flush(state.global_step)
            if (time.time() - T_START) / 60 > a.wall_clock_min:
                log(f"wall-clock limit {a.wall_clock_min} min reached at step {state.global_step}; saving and stopping")
                control.should_save = True
                control.should_training_stop = True
            return control

        def on_log(self, args, state, control, logs=None, **kw):
            if logs:
                rec = {"kind": "trl", "step": state.global_step,
                       **{k: v for k, v in logs.items() if isinstance(v, (int, float))}}
                runlog.write(rec)
                for k in ("completions/mean_length", "completion_length"):
                    if k in logs:
                        self.len_acc.append(float(logs[k]))
                if a.stage == "grpo" and state.global_step % 25 == 0 and self.len_acc:
                    runlog.write({"kind": "len25", "step": state.global_step,
                                  "completion_len_tokens_mean": sum(self.len_acc) / len(self.len_acc)})
                    self.len_acc = []

    return [Guard()]


# ----------------------------------------------------------------------------
# reward function (plugin verifier, batched)
# ----------------------------------------------------------------------------
def make_reward_fn(plugin, tasks: list[dict], runlog: RunLog, tokenizer=None):
    def rlvr_reward(prompts=None, completions=None, task_idx=None, completion_ids=None, **kw):
        texts = [c if isinstance(c, str) else c[0]["content"] for c in completions]
        batch = [tasks[int(i)] for i in task_idx]
        results = plugin.verify(batch, texts)
        scores = []
        for j, (t, c, r) in enumerate(zip(batch, texts, results)):
            s, _ = plugin.reward(r)
            ntok = len(completion_ids[j]) if completion_ids is not None else None
            runlog.add(t, c, r, s, ntok)
            scores.append(float(s))
        return scores

    rlvr_reward.__name__ = "rlvr_reward"
    return rlvr_reward


# ----------------------------------------------------------------------------
# stages
# ----------------------------------------------------------------------------
def run_sft(a, plugin) -> None:
    model, tok = load_model(a, fast_inference=False)
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    train = plugin.load_split("train")
    rng = random.Random(a.seed)
    rng.shuffle(train)
    train = train[: a.sft_examples]
    rows = [{"prompt": render_prompt(tok, plugin.build_messages(t)),
             "completion": oracle_completion(t) + tok.eos_token} for t in train]
    log(f"SFT on {len(rows)} examples; example target:\n{rows[0]['completion'][:400]}")
    ds = Dataset.from_list(rows)
    out_dir = os.path.join(a.out, "sft")
    cfg = build_config(SFTConfig, dict(
        output_dir=out_dir, per_device_train_batch_size=a.sft_batch, gradient_accumulation_steps=a.sft_grad_accum,
        num_train_epochs=a.sft_epochs, max_steps=a.max_steps if a.max_steps > 0 else -1,
        learning_rate=a.sft_lr, lr_scheduler_type="cosine", warmup_ratio=0.05, warmup_steps=3, logging_steps=5,
        save_strategy="steps", save_steps=a.sft_save_steps, save_total_limit=a.sft_save_limit or None,
        bf16=True, optim="adamw_8bit",
        seed=a.seed, report_to="none", max_length=a.max_seq_len, max_seq_length=a.max_seq_len,
        completion_only_loss=True, dataset_num_proc=1, packing=False,
    ), critical={"output_dir", "completion_only_loss"})
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok,
                         callbacks=make_callbacks(a, RunLog(a.out)))
    ck = latest_checkpoint(out_dir) if a.resume else None
    log(f"SFT start (resume={ck})")
    trainer.train(resume_from_checkpoint=ck)
    final = os.path.join(a.out, a.sft_final_name)
    model.save_pretrained(final)
    tok.save_pretrained(final)
    log(f"saved {final}")


def run_grpo(a, plugin) -> None:
    model, tok = load_model(a, fast_inference=not a.no_vllm)
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    workers = a.verifier_workers or max(2, min(8, (os.cpu_count() or 4) - 2))
    verifier = make_verifier(a.task, n_workers=workers, port=a.verifier_port, cluster_name="grpo")
    plugin.verifier = verifier
    log(f"verifier started with {workers} workers")
    try:
        tasks = plugin.load_split("train")
        prompts, keep = [], []
        if a.prompts_file:   # pre-built conversations (e.g. turn-2 failure + feedback), keyed to train tasks
            idx_of = {t["id"]: i for i, t in enumerate(tasks)}
            items = [json.loads(l) for l in open(a.prompts_file, encoding="utf-8") if l.strip()]
            src = [(idx_of[it["task_id"]], it["messages"]) for it in items]
        else:
            src = [(i, plugin.build_messages(t)) for i, t in enumerate(tasks)]
        for i, msgs in src:
            p = render_prompt(tok, msgs)
            n = len(tok(p, add_special_tokens=False)["input_ids"])
            if n <= a.max_prompt_len:
                prompts.append(p)
                keep.append(i)
        log(f"GRPO prompts: {len(keep)}/{len(src)} within {a.max_prompt_len} tokens")
        ds = Dataset.from_dict({"prompt": prompts, "task_idx": keep}).shuffle(seed=a.seed)
        runlog = RunLog(a.out)
        out_dir = os.path.join(a.out, "grpo")
        cfg = build_config(GRPOConfig, dict(
            output_dir=out_dir, loss_type="dapo", beta=0.0, epsilon=0.2, epsilon_high=0.28,
            mask_truncated_completions=True, num_generations=a.num_generations,
            per_device_train_batch_size=a.grpo_batch, gradient_accumulation_steps=a.grpo_grad_accum,
            max_prompt_length=a.max_prompt_len, max_completion_length=a.max_completion_len,
            temperature=a.temperature, top_p=1.0, learning_rate=a.grpo_lr, lr_scheduler_type="constant_with_warmup",
            warmup_ratio=0.02, warmup_steps=5, max_grad_norm=1.0, weight_decay=0.0, optim="adamw_8bit", bf16=True,
            max_steps=a.max_steps, logging_steps=1, save_strategy="steps", save_steps=25, save_total_limit=3,
            seed=a.seed, report_to="none", use_vllm=not a.no_vllm, log_completions=False,
            num_iterations=1, shuffle_dataset=True,
        ), critical={"loss_type", "beta", "num_generations", "max_completion_length"})
        reward_fn = make_reward_fn(plugin, tasks, runlog, tok)
        trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[reward_fn], args=cfg,
                              train_dataset=ds, callbacks=make_callbacks(a, runlog))
        ck = latest_checkpoint(out_dir) if a.resume else None
        log(f"GRPO start (resume={ck}) G={a.num_generations} batch={a.grpo_batch}x{a.grpo_grad_accum}")
        trainer.train(resume_from_checkpoint=ck)
        runlog.flush(trainer.state.global_step, kind="reward_final")
        final = os.path.join(a.out, a.grpo_out_name)
        model.save_pretrained(final)
        tok.save_pretrained(final)
        log(f"saved {final} at step {trainer.state.global_step}")
    finally:
        verifier.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pg_rls_migrations")
    ap.add_argument("--stage", choices=["sft", "grpo"], required=True)
    ap.add_argument("--model", default="unsloth/Qwen3-4B")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init-adapter", default=None, help="LoRA to start GRPO from (e.g. <out>/sft-only)")
    ap.add_argument("--max-steps", type=int, default=-1, help="SFT: -1 = use epochs; GRPO: required > 0")
    ap.add_argument("--wall-clock-min", type=float, default=240.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="15 steps, small batches")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--quant", choices=["auto", "fp8", "4bit", "bf16"], default="auto")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--max-seq-len", type=int, default=3072)
    ap.add_argument("--gpu-util", type=float, default=0.80)
    # SFT
    ap.add_argument("--sft-examples", type=int, default=100)
    ap.add_argument("--sft-epochs", type=float, default=2.0)
    ap.add_argument("--sft-batch", type=int, default=2)
    ap.add_argument("--sft-grad-accum", type=int, default=4)
    ap.add_argument("--sft-lr", type=float, default=2e-4)
    ap.add_argument("--sft-save-steps", type=int, default=25)
    ap.add_argument("--sft-save-limit", type=int, default=2, help="0 = keep every checkpoint")
    ap.add_argument("--sft-final-name", default="sft-only")
    # GRPO
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--grpo-batch", type=int, default=8, help="per-device completions per micro-batch")
    ap.add_argument("--grpo-grad-accum", type=int, default=4)
    ap.add_argument("--grpo-lr", type=float, default=5e-6)
    ap.add_argument("--max-prompt-len", type=int, default=2048)
    ap.add_argument("--max-completion-len", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--no-vllm", action="store_true")
    ap.add_argument("--verifier-workers", type=int, default=0)
    ap.add_argument("--verifier-port", type=int, default=5460)
    ap.add_argument("--prompts-file", default=None, help="JSONL {task_id, messages}: GRPO on these conversations")
    ap.add_argument("--grpo-out-name", default="grpo-final")
    ap.add_argument("--plan-only", action="store_true",
                    help="validate args, data and --init-adapter, print the plan, exit (CPU dry-run; no model load)")
    a = ap.parse_args(argv)

    if a.smoke:
        a.max_steps = 15
        a.sft_examples = min(a.sft_examples, 40)
        a.num_generations = 4
        a.grpo_batch = 4
        a.grpo_grad_accum = 1
        a.max_completion_len = min(a.max_completion_len, 384)
    if a.stage == "grpo" and a.max_steps <= 0:
        raise SystemExit("--max-steps is required for GRPO")
    os.makedirs(a.out, exist_ok=True)
    plugin = get_plugin(a.task)
    a.quant_used = None
    if a.plan_only:
        n_train = len(plugin.load_split("train"))
        n_prompts = sum(1 for _ in open(a.prompts_file, encoding="utf-8")) if a.prompts_file else n_train
        ad_ok = (not a.init_adapter) or os.path.exists(os.path.join(a.init_adapter, "adapter_model.safetensors"))
        per_step = a.grpo_batch * a.grpo_grad_accum
        log(f"PLAN-ONLY stage={a.stage} train_tasks={n_train} prompts={n_prompts} init_adapter={a.init_adapter} "
            f"ok={ad_ok} lr={a.grpo_lr} G={a.num_generations} completions/step={per_step} "
            f"prompts/step={per_step // a.num_generations} max_steps={a.max_steps} "
            f"epochs~{a.max_steps * per_step / a.num_generations / max(1, n_prompts):.2f} "
            f"wall_clock_min={a.wall_clock_min} out_name={a.grpo_out_name}")
        return 0 if ad_ok else 2
    cfg_path = os.path.join(a.out, f"run_config_{a.stage}.json")
    log(f"args: {vars(a)}")
    try:
        if a.stage == "sft":
            run_sft(a, plugin)
        else:
            run_grpo(a, plugin)
    finally:
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump({"args": vars(a), "versions": versions(),
                       "elapsed_min": (time.time() - T_START) / 60}, f, indent=2, default=str)
    return 0


if __name__ == "__main__":
    _rc = main()
    # vLLM / torch background threads can hang interpreter shutdown forever (smoke4: GRPO
    # finished and saved, then spun at 94% CPU in teardown). Flush and hard-exit instead.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
