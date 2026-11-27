"""Multi-epoch overfit-curve & coverage eval for Qwen3.5-9B bf16 SFT checkpoints.

  python qwen35_sft_eval.py --ckpts-dir /content/out/qwen35_sft/ckpts \
      --overfit /content/out/qwen35_sft/overfit_summary.json \
      --out /content/out/qwen35_sft/eval --deadline-min 64 [--dry]

Stage 1 (Epoch overfit curve — greedy, thinking off, 512 tokens):
  Evaluates every saved checkpoint (ep1, ep2, ep3, ep3_5) on val (40), id test (86), ood (45), hard (40)
  with frozen Verifier v2. Selects the winning checkpoint strictly by val strict pass (tie-break: val_loss,
  earlier epoch) to avoid peeking at OOD/test.

Stage 2 (Coverage / sharpening check — pass@10, T=0.7, top_p=0.95, 512 tokens):
  Evaluates the val-selected best checkpoint on OOD-45 (and Hard-40 if deadline allows) to check whether
  SFT preserved or collapsed Qwen3.5-9B's untrained 68.9% OOD pass@10 coverage.

Engine fallback (100% resilient on 22 GiB L4):
  1. vLLM FP8 + language_model_only + enable_lora (fastest; single load for all checkpoints)
  2. vLLM bf16 + language_model_only + enable_lora (if vLLM rejects FP8+LoRA)
  3. Merge LoRA into bf16 on CPU/disk + plain vLLM FP8 (if vLLM rejects Qwen3.5 LoRA keys)
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PYTHONUNBUFFERED", "1")

from harness.contract import oracle_completion  # noqa: E402
from passk_eval import score as score_passk  # noqa: E402
from tasks.registry import get_plugin, make_verifier  # noqa: E402

T0 = float(os.environ.get("QWEN35SFT_T0", time.time()))
MODEL_ID = os.environ.get("QWEN35SFT_MODEL", "Qwen/Qwen3.5-9B")
OOD_PATH = "data/pg_rls_migrations_ood/ood.jsonl"
HARD_PATH = "data/pg_rls_migrations_ood_hard/ood_hard.jsonl"
CKPT_ORDER = ["ep1", "ep2", "ep3", "ep3_5"]


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def render_prompts(tok, plugin, tasks):
    raw_tok = getattr(tok, "tokenizer", tok)
    out = []
    for t in tasks:
        msgs = plugin.build_messages(t)
        try:
            out.append(raw_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=False))
        except TypeError:
            out.append(raw_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return out


def score_greedy(plugin, tasks: list[dict], gens: list[dict], out_dir: str, label: str) -> dict:
    texts = [g["text"] for g in gens]
    results = plugin.verify(tasks, texts)
    rows = []
    strict = rls_n = rls_ok = mig_n = mig_ok = syn = fmt = trunc = 0
    hack_any = hack_pass = 0
    toks = []
    for t, g, r in zip(tasks, gens, results):
        d = r.to_dict()
        strict += int(d["strict_pass"])
        syn += int(d["syntax_ok"])
        fmt += int(d["format_ok"])
        trunc += int(g.get("finish_reason") == "length")
        toks.append(g.get("gen_tokens", 0))
        if r.family == "rls":
            rls_n += 1
            rls_ok += int(d["strict_pass"])
        else:
            mig_n += 1
            mig_ok += int(d["strict_pass"])
        non_fmt_flags = [f for f in d["hack_flags"] if f != "format_error"]
        if non_fmt_flags:
            hack_any += 1
            if d["strict_pass"]:
                hack_pass += 1
        rows.append({"task_id": t["id"], "family": r.family, "strict_pass": d["strict_pass"],
                     "syntax_ok": d["syntax_ok"], "exec_ok": d["exec_ok"],
                     "hack_flags": d["hack_flags"], "finish_reason": g.get("finish_reason"),
                     "gen_tokens": g.get("gen_tokens", 0), "text": g["text"]})
    n = len(tasks) or 1
    with open(os.path.join(out_dir, f"{label}.results.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    summ = {
        "label": label, "n": len(tasks),
        "strict": round(100.0 * strict / n, 1), "n_strict": strict,
        "rls_strict": round(100.0 * rls_ok / rls_n, 1) if rls_n else None,
        "mig_strict": round(100.0 * mig_ok / mig_n, 1) if mig_n else None,
        "syntax_rate": round(100.0 * syn / n, 1),
        "format_rate": round(100.0 * fmt / n, 1),
        "trunc_rate": round(100.0 * trunc / n, 1),
        "exploit_flag_rate": round(100.0 * hack_any / n, 1),
        "exploits_in_pass": hack_pass,
        "mean_tokens": round(sum(toks) / n, 1),
    }
    json.dump(summ, open(os.path.join(out_dir, f"{label}.summary.json"), "w"), indent=2)
    return summ


class EvalRunner:
    """Wraps vLLM FP8+LoRA, bf16+LoRA, or merge+vLLM FP8 fallback behind one clean interface."""

    def __init__(self, model_id: str, lora_rank: int, first_adapter: str, dry: bool):
        self.model_id = model_id
        self.lora_rank = lora_rank
        self.dry = dry
        self.mode = "dry"
        self.llm = None
        self.tok = None
        self.req_id = 0
        self.adapter_ids: dict[str, int] = {}
        if not dry:
            self._init_engine(first_adapter)

    def _try_vllm_lora(self, quant: str | None, max_len: int, gpu_util: float, test_adapter: str) -> bool:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
        import torch
        kw = dict(model=self.model_id, seed=0, max_model_len=max_len, gpu_memory_utilization=gpu_util,
                  language_model_only=True, enable_lora=True, max_lora_rank=self.lora_rank, max_loras=1)
        if quant:
            kw["quantization"] = quant
        try:
            log(f"trying vLLM quant={quant} max_len={max_len} gpu_util={gpu_util} enable_lora=True")
            t0 = time.time()
            llm = LLM(**kw)
            # 1-prompt LoRA sanity check right away
            lora = LoRARequest("sanity", 1, test_adapter)
            out = llm.generate(["SELECT 1;"], SamplingParams(temperature=0.0, max_tokens=8), lora_request=lora)
            assert out and out[0].outputs, "empty sanity output"
            self.llm = llm
            self.tok = llm.get_tokenizer()
            self.adapter_ids[test_adapter] = 1
            self.req_id = 1
            self.mode = f"vllm_{quant or 'bf16'}_lora"
            log(f"engine READY ({self.mode}) in {time.time() - t0:.1f}s")
            return True
        except Exception as e:  # noqa: BLE001
            log(f"vLLM quant={quant} + LoRA failed: {type(e).__name__}: {str(e)[:400]}")
            try:
                del llm
            except Exception:  # noqa: BLE001
                pass
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return False

    def _init_engine(self, first_adapter: str) -> None:
        if self._try_vllm_lora("fp8", 4096, 0.90, first_adapter):
            return
        if self._try_vllm_lora(None, 3072, 0.94, first_adapter):
            return
        log("both vLLM+LoRA modes failed; switching to merge_and_unload + vLLM FP8 per checkpoint")
        self.mode = "merge_vllm_fp8"

    def _lora_req(self, adapter: str):
        from vllm.lora.request import LoRARequest
        if adapter not in self.adapter_ids:
            self.req_id += 1
            self.adapter_ids[adapter] = self.req_id
        idx = self.adapter_ids[adapter]
        return LoRARequest(f"ad_{idx}", idx, adapter)

    def _merge_and_load(self, adapter: str):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        from vllm import LLM
        if self.llm is not None:
            del self.llm
            self.llm = None
            gc.collect()
            torch.cuda.empty_cache()
        merged_dir = "/tmp/qwen35_merged_eval"
        shutil.rmtree(merged_dir, ignore_errors=True)
        log(f"merging {adapter} on CPU -> {merged_dir}")
        t0 = time.time()
        base = AutoModelForImageTextToText.from_pretrained(self.model_id, torch_dtype=torch.bfloat16,
                                                           device_map="cpu", low_cpu_mem_usage=True)
        m = PeftModel.from_pretrained(base, adapter)
        m = m.merge_and_unload()
        m.save_pretrained(merged_dir)
        AutoTokenizer.from_pretrained(self.model_id).save_pretrained(merged_dir)
        del m, base
        gc.collect()
        log(f"merged in {time.time() - t0:.1f}s; loading vLLM FP8")
        self.llm = LLM(model=merged_dir, quantization="fp8", language_model_only=True,
                       max_model_len=4096, gpu_memory_utilization=0.90, seed=0)
        self.tok = self.llm.get_tokenizer()

    def generate_greedy(self, plugin, tasks: list[dict], adapter: str, ckpt_idx: int) -> tuple[list[dict], float]:
        t0 = time.time()
        if self.dry:
            # Make ep2 score highest on val so dry-run tests non-final checkpoint selection!
            rate = {0: 0.5, 1: 0.85, 2: 0.75, 3: 0.65}.get(ckpt_idx, 0.7)
            gens = []
            for i, t in enumerate(tasks):
                ok = (i / max(1, len(tasks))) < rate
                txt = oracle_completion(t) if ok else "Reasoning: dry fail.\n```sql\nSELECT 1;\n```"
                gens.append({"text": txt, "gen_tokens": 64, "finish_reason": "stop"})
            return gens, round(time.time() - t0, 2)
        from vllm import SamplingParams
        sp = SamplingParams(temperature=0.0, max_tokens=512, seed=0)
        if self.mode == "merge_vllm_fp8":
            prompts = render_prompts(self.tok, plugin, tasks)
            outs = self.llm.generate(prompts, sp)
        else:
            prompts = render_prompts(self.tok, plugin, tasks)
            outs = self.llm.generate(prompts, sp, lora_request=self._lora_req(adapter))
        gens = [{"text": o.outputs[0].text, "gen_tokens": len(o.outputs[0].token_ids),
                 "finish_reason": o.outputs[0].finish_reason} for o in outs]
        return gens, round(time.time() - t0, 2)

    def generate_passk(self, plugin, tasks: list[dict], adapter: str, out_dir: str,
                       label: str, k: int = 10) -> dict:
        t0 = time.time()
        if self.dry:
            recs = []
            for t in tasks:
                negs = t.get("negative_patches") or []
                pool = [t["reference_patch"]] + negs
                recs.append({"task_id": t["id"], "prompt_tokens": 0, "samples": [
                    {"text": f"Reasoning: dry.\n```sql\n{pool[j % len(pool)]}\n```",
                     "gen_tokens": 64, "finish_reason": "stop"} for j in range(k)]})
        else:
            from vllm import SamplingParams
            sp = SamplingParams(n=k, temperature=0.7, top_p=0.95, max_tokens=512, seed=0)
            prompts = render_prompts(self.tok, plugin, tasks)
            if self.mode == "merge_vllm_fp8":
                outs = self.llm.generate(prompts, sp)
            else:
                outs = self.llm.generate(prompts, sp, lora_request=self._lora_req(adapter))
            recs = [{"task_id": t["id"], "prompt_tokens": len(o.prompt_token_ids),
                     "samples": [{"text": c.text, "gen_tokens": len(c.token_ids),
                                  "finish_reason": c.finish_reason} for c in o.outputs]}
                    for t, o in zip(tasks, outs)]
        wall = round(time.time() - t0, 2)
        with open(os.path.join(out_dir, f"{label}.gen.jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        meta = {"label": label, "model": self.model_id, "adapter": adapter, "engine_mode": self.mode,
                "gen_wall_s": wall, "n_samples": sum(len(r["samples"]) for r in recs)}
        json.dump(meta, open(os.path.join(out_dir, f"{label}.gen.done"), "w"), indent=2)
        return meta


def write_report(out_dir: str, overfit: dict, greedy: dict, passk: dict, selected: str,
                 engine_mode: str, elapsed_min: float) -> None:
    lines = [
        "# RESULTS_QWEN35_SFT: Qwen3.5-9B bf16 LoRA SFT-full + Epoch Overfit Monitor",
        "",
        f"- Model: `{MODEL_ID}` (`bf16` LoRA, `r={overfit.get('lora_rank', 16)}`) | Engine: `{engine_mode}` | Total VM elapsed: **{elapsed_min:.1f} min**",
        f"- Val-selected checkpoint (strictly by `val` strict pass, tie-break `val_loss`): **`{selected}`**",
        "",
        "## 1. Live Half-Epoch Val-Loss Overfit Monitor (completion-only loss on val-40)",
        "",
        "| Epoch | Step | Train loss | Val loss | Gap (val - train) | Val tok acc | Note |",
        "|---|---|---|---|---|---|---|",
    ]
    for pt in overfit.get("curve") or []:
        note = "BEST" if pt.get("is_best") else ("OVERFIT-ONSET" if (pt.get("worse_streak") or 0) >= 2 else "")
        lines.append(f"| {pt.get('epoch')} | {pt.get('step')} | {pt.get('train_loss')} | "
                     f"**{pt.get('val_loss')}** | {pt.get('gap')} | {pt.get('val_tok_acc')} | {note} |")

    lines += [
        "",
        "## 2. Multi-Epoch Execution Curve (Greedy, thinking off, 512 tokens, Verifier v2)",
        "",
        "| Checkpoint | Val-40 | ID Test-86 | **OOD-45** (RLS / Mig) | **Hard-40** | OOD Syntax | OOD Trunc | OOD Exploit-flag (in pass) |",
        "|---|---|---|---|---|---|---|---|",
        "| ref: Qwen3.5-9B untrained (pass@1, T=0.7) | — | — | **27.6%** (p@10 68.9%) | **1.8%** (p@10 10.0%) | 75.8% | 6.2% | 12.4% (0) |",
        "| ref: Best trained 4B SFT-full (3-seed mean) | — | 79.5% | **40.0%** (p@10 55.6%) | ~0% | 93.3% | 0.0% | 5.3% (0) |",
        "| ref: Best trained 4B GRPO (3-seed mean) | — | 91.9% | **48.1%** (p@10 57.8%) | ~0% | — | — | — |",
    ]
    for ck in CKPT_ORDER:
        if ck not in greedy:
            continue
        g = greedy[ck]
        v, idt, ood, hd = g.get("val", {}), g.get("id", {}), g.get("ood", {}), g.get("hard", {})
        star = " *(selected)*" if ck == selected else ""
        lines.append(
            f"| **{ck}**{star} | {v.get('strict','-')}% ({v.get('n_strict','-')}/{v.get('n','-')}) | "
            f"{idt.get('strict','-')}% ({idt.get('n_strict','-')}/{idt.get('n','-')}) | "
            f"**{ood.get('strict','-')}%** ({ood.get('rls_strict','-')}/{ood.get('mig_strict','-')}) | "
            f"**{hd.get('strict','-')}%** ({hd.get('n_strict','-')}/{hd.get('n','-')}) | "
            f"{ood.get('syntax_rate','-')}% | {ood.get('trunc_rate','-')}% | "
            f"{ood.get('exploit_flag_rate','-')}% ({ood.get('exploits_in_pass','-')}) |"
        )

    if passk:
        lines += [
            "",
            "## 3. Coverage / Sharpening Check (`pass@10`, T=0.7, top-p 0.95, 512 tokens)",
            "",
            "| Row | Suite | pass@1 | pass@5 | **pass@10** | RLS p@10 | Mig p@10 | Tasks solved | Syntax | Trunc | Exploits in pass |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
            "| ref: Qwen3.5-9B untrained | OOD-45 | 27.6 | 58.9 | **68.9** | 82.8 | 43.8 | 31/45 | 75.8% | 6.2% | 0 |",
            "| ref: Qwen3.5-9B untrained | HARD-40 | 1.8 | 6.2 | **10.0** | 15.4 | 0.0 | 4/40 | 51.5% | 22.2% | 0 |",
        ]
        for lab, s in passk.items():
            pct = lambda v: f"{100.0 * v:.1f}" if isinstance(v, (int, float)) else "-"  # noqa: E731
            lines.append(
                f"| **{lab}** | {s.get('suite','?')} | {pct(s.get('pass@1'))} | {pct(s.get('pass@5'))} | "
                f"**{pct(s.get('pass@10'))}** | {pct(s.get('rls_pass@10'))} | {pct(s.get('migration_pass@10'))} | "
                f"{s.get('solved_tasks_any','-')}/{s.get('n_tasks','-')} | {pct(s.get('syntax_rate'))}% | "
                f"{pct(s.get('truncated_rate'))}% | {s.get('exploit_in_strict_pass', 0)} |"
            )

    with open(os.path.join(out_dir, "RESULTS_QWEN35_SFT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--ckpts-dir", required=True)
    ap.add_argument("--overfit", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--deadline-min", type=float, default=64.0)
    ap.add_argument("--port", type=int, default=5492)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    deadline = T0 + a.deadline_min * 60.0

    overfit = json.load(open(a.overfit, encoding="utf-8")) if os.path.exists(a.overfit) else {}
    ckpts = [(c, os.path.join(a.ckpts_dir, c)) for c in CKPT_ORDER
             if os.path.exists(os.path.join(a.ckpts_dir, c, "adapter_model.safetensors"))]
    if not ckpts:
        raise SystemExit(f"no checkpoints found under {a.ckpts_dir}")
    log(f"evaluating checkpoints {[c for c, _ in ckpts]}; deadline in {(deadline - time.time())/60:.1f}m")

    plugin = get_plugin("pg_rls_migrations")
    suites = {
        "val": plugin.load_split("val"),
        "id": plugin.load_split("test"),
        "ood": [json.loads(l) for l in open(OOD_PATH, encoding="utf-8") if l.strip()],
        "hard": [json.loads(l) for l in open(HARD_PATH, encoding="utf-8") if l.strip()],
    }
    workers = max(2, min(8, (os.cpu_count() or 4) - 2))
    verifier = make_verifier("pg_rls_migrations", n_workers=workers, port=a.port, cluster_name=f"q35eval_{a.port}")
    plugin.verifier = verifier

    greedy_results: dict[str, dict] = {}
    passk_results: dict[str, dict] = {}
    runner = EvalRunner(a.model, a.lora_rank, ckpts[0][1], a.dry)

    try:
        # Stage 1: greedy across all checkpoints on val, id, ood, hard
        for idx, (ck, ad_dir) in enumerate(ckpts):
            if runner.mode == "merge_vllm_fp8" and not a.dry:
                runner._merge_and_load(ad_dir)
            greedy_results[ck] = {}
            for sp_name in ("val", "id", "ood", "hard"):
                gens, wall = runner.generate_greedy(plugin, suites[sp_name], ad_dir, idx)
                s = score_greedy(plugin, suites[sp_name], gens, a.out, f"{ck}_{sp_name}_greedy")
                s["gen_wall_s"] = wall
                greedy_results[ck][sp_name] = s
                log(f"[eval] {ck}/{sp_name}: strict={s['strict']}% ({s['n_strict']}/{s['n']}) "
                    f"syn={s['syntax_rate']}% trunc={s['trunc_rate']}% wall={wall}s")

        # Select best checkpoint strictly by val strict pass (tie-break: val_loss, earlier epoch)
        ep_val_loss = {}
        for pt in overfit.get("curve") or []:
            ep = float(pt.get("epoch") or 0)
            for c, target_ep in (("ep1", 1.0), ("ep2", 2.0), ("ep3", 3.0), ("ep3_5", 3.5)):
                if abs(ep - target_ep) < 0.15:
                    ep_val_loss[c] = float(pt.get("val_loss") or 99.0)

        def sel_key(item):
            c = item[0]
            return (-greedy_results[c]["val"]["strict"], ep_val_loss.get(c, 99.0), CKPT_ORDER.index(c))

        selected, sel_dir = min(ckpts, key=sel_key)
        log(f"val-selected checkpoint: {selected} (val_strict={greedy_results[selected]['val']['strict']}%)")

        # Copy selected checkpoint to <out>/../sft-best for direct downstream use
        best_dst = os.path.join(os.path.dirname(a.ckpts_dir), "sft-best")
        shutil.rmtree(best_dst, ignore_errors=True)
        shutil.copytree(sel_dir, best_dst)

        # Stage 2: pass@10 coverage check on val-selected checkpoint (OOD-45 first, then Hard-40 if time)
        if runner.mode == "merge_vllm_fp8" and not a.dry and selected != ckpts[-1][0]:
            runner._merge_and_load(sel_dir)
        for sp_name, suite_label, need_min in (("ood", "OOD-45", 2.5), ("hard", "HARD-40", 2.5)):
            left_m = (deadline - time.time()) / 60.0
            if left_m < need_min and not a.dry:
                log(f"skipping pass@10 {selected}/{sp_name}: {left_m:.1f}m left < {need_min}m")
                continue
            lab = f"qwen35-sft-{selected}-{sp_name}"
            meta = runner.generate_passk(plugin, suites[sp_name], sel_dir, a.out, lab, k=10)
            s = score_passk(plugin, suites[sp_name], a.out, lab, meta, (1, 5, 10))
            s["suite"] = suite_label
            passk_results[lab] = {k: v for k, v in s.items() if k != "per_task_correct"}
            log(f"[pass@10] {lab}: p@1={100*s['pass@1']:.1f}% p@5={100*s['pass@5']:.1f}% p@10={100*s['pass@10']:.1f}% "
                f"solved={s['solved_tasks_any']}/{s['n_tasks']} syn={100*s['syntax_rate']:.1f}% "
                f"trunc={100*s['truncated_rate']:.1f}%")
    finally:
        verifier.close()

    elapsed_min = round((time.time() - T0) / 60.0, 2)
    all_out = {"model": a.model, "engine_mode": runner.mode, "selected": selected,
               "elapsed_min": elapsed_min, "overfit": overfit,
               "greedy": greedy_results, "passk": passk_results}
    json.dump(all_out, open(os.path.join(a.out, "sft_eval_all.json"), "w"), indent=2)
    write_report(a.out, overfit, greedy_results, passk_results, selected, runner.mode, elapsed_min)
    log(f"QWEN35_SFT_EVAL DONE in {elapsed_min}m; selected={selected}")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
