"""4-row credibility eval ladder: score a model, precomputed completions, or the oracle.

Examples
  python eval_ladder.py --split test --model Qwen/Qwen3-4B --label base --out /content/out/eval
  python eval_ladder.py --split test --model Qwen/Qwen3-4B --adapter /content/out/sft/sft-only --label sft-only ...
  python eval_ladder.py --split test --completions frontier.jsonl --label "frontier-1shot (glm-5.3)" ...
  python eval_ladder.py --split test --oracle --label oracle ...

Decoding is greedy (temperature 0, seed 0) so rows are deterministic. Every
row is scored by the same verifier (tasks.<plugin>.verify).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from harness.contract import oracle_completion  # noqa: E402
from harness.metrics import TABLE_HEADER, full_report, table_row  # noqa: E402
from tasks.registry import get_plugin, make_verifier  # noqa: E402


def log(*a):
    print(*a, flush=True)


def render_prompt(tokenizer, messages: list[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False)
    except TypeError:  # template without enable_thinking
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def generate_vllm(model: str, adapter: str | None, prompts: list[str], max_new: int, lora_rank: int,
                  gpu_util: float) -> tuple[list[str], list[float]]:
    from vllm import LLM, SamplingParams
    kw = dict(model=model, seed=0, gpu_memory_utilization=gpu_util, max_model_len=4096, enforce_eager=False)
    if adapter:
        kw.update(enable_lora=True, max_lora_rank=lora_rank)
    llm = LLM(**kw)
    sp = SamplingParams(temperature=0.0, max_tokens=max_new, seed=0)
    lora = None
    if adapter:
        from vllm.lora.request import LoRARequest
        lora = LoRARequest("adapter", 1, adapter)
    t0 = time.time()
    outs = llm.generate(prompts, sp, lora_request=lora)
    wall = time.time() - t0
    texts = [o.outputs[0].text for o in outs]
    # vLLM batches everything; report amortized per-request latency (documented in summary)
    return texts, [wall / max(1, len(prompts))] * len(prompts)


def generate_hf(model: str, adapter: str | None, prompts: list[str], max_new: int, bs: int = 8):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    m = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16, device_map="auto")
    if adapter:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter)
    m.eval()
    texts, lats = [], []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        enc = tok(chunk, return_tensors="pt", padding=True).to(m.device)
        t0 = time.time()
        with torch.no_grad():
            out = m.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        dt = time.time() - t0
        for row in out:
            texts.append(tok.decode(row[enc["input_ids"].shape[1]:], skip_special_tokens=True))
        lats += [dt / len(chunk)] * len(chunk)
        log(f"  hf generate {min(i + bs, len(prompts))}/{len(prompts)}")
    return texts, lats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pg_rls_migrations")
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--completions", default=None, help="JSONL with {id, completion[, latency_s]}")
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    ap.add_argument("--lora-rank", type=int, default=64)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--port", type=int, default=5470)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--tasks-file", default=None, help="override: score tasks from this JSONL")
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", a.label)
    plugin = get_plugin(a.task, **({"data_dir": a.data_dir} if a.data_dir else {}))
    if a.tasks_file:
        with open(a.tasks_file, encoding="utf-8") as f:
            tasks = [json.loads(l) for l in f if l.strip()]
    else:
        tasks = plugin.load_split(a.split)
    if a.limit:
        tasks = tasks[: a.limit]
    log(f"[eval] {a.label}: {len(tasks)} tasks from {a.split}")

    gen_lat: list[float] = []
    if a.oracle:
        comps = [oracle_completion(t) for t in tasks]
    elif a.completions:
        with open(a.completions, encoding="utf-8") as f:
            by_id = {}
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    by_id[d["id"]] = d
        missing = [t["id"] for t in tasks if t["id"] not in by_id]
        if missing:
            log(f"[eval] WARNING {len(missing)} tasks have no completion; scored as empty (format fail)")
        comps = [by_id.get(t["id"], {}).get("completion", "") for t in tasks]
        gen_lat = [by_id[t["id"]]["latency_s"] for t in tasks if t["id"] in by_id and "latency_s" in by_id[t["id"]]]
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
        prompts = [render_prompt(tok, plugin.build_messages(t)) for t in tasks]
        backend = a.backend
        if backend == "auto":
            try:
                import vllm  # noqa: F401
                backend = "vllm"
            except Exception:
                backend = "hf"
        log(f"[eval] generating with {backend} (greedy, max_new_tokens={a.max_new_tokens})")
        t0 = time.time()
        if backend == "vllm":
            comps, gen_lat = generate_vllm(a.model, a.adapter, prompts, a.max_new_tokens, a.lora_rank, a.gpu_util)
        else:
            comps, gen_lat = generate_hf(a.model, a.adapter, prompts, a.max_new_tokens)
        log(f"[eval] generation done in {time.time() - t0:.0f}s")
        with open(os.path.join(a.out, f"{slug}.completions.jsonl"), "w", encoding="utf-8") as f:
            for t, c, l in zip(tasks, comps, gen_lat):
                f.write(json.dumps({"id": t["id"], "completion": c, "latency_s": l}) + "\n")

    workers = a.workers or max(2, min(8, (os.cpu_count() or 4) - 2))
    verifier = make_verifier(a.task, n_workers=workers, port=a.port, cluster_name=f"eval_{a.port}")
    plugin.verifier = verifier
    try:
        t0 = time.time()
        res = plugin.verify(tasks, comps)
        log(f"[eval] verified {len(res)} in {time.time() - t0:.1f}s with {workers} workers")
    finally:
        verifier.close()

    rows = []
    with open(os.path.join(a.out, f"{slug}.results.jsonl"), "w", encoding="utf-8") as f:
        for t, c, r in zip(tasks, comps, res):
            d = r.to_dict()
            d["bug_type"] = t.get("bug_type", "?")
            d["template_id"] = t.get("template_id")
            d["reward"] = plugin.reward(r)[0]
            d["completion"] = c
            rows.append(d)
            f.write(json.dumps(d) + "\n")
    rep = full_report(rows, gen_lat or None)
    rep.update(label=a.label, split=a.split, model=a.model, adapter=a.adapter,
               mode="oracle" if a.oracle else ("completions" if a.completions else "generate"),
               decoding="greedy temperature=0 seed=0", latency_note="vLLM latency is amortized batch wall/n")
    with open(os.path.join(a.out, f"{slug}.summary.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    log(TABLE_HEADER)
    log(table_row(a.label, rep))
    for fam, s in rep["by_family"].items():
        log(f"  {fam}: strict {s['strict_pass']['rate']:.3f} (n={s['n']})")
    return 0


if __name__ == "__main__":
    _rc = main()
    # vLLM / torch background threads can hang interpreter shutdown forever (smoke4: GRPO
    # finished and saved, then spun at 94% CPU in teardown). Flush and hard-exit instead.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
