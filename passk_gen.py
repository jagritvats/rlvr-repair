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

Generalised mode (new-model probe, newmodel_eval.py): --jobs JOBS.json replaces --rows. One engine, several
(suite, thinking, k, max_new) jobs; consecutive jobs with identical sampling share one generate() call:
  [{"label": "qwen35-off-ood", "tasks": "data/.../ood.jsonl", "thinking": false, "k": 10, "max_new": 512,
    "passes": 1, "est_min": 3}, ...]
  * thinking on: the reasoning is split off with think_strip.split_reasoning (vLLM reasoning-parser semantics);
    sample["text"] is the answer the verifier sees, sample["raw"] the full completion.
  * passes > 1 splits k into `passes` generate() calls of k/passes samples (seed = pass index); a pass that
    does not fit before --deadline-epoch (minus --reserve-min) is skipped and the row keeps the passes done.
  * a job whose est_min does not fit before the deadline is skipped ({label}.skipped.json).
--llm-kw is a JSON dict of extra vllm.LLM kwargs (e.g. {"language_model_only": true}).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tasks.registry import get_plugin  # noqa: E402
from think_strip import split_reasoning  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--rows", default=None, help="label[=adapter_path],...")
    ap.add_argument("--jobs", default=None, help="JSON file: list of jobs (generalised mode, see docstring)")
    ap.add_argument("--llm-kw", default="{}", help="JSON dict of extra vllm.LLM kwargs")
    ap.add_argument("--deadline-epoch", type=float, default=0.0, help="jobs/passes that do not fit are skipped")
    ap.add_argument("--reserve-min", type=float, default=0.0, help="minutes kept free before the deadline")
    ap.add_argument("--ood", default="data/pg_rls_migrations_ood/ood.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.88)
    ap.add_argument("--adapter-wait-min", type=float, default=12)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.jobs:
        return run_jobs(a)
    assert a.rows, "--rows or --jobs"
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


def _fake_samples(t, k, thinking, salt=0):
    """--dry stand-ins: reference / negative patches; thinking on also yields closed and unclosed reasoning."""
    pool = [t["reference_patch"]] + (t.get("negative_patches") or [])
    out = []
    for j in range(k):
        body = f"Reasoning: dry.\n```sql\n{pool[(j + salt) % len(pool)]}\n```"
        if thinking:
            raw = f"dry reasoning {j}\n</think>\n\n{body}" if (j + salt) % 3 != 2 else f"dry reasoning {j} never closed"
        else:
            raw = body
        out.append({"raw": raw, "gen_tokens": len(raw) // 4,
                    "finish_reason": "stop" if ("</think>" in raw or not thinking) else "length"})
    return out


def run_jobs(a) -> int:
    """Generalised mode: one engine, many (suite, thinking, k, max_new) jobs. Writes {label}.gen.jsonl/.gen.done."""
    plugin = get_plugin("pg_rls_migrations")
    jobs = json.load(open(a.jobs, encoding="utf-8"))
    suites = {}
    for j in jobs:
        j.setdefault("passes", 1)
        j.setdefault("est_min", 0)
        if j["tasks"] not in suites:
            suites[j["tasks"]] = [json.loads(l) for l in open(j["tasks"], encoding="utf-8") if l.strip()]
    deadline = a.deadline_epoch or float("inf")

    def fits(minutes, reserve=None):   # per-job "reserve_min" overrides --reserve-min
        return time.time() + minutes * 60 + (a.reserve_min if reserve is None else reserve) * 60 <= deadline

    llm = tok = None
    load_s = 0.0
    versions = {}
    if not a.dry:
        import torch
        import transformers
        import vllm
        from vllm import LLM, SamplingParams
        versions = {"vllm": vllm.__version__, "transformers": transformers.__version__, "torch": torch.__version__}
        print(f"[gen] versions {versions}", flush=True)
        kw = dict(model=a.model, seed=0, gpu_memory_utilization=a.gpu_util, max_model_len=a.max_model_len)
        if a.quantization:
            kw["quantization"] = a.quantization
        kw.update(json.loads(a.llm_kw))
        t_load = time.time()
        llm = LLM(**kw)
        load_s = time.time() - t_load
        print(f"[gen] loaded {a.model} quant={a.quantization} kw={a.llm_kw} in {load_s:.0f}s", flush=True)
        tok = llm.get_tokenizer()

    # group consecutive jobs with identical sampling into one generate() call per pass
    groups = []
    for j in jobs:
        key = (bool(j["thinking"]), j["k"], j["max_new"], j["passes"])
        if groups and groups[-1][0] == key:
            groups[-1][1].append(j)
        else:
            groups.append((key, [j]))
    for (thinking, k, max_new, passes), gjobs in groups:
        todo = []
        for j in gjobs:
            if fits(j["est_min"], j.get("reserve_min")):
                todo.append(j)
                continue
            left = (deadline - time.time()) / 60
            res = j.get("reserve_min", a.reserve_min)
            print(f"[gen] {j['label']}: SKIPPED (est {j['est_min']} min, {left:.1f} min to deadline, "
                  f"reserve {res})", flush=True)
            json.dump({"label": j["label"], "skipped": True, "reason": "deadline", "est_min": j["est_min"],
                       "min_to_deadline": round(left, 2), "reserve_min": res},
                      open(os.path.join(a.out, f"{j['label']}.skipped.json"), "w"))
        if not todo:
            continue
        labels = [j["label"] for j in todo]
        flat = [(j, t) for j in todo for t in suites[j["tasks"]]]
        prompts = None
        if not a.dry:
            prompts = [tok.apply_chat_template(plugin.build_messages(t), tokenize=False, add_generation_prompt=True,
                                               enable_thinking=thinking) for _, t in flat]
        per = max(1, k // passes)
        samples = [[] for _ in flat]
        prompt_tokens = [0] * len(flat)
        pass_walls = []
        for pi in range(passes):
            if pi > 0:
                est = pass_walls[-1] / 60 * 1.1
                res = todo[0].get("reserve_min", a.reserve_min)
                if not fits(est, res):
                    print(f"[gen] {labels}: pass {pi + 1}/{passes} SKIPPED (est {est:.1f} min, "
                          f"{(deadline - time.time()) / 60:.1f} min to deadline, reserve {res})", flush=True)
                    break
            t0 = time.time()
            if a.dry:
                for i, (_, t) in enumerate(flat):
                    samples[i] += _fake_samples(t, per, thinking, salt=pi)
            else:
                sp = SamplingParams(n=per, temperature=0.7, top_p=0.95, max_tokens=max_new, seed=pi)
                outs = llm.generate(prompts, sp)
                for i, o in enumerate(outs):
                    prompt_tokens[i] = len(o.prompt_token_ids)
                    samples[i] += [{"raw": c.text, "gen_tokens": len(c.token_ids), "finish_reason": c.finish_reason}
                                   for c in o.outputs]
            pass_walls.append(time.time() - t0)
            print(f"[gen] pass {pi + 1}/{passes} {labels}: {per * len(flat)} samples in {pass_walls[-1]:.0f}s",
                  flush=True)
        for s_list in samples:
            for s in s_list:
                reasoning, answer, closed = split_reasoning(s["raw"], thinking)
                s.update(text=answer, think_closed=closed, reasoning_chars=len(reasoning))
                if answer == s["raw"]:
                    s.pop("raw")        # nothing stripped: keep one copy only
        wall = sum(pass_walls)
        k_done = len(pass_walls) * per
        for j in todo:
            idx = [i for i, (jj, _) in enumerate(flat) if jj is j]
            with open(os.path.join(a.out, f"{j['label']}.gen.jsonl"), "w", encoding="utf-8") as f:
                for i in idx:
                    f.write(json.dumps({"task_id": flat[i][1]["id"], "prompt_tokens": prompt_tokens[i],
                                        "samples": samples[i]}) + "\n")
            n = sum(len(samples[i]) for i in idx)
            json.dump({"label": j["label"], "model": a.model, "quantization": a.quantization, "llm_kw": a.llm_kw,
                       "tasks_file": j["tasks"], "thinking": thinking, "k_requested": k, "k_done": k_done,
                       "passes_done": len(pass_walls), "passes": passes, "max_new_tokens": max_new,
                       "gen_wall_s": round(wall, 1), "gen_wall_shared_with": labels,
                       "engine_load_s": round(load_s, 1), "n_samples": n, "versions": versions,
                       "max_model_len": a.max_model_len, "gpu_util": a.gpu_util,
                       "decoding": f"n={k_done} T=0.7 top_p=0.95 thinking={'on' if thinking else 'off'} "
                                   f"max_new_tokens={max_new} seed=pass index ({len(pass_walls)} pass(es))"},
                      open(os.path.join(a.out, f"{j['label']}.gen.done"), "w"))
            print(f"[gen] {j['label']}: {n} samples (group wall {wall:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
