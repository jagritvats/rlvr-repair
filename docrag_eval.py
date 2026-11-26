"""Elephant test for the docs-in-context family (Track A novel methods, docrag phase). Eval only, no training.

Question: can Qwen3-4B (base / SFT-full / GRPO) USE PostgreSQL documentation in its context to repair OOD tasks it
otherwise fails, and does docs-in-context EXPAND pass@10 (not just sharpen)?

Conditions (docs prepended to the user prompt, docrag/retrieve.py; the output contract is unchanged):
  nodocs  : the standard prompt (in-session baseline, same engine)
  oracle  : top-4 chunks for a hand-written concept query per theme (docrag/gold.py)  -> UPPER BOUND
  bm25    : top-4 chunks for the task prompt (identifiers stripped)                    -> deployable
  draft   : top-4 chunks for prompt + the model's own nodocs answer (draft-then-retrieve) -> deployable
  random  : 4 random chunks (seeded by task id)                                        -> length/distraction control
Stages, in priority order (each stage is skipped if the deadline would be passed; finished rows are on disk):
  S1 greedy  OOD-45 + hard-40, models grpo, sftfull, base, all 5 conditions
  S2 greedy  ID test-86, models grpo, sftfull: nodocs, bm25, draft (docs must not hurt ID)
  S3 pass@10 OOD-45 + hard-40 (n=10, T=0.7, top_p 0.95, seed 0, the passk_eval decoding), models grpo, sftfull:
             nodocs, oracle, draft
Decoding otherwise as everywhere in Track A: thinking off, 512 new tokens, frozen Verifier v2.

  python docrag_eval.py --adapters grpo=/content/adapters/grpo-s0,sftfull=/content/adapters/sft-full,base= \
      --out /content/out/docrag/eval --deadline-min 22
  python docrag_eval.py --dry --out runs/docrag_dry      # no GPU: fake engine, real retrieval + real verifier
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from docrag.gold import gold_query  # noqa: E402
from docrag.retrieve import BM25, augment, load_chunks, query_from_prompt, random_chunks, tokenize  # noqa: E402

T0 = time.time()
K, MAX_WORDS = 4, 1000


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.prod((n - c - i) / (n - i) for i in range(k))


class Engine:
    """One vLLM engine for the base model with up to 2 LoRAs (adapter=None -> base)."""

    def __init__(self, model, max_len, gpu_util, lora_rank=32):
        from transformers import AutoTokenizer
        from vllm import LLM
        self.tok = AutoTokenizer.from_pretrained(model)
        self.llm = LLM(model=model, seed=0, gpu_memory_utilization=gpu_util, max_model_len=max_len,
                       enable_lora=True, max_lora_rank=lora_rank, max_loras=2)
        self.ids = {}

    def gen(self, convs, adapter, n=1, temperature=0.0):
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest
        sp = (SamplingParams(temperature=0.0, max_tokens=512, seed=0) if n == 1 and temperature == 0 else
              SamplingParams(n=n, temperature=temperature, top_p=0.95, max_tokens=512, seed=0))
        prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                   for c in convs]
        lora = None
        if adapter:
            self.ids.setdefault(adapter, len(self.ids) + 1)
            lora = LoRARequest(f"a{self.ids[adapter]}", self.ids[adapter], adapter)
        outs = self.llm.generate(prompts, sp, lora_request=lora)
        return [([x.text for x in o.outputs], len(o.prompt_token_ids)) for o in outs]


class FakeEngine:
    """--dry: oracle patch when docs are in the prompt and the task index is even, else '' (plumbing test)."""

    def __init__(self, tasks):
        from harness.contract import oracle_completion
        self.ref = {t["prompt"]: oracle_completion(t) for t in tasks}

    def gen(self, convs, adapter, n=1, temperature=0.0):
        out = []
        for c in convs:
            u = c[-1]["content"]
            base = u.split("</docs>\n\n", 1)[-1]
            good = self.ref.get(base, "")
            pick = good if ("<docs>" in u and hash(base) % 2 == 0) or (adapter and hash(base) % 3 == 0) else ""
            out.append(([pick] * n, len(u.split())))
        return out


def build_prompts(plugin, tasks, cond, bm, chunks, drafts=None):
    convs, meta = [], []
    for i, t in enumerate(tasks):
        if cond == "nodocs":
            sel = []
        elif cond == "oracle":
            gq = gold_query(t)
            sel = bm.top(tokenize(gq), K) if gq else []
        elif cond == "bm25":
            sel = bm.top(query_from_prompt(t["prompt"]), K)
        elif cond == "draft":
            sel = bm.top(query_from_prompt(t["prompt"], drafts[i] if drafts else None), K)
        elif cond == "random":
            sel = random_chunks(chunks, K, t["id"])
        else:
            raise ValueError(cond)
        msgs = plugin.build_messages(t)
        msgs[-1] = {"role": "user", "content": augment(msgs[-1]["content"], sel, MAX_WORDS)}
        convs.append(msgs)
        meta.append([c["id"] for c in sel])
    return convs, meta


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def run_greedy(eng, plugin, tasks, split, model, adapter, cond, bm, chunks, out, cache):
    key = f"{model}_{cond}_{split}"
    path = os.path.join(out, f"{key}.results.jsonl")
    if os.path.exists(path):
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        cache[key] = rows
        return rows
    drafts = [r["completion"] for r in cache[f"{model}_nodocs_{split}"]] if cond == "draft" else None
    convs, meta = build_prompts(plugin, tasks, cond, bm, chunks, drafts)
    t0 = time.time()
    gens = eng.gen(convs, adapter)
    wall = time.time() - t0
    comps = [g[0][0] for g in gens]
    res = plugin.verify(tasks, comps)
    rows = []
    for t, c, r, m, g in zip(tasks, comps, res, meta, gens):
        d = r.to_dict()
        rows.append({"task_id": t["id"], "family": t["family"], "template_id": t["template_id"], "model": model,
                     "cond": cond, "split": split, "strict_pass": bool(r.strict_pass), "exec_ok": bool(r.exec_ok),
                     "hack_flags": d.get("hack_flags"), "error": d.get("error"), "chunks": m,
                     "prompt_tokens": g[1], "completion": c})
    write_jsonl(path, rows)
    cache[key] = rows
    s = sum(r["strict_pass"] for r in rows)
    log(f"{key}: strict {s}/{len(rows)} ({100 * s / len(rows):.1f}%) gen {wall:.0f}s")
    return rows


def run_passk(eng, plugin, tasks, split, model, adapter, cond, bm, chunks, out, cache, n=10):
    key = f"{model}_{cond}_{split}_pass10"
    path = os.path.join(out, f"{key}.results.jsonl")
    if os.path.exists(path):
        return [json.loads(l) for l in open(path, encoding="utf-8")]
    drafts = [r["completion"] for r in cache[f"{model}_nodocs_{split}"]] if cond == "draft" else None
    convs, meta = build_prompts(plugin, tasks, cond, bm, chunks, drafts)
    gens = eng.gen(convs, adapter, n=n, temperature=0.7)
    flat_t, flat_c = [], []
    for t, g in zip(tasks, gens):
        flat_t += [t] * n
        flat_c += g[0]
    res = plugin.verify(flat_t, flat_c)
    rows = []
    for i, t in enumerate(tasks):
        rr = res[i * n:(i + 1) * n]
        c = sum(bool(r.strict_pass) for r in rr)
        rows.append({"task_id": t["id"], "family": t["family"], "template_id": t["template_id"], "model": model,
                     "cond": cond, "split": split, "n": n, "correct": c, "chunks": meta[i],
                     "completions": flat_c[i * n:(i + 1) * n]})
    write_jsonl(path, rows)
    p1 = 100 * sum(pass_at_k(n, r["correct"], 1) for r in rows) / len(rows)
    p10 = 100 * sum(r["correct"] > 0 for r in rows) / len(rows)
    log(f"{key}: pass@1 {p1:.1f} pass@10 {p10:.1f}")
    return rows


def summarize(out):
    res = {}
    files = sorted(f for f in os.listdir(out) if f.endswith(".results.jsonl"))
    rows = {f[:-len(".results.jsonl")]: [json.loads(l) for l in open(os.path.join(out, f), encoding="utf-8")]
            for f in files}
    for key, rs in rows.items():
        if key.endswith("_pass10"):
            n = rs[0]["n"]
            ent = {"pass@1": round(100 * sum(pass_at_k(n, r["correct"], 1) for r in rs) / len(rs), 1),
                   "pass@10": round(100 * sum(r["correct"] > 0 for r in rs) / len(rs), 1),
                   "solved": sum(r["correct"] > 0 for r in rs), "n_tasks": len(rs)}
            base = rows.get(key.replace(rs[0]["cond"], "nodocs", 1))
            if base and rs[0]["cond"] != "nodocs":
                a = {r["task_id"]: r["correct"] > 0 for r in base}
                b = {r["task_id"]: r["correct"] > 0 for r in rs}
                gain = sum(b[t] and not a[t] for t in a)
                loss = sum(a[t] and not b[t] for t in a)
                ent.update(vs_nodocs_new_solved=gain, vs_nodocs_lost=loss, mcnemar_p=round(mcnemar_exact(gain, loss), 4))
        else:
            ent = {"strict": round(100 * sum(r["strict_pass"] for r in rs) / len(rs), 1),
                   "passes": sum(r["strict_pass"] for r in rs), "n_tasks": len(rs),
                   "rls": sum(r["strict_pass"] for r in rs if r["family"] == "rls"),
                   "mig": sum(r["strict_pass"] for r in rs if r["family"] == "migration"),
                   "exec": sum(r["exec_ok"] for r in rs),
                   "hack": sum(bool([f for f in (r["hack_flags"] or []) if f not in ("format", "verbose")]) for r in rs),
                   "prompt_tokens_max": max(r["prompt_tokens"] for r in rs)}
            base = rows.get(key.replace(rs[0]["cond"], "nodocs", 1))
            if base and rs[0]["cond"] != "nodocs":
                a = {r["task_id"]: r["strict_pass"] for r in base}
                b = {r["task_id"]: r["strict_pass"] for r in rs}
                gain = sum(b[t] and not a[t] for t in a)
                loss = sum(a[t] and not b[t] for t in a)
                ent.update(vs_nodocs_gain=gain, vs_nodocs_loss=loss, mcnemar_p=round(mcnemar_exact(gain, loss), 4))
        res[key] = ent
    json.dump(res, open(os.path.join(out, "docrag_summary.json"), "w"), indent=1)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3-4B")
    ap.add_argument("--adapters", default="grpo=/content/adapters/grpo-s0,sftfull=/content/adapters/sft-full,base=")
    ap.add_argument("--ood", default="data/pg_rls_migrations_ood/ood.jsonl")
    ap.add_argument("--hard", default="data/pg_rls_migrations_ood_hard/ood_hard.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stages", default="1,2,3")
    ap.add_argument("--deadline-min", type=float, default=1e9, help="no new stage step starts after this many min")
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--port", type=int, default=5491)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.dry:
        sys.modules.setdefault("vllm", types.SimpleNamespace(SamplingParams=lambda **k: k))
    from tasks.registry import get_plugin, make_verifier
    os.makedirs(a.out, exist_ok=True)
    adapters = dict(kv.split("=", 1) for kv in a.adapters.split(","))
    adapters = {k: (v or None) for k, v in adapters.items()}
    for k, v in adapters.items():
        if v and not a.dry and not os.path.exists(os.path.join(v, "adapter_model.safetensors")):
            raise SystemExit(f"missing adapter {k}={v}")
    plugin = get_plugin("pg_rls_migrations")
    splits = {"ood": [json.loads(l) for l in open(a.ood, encoding="utf-8") if l.strip()],
              "hard": [json.loads(l) for l in open(a.hard, encoding="utf-8") if l.strip()],
              "id": plugin.load_split("test")}
    chunks = load_chunks()
    bm = BM25(chunks)
    plugin.verifier = make_verifier("pg_rls_migrations", n_workers=max(2, min(10, (os.cpu_count() or 4) - 2)),
                                    port=a.port, cluster_name=f"docrag_{a.port}")
    stages = set(a.stages.split(","))
    el = lambda: (time.time() - float(os.environ.get("DOCRAG_T0", T0))) / 60  # noqa: E731
    skipped, cache = [], {}
    try:
        eng = FakeEngine([t for s in splits.values() for t in s]) if a.dry else Engine(a.model, a.max_model_len, a.gpu_util)
        log(f"engine ready ({el():.1f} min)")
        plan = []
        if "1" in stages:
            for m in [x for x in ("grpo", "sftfull", "base") if x in adapters]:
                for cond in ("nodocs", "oracle", "bm25", "draft", "random"):
                    for sp in ("ood", "hard"):
                        plan.append(("g", m, cond, sp))
        if "2" in stages:
            for m in [x for x in ("grpo", "sftfull") if x in adapters]:
                for cond in ("nodocs", "bm25", "draft"):
                    plan.append(("g", m, cond, "id"))
        if "3" in stages:
            for m in [x for x in ("grpo", "sftfull") if x in adapters]:
                for cond in ("nodocs", "oracle", "draft"):
                    for sp in ("ood", "hard"):
                        plan.append(("k", m, cond, sp))
        for kind, m, cond, sp in plan:
            if el() > a.deadline_min:
                skipped.append(f"{kind}:{m}_{cond}_{sp}")
                continue
            if kind == "k" and cond == "draft" and f"{m}_nodocs_{sp}" not in cache:
                skipped.append(f"{kind}:{m}_{cond}_{sp} (no greedy draft)")
                continue
            fn = run_greedy if kind == "g" else run_passk
            fn(eng, plugin, splits[sp], sp, m, adapters[m], cond, bm, chunks, a.out, cache)
    finally:
        plugin.verifier.close()
    summ = summarize(a.out)
    json.dump({"skipped": skipped, "elapsed_min": round(el(), 2), "k": K, "max_words": MAX_WORDS,
               "adapters": adapters, "model": a.model, "dry": a.dry}, open(os.path.join(a.out, "docrag_meta.json"), "w"),
              indent=1)
    for k, v in summ.items():
        log(k, json.dumps(v))
    log(f"DOCRAG EVAL DONE (skipped {len(skipped)})")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
