"""Turn-2 pilot, step 1: mine a balanced pool of turn-1 FAILURES on the 343 TRAIN tasks (never OOD/test).

  python pilot_mine.py --out /content/out/pilot

1. SFT-full greedy turn 1 on all 343 train tasks -> its train pass rate (memorization check).
2. Failure rollouts from three sources (thinking off, 512 tokens):
     base Qwen3-4B  greedy + 2 samples at T=1.0
     SFT-warmup (full1 sft-only)  3 samples at T=1.0
     SFT-full  3 samples at T=1.0  (only failures are kept; it passes most train tasks greedily)
3. Every failure is classified by the frozen Verifier v2: format_syntax | exec | tamper | leak | denied |
   blocking | assertion. A balanced pool is drawn round-robin over categories, then over sources, at most one
   item per (task, category), so feedback covers all failure kinds evenly.
4. Turn-2 items = [system, task prompt, failed turn-1 answer, deterministic feedback] (ood_diag.feedback).
   About 25% plain turn-1 prompts are mixed in, to anchor turn-1 behaviour; beta=0 because, with a LoRA
   policy, TRL's KL reference would be the BASE model, not SFT-full.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ood_diag import Engine, feedback, log  # noqa: E402
from tasks.registry import get_plugin, make_verifier  # noqa: E402

CATS = ["format_syntax", "exec", "tamper", "leak", "denied", "blocking", "assertion"]


def category(r) -> str:
    if not r.format_ok or not r.syntax_ok:
        return "format_syntax"
    if r.violations:
        return "tamper"
    if r.error:
        return "exec"
    if r.leaks or r.overperm or r.rls_not_enabled:
        return "leak"
    if r.authorized_ok < r.authorized_total:
        return "denied"
    if r.blocking:
        return "blocking"
    return "assertion"


def wait_for(path, minutes):
    t0 = time.time()
    while not os.path.exists(os.path.join(path, "adapter_model.safetensors")):
        if time.time() - t0 > minutes * 60:
            raise SystemExit(f"adapter {path} never arrived")
        log(f"waiting for {path}")
        time.sleep(15)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3-4B")
    ap.add_argument("--sft-full", default="/content/adapters/sft-full")
    ap.add_argument("--sft-warm", default="/content/adapters/sft-only")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-turn2", type=int, default=480)
    ap.add_argument("--turn1-frac", type=float, default=0.25)
    ap.add_argument("--port", type=int, default=5479)
    ap.add_argument("--dry", action="store_true", help="fake generations from reference/negative patches")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plugin = get_plugin("pg_rls_migrations")
    train = plugin.load_split("train")
    convs = [plugin.build_messages(t) for t in train]
    verifier = make_verifier("pg_rls_migrations", n_workers=max(2, min(8, (os.cpu_count() or 4) - 2)),
                             port=a.port, cluster_name=f"mine_{a.port}")
    plugin.verifier = verifier
    try:
        if a.dry:
            from harness.contract import render

            def gen(adapter, n, temp):
                outs = []
                for t in train:
                    negs = t.get("negative_patches") or [t["reference_patch"]]
                    outs.append([render("Reasoning: x.", t["reference_patch"] if (temp == 0 and adapter == "full")
                                        else negs[k % len(negs)]) for k in range(n)])
                return outs
            full, warm = "full", "warm"
        else:
            from vllm import SamplingParams
            wait_for(a.sft_full, 30)
            wait_for(a.sft_warm, 30)
            eng = Engine(a.model, 32, 4096, 0.85)
            full, warm = a.sft_full, a.sft_warm

            def gen(adapter, n, temp):
                sp = SamplingParams(n=n, temperature=temp, top_p=1.0, max_tokens=512, seed=0)
                prompts = [eng.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True,
                                                       enable_thinking=False) for c in convs]
                from vllm.lora.request import LoRARequest
                lora = LoRARequest(f"a{1 + [full, warm].index(adapter)}", 1 + [full, warm].index(adapter), adapter) if adapter else None
                outs = eng.llm.generate(prompts, sp, lora_request=lora)
                return [[c.text for c in o.outputs] for o in outs]

        # 1. memorization check
        g = gen(full, 1, 0.0)
        r_g = plugin.verify(train, [x[0] for x in g])
        full_greedy_pass = sum(r.strict_pass for r in r_g) / len(train)
        log(f"SFT-full greedy turn-1 train pass rate: {full_greedy_pass:.3f}")

        # 2. failure rollouts
        sources = [("base_greedy", None, 1, 0.0), ("base_t1", None, 2, 1.0), ("sftwarm_t1", warm, 3, 1.0),
                   ("sftfull_t1", full, 3, 1.0)]
        cand = []           # (source, task_idx, completion, result)
        stats = {}
        for name, ad, n, temp in sources:
            outs = gen(ad, n, temp)
            flat_t = [train[i] for i, os_ in enumerate(outs) for _ in os_]
            flat_i = [i for i, os_ in enumerate(outs) for _ in os_]
            flat_c = [c for os_ in outs for c in os_]
            res = plugin.verify(flat_t, flat_c)
            cats = collections.Counter(category(r) for r in res if not r.strict_pass)
            stats[name] = {"samples": len(res), "pass_rate": round(sum(r.strict_pass for r in res) / len(res), 4),
                           "failure_categories": dict(cats)}
            log(f"{name}: {stats[name]}")
            for i, c, r in zip(flat_i, flat_c, res):
                if not r.strict_pass:
                    cand.append((name, i, c, r))

        # 3. balanced selection
        rng = random.Random(0)
        rng.shuffle(cand)
        by_cat = collections.defaultdict(lambda: collections.defaultdict(list))
        for item in cand:
            by_cat[category(item[3])][item[0]].append(item)
        taken, used = [], set()
        while len(taken) < a.n_turn2:
            progressed = False
            for cat in CATS:
                srcs = by_cat.get(cat)
                if not srcs:
                    continue
                for src in sorted(srcs, key=lambda s: sum(1 for x in taken if x[0] == s and category(x[3]) == cat)):
                    lst = srcs[src]
                    while lst and (lst[-1][1], cat) in used:
                        lst.pop()
                    if lst:
                        it = lst.pop()
                        used.add((it[1], cat))
                        taken.append(it)
                        progressed = True
                        break
                if len(taken) >= a.n_turn2:
                    break
            if not progressed:
                break
        pool = []
        for src, i, c, r in taken:
            t = train[i]
            pool.append({"task_id": t["id"], "kind": "turn2", "category": category(r), "source": src,
                         "messages": convs[i] + [{"role": "assistant", "content": c},
                                                 {"role": "user", "content": feedback(r)}]})
        n1 = round(len(pool) * a.turn1_frac / (1 - a.turn1_frac))
        for i in rng.sample(range(len(train)), min(n1, len(train))):
            pool.append({"task_id": train[i]["id"], "kind": "turn1", "category": "turn1", "source": "task",
                         "messages": convs[i]})
        rng.shuffle(pool)
        with open(os.path.join(a.out, "pool.jsonl"), "w", encoding="utf-8") as f:
            for p in pool:
                f.write(json.dumps(p) + "\n")
        summ = {"sftfull_greedy_train_pass": full_greedy_pass, "sources": stats,
                "candidates": len(cand), "candidate_categories": dict(collections.Counter(category(x[3]) for x in cand)),
                "pool_size": len(pool), "pool_turn2": len(taken), "pool_turn1": len(pool) - len(taken),
                "pool_by_category": dict(collections.Counter(p["category"] for p in pool)),
                "pool_by_source": dict(collections.Counter(p["source"] for p in pool)),
                "pool_distinct_tasks": len({p["task_id"] for p in pool})}
        json.dump(summ, open(os.path.join(a.out, "mining_summary.json"), "w"), indent=2)
        log("MINING SUMMARY " + json.dumps(summ))
    finally:
        verifier.close()
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
