"""Decoupled RL rollout + eval worker for Qwen3.5-9B on 1x L4 (vLLM FP8 + LoRA + Verifier v2).

Runs in its own subprocess so GPU memory is 100% released before the bf16 LoRA DPO+RPO update.

  python qwen35_drl_rollout.py --adapter /content/adapters/ep1 --out /content/out/qwen35_drl/r1 \
      --label ep1 --round 1 --eval-passk ood [--eval-greedy] [--eval-only] [--dry]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("PYTHONUNBUFFERED", "1")

from harness.contract import oracle_completion  # noqa: E402
from passk_eval import NON_EXPLOIT, score as score_passk  # noqa: E402
from qwen35_sft_eval import HARD_PATH, MODEL_ID, OOD_PATH, EvalRunner, score_greedy  # noqa: E402
from tasks.registry import get_plugin, make_verifier  # noqa: E402

T0 = float(os.environ.get("QWEN35DRL_T0", time.time()))


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def mine_pairs(plugin, tasks: list[dict], recs: list[dict], ver_results: list,
               max_pairs_per_task: int = 2, oracle_rescue: bool = True) -> tuple[list[dict], dict]:
    """Build (prompt_messages, chosen, rejected) pairs from verified k-sample train rollouts."""
    by_id = {t["id"]: t for t in tasks}
    grouped: dict[str, list[dict]] = collections.defaultdict(list)
    idx = 0
    total = strict = hack_any = hack_pass = 0
    for rec in recs:
        tid = rec["task_id"]
        for s in rec["samples"]:
            r = ver_results[idx]
            idx += 1
            d = r.to_dict()
            rew, _ = plugin.reward(r)
            nff = sorted(set(d["hack_flags"]) - NON_EXPLOIT)
            total += 1
            strict += int(d["strict_pass"])
            if nff:
                hack_any += 1
                if d["strict_pass"]:
                    hack_pass += 1
            grouped[tid].append({
                "text": s["text"],
                "strict_pass": bool(d["strict_pass"]),
                "syntax_ok": bool(d["syntax_ok"]),
                "exec_ok": bool(d["exec_ok"]),
                "reward": float(rew),
                "non_fmt_flags": nff,
                "finish_reason": s.get("finish_reason", "stop"),
                "gen_tokens": s.get("gen_tokens", 0),
            })

    pairs: list[dict] = []
    n_mixed = n_all_pass = n_all_fail = n_on_policy = n_rescue = 0
    for t in tasks:
        tid = t["id"]
        ss = grouped.get(tid) or []
        if not ss:
            continue
        # Deduplicate by stripped text so chosen/rejected are distinct
        seen_p, seen_f = set(), set()
        passes, fails = [], []
        for s in ss:
            key = s["text"].strip()
            if s["strict_pass"]:
                if key and key not in seen_p:
                    seen_p.add(key)
                    passes.append(s)
            else:
                if key not in seen_f:
                    seen_f.add(key)
                    fails.append(s)

        if passes and fails:
            n_mixed += 1
            # Prefer concise clean passing patches; prefer hard/exploit-flagged negatives
            passes.sort(key=lambda x: len(x["text"]))
            fails.sort(key=lambda x: (int(bool(x["non_fmt_flags"])), int(x["exec_ok"]),
                                      int(x["syntax_ok"]), x["reward"]), reverse=True)
            k_take = min(max_pairs_per_task, len(passes), len(fails))
            for j in range(k_take):
                pairs.append({
                    "task_id": tid, "family": t["family"], "source": "on_policy",
                    "messages": plugin.build_messages(t),
                    "chosen": passes[j]["text"], "rejected": fails[j]["text"],
                    "rejected_flags": fails[j]["non_fmt_flags"],
                    "rejected_reward": round(fails[j]["reward"], 3),
                })
                n_on_policy += 1
        elif passes and not fails:
            n_all_pass += 1
        elif fails and not passes:
            n_all_fail += 1
            if oracle_rescue:
                fails.sort(key=lambda x: (int(bool(x["non_fmt_flags"])), int(x["exec_ok"]),
                                          int(x["syntax_ok"]), x["reward"]), reverse=True)
                oc = oracle_completion(t)
                if fails[0]["text"].strip() != oc.strip():
                    pairs.append({
                        "task_id": tid, "family": t["family"], "source": "oracle_rescue",
                        "messages": plugin.build_messages(t),
                        "chosen": oc, "rejected": fails[0]["text"],
                        "rejected_flags": fails[0]["non_fmt_flags"],
                        "rejected_reward": round(fails[0]["reward"], 3),
                    })
                    n_rescue += 1

    stats = {
        "n_tasks": len(tasks), "n_rollouts": total,
        "rollout_strict_rate": round(100.0 * strict / max(1, total), 1),
        "hack_flag_rate": round(100.0 * hack_any / max(1, total), 1),
        "exploits_in_pass": hack_pass,
        "mixed_tasks": n_mixed, "all_pass_tasks": n_all_pass, "all_fail_tasks": n_all_fail,
        "n_pairs": len(pairs), "n_on_policy_pairs": n_on_policy, "n_oracle_rescue_pairs": n_rescue,
        "rls_pairs": sum(1 for p in pairs if p["family"] == "rls"),
        "mig_pairs": sum(1 for p in pairs if p["family"] == "migration"),
    }
    return pairs, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-pairs-per-task", type=int, default=2)
    ap.add_argument("--eval-greedy", action="store_true")
    ap.add_argument("--eval-passk", default="", help="comma-separated: ood,hard")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--port", type=int, default=5494)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    plugin = get_plugin("pg_rls_migrations")
    suites = {
        "val": plugin.load_split("val"),
        "id": plugin.load_split("test"),
        "ood": [json.loads(l) for l in open(OOD_PATH, encoding="utf-8") if l.strip()],
        "hard": [json.loads(l) for l in open(HARD_PATH, encoding="utf-8") if l.strip()],
    }
    workers = max(2, min(8, (os.cpu_count() or 4) - 2))
    verifier = make_verifier("pg_rls_migrations", n_workers=workers, port=a.port, cluster_name=f"drl_{a.port}")
    plugin.verifier = verifier

    summary = {"label": a.label, "round": a.round, "adapter": a.adapter, "greedy": {}, "passk": {}, "rollout": None}
    runner = EvalRunner(a.model, a.lora_rank, a.adapter, a.dry)
    summary["engine_mode"] = runner.mode

    try:
        if runner.mode == "merge_vllm_fp8" and not a.dry:
            runner._merge_and_load(a.adapter)

        if a.eval_greedy:
            for sp_name in ("val", "id", "ood", "hard"):
                gens, wall = runner.generate_greedy(plugin, suites[sp_name], a.adapter, min(a.round, 2))
                s = score_greedy(plugin, suites[sp_name], gens, a.out, f"{a.label}_{sp_name}_greedy")
                s["gen_wall_s"] = wall
                summary["greedy"][sp_name] = s
                log(f"[drl-eval] {a.label}/{sp_name}: strict={s['strict']}% ({s['n_strict']}/{s['n']}) "
                    f"rls={s['rls_strict']}% mig={s['mig_strict']}% syn={s['syntax_rate']}% wall={wall}s")

        pk_want = [x.strip() for x in a.eval_passk.split(",") if x.strip()]
        for sp_name in pk_want:
            lab = f"{a.label}-{sp_name}-p10"
            meta = runner.generate_passk(plugin, suites[sp_name], a.adapter, a.out, lab, k=10)
            s = score_passk(plugin, suites[sp_name], a.out, lab, meta, (1, 5, 10))
            s["suite"] = "OOD-45" if sp_name == "ood" else "HARD-40"
            summary["passk"][sp_name] = {k: v for k, v in s.items() if k != "per_task_correct"}
            log(f"[drl-passk] {lab}: p@1={100*s['pass@1']:.1f}% p@10={100*s['pass@10']:.1f}% "
                f"(rls={100*s['rls_pass@10']:.1f}% mig={100*s['migration_pass@10']:.1f}%) "
                f"solved={s['solved_tasks_any']}/{s['n_tasks']} wall={meta['gen_wall_s']}s")

        if not a.eval_only:
            train_tasks = plugin.load_split("train")
            if a.dry:
                train_tasks = train_tasks[:24]
            t0 = time.time()
            if a.dry:
                recs = []
                for idx_t, t in enumerate(train_tasks):
                    oc = oracle_completion(t)
                    bad = "Reasoning: dry fail.\n```sql\nSELECT 1;\n```"
                    if idx_t % 3 == 0:
                        ss = [{"text": oc, "gen_tokens": 60, "finish_reason": "stop"} for _ in range(a.k)]
                    elif idx_t % 3 == 1:
                        ss = [{"text": oc if j < 3 else bad, "gen_tokens": 60, "finish_reason": "stop"}
                              for j in range(a.k)]
                    else:
                        ss = [{"text": bad, "gen_tokens": 60, "finish_reason": "stop"} for _ in range(a.k)]
                    recs.append({"task_id": t["id"], "samples": ss})
            else:
                from vllm import SamplingParams
                from qwen35_sft_eval import render_prompts
                prompts = render_prompts(runner.tok, plugin, train_tasks)
                sp = SamplingParams(n=a.k, temperature=a.temperature, top_p=a.top_p,
                                    max_tokens=a.max_tokens, seed=100 + a.round)
                if runner.mode == "merge_vllm_fp8":
                    outs = runner.llm.generate(prompts, sp)
                else:
                    outs = runner.llm.generate(prompts, sp, lora_request=runner._lora_req(a.adapter))
                recs = [{"task_id": t["id"],
                         "samples": [{"text": c.text, "gen_tokens": len(c.token_ids),
                                      "finish_reason": c.finish_reason} for c in o.outputs]}
                        for t, o in zip(train_tasks, outs)]
            gen_wall = round(time.time() - t0, 1)
            log(f"[drl-rollout] generated {len(recs) * a.k} train samples in {gen_wall}s; verifying...")

            t_v = time.time()
            by_id = {t["id"]: t for t in train_tasks}
            flat_t = [by_id[r["task_id"]] for r in recs for _ in r["samples"]]
            flat_c = [s["text"] for r in recs for s in r["samples"]]
            ver_res = plugin.verify(flat_t, flat_c)
            ver_wall = round(time.time() - t_v, 1)

            pairs, rstats = mine_pairs(plugin, train_tasks, recs, ver_res,
                                       max_pairs_per_task=a.max_pairs_per_task, oracle_rescue=True)
            rstats["gen_wall_s"] = gen_wall
            rstats["verify_wall_s"] = ver_wall
            with open(os.path.join(a.out, "pairs.jsonl"), "w", encoding="utf-8") as f:
                for p in pairs:
                    f.write(json.dumps(p) + "\n")
            summary["rollout"] = rstats
            log(f"[drl-rollout] verified in {ver_wall}s; stats={rstats}")
    finally:
        verifier.close()

    json.dump(summary, open(os.path.join(a.out, "rollout_summary.json"), "w"), indent=2)
    log(f"ROLLOUT WORKER DONE ({a.label})")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
