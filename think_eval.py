"""Diagnostic row: Base Qwen3-4B with NATIVE thinking (no SFT), scored by the frozen Verifier v2.

  python think_eval.py --out /content/out/think/eval [--max-new-tokens 2048]

Prompt: same task text, but the output contract drops the 'Reasoning:' line. The model must think natively
(Qwen3 chat template, enable_thinking=True) and then answer with exactly one ```sql block after </think>.
Decoding: greedy (temperature 0, seed 0), as for every other row.
Scoring: the answer after </think> is searched for its last ```sql block. That SQL is wrapped into the
standard contract ("Reasoning: ..." + one sql block) and given to the unchanged verifier, so format_ok here
means "a SQL block was produced after the thinking". A truncated generation (no </think>, or no block)
gets an empty completion and fails. The raw output, thinking-token count and truncation are saved per task.
--dry fakes generations from the reference patches (plumbing test, no GPU).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from harness.contract import render  # noqa: E402
from harness.metrics import full_report, table_row  # noqa: E402
from tasks.pg_rls_migrations import VERIFIER_VERSION, ood_jsonl  # noqa: E402
from tasks.registry import get_plugin, make_verifier  # noqa: E402

SYSTEM_THINK = (
    "You are a PostgreSQL security and reliability engineer. You repair multi-tenant row-level-security "
    "policies and rewrite unsafe schema migrations into zero-downtime ones. Think the problem through, then "
    "answer with exactly one ```sql fenced block containing the complete patch, and nothing after it.")
CONTRACT = re.compile(r"""one line starting with ["']Reasoning:["'] \(at most 3 short sentences\), then """)
FENCE = re.compile(r"```sql[ \t]*\r?\n(.*?)```", re.S | re.I)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def think_prompt(task: dict) -> str:
    p, n = CONTRACT.subn("", task["prompt"])
    if n != 1:
        raise SystemExit(f"{task['id']}: output contract not found in prompt")
    return p


def split_think(text: str) -> tuple[str, str, bool]:
    """(thinking, answer, closed). The generation prompt ends at 'assistant\\n', so text starts with <think>."""
    if "</think>" in text:
        th, ans = text.split("</think>", 1)
        return th.replace("<think>", "", 1).strip(), ans.strip(), True
    return text.replace("<think>", "", 1).strip(), "", False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3-4B")
    ap.add_argument("--ood", default=ood_jsonl())   # v1 unless RLVR_DATA_VERSION is set
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--port", type=int, default=5477)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plugin = get_plugin("pg_rls_migrations")
    with open(a.ood, encoding="utf-8") as f:
        ood = [json.loads(l) for l in f if l.strip()]
    suites = {"id": plugin.load_split("test"), "ood": ood}

    if a.dry:
        tok = None
    else:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        tok = AutoTokenizer.from_pretrained(a.model)
        llm = LLM(model=a.model, seed=0, gpu_memory_utilization=a.gpu_util, max_model_len=a.max_model_len)
        sp = SamplingParams(temperature=0.0, max_tokens=a.max_new_tokens, seed=0)

    workers = a.workers or max(2, min(8, (os.cpu_count() or 4) - 2))
    verifier = make_verifier("pg_rls_migrations", n_workers=workers, port=a.port, cluster_name=f"think_{a.port}")
    plugin.verifier = verifier
    try:
        for suite, tasks in suites.items():
            msgs = [[{"role": "system", "content": SYSTEM_THINK}, {"role": "user", "content": think_prompt(t)}]
                    for t in tasks]
            if a.dry:
                outs = [(f"<think>dry</think>\n\n```sql\n{t['reference_patch']}\n```", 10, "stop") for t in tasks]
                wall = 0.0
            else:
                prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=True)
                           for m in msgs]
                assert "<think>" not in prompts[0][-40:], "template pre-filled an empty think block"
                t0 = time.time()
                res = llm.generate(prompts, sp)
                wall = time.time() - t0
                outs = [(o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason) for o in res]
            log(f"{suite}: generated {len(outs)} in {wall:.0f}s")
            comps, extra = [], []
            for (text, ntok, fin) in outs:
                th, ans, closed = split_think(text)
                blocks = list(FENCE.finditer(ans))
                sql = blocks[-1].group(1).strip() if blocks else ""
                comps.append(render("Reasoning: native thinking (stripped before scoring).", sql) if sql else "")
                extra.append({"raw": text, "gen_tokens": ntok, "finish_reason": fin, "truncated": fin == "length",
                              "think_closed": closed,
                              "think_tokens": len(tok(th, add_special_tokens=False)["input_ids"]) if tok else 0,
                              "answer_blocks": len(blocks),
                              "answer_strict_format": len(blocks) == 1 and not ans[blocks[-1].end():].strip()
                              and not ans[:blocks[0].start()].strip() if blocks else False})
            results = plugin.verify(tasks, comps)
            label = f"think_base_{suite}"
            rows = []
            with open(os.path.join(a.out, f"{label}.results.jsonl"), "w", encoding="utf-8") as f, \
                 open(os.path.join(a.out, f"{label}.completions.jsonl"), "w", encoding="utf-8") as g:
                for t, c, r, e in zip(tasks, comps, results, extra):
                    d = r.to_dict()
                    d.update(bug_type=t.get("bug_type"), template_id=t.get("template_id"),
                             reward=plugin.reward(r)[0], completion=c, **e)
                    rows.append(d)
                    f.write(json.dumps(d) + "\n")
                    g.write(json.dumps({"id": t["id"], "completion": c, "latency_s": wall / len(tasks),
                                        "raw": e["raw"]}) + "\n")
            rep = full_report(rows, [wall / len(tasks)] * len(rows))
            med = lambda k: statistics.median(e[k] for e in extra)  # noqa: E731
            rep.update(label=label, verifier=VERIFIER_VERSION, model=a.model, suite=suite,
                       decoding=f"greedy temperature=0 seed=0, enable_thinking=True, max_new_tokens={a.max_new_tokens}",
                       truncated_rate=sum(e["truncated"] for e in extra) / len(extra),
                       think_unclosed_rate=sum(not e["think_closed"] for e in extra) / len(extra),
                       no_sql_block_rate=sum(not c for c in comps) / len(comps),
                       answer_strict_format_rate=sum(e["answer_strict_format"] for e in extra) / len(extra),
                       median_think_tokens=med("think_tokens"), median_gen_tokens=med("gen_tokens"),
                       wall_s=wall, latency_note="vLLM batch wall / n (amortized), L4")
            with open(os.path.join(a.out, f"{label}.summary.json"), "w", encoding="utf-8") as f:
                json.dump(rep, f, indent=2)
            log(table_row(label, rep))
            log(f"{suite}: truncated {rep['truncated_rate']:.3f} no_sql {rep['no_sql_block_rate']:.3f} "
                f"median think tokens {rep['median_think_tokens']} by_family "
                f"{ {k: round(v['strict_pass']['rate'], 3) for k, v in rep['by_family'].items()} }")
    finally:
        verifier.close()
    log("THINK EVAL DONE")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
