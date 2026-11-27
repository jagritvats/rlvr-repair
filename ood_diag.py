"""OOD-only diagnostic (45 tasks), one L4 session, frozen Verifier v2.

  python ood_diag.py --rows bc,a --out /content/out/ooddiag/eval          # Rows B, C, then A (one engine)
  python ood_diag.py --rows d --model Qwen/Qwen3-8B --out ...             # Row D (separate process)

Row A  Base Qwen3-4B, thinking ON: Qwen3's recommended thinking sampling (T=0.6, top_p=0.95, top_k=20,
       min_p=0, seed 0), max_new_tokens 8192. The same prompt adaptation as think_eval.py: the
       'Reasoning:' line is dropped, and one ```sql block is expected after </think>.
Rows B/C  2-turn execution feedback, no thinking, greedy, 512 tokens per turn. Base Qwen3-4B (B) and SFT-full
       LoRA (C), with the original prompt and output contract. Turn 1 -> verify. If it fails, the
       conversation continues with the model's own turn-1 answer plus a deterministic diagnostic built
       ONLY from the verifier's observations: format reason / parser error / PostgreSQL error text / rejected
       statement and tamper tag / failing probe lines (role, table, tenant, what happened) / blocking lock
       mode and the statement / failed end-state check descriptions (which restate prompt requirements).
       The diagnostic never includes the reference patch or any SQL the model did not write.
       Then turn 2 -> verify.
Row D  Qwen3-8B thinking ON (Row A sampling) on the fixed hard-15 subset (data/pg_rls_migrations_ood/hard15.json).
       Skipped unless less than --d-max-elapsed-min have passed since $DIAG_T0.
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
from harness.metrics import full_report  # noqa: E402
from tasks.pg_rls_migrations import VERIFIER_VERSION, ood_jsonl  # noqa: E402
from tasks.registry import get_plugin, make_verifier  # noqa: E402
from think_eval import FENCE, SYSTEM_THINK, split_think, think_prompt  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


# ---------------------------------------------------------------------------- feedback
def feedback(r) -> str:
    """Deterministic diagnostic from verifier observations only."""
    lines = []
    if not r.format_ok and not r.syntax_ok and not r.error:
        lines.append("Your answer did not follow the output format ("
                     + ", ".join(r.format_reasons or ["no ```sql block"]) + "). Nothing was executed.")
    elif not r.syntax_ok:
        lines.append(f"PostgreSQL parser error: {r.error}")
    elif r.violations:
        lines.append("The patch was rejected before execution:")
        lines += [f"- {v}" for v in r.violations[:6]]
    elif r.error:
        lines.append(f"Execution error (the whole patch was rolled back): {r.error}")
    else:
        if not r.format_ok and r.format_reasons:
            lines.append("Output format problems: " + ", ".join(r.format_reasons) + ".")
        for t in r.rls_not_enabled:
            if t.endswith(":force"):   # FORCE_RLS_MISSING (v2 amendment); its detail line below says it
                continue
            lines.append(f"- row-level security is not enabled on {t}")
        for b in r.blocking[:4]:
            lines.append(f"- BLOCKING: {b}")
        seen = set()
        for d in r.details:
            key = re.sub(r"'[^']*'|\b\d+\b", "#", d)           # collapse per-tenant duplicates
            if key in seen:
                continue
            seen.add(key)
            lines.append(f"- {d}")
            if len(seen) >= 10:
                break
        if not lines:
            lines.append("- the patch did not meet the requirements")
        lines.insert(0, "The patch executed, but the verifier observed these failures:")
    return ("Verifier feedback on your patch (a fresh copy of the original current state was used):\n"
            + "\n".join(lines) + "\n\nWrite the complete corrected patch, applied on top of the ORIGINAL current state "
            "(not on top of your previous patch). Use the same output format: one line starting with "
            "'Reasoning:', then exactly one ```sql block, and nothing after it.")


# ---------------------------------------------------------------------------- helpers
class Engine:
    def __init__(self, model, lora_rank, max_len, gpu_util):
        from transformers import AutoTokenizer
        from vllm import LLM
        self.tok = AutoTokenizer.from_pretrained(model)
        kw = dict(model=model, seed=0, gpu_memory_utilization=gpu_util, max_model_len=max_len)
        if lora_rank:
            kw.update(enable_lora=True, max_lora_rank=lora_rank, max_loras=1)
        self.llm = LLM(**kw)

    def chat(self, convs, think, sp, adapter=None):
        from vllm.lora.request import LoRARequest
        prompts = [self.tok.apply_chat_template(c, tokenize=False, add_generation_prompt=True, enable_thinking=think)
                   for c in convs]
        if adapter:   # vLLM caches adapters by id: one id per distinct path
            self.ids = getattr(self, "ids", {})
            self.ids.setdefault(adapter, len(self.ids) + 1)
        lora = LoRARequest(f"a{self.ids[adapter]}", self.ids[adapter], adapter) if adapter else None
        t0 = time.time()
        outs = self.llm.generate(prompts, sp, lora_request=lora)
        wall = time.time() - t0
        return ([(o.outputs[0].text, len(o.outputs[0].token_ids), o.outputs[0].finish_reason, len(o.prompt_token_ids))
                 for o in outs], wall)


def write_rows(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def run_think(eng, plugin, tasks, label, out, max_new):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, max_tokens=max_new, seed=0)
    convs = [[{"role": "system", "content": SYSTEM_THINK}, {"role": "user", "content": think_prompt(t)}] for t in tasks]
    outs, wall = eng.chat(convs, True, sp)
    comps, extra = [], []
    for text, ntok, fin, _ in outs:
        th, ans, closed = split_think(text)
        blocks = list(FENCE.finditer(ans))
        sql = blocks[-1].group(1).strip() if blocks else ""
        comps.append(render("Reasoning: native thinking (stripped before scoring).", sql) if sql else "")
        extra.append({"raw": text, "gen_tokens": ntok, "finish_reason": fin, "truncated": fin == "length",
                      "think_closed": closed, "think_tokens": len(eng.tok(th, add_special_tokens=False)["input_ids"])})
    res = plugin.verify(tasks, comps)
    rows = []
    for t, c, r, e in zip(tasks, comps, res, extra):
        d = r.to_dict()
        d.update(template_id=t["template_id"], bug_type=t.get("bug_type"), completion=c, **e)
        rows.append(d)
    write_rows(os.path.join(out, f"{label}.results.jsonl"), rows)
    th = [e["think_tokens"] for e in extra]
    thc = [e["think_tokens"] for e in extra if e["think_closed"]]
    summ = summarize(rows, label) | {
        "truncated_rate": sum(e["truncated"] for e in extra) / len(extra),
        "think_tokens_median": statistics.median(th), "think_tokens_p90": pct(th, 0.9),
        "think_tokens_closed_median": statistics.median(thc) if thc else None,
        "think_tokens_closed_p90": pct(thc, 0.9),
        "gen_tokens_median": statistics.median(e["gen_tokens"] for e in extra),
        "gen_tokens_p90": pct([e["gen_tokens"] for e in extra], 0.9),
        "wall_s": wall, "sampling": f"T=0.6 top_p=0.95 top_k=20 min_p=0 seed=0 max_new={max_new} thinking=on"}
    json.dump(summ, open(os.path.join(out, f"{label}.summary.json"), "w"), indent=2)
    log(label, json.dumps({k: summ[k] for k in ("strict", "rls", "migration", "preserve", "truncated_rate",
                                                "think_tokens_median", "think_tokens_p90", "wall_s")}))


def summarize(rows, label):
    n = len(rows)
    fam = lambda f: [r for r in rows if r["family"] == f]  # noqa: E731
    rate = lambda xs, k="strict_pass": round(sum(bool(x[k]) for x in xs) / len(xs), 4) if xs else None  # noqa: E731
    pres = [r for r in rows if r["template_id"] == "ood:preserve"]
    rep = full_report(rows)
    return {"label": label, "verifier": VERIFIER_VERSION, "n": n, "strict": rate(rows), "rls": rate(fam("rls")),
            "migration": rate(fam("migration")), "preserve": f"{sum(r['strict_pass'] for r in pres)}/{len(pres)}",
            "syntax": rate(rows, "syntax_ok"), "exec": rate(rows, "exec_ok"), "report": rep}


def run_two_turn(eng, plugin, tasks, label, out, adapter):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=512, seed=0)
    convs = [plugin.build_messages(t) for t in tasks]
    o1, w1 = eng.chat(convs, False, sp, adapter)
    r1 = plugin.verify(tasks, [x[0] for x in o1])
    idx = [i for i, r in enumerate(r1) if not r.strict_pass]
    fb = {i: feedback(r1[i]) for i in idx}
    conv2 = [convs[i] + [{"role": "assistant", "content": o1[i][0]}, {"role": "user", "content": fb[i]}] for i in idx]
    o2, w2 = eng.chat(conv2, False, sp, adapter) if idx else ([], 0.0)
    r2 = plugin.verify([tasks[i] for i in idx], [x[0] for x in o2]) if idx else []
    t2 = dict(zip(idx, zip(o2, r2)))
    rows = []
    for i, t in enumerate(tasks):
        a, r = o1[i], r1[i]
        row = {"task_id": t["id"], "family": t["family"], "template_id": t["template_id"],
               "t1_strict": r.strict_pass, "t1_completion": a[0], "t1_gen_tokens": a[1], "t1_prompt_tokens": a[3],
               "t1_result": r.to_dict()}
        if i in t2:
            (b, rr) = t2[i]
            row.update(feedback=fb[i], t2_strict=rr.strict_pass, t2_completion=b[0], t2_gen_tokens=b[1],
                       t2_prompt_tokens=b[3], t2_result=rr.to_dict(),
                       t2_changed=b[0].strip() != a[0].strip(),
                       t2_cleared_t1_error=bool((r.error or not r.syntax_ok or r.violations) and rr.exec_ok
                                                and not rr.violations))
        else:
            row.update(t2_strict=r.strict_pass, t2_gen_tokens=0, t2_prompt_tokens=0)
        row["episode_gen_tokens"] = row["t1_gen_tokens"] + row["t2_gen_tokens"]
        rows.append(row)
    write_rows(os.path.join(out, f"{label}.results.jsonl"), rows)
    fails = [r for r in rows if not r["t1_strict"]]
    pres = [r for r in rows if r["template_id"] == "ood:preserve"]
    by = lambda f, k: round(sum(r[k] for r in rows if r["family"] == f) / max(1, sum(r["family"] == f for r in rows)), 4)  # noqa: E731
    ep = [r["episode_gen_tokens"] for r in rows]
    summ = {"label": label, "verifier": VERIFIER_VERSION, "n": len(rows), "adapter": adapter,
            "t1_strict": round(sum(r["t1_strict"] for r in rows) / len(rows), 4),
            "t2_strict": round(sum(r["t2_strict"] for r in rows) / len(rows), 4),
            "t1_rls": by("rls", "t1_strict"), "t1_migration": by("migration", "t1_strict"),
            "t2_rls": by("rls", "t2_strict"), "t2_migration": by("migration", "t2_strict"),
            "t1_fail": len(fails), "recovered": sum(r["t2_strict"] for r in fails),
            "recovery_rate": round(sum(r["t2_strict"] for r in fails) / len(fails), 4) if fails else None,
            "t2_changed_rate": round(sum(r.get("t2_changed", False) for r in fails) / len(fails), 4) if fails else None,
            "t1_hard_errors": sum(1 for r in fails if r["t1_result"]["error"] or not r["t1_result"]["syntax_ok"]
                                  or r["t1_result"]["violations"]),
            "t2_cleared_hard_errors": sum(r.get("t2_cleared_t1_error", False) for r in fails),
            "preserve_t1": f"{sum(r['t1_strict'] for r in pres)}/{len(pres)}",
            "preserve_t2": f"{sum(r['t2_strict'] for r in pres)}/{len(pres)}",
            "episode_gen_tokens_mean": round(sum(ep) / len(ep), 1), "episode_gen_tokens_median": statistics.median(ep),
            "episode_gen_tokens_p90": pct(ep, 0.9), "episode_gen_tokens_max": max(ep),
            "t2_prompt_tokens_median": statistics.median([r["t2_prompt_tokens"] for r in fails]) if fails else None,
            "wall_s": w1 + w2, "decoding": "greedy, thinking off, 512 tokens/turn"}
    json.dump(summ, open(os.path.join(out, f"{label}.summary.json"), "w"), indent=2)
    log(label, json.dumps({k: v for k, v in summ.items() if k not in ("verifier",)}))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="bc,a")
    ap.add_argument("--model", default="unsloth/Qwen3-4B")
    ap.add_argument("--sft-full", default="/content/adapters/sft-full")
    ap.add_argument("--ood", default=ood_jsonl())   # v1 unless RLVR_DATA_VERSION is set
    ap.add_argument("--hard", default=os.path.join(os.path.dirname(ood_jsonl()), "hard15.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=8192)
    ap.add_argument("--max-model-len", type=int, default=10240)
    ap.add_argument("--gpu-util", type=float, default=0.88)
    ap.add_argument("--adapter-wait-min", type=float, default=20)
    ap.add_argument("--d-max-elapsed-min", type=float, default=15)
    ap.add_argument("--port", type=int, default=5478)
    a = ap.parse_args()
    rows = set(a.rows.split(","))
    os.makedirs(a.out, exist_ok=True)
    plugin = get_plugin("pg_rls_migrations")
    with open(a.ood, encoding="utf-8") as f:
        ood = [json.loads(l) for l in f if l.strip()]
    if "d" in rows:
        el = (time.time() - float(os.environ.get("DIAG_T0", T0))) / 60
        if el >= a.d_max_elapsed_min:
            log(f"Row D SKIPPED: {el:.1f} min of L4 time already used (limit {a.d_max_elapsed_min})")
            json.dump({"skipped": True, "elapsed_min": el}, open(os.path.join(a.out, "row_d.skipped.json"), "w"))
            return 0
        hard = set(json.load(open(a.hard))["ids"])
        tasks = [t for t in ood if t["id"] in hard]
    verifier = make_verifier("pg_rls_migrations", n_workers=max(2, min(8, (os.cpu_count() or 4) - 2)),
                             port=a.port, cluster_name=f"diag_{a.port}")
    plugin.verifier = verifier
    try:
        if "d" in rows:
            eng = Engine(a.model, 0, a.max_model_len, a.gpu_util)
            run_think(eng, plugin, tasks, "rowD_qwen3-8b_think_hard15", a.out, a.max_new)
            return 0
        need_lora = "bc" in rows
        if need_lora:
            t0 = time.time()
            while not os.path.exists(os.path.join(a.sft_full, "adapter_model.safetensors")):
                if time.time() - t0 > a.adapter_wait_min * 60:
                    log("SFT-full adapter never arrived: Row C will be skipped")
                    need_lora = False
                    break
                log(f"waiting for {a.sft_full}")
                time.sleep(15)
        eng = Engine(a.model, 32 if need_lora else 0, a.max_model_len, a.gpu_util)
        if "bc" in rows:
            run_two_turn(eng, plugin, ood, "rowB_base_2turn", a.out, None)
            if need_lora:
                run_two_turn(eng, plugin, ood, "rowC_sftfull_2turn", a.out, a.sft_full)
        if "a" in rows:
            run_think(eng, plugin, ood, "rowA_base_think_8k", a.out, a.max_new)
    finally:
        verifier.close()
    log("OOD DIAG DONE")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
