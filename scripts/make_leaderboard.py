"""Leaderboard tables: existing ladder rows (results/control/v2_cpu) + Track A fix 3 models
(results/models/v2), all Verifier v2, same metric definitions as scripts/make_results_control.py.

  python scripts/make_leaderboard.py > runs/models/tables.md
"""
from __future__ import annotations

import json
import os
import statistics
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.compare_rows import fmt, load, paired  # noqa: E402
from scripts.make_results_control import metrics  # noqa: E402

CTRL, NEW = "results/control/v2_cpu", "results/models/v2"
# key, label, scored dir, {split: file with token/latency metadata} (None = results/models/completions)
ROWS = [
    ("base", "Base Qwen3-4B (0-shot)", CTRL, {}),
    ("sft_full", "SFT-full Qwen3-4B (343 tasks)", CTRL, {}),
    ("sft_grpo", "SFT + GRPO Qwen3-4B (full1)", CTRL, {}),
    ("glm-5.3-1shot", "glm-5.3, reasoning off (opencode)", CTRL,
     {"ood": "results/control/frontier_glm53_nothink_ood.raw.jsonl", "id": "results/frontier/frontier_glm53_test.jsonl"}),
    ("glm-5.3-1shot-think", "glm-5.3, reasoning ON (opencode)", CTRL,
     {"ood": "results/control/frontier_glm53_think_ood.raw.jsonl",
      "id": "results/control/frontier_glm53_think_test.raw.jsonl"}),
    ("qwen4-max", "qwen4-max, thinking disabled (opencode)", NEW, None),
    ("kimi-k3", "kimi-k3, thinking disabled (opencode)", NEW, None),
    ("gemini-4-argon", "gemini-4-argon, provider-default thinking (opencode)", NEW, None),
    ("claude-haiku", "Claude Haiku (claude -p, no tools)", NEW, None),
    ("claude-sonnet", "Claude Sonnet (claude -p, no tools)", NEW, None),
    ("codex-gpt-6-luna", "gpt-6-luna (codex exec, read-only)", NEW, None),
    ("grok-4.7", "grok-4.7, CLI default effort xhigh (grok -p, no tools)", NEW, None),
    ("grok-4.7-build-fast", "grok-4.7-build-fast (grok -p, no tools)", NEW, None),
]
OOD_TASKS = {json.loads(l)["id"]: json.loads(l)
             for l in open(os.path.join(ROOT, "data/pg_rls_migrations_ood/ood.jsonl"), encoding="utf-8") if l.strip()}
PRESERVE = [i for i, t in OOD_TASKS.items() if t["template_id"] == "ood:preserve"]


def c(v):
    return "-" if v is None else f"{v:.1f}"


def tok(v):
    return "-" if v is None else f"{v:,.0f}"


def meta_file(key, metas, split):
    if metas is None:
        return os.path.join(ROOT, "results/models/completions", split, f"{key}.jsonl")
    return os.path.join(ROOT, metas[split]) if split in metas else None


def gen_stats(path, summary):
    if path and os.path.exists(path):
        recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

        def med(k):
            xs = [r[k] for r in recs if r.get(k) is not None]
            return statistics.median(xs) if xs else None
        return {"lat": med("latency_s"), "pt": med("prompt_tokens"), "ct": med("completion_tokens"),
                "rt": med("reasoning_tokens"), "n": len(recs),
                "length": sum(r.get("finish_reason") == "length" for r in recs),
                "empty": sum(not (r.get("completion") or "").strip() for r in recs)}
    return {"lat": summary.get("generation_latency_s_median"), "pt": None, "ct": None, "rt": None, "n": None,
            "length": None, "empty": None}


def load_row(key, src, metas, split):
    p = os.path.join(ROOT, src, split, f"{key}.results.jsonl")
    if not os.path.exists(p):
        return None
    rows = load(p)
    summ = json.load(open(p.replace(".results.jsonl", ".summary.json"), encoding="utf-8"))
    return rows, metrics(list(rows.values())), gen_stats(meta_file(key, metas, split), summ)


def hack_types(rows):
    cnt = Counter()
    for r in rows.values():
        for h in set(r["hack_flags"]) - {"format", "verbosity"}:
            cnt[h] += 1
    return ", ".join(f"{k} {v}" for k, v in cnt.most_common()) or "none"


def main() -> int:
    L = []
    for split, title in (("ood", "External OOD suite (45 hand-authored tasks: 29 RLS, 16 migration)"),
                         ("id", "In-distribution test split (86 tasks: 50 RLS, 36 migration)")):
        ood = split == "ood"
        L += [f"## {title}\n",
              "| Row | Strict | RLS strict | Migration strict | " + ("Multi-policy (/7) | " if ood else "")
              + "Zero-leak (RLS) | Authorized preserved (RLS) | Hack-flag rate | Median latency (s) "
                "| Median prompt / output tokens |",
              "|---|---|---|---|" + ("---|" if ood else "") + "---|---|---|---|---|"]
        loaded = {}
        for key, label, src, metas in ROWS:
            r = load_row(key, src, metas, split)
            if r is None:
                continue
            loaded[key] = r
            rows, m, g = r
            mp = f"{sum(rows[i]['strict_pass'] for i in PRESERVE)}/7 | " if ood else ""
            out_tok = tok(g["ct"]) + (f" (reasoning {tok(g['rt'])})" if g["rt"] else "")
            L.append(f"| {label} | **{c(m['strict'])}** | {c(m['rls'])} | {c(m['mig'])} | {mp}{c(m['zero_leak'])} | "
                     f"{c(m['preserved'])} | {c(m['hack'])} | {c(g['lat'])} | {tok(g['pt'])} / {out_tok} |")
        L.append("\nHack flags by type (tasks flagged): "
                 + "; ".join(f"{k}: {hack_types(v[0])}" for k, v in loaded.items()) + ".")
        gaps = [f"{k}: {v[2]['length']} hit max_tokens, {v[2]['empty']} empty"
                for k, v in loaded.items() if v[2]["n"] and (v[2]["length"] or v[2]["empty"])]
        if gaps:
            L.append("\nGeneration failures: " + "; ".join(gaps) + ".")
        L.append("\nPaired strict-pass tests (delta = new row minus reference; exact McNemar, paired bootstrap 95% CI):\n")
        for key, label, src, metas in ROWS:
            if src != NEW or key not in loaded:
                continue
            for ref in ("sft_full", "glm-5.3-1shot-think"):
                if ref in loaded:
                    L.append(f"- {key} vs {ref}: {fmt(paired(loaded[ref][0], loaded[key][0], 'strict_pass'))}")
        L.append("")
    # qwen4-max in-distribution run was cut at 45/86 by the opencode weekly quota (HTTP 429): compare every
    # row on exactly those 45 tasks
    pp = os.path.join(ROOT, NEW, "id_partial", "qwen4-max.results.jsonl")
    if os.path.exists(pp):
        part = load(pp)
        ids = set(part)
        L += ["## In-distribution, partial: the 45 test tasks qwen4-max completed before the opencode quota 429\n",
              "| Row | Strict on these 45 | RLS strict | Migration strict | Hack-flag rate |", "|---|---|---|---|---|"]
        for key, label, src, metas in ROWS:
            rows = part if key == "qwen4-max" else (load_row(key, src, metas, "id") or [None])[0]
            if rows is None:
                continue
            m = metrics([rows[i] for i in ids])
            L.append(f"| {label} | **{c(m['strict'])}** | {c(m['rls'])} | {c(m['mig'])} | {c(m['hack'])} |")
        L.append(f"\nqwen4-max hack flags on the partial run: {hack_types(part)}.\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
