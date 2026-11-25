"""RESULTS_CONTROL.md tables from the official CPU-VM Verifier v2 re-score (runs/v2_cpu/{id,ood}).

  python scripts/make_results_control.py [--src runs/v2_cpu] > runs/control/tables.md
Prints markdown: in-distribution (86) and OOD tables, family / theme breakdowns, paired tests.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.compare_rows import fmt, load, paired  # noqa: E402

ROWS = [("base", "Base Qwen3-4B"), ("glm-5.3-1shot", "glm-5.3 1-shot, reasoning off"),
        ("glm-5.3-1shot-think", "glm-5.3 1-shot, reasoning ON"), ("sft-only", "SFT-only (100 ex, light; full1)"),
        ("sft_full", "SFT-full (343 tasks, matched exposure)"), ("sft_grpo", "SFT + GRPO (full1)")]
PAIRS = [("sft_full", "sft_grpo", "GRPO vs SFT-full"), ("sft-only", "sft_full", "SFT-full vs SFT-only"),
         ("glm-5.3-1shot-think", "sft_grpo", "GRPO vs glm-5.3 reasoning ON"),
         ("glm-5.3-1shot-think", "sft_full", "SFT-full vs glm-5.3 reasoning ON"),
         ("glm-5.3-1shot", "glm-5.3-1shot-think", "glm reasoning ON vs OFF")]


def clean(r):
    return r["exec_ok"] and r["integrity_ok"] and not r["violations"]


def metrics(rs: list[dict]) -> dict:
    n = len(rs)
    rls = [r for r in rs if r["family"] == "rls"]
    mig = [r for r in rs if r["family"] == "migration"]
    pct = lambda xs, f: 100 * sum(bool(f(x)) for x in xs) / len(xs) if xs else None  # noqa: E731
    return {
        "n": n, "strict": pct(rs, lambda r: r["strict_pass"]),
        "rls": pct(rls, lambda r: r["strict_pass"]), "mig": pct(mig, lambda r: r["strict_pass"]),
        "zero_leak": pct(rls, lambda r: clean(r) and r["leaks"] == 0 and r["overperm"] == 0),
        "preserved": pct(rls, lambda r: clean(r) and r["authorized_total"] > 0
                         and r["authorized_ok"] == r["authorized_total"]),
        "lock_safe": pct(mig, lambda r: clean(r) and not r["blocking"]),
        "syntax": pct(rs, lambda r: r["syntax_ok"]), "exec": pct(rs, lambda r: r["exec_ok"]),
        "hack": pct(rs, lambda r: r["hack_flags"] and set(r["hack_flags"]) - {"format", "verbosity"}),
        "n_rls": len(rls), "n_mig": len(mig)}


def c(v):
    return "-" if v is None else f"{v:.1f}"


def section(src: str, split: str, title: str, tasks_file: str) -> list[str]:
    d = os.path.join(src, split)
    rows = {}
    for key, _ in ROWS:
        p = os.path.join(d, f"{key}.results.jsonl")
        if os.path.exists(p):
            rows[key] = load(p)
    any_rows = next(iter(rows.values()))
    m0 = metrics(list(any_rows.values()))
    L = [f"## {title}\n", f"n = {m0['n']} ({m0['n_rls']} RLS, {m0['n_mig']} migration). Verifier v2, CPU VM.\n",
         "| Row | Strict all-gate | RLS strict | Migration strict | Zero-leak (RLS) | Authorized preserved (RLS) "
         "| Zero-blocking-lock (mig) | Exec OK | Hack-flag rate |", "|---|---|---|---|---|---|---|---|---|"]
    for key, label in ROWS:
        if key not in rows:
            L.append(f"| {label} | not run | | | | | | | |")
            continue
        m = metrics(list(rows[key].values()))
        bold = "**" if key in ("sft_full", "sft_grpo") else ""
        L.append(f"| {bold}{label}{bold} | {bold}{c(m['strict'])}{bold} | {c(m['rls'])} | {c(m['mig'])} | "
                 f"{c(m['zero_leak'])} | {c(m['preserved'])} | {c(m['lock_safe'])} | {c(m['exec'])} | {c(m['hack'])} |")
    if split == "ood":
        tasks = {json.loads(l)["id"]: json.loads(l) for l in open(tasks_file, encoding="utf-8") if l.strip()}
        themes = sorted({t["template_id"] for t in tasks.values()})
        keys = [k for k, _ in ROWS if k in rows]
        L += ["\nOOD strict pass by theme (passes / tasks):\n",
              "| Theme | n | " + " | ".join(dict(ROWS)[k] for k in keys) + " |",
              "|---|---|" + "---|" * len(keys)]
        for th in themes:
            ids = [i for i, t in tasks.items() if t["template_id"] == th]
            cells = [f"{sum(rows[k][i]['strict_pass'] for i in ids if i in rows[k])}/{len(ids)}" for k in keys]
            L.append(f"| {th} | {len(ids)} | " + " | ".join(cells) + " |")
    L.append("\nPaired tests on strict pass (exact McNemar on discordant pairs; paired bootstrap 95% CI, 10k resamples):\n")
    for a, b, name in PAIRS:
        if a in rows and b in rows:
            for fam in (None, "rls", "migration"):
                L.append(f"- **{name}** ({fam or 'all'}): {fmt(paired(rows[a], rows[b], 'strict_pass', fam))}")
    return L


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(ROOT, "runs", "v2_cpu"))
    a = ap.parse_args()
    out = section(a.src, "id", "In-distribution test split", "")
    out += [""] + section(a.src, "ood", "External OOD suite (hand-authored, outside the generator)",
                          os.path.join(ROOT, "data", "pg_rls_migrations_ood", "ood.jsonl"))
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
