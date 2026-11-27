"""RESULTS_NEWMODELS.md from a newmodel_passk run (read-only; no GPU, no verifier).

  python analyze_newmodels.py --eval RUNS/newmodel/extract/out/newmodel/eval --cu RUNS/newmodel/cu.txt \
      --session RUNS/newmodel/session_id.txt --out RESULTS_NEWMODELS.md

References: results/passk/*.summary.json (Qwen3-8B FP8, base 4B, SFT-full 4B; same OOD-45 decoding and
Verifier v2) and, for hard-40, the greedy no-docs rows of the docrag elephant test (if --docrag-summary exists).
"""
from __future__ import annotations

import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = {"qwen35": "Qwen3.5-9B", "granite42": "Granite-4.2-8B"}
DOCRAG = "E:/dev/research/trackA/novel_methods/runs/docrag/extract/out/docrag/eval/docrag_summary.json"


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}"


def load(d, label):
    p = os.path.join(d, f"{label}.summary.json")
    return json.load(open(p)) if os.path.exists(p) else None


def solved(s):
    return {t for t, c in (s or {}).get("per_task_correct", {}).items() if c > 0}


def nontrunc(d, label, thinking):
    """Strict pass over non-truncated samples only (finish != length and </think> closed when thinking).
    -> (n_kept, n_all, pass@1 over kept samples, tasks solved by a kept sample, tasks with >= 1 kept sample)."""
    p = os.path.join(d, f"{label}.results.jsonl")
    if not os.path.exists(p):
        return None
    rs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    kept = [r for r in rs if r.get("finish_reason") != "length" and (not thinking or r.get("think_closed", True))]
    tasks = {r["task_id"] for r in kept}
    return (len(kept), len(rs), (sum(r["strict_pass"] for r in kept) / len(kept)) if kept else None,
            len({r["task_id"] for r in kept if r["strict_pass"]}), len(tasks))


def trunc_cells(s):
    """-> (cap/k text, autofix status, union truncation %, lower-bound marker)."""
    t = s.get("trunc") or {}
    cap = s.get("max_new_tokens")
    cap0, k0 = s.get("max_new_tokens_planned", cap), s.get("k_planned", s.get("k_requested"))
    capk = f"{cap0}/{k0}" + (f" -> {cap}/{s.get('k_done')}" if (cap, s.get("k_done")) != (cap0, k0) else "")
    st = (s.get("autofix") or {}).get("status", "n/a")
    lb = "**LOWER BOUND**: " + s.get("lower_bound_reason", "") if s.get("lower_bound") else "no"
    return capk, st, (pct(t.get("trunc_rate")) + "%") if t else "n/a", lb


def flags(s):
    f = s.get("exploit_flags") or {}
    return ", ".join(f"{k} {v}" for k, v in sorted(f.items(), key=lambda kv: -kv[1])) or "none"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", required=True)
    ap.add_argument("--cu", default=None)
    ap.add_argument("--session", default=None)
    ap.add_argument("--docrag-summary", default=DOCRAG)
    ap.add_argument("--out", default=os.path.join(HERE, "RESULTS_NEWMODELS.md"))
    a = ap.parse_args()
    allj = json.load(open(os.path.join(a.eval, "newmodels_all.json")))
    ref = {lab: json.load(open(os.path.join(HERE, "results/passk", f"{lab}.summary.json")))
           for lab in ("qwen3-8b", "base-4b", "sftfull-4b")}
    rows = {lab: load(a.eval, lab) for m in NAMES for lab in
            (f"{m}-off-ood", f"{m}-off-hard", f"{m}-on-ood", f"{m}-on-hard")}
    L = []
    w = L.append
    w("# RESULTS_NEWMODELS: base pass@k probe of Qwen3.5-9B and Granite-4.2-8B (eval only)\n")
    cu = ""
    if a.cu and os.path.exists(a.cu):
        for line in open(a.cu):
            p = line.split()
            if p and p[0] == "attempt" and len(p) > 5 and p[5] not in ("", "UNKNOWN"):
                cu = f"**{float(p[3]) - float(p[5]):.2f} CU** (balance {p[3]} -> {p[5]}), cap 2.0"
    sess = open(a.session).read().strip() if a.session and os.path.exists(a.session) else "?"
    w(f"- One L4 session `rlvr-newmodel-probe` ({sess}); {cu or 'CU: see cu.txt'}; "
      f"VM job {allj.get('elapsed_min')} min of a {allj.get('deadline_min')} min generation deadline.")
    vers = next((json.load(open(os.path.join(a.eval, f))).get("versions") for f in sorted(os.listdir(a.eval))
                 if f.endswith(".gen.done")), None)
    w(f"- Stack: {vers}. Prompts: the standard 1-turn messages (`plugin.build_messages`) rendered with each "
      "model's own chat template. Scoring: frozen Verifier v2 (same code as every earlier row).")
    for st in allj["stages"]:
        c = st.get("config")
        w(f"- Stage {st['stage']} ({NAMES.get(st['engine'], st['engine'])}): "
          + ("SKIPPED (deadline)" if st.get("skipped") else
             f"`{c['model']}` quant={c['quant']} kw={c['kw']}, {st['wall_s'] / 60:.1f} min, rows {st['done']}"
             if c else f"NO engine config loaded; attempts {st.get('attempts')}"))
    w(f"- **Skipped rows (deadline):** {', '.join(allj['skipped']) or 'none'}.\n")

    w("## Thinking OFF (n = 10, T = 0.7, top-p 0.95, 512 new tokens, unbiased pass@k)\n")
    w("| Model | Suite | pass@1 | pass@5 | **pass@10** | RLS p@10 | Mig p@10 | Tasks solved (any) | Syntax-valid | "
      "Exploit-flag rate | Exploits in strict pass | Mean gen tokens | Truncated | Gen wall (s) |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m, nm in NAMES.items():
        for suite in ("ood", "hard"):
            s = rows[f"{m}-off-{suite}"]
            if not s:
                w(f"| {nm} | {suite} | not run | | | | | | | | | | | |")
                continue
            w(f"| {nm} | {suite.upper()}-{s['n_tasks']} | {pct(s['pass@1'])} | {pct(s.get('pass@5'))} | "
              f"**{pct(s.get('pass@10'))}** | {pct(s.get('rls_pass@10'))} | {pct(s.get('migration_pass@10'))} | "
              f"{s['solved_tasks_any']}/{s['n_tasks']} | {pct(s['syntax_rate'])}% | {pct(s['exploit_flag_rate'])}% | "
              f"{s['exploit_in_strict_pass']} | {s.get('gen_tokens_mean')} | {pct(s['truncated_rate'])}% | "
              f"{s['gen_wall_s']:.0f} (shared: {', '.join(s.get('gen_wall_shared_with', []))}) |")
    for lab, nm in (("qwen3-8b", "ref: base Qwen3-8B FP8"), ("base-4b", "ref: base Qwen3-4B"),
                    ("sftfull-4b", "ref: SFT-full 4B")):
        s = ref[lab]
        w(f"| {nm} | OOD-45 | {pct(s['pass@1'])} | {pct(s['pass@5'])} | **{pct(s['pass@10'])}** | "
          f"{pct(s['rls_pass@10'])} | {pct(s['migration_pass@10'])} | {s['solved_tasks_any']}/45 | "
          f"{pct(s['syntax_rate'])}% | {pct(s['exploit_flag_rate'])}% | {s['exploit_in_strict_pass']} | "
          f"median {s['gen_tokens_median']} | {pct(s['truncated_rate'])}% | {s['gen_wall_s']:.0f} |")
    if a.docrag_summary and os.path.exists(a.docrag_summary):
        d = json.load(open(a.docrag_summary))
        refs = ", ".join(f"{k.split('_')[0]} {d[k]['passes']}/40" for k in ("base_nodocs_hard", "sftfull_nodocs_hard",
                                                                             "grpo_nodocs_hard") if k in d)
        w(f"\nHard-40 has no earlier pass@10 row; greedy 1-sample references (docrag no-docs condition): {refs}.")
    w("\nExploit flags (non-format) per row: " + "; ".join(
        f"{lab}: {flags(s)}" for lab, s in rows.items() if s and "-off-" in lab) + ".\n")

    w("## Thinking ON (planned n = 4, T = 0.7, top-p 0.95, 4,096 new tokens; reasoning stripped before "
      "verification; AUTOFIX may raise the cap to 8,192 with n = 2, see the truncation table)\n")
    w("| Model | Suite | n | pass@1 | pass@2 | **pass@k_max (4, or 2 after autofix)** | Tasks solved (any) | </think> closed | Empty answer | "
      "Syntax-valid | Exploit-flag rate | Exploits in strict pass | Mean gen tokens (incl. reasoning) | Truncated | "
      "Gen wall (s) |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m, nm in NAMES.items():
        for suite in ("ood", "hard"):
            s = rows[f"{m}-on-{suite}"]
            if not s:
                w(f"| {nm} | {suite} | {'not planned' if (m, suite) == ('granite42', 'hard') else 'not run'} "
                  "| | | | | | | | | | | | |")
                continue
            km = s.get("k_max", s["k_samples"])
            w(f"| {nm}{' (LOWER BOUND)' if s.get('lower_bound') else ''} | {suite.upper()}-{s['n_tasks']} | "
              f"{s['k_samples']} (cap {s.get('max_new_tokens')}) | {pct(s['pass@1'])} | "
              f"{pct(s.get('pass@2'))} | **{pct(s.get(f'pass@{km}'))} (k={km})** | "
              f"{s['solved_tasks_any']}/{s['n_tasks']} | "
              f"{pct(s.get('think_closed_rate'))}% | {pct(s.get('empty_answer_rate'))}% | {pct(s['syntax_rate'])}% | "
              f"{pct(s['exploit_flag_rate'])}% | {s['exploit_in_strict_pass']} | {s.get('gen_tokens_mean')} | "
              f"{pct(s['truncated_rate'])}% | {s['gen_wall_s']:.0f} |")
    w("\nReference: glm-5.3 reasoning ON, 1 sample: 95.6 on OOD-45; frontier greedy 87-100%.\n")

    w("## Truncation and autofix (every row)\n")
    w("Truncated = finish_reason `length` or (thinking on) `</think>` never closed. Pilot = 1 sample x 12 tasks at "
      "the planned cap, run before a thinking-on row; > 30% truncated -> cap 8,192, n 4 -> 2. A row still > 30% "
      "truncated is a LOWER BOUND. Non-truncated columns score only samples that finished.\n")
    w("| Row | cap/k planned -> used | Pilot truncated | Autofix | Truncated (row) | Lower bound | "
      "pass@1 all | pass@1 non-truncated (kept/all) | Solved any: all / non-truncated |")
    w("|---|---|---|---|---|---|---|---|---|")
    for lab, s in rows.items():
        if not s:
            continue
        capk, st, tr, lb = trunc_cells(s)
        pil = (s.get("autofix") or {}).get("pilot")
        pil = f"{pct(pil['trunc_rate'])}% ({pil['union']}/{pil['n']})" if pil else "-"
        nt = nontrunc(a.eval, lab, bool(s.get("thinking")))
        ntc = (f"{pct(nt[2])} ({nt[0]}/{nt[1]})" if nt and nt[2] is not None else
               (f"none kept (0/{nt[1]})" if nt else "n/a"))
        sol = f"{s['solved_tasks_any']} / {nt[3]}" if nt else f"{s['solved_tasks_any']} / n/a"
        w(f"| {lab} | {capk} | {pil} | {st} | {tr} | {lb} | {pct(s['pass@1'])} | {ntc} | {sol} |")
    lbs = [lab for lab, s in rows.items() if s and s.get("lower_bound")]
    w(f"\n**Lower-bound rows:** {', '.join(lbs) or 'none'}.\n")

    w("## OOD-45 coverage (tasks solved by at least one sample)\n")
    base = {k: solved(v) for k, v in ref.items()}
    union_old = set().union(*base.values())
    for lab in [l for l in rows if l.endswith("-ood") and rows[l]]:
        c = solved(rows[lab])
        w(f"- {lab}: {len(c)} tasks; vs base 4B +{len(c - base['base-4b'])}/-{len(base['base-4b'] - c)}, "
          f"vs 8B +{len(c - base['qwen3-8b'])}/-{len(base['qwen3-8b'] - c)}, "
          f"vs SFT-full +{len(c - base['sftfull-4b'])}/-{len(base['sftfull-4b'] - c)}; "
          f"new vs union of all three earlier rows ({len(union_old)}): {sorted(c - union_old)}")
    w("")
    w("## Reading (descriptive rule set before the run)\n")
    w("- \"Much better starting point\" = thinking-off OOD pass@10 >= 55.6 (SFT-full 4B's ceiling) for the base model.")
    w("- Between 37.8 (base 8B) and 55.6: better than Qwen3-8B as a base, but not better than our own SFT-full 4B.")
    w("- <= 37.8: no better than Qwen3-8B.")
    for m, nm in NAMES.items():
        s = rows[f"{m}-off-ood"]
        if s:
            v = s["pass@10"]
            verdict = ("MUCH BETTER" if v >= 0.556 else "better than 8B, below SFT-full" if v > 0.378
                       else "no better than Qwen3-8B")
            w(f"- **{nm}**: OOD pass@10 {pct(v)} -> {verdict}.")
    w("\nRaw data: `results/newmodels/` (every sample incl. the reasoning text for thinking-on rows, its Verifier v2 "
      "result, per-task correct counts in `*.summary.json`).")
    open(a.out, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
