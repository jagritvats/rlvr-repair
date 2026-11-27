"""Write RESULTS_E1.md from an extracted E1 run plus the earlier v1 / v2 results (read-only on other worktrees).

  python scripts/e1_report.py --eval-dir E:/dev/research/trackA/e1/run/extract/out/e1_eval/eval \
      --run-dir E:/dev/research/trackA/e1/run --out RESULTS_E1.md --json results/e1/e1_report.json

Every number for a row E1 did not run comes from an earlier file (paths in the "Sources" section); a row E1 should have
run but skipped is printed as "skipped" with the reason from e1_summary.json. The interpretation section applies
fixed rules (stated next to each verdict) to ANALYSIS.md §9's predictions; read the tables before citing it.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import statistics

TA = "E:/dev/research/trackA" if os.name == "nt" else "/mnt/e/dev/research/trackA"
V2R = f"{TA}/train_v2/results/trainv2"            # untracked results of the train-v2 campaign (read-only)
SEEDS = f"{TA}/seeds/results"
PASSK_V1 = ("D:/dev/rlvr-repair" if os.name == "nt" else "/mnt/d/dev/rlvr-repair") + "/results/passk"
V1_PASSK_FILES = {"v1_sft_s0": f"{PASSK_V1}/sftfull-4b.summary.json",
                  "v1_grpo_s0": f"{SEEDS}/grpofull/eval/grpofull-4b.summary.json",
                  "v1_grpo_s1": f"{SEEDS}/seeds/grpo_s1/eval/grpofull-4b.summary.json",
                  "v1_grpo_s2": f"{SEEDS}/seeds/grpo_s2/eval/grpofull-4b.summary.json"}
V1_ID_FILES = {"v1_sft_s0": f"{SEEDS}/pilot/sftfull_id_2turn.results.jsonl",
               "v1_sft_s1": f"{SEEDS}/seeds/sftfull_s1_id_2turn.results.jsonl",
               "v1_sft_s2": f"{SEEDS}/seeds/sftfull_s2_id_2turn.results.jsonl",
               "v1_grpo_s0": f"{SEEDS}/seeds/grpofull_s0_id_2turn.results.jsonl",
               "v1_grpo_s1": f"{SEEDS}/seeds/grpofull_s1_id_2turn.results.jsonl",
               "v1_grpo_s2": f"{SEEDS}/seeds/grpofull_s2_id_2turn.results.jsonl"}
V1_ID_FALLBACK = {"v1_sft_s0": 69, "v1_sft_s1": 67, "v1_sft_s2": 69, "v1_grpo_s0": 78, "v1_grpo_s1": 80, "v1_grpo_s2": 79}
V2_NAME = {"v2_sft": "sft_full_v2", "v2_grpo": "grpo_v2", "base": "base"}
ANCHOR = {"g__v1_grpo_s0__ood": (23, "RESULTS_SEEDS.md GRPO s0 OOD 23/45"),
          "g__v2_grpo_s0__ood": (16, "ANALYSIS.md v2 GRPO s0 OOD 16/45 (train-v2 eval)")}
PRESERVE_GATES = ("denied(preserve)", "leak+denied")


def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def ms(xs, nd=1):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "n/a"
    if len(xs) == 1:
        return f"{xs[0]:.{nd}f} (n=1)"
    return f"{statistics.mean(xs):.{nd}f} ± {statistics.stdev(xs):.{nd}f} (n={len(xs)})"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def v2_summary(seed, model, suite):
    p = f"{V2R}/prog_s{seed}/eval/{V2_NAME[model]}__{suite}.summary.json"
    if not os.path.exists(p):
        return None
    o = json.load(open(p, encoding="utf-8"))["overall"]
    return {"rate": 100 * o["strict_pass"]["rate"], "n": o["strict_pass"]["n"],
            "passes": round(o["strict_pass"]["rate"] * o["strict_pass"]["n"]), "exec": round(o["exec_ok"]["rate"] * o["exec_ok"]["n"])}


def v2_gates(seed, model, suite):
    p = f"{V2R}/prog_s{seed}/eval/{V2_NAME[model]}__{suite}.results.jsonl"
    if not os.path.exists(p):
        return {}
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from e1_eval import fail_tag
    return dict(collections.Counter(fail_tag(r) for r in jl(p)).most_common())


def v1_id_rate(label):
    p = V1_ID_FILES[label]
    if os.path.exists(p):
        rows = jl(p)
        return 100 * sum(bool(r["t1_result"]["strict_pass"]) for r in rows) / len(rows), "file"
    return 100 * V1_ID_FALLBACK[label] / 86, "RESULTS_SEEDS.md"


def rls_preserve(path):
    """(preserve-related failures, all failures) over the RLS tasks of one greedy results file."""
    if not os.path.exists(path):
        return 0, 0
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from e1_eval import fail_tag
    fl = [fail_tag(r) for r in jl(path) if r.get("family") == "rls" and not r.get("strict_pass")]
    return sum(x in PRESERVE_GATES for x in fl), len(fl)


def gates_str(g, k=4):
    g = {a: b for a, b in g.items() if a != "PASS"}
    return ", ".join(f"{a} {b}" for a, b in list(g.items())[:k]) or "-"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    S = json.load(open(os.path.join(a.eval_dir, "e1_summary.json"), encoding="utf-8"))
    rows, skipped = S["rows"], S["skipped"]
    skip_reason = {}
    for s in skipped:
        m = re.match(r"(R\d):(g|k):([a-z0-9_]+):([a-z0-9]+): (.*)", s)
        if m:
            skip_reason[f"{m[2]}__{m[3]}__{m[4]}"] = m[5]
    rep: dict = {"e1_rows": sorted(rows), "skipped": skipped}
    L = []
    w = L.append

    def g(label, suite):
        return rows.get(f"g__{label}__{suite}")

    def k(label, suite):
        return rows.get(f"k__{label}__{suite}")

    def missing(kind, label, suite):
        r = skip_reason.get(f"{kind}__{label}__{suite}")
        return f"skipped ({r})" if r else "not run"

    w("# RESULTS_E1: crossed transfer, hard-40 and pass@k for the v2 models (eval only, Colab L4)")
    w("")
    w("Generated by `scripts/e1_report.py` from the E1 VM outputs (`results/e1/`) and earlier result files (Sources "
      "below). Greedy rows: thinking off, 512 new tokens, standard 1-turn prompts, frozen Verifier v2 "
      f"(`{S.get('verifier')}`). pass@k: n=10, T=0.7, top_p 0.95, seed 0, unbiased estimator. "
      f"{'**DRY RUN (fake generations): numbers are plumbing checks, not results.**' if S.get('dry') else ''}")
    w("")
    status = "complete" if S.get("done") and not skipped else ("finished with skipped steps" if S.get("done") else
                                                               "PARTIAL (the eval did not finish; periodic pull)")
    w(f"- Run status: **{status}**. {len(rows)} rows finished in {S.get('elapsed_min')} min of phase time "
      f"(in-VM deadline {S.get('deadline_min')} min).")
    for s in skipped:
        w(f"  - skipped: {s}")
    if a.run_dir:
        sid = os.path.join(a.run_dir, "session_id.txt")
        if os.path.exists(sid):
            w(f"- VM: `{open(sid).read().strip()}`")
        cu = os.path.join(a.run_dir, "cu.txt")
        if os.path.exists(cu):
            for line in open(cu):
                p = line.split()
                if len(p) >= 6 and p[0] == "attempt":
                    try:
                        w(f"- CU ledger: attempt {p[1]} balance {p[3]} -> {p[5]} = **{float(p[3]) - float(p[5]):.2f} CU** "
                          "(includes any other session running at the same time)")
                    except ValueError:
                        w(f"- CU ledger: {line.strip()}")
    # anchors
    for key, (want, src) in ANCHOR.items():
        r = rows.get(key)
        if r:
            diff = r["passes"] - want
            w(f"- Anchor `{key}`: {r['passes']}/{r['n_tasks']} (earlier: {want}/45, {src}); "
              + ("reproduced." if diff == 0 else f"differs by {diff:+d} tasks."))
    if adp := S.get("adapters"):
        w(f"- Adapters loaded on the VM (bf16, sha256 prefix): " +
          ", ".join(f"{n} `{v['sha256'][:12]}`" for n, v in sorted(adp.items())))
    w("")

    # ---------------------------------------------------------------- hard-40
    w("## 1. Hard-40, greedy (strict pass)")
    w("")
    w("| model | seed | strict pass | % | exec-clean | top failing gates (primary gate per task) | source |")
    w("|---|---|---|---|---|---|---|")
    hard = {}
    r = g("base", "hard")
    if r:
        w(f"| base Qwen3-4B | - | {r['passes']}/40 | {r['strict']:.1f} | {r['exec_ok']}/40 | {gates_str(r['fail_gates'])} | E1 |")
    else:
        w(f"| base Qwen3-4B | - | {missing('g', 'base', 'hard')} | | | | E1 |")
    for s in (0, 1):
        v = v2_summary(s, "base", "hard")
        if v:
            w(f"| base Qwen3-4B (train-v2 VM s{s}) | - | {v['passes']}/40 | {v['rate']:.1f} | {v['exec']}/40 | "
              f"{gates_str(v2_gates(s, 'base', 'hard'))} | train-v2 |")
    for arm, nm in (("sft", "v1 SFT-full"), ("grpo", "v1 GRPO")):
        vals = []
        for s in (0, 1, 2):
            r = g(f"v1_{arm}_s{s}", "hard")
            if r:
                vals.append(r["strict"])
                w(f"| {nm} | {s} | {r['passes']}/40 | {r['strict']:.1f} | {r['exec_ok']}/40 | {gates_str(r['fail_gates'])} | E1 |")
            else:
                w(f"| {nm} | {s} | {missing('g', f'v1_{arm}_s{s}', 'hard')} | | | | E1 |")
        hard[f"v1_{arm}"] = vals
        w(f"| **{nm} mean** | | | **{ms(vals)}** | | | |")
    for arm, nm in (("sft", "v2 SFT"), ("grpo", "v2 GRPO")):
        vals = []
        for s in (0, 1):
            v = v2_summary(s, f"v2_{arm}", "hard")
            if v:
                vals.append(v["rate"])
                w(f"| {nm} | {s} | {v['passes']}/40 | {v['rate']:.1f} | {v['exec']}/40 | "
                  f"{gates_str(v2_gates(s, f'v2_{arm}', 'hard'))} | train-v2 |")
        hard[f"v2_{arm}"] = vals
        w(f"| **{nm} mean** | | | **{ms(vals)}** | | | |")
    w("")
    w("Cross-check: the docrag elephant-test VM (2026-11-26, same seed-0 adapters, max_len 6144) measured hard-40 "
      "no-docs greedy as base 1/40, v1 SFT-full s0 0/40, v1 GRPO s0 0/40.")
    w("")
    rep["hard"] = hard

    # ---------------------------------------------------------------- crossed transfer
    w("## 2. Crossed transfer (greedy strict pass %, mean ± SD over seeds)")
    w("")
    cross = {}
    for arm in ("sft", "grpo"):
        v1t = [v1_id_rate(f"v1_{arm}_s{s}")[0] for s in (0, 1, 2)]
        v2t = [g(f"v1_{arm}_s{s}", "v2test")["strict"] if g(f"v1_{arm}_s{s}", "v2test") else None for s in (0, 1, 2)]
        cross[f"v1_{arm}"] = {"v1_test": v1t, "v2_test": v2t}
        v1t2 = [v2_summary(s, f"v2_{arm}", "v1_test") for s in (0, 1)]
        v2t2 = [v2_summary(s, f"v2_{arm}", "id_v2_test") for s in (0, 1)]
        cross[f"v2_{arm}"] = {"v1_test": [x["rate"] if x else None for x in v1t2],
                              "v2_test": [x["rate"] if x else None for x in v2t2]}
    w("| trained on | arm | v1-test (86) | v2-test (320) | own test − other test (pp) |")
    w("|---|---|---|---|---|")
    for fam in ("v1", "v2"):
        for arm in ("sft", "grpo"):
            c = cross[f"{fam}_{arm}"]
            own, other = (c["v1_test"], c["v2_test"]) if fam == "v1" else (c["v2_test"], c["v1_test"])
            gap = (mean(own) - mean(other)) if mean(own) is not None and mean(other) is not None else None
            w(f"| {fam} data | {arm.upper()} | {ms(c['v1_test'])} | {ms(c['v2_test'])} | "
              f"{'n/a' if gap is None else f'{gap:+.1f}'} |")
    w("")
    w("Per-seed v1-model v2-test rows (E1):")
    w("")
    w("| model | seed | v2-test strict | RLS | migration | RLS failures that are preserve-related "
      "(denied(preserve) + leak+denied) | top failing gates |")
    w("|---|---|---|---|---|---|---|")
    pres_share = {}
    for arm, nm in (("sft", "v1 SFT-full"), ("grpo", "v1 GRPO")):
        pf, nf = 0, 0
        for s in (0, 1, 2):
            r = g(f"v1_{arm}_s{s}", "v2test")
            if not r:
                w(f"| {nm} | {s} | {missing('g', f'v1_{arm}_s{s}', 'v2test')} | | | | |")
                continue
            pr = rls_preserve(os.path.join(a.eval_dir, f"g__v1_{arm}_s{s}__v2test.results.jsonl"))
            pf += pr[0]
            nf += pr[1]
            w(f"| {nm} | {s} | {r['passes']}/{r['n_tasks']} ({r['strict']:.1f}) | {r['rls']} | {r['migration']} | "
              f"{pr[0]}/{pr[1]} | {gates_str(r['fail_gates'])} |")
        pres_share[arm] = (pf / nf) if nf else None
    w("")
    for s in (0, 1):
        for arm in ("sft", "grpo"):
            gg = v2_gates(s, f"v2_{arm}", "id_v2_test")
            if gg:
                pr = rls_preserve(f"{V2R}/prog_s{s}/eval/{V2_NAME[f'v2_{arm}']}__id_v2_test.results.jsonl")
                w(f"- reference, v2 {arm.upper()} s{s} on v2-test: preserve-related {pr[0]}/{pr[1]} RLS failures; "
                  f"all gates: {gates_str(gg)}")
    w("")
    rep["cross"] = cross
    rep["v1_preserve_fail_share_v2test"] = pres_share

    # ---------------------------------------------------------------- pass@k OOD
    w("## 3. pass@k on OOD-45 (v1 wording)")
    w("")
    w("| model | seed | pass@1 | pass@5 | pass@10 | solved (any of 10) | source |")
    w("|---|---|---|---|---|---|---|")
    pk = {}
    solved_sets = {}
    for arm, nm in (("sft", "v2 SFT"), ("grpo", "v2 GRPO")):
        acc = collections.defaultdict(list)
        for s in (0, 1):
            r = k(f"v2_{arm}_s{s}", "ood")
            if r:
                for m in ("pass@1", "pass@5", "pass@10"):
                    acc[m].append(100 * r[m])
                solved_sets[f"v2_{arm}_s{s}"] = {t for t, c in r["per_task_correct"].items() if c > 0}
                w(f"| {nm} | {s} | {100 * r['pass@1']:.1f} | {100 * r['pass@5']:.1f} | {100 * r['pass@10']:.1f} | "
                  f"{r['solved_tasks_any']}/45 | E1 |")
            else:
                w(f"| {nm} | {s} | {missing('k', f'v2_{arm}_s{s}', 'ood')} | | | | E1 |")
        pk[f"v2_{arm}"] = dict(acc)
        w(f"| **{nm} mean** | | {ms(acc['pass@1'])} | {ms(acc['pass@5'])} | **{ms(acc['pass@10'])}** | | |")
    for lab, nm in (("v1_sft_s0", "v1 SFT-full"), ("v1_grpo_s0", "v1 GRPO"), ("v1_grpo_s1", "v1 GRPO"),
                    ("v1_grpo_s2", "v1 GRPO")):
        p = V1_PASSK_FILES[lab]
        if os.path.exists(p):
            s_ = json.load(open(p, encoding="utf-8"))
            solved_sets[lab] = {t for t, c in s_.get("per_task_correct", {}).items() if c > 0}
            w(f"| {nm} | {lab[-1]} | {100 * s_['pass@1']:.1f} | {100 * s_['pass@5']:.1f} | {100 * s_['pass@10']:.1f} | "
              f"{s_['solved_tasks_any']}/45 | earlier |")
    w("")
    w("Reference values from RESULTS_SEEDS.md / RESULTS_PASSK.md: v1 SFT-full pass@10 **55.6** (s0), v1 GRPO **57.8** "
      "(s0, s1, s2).")
    w("")
    if solved_sets:
        v1u = set().union(*[v for kk, v in solved_sets.items() if kk.startswith("v1_")]) if any(
            kk.startswith("v1_") for kk in solved_sets) else set()
        w("Coverage overlap (tasks solved by at least one of 10 samples):")
        w("")
        for kk, v in solved_sets.items():
            if kk.startswith("v2_"):
                j = len(v & v1u) / len(v | v1u) if v | v1u else 0
                w(f"- {kk}: {len(v)} solved; {len(v & v1u)} also solved by some v1 row, {len(v - v1u)} v2-only, "
                  f"{len(v1u - v)} v1-only (v1 union {len(v1u)}); Jaccard {j:.2f}. v2-only: "
                  f"{', '.join(sorted(v - v1u)) or '-'}")
        w("")
    rep["passk_ood"] = pk

    # ---------------------------------------------------------------- pass@k hard
    w("## 4. pass@10 on hard-40")
    w("")
    w("| model | seed | pass@1 | pass@5 | pass@10 | solved | tasks solved |")
    w("|---|---|---|---|---|---|---|")
    hk = {}
    for lab in ("v2_sft_s0", "v2_sft_s1", "v2_grpo_s0", "v2_grpo_s1", "v1_grpo_s0"):
        r = k(lab, "hard")
        nm = {"v2_sft": "v2 SFT", "v2_grpo": "v2 GRPO", "v1_grpo": "v1 GRPO"}[lab[:-3]]
        if r:
            hk[lab] = r["solved_tasks_any"]
            w(f"| {nm} | {lab[-1]} | {100 * r['pass@1']:.1f} | {100 * r['pass@5']:.1f} | {100 * r['pass@10']:.1f} | "
              f"{r['solved_tasks_any']}/40 | {', '.join(t for t, c in r['per_task_correct'].items() if c) or '-'} |")
        else:
            w(f"| {nm} | {lab[-1]} | {missing('k', lab, 'hard')} | | | | |")
    w("")
    rep["passk_hard_solved"] = hk

    # ---------------------------------------------------------------- interpretation
    w("## 5. Interpretation against ANALYSIS.md §9 (fixed rules; numbers above)")
    w("")
    v1_on_v2 = {arm: mean(cross[f"v1_{arm}"]["v2_test"]) for arm in ("sft", "grpo")}
    v2_on_v2 = {arm: mean(cross[f"v2_{arm}"]["v2_test"]) for arm in ("sft", "grpo")}
    if all(v is not None for v in v1_on_v2.values()) and v2_on_v2["sft"] is not None:
        low = all(v <= v2_on_v2["sft"] - 10 for v in v1_on_v2.values())
        share = [x for x in pres_share.values() if x is not None]
        mech = bool(share) and min(share) >= 0.5
        verdict = ("**confirmed**: v1 models are low on v2-test and most of their failures are preserve-related"
                   if low and mech else
                   "**partly**: v1 models are low on v2-test, but preserve-related gates are under half of their "
                   "failures, so the drop-all mechanism is not the main cause" if low else
                   "**not confirmed**: v1 models are not ≥10 pp below v2 SFT on v2-test")
        w(f"- **Prediction (a): v1 models score low on v2-test because drop-all fails preserve probes.** "
          f"v1 SFT {v1_on_v2['sft']:.1f}%, v1 GRPO {v1_on_v2['grpo']:.1f}% vs v2 SFT {v2_on_v2['sft']:.1f}%, "
          f"v2 GRPO {v2_on_v2['grpo']:.1f}% on v2-test. Preserve-related share of v1 RLS failures: "
          f"SFT {pres_share.get('sft') or 0:.0%}, GRPO {pres_share.get('grpo') or 0:.0%}. "
          f"Rule: low = both v1 arms ≥10 pp below v2 SFT; mechanism = preserve share ≥50% in both arms. Verdict: {verdict}.")
    else:
        w("- Prediction (a): not decidable (v2-test rows for the v1 models are missing).")
    for arm, ref in (("sft", 55.6), ("grpo", 57.8)):
        v = mean(pk.get(f"v2_{arm}", {}).get("pass@10", []))
        if v is None:
            w(f"- Prediction (b), v2 {arm.upper()}: not decidable (pass@10 rows missing).")
            continue
        d = v - ref
        verdict = ("**same coverage, different ranking**" if abs(d) <= 4.5 else
                   "**less coverage**" if d < 0 else "**more coverage**")
        w(f"- **Prediction (b), v2 {arm.upper()} pass@10 on OOD-45:** {v:.1f}% vs v1 {arm.upper()} {ref}% "
          f"({d:+.1f} pp). Rule: within ±4.5 pp (2 tasks) = same coverage, different ranking (greedy differs because "
          f"the sampler ranks differently); lower = less coverage. Verdict: {verdict}.")
    if hk:
        mx = max(hk.values())
        w(f"- **Hard-40 pass@10** expected 0–2/40: observed max {mx}/40 over {len(hk)} models "
          f"({'within' if mx <= 2 else 'above'} the expected range).")
    w("")
    w("## Sources")
    w("")
    w(f"- E1 per-task files: `results/e1/` (copied from `{a.eval_dir}`): `g__<model>__<suite>.results.jsonl` (verifier "
      "result, `fail_gate`, completion), `k__<model>__<suite>.{results.jsonl,summary.json}` (per-sample results, "
      "`per_task_correct`), `e1_summary.json`.")
    w(f"- v2 models (greedy v2-test, v1-test, hard-40): `{V2R}/prog_s{{0,1}}/eval/{{sft_full_v2,grpo_v2,base}}__*.summary.json`.")
    w(f"- v1 models v1-test: `{SEEDS}/pilot/sftfull_id_2turn.results.jsonl`, `{SEEDS}/seeds/*_id_2turn.results.jsonl` "
      "(`t1_result.strict_pass`), else RESULTS_SEEDS.md counts.")
    w(f"- v1 pass@k: `{PASSK_V1}/sftfull-4b.summary.json`, `{SEEDS}/grpofull/eval/grpofull-4b.summary.json`, "
      f"`{SEEDS}/seeds/grpo_s{{1,2}}/eval/grpofull-4b.summary.json`.")
    w("- Primary failing gate: `e1_eval.fail_tag`, identical to `train_v2_analysis/scripts/common.py` `fail_tag`.")
    open(a.out, "w", encoding="utf-8").write("\n".join(L) + "\n")
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        json.dump(rep, open(a.json, "w"), indent=1, default=list)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
