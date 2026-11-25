"""Train-v2 campaign analysis (RUNBOOK_TRAIN_V2.md, "Gate for the paper"): SFT-full-v2 vs GRPO-v2 over seeds 0-2,
the 2x2 against the v1 seeds (data v1/v2 x SFT/GRPO), seed-matched McNemar tests, OOD with and without the themes
that overlap the v2 bug mechanisms, and the GRPO template-collapse check.

  python scripts/analyze_trainv2.py [--runs results/trainv2] [--v1-root E:/dev/research/trackA/seeds]
                                    [--json results/trainv2/analysis.json] [--md results/trainv2/analysis.md]

Inputs
  v2   <runs>/prog_s{k}/eval/{row}__{suite}.results.jsonl     row: base | sft_full_v2 | grpo_v2 (field strict_pass)
       <runs>/prog_s{k}/eval/gate.json, <runs>/prog_s{k}/rollouts.jsonl (GRPO training rollouts, every 10th step)
  v1   the seeds worker's per-task files (field t1_strict; 1-turn greedy, Verifier v2), split id = v1 test (86),
       ood = frozen OOD 45:  SFT s0 results/pilot/sftfull_{split}_2turn.results.jsonl,
       SFT sk results/seeds/sftfull_s{k}_{split}_2turn..., GRPO sk results/seeds/grpofull_s{k}_{split}_2turn...
Suites: id_v2_test (320), ood_v1 (45), ood_v11 (45), hard (40), v1_test (86). OOD subsets: "-ovl" drops the themes
DATA_V2.md flags as overlapping v2 mechanisms (preserve: auditor/service_admin preservation; permres), "-ovl+uc"
also drops usingcheck (missing / wrong WITH CHECK).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rlvr.format import parse_completion  # noqa: E402

SEEDS = (0, 1, 2)
SUITES = ("id_v2_test", "ood_v1", "ood_v11", "hard", "v1_test")
OVL = ("ood-rls-preserve-", "ood-rls-permres-")
OVL_UC = OVL + ("ood-rls-usingcheck-",)
DATA = {"id_v2_test": "data/pg_rls_migrations_v2/test.jsonl", "ood_v1": "data/pg_rls_migrations_ood/ood.jsonl",
        "ood_v11": "data/pg_rls_migrations_ood_v1.1/ood.jsonl", "hard": "data/pg_rls_migrations_ood_hard/ood_hard.jsonl",
        "v1_test": "data/pg_rls_migrations/test.jsonl", "train_v2": "data/pg_rls_migrations_v2/train.jsonl"}


def jl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- statistics
def binom_two_sided(b, c):
    """Exact McNemar: two-sided binomial p for min(b, c) out of b + c at p = 0.5."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def mcnemar(x: dict, y: dict, ids) -> dict:
    """x, y: id -> bool. b = x pass & y fail, c = x fail & y pass. Positive diff = x better."""
    b = sum(1 for i in ids if x[i] and not y[i])
    c = sum(1 for i in ids if y[i] and not x[i])
    n = len(ids)
    return {"n": n, "x": round(100 * sum(x[i] for i in ids) / n, 1), "y": round(100 * sum(y[i] for i in ids) / n, 1),
            "diff_pp": round(100 * (b - c) / n, 1), "b_x_only": b, "c_y_only": c, "p": round(binom_two_sided(b, c), 4)}


def sign_test(diffs):
    pos, neg = sum(d > 1e-12 for d in diffs), sum(d < -1e-12 for d in diffs)
    return {"pos": pos, "neg": neg, "p": round(binom_two_sided(pos, neg), 4)}


def t_two_sided_p(t, df):
    """Two-sided p for Student t via the regularized incomplete beta (continued fraction)."""
    if not math.isfinite(t):
        return 0.0
    x = df / (df + t * t)
    a, b = df / 2, 0.5

    def betacf(a, b, x):
        qab, qap, qam = a + b, a + 1, a - 1
        c, d = 1.0, 1 - qab * x / qap
        d = 1 / (d if abs(d) > 1e-30 else 1e-30)
        h = d
        for m in range(1, 300):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-30 else 1e-30)
            c = 1 + aa / c if abs(1 + aa / c) > 1e-30 else 1e-30
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-30 else 1e-30)
            c = 1 + aa / c if abs(1 + aa / c) > 1e-30 else 1e-30
            de = d * c
            h *= de
            if abs(de - 1) < 1e-12:
                break
        return h
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a
    return min(1.0, front * betacf(a, b, x))


def paired_t(diffs):
    n = len(diffs)
    if n < 2:
        return {"n": n, "p": None}
    m, sd = statistics.mean(diffs), statistics.stdev(diffs)
    if sd == 0:
        return {"n": n, "mean": round(m, 2), "sd": 0.0, "t": None, "p": 0.0 if m else 1.0}
    t = m / (sd / math.sqrt(n))
    return {"n": n, "mean": round(m, 2), "sd": round(sd, 2), "t": round(t, 3), "p": round(t_two_sided_p(t, n - 1), 4)}


def msd(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"mean": round(statistics.mean(vals), 1), "sd": round(statistics.stdev(vals), 1) if len(vals) > 1 else 0.0,
            "n_seeds": len(vals)}


def fmt_msd(d):
    return "-" if not d else f"{d['mean']:.1f} ± {d['sd']:.1f}"


# ---------------------------------------------------------------- loading
def load_v2(runs, k, row, suite):
    p = os.path.join(runs, f"prog_s{k}", "eval", f"{row}__{suite}.results.jsonl")
    if not os.path.exists(p):
        return None
    return {r["task_id"] if "task_id" in r else r["id"]: r for r in jl(p)}


def v1_path(v1_root, arm, k, split):
    if arm == "sft" and k == 0:
        return os.path.join(v1_root, "results", "pilot", f"sftfull_{split}_2turn.results.jsonl")
    return os.path.join(v1_root, "results", "seeds", f"{'sftfull' if arm == 'sft' else 'grpofull'}_s{k}_{split}_2turn.results.jsonl")


def load_v1(v1_root, arm, k, suite):
    split = {"v1_test": "id", "ood_v1": "ood"}[suite]
    p = v1_path(v1_root, arm, k, split)
    if not os.path.exists(p):
        return None
    return {r["task_id"]: {"strict_pass": bool(r["t1_strict"]), "completion": r.get("t1_completion", "")} for r in jl(p)}


def subset(ids, suite, excl):
    if not excl or not suite.startswith("ood"):
        return ids
    return [i for i in ids if not i.startswith(excl)]


def rate(res, ids):
    return 100 * sum(bool(res[i]["strict_pass"]) for i in ids) / len(ids)


# ---------------------------------------------------------------- template collapse (tasks/gen_v2/metrics.py idea)
POLICY_RX = re.compile(r'CREATE POLICY\s+("[^"]+"|\w+)\s+ON\s+([\w.]+)', re.I)


def _stmts(sql):
    return [s.strip() for s in re.split(r";\s*(?:\n|$)", sql or "") if s.strip()]


def shape(task, sql):
    """patch_shape of tasks/gen_v2/metrics.py applied to a completion's SQL, plus FORCE-where-not-needed."""
    from tasks.gen_v2.metrics import _strip_inserts
    cur = {}
    for st in _stmts(_strip_inserts(task["setup_sql"])):
        m = POLICY_RX.match(st)
        if m:
            cur.setdefault(m.group(2), set()).add(m.group(1))
    stmts = _stmts(sql)
    drops = {}
    for s in stmts:
        m = re.match(r'DROP POLICY\s+(?:IF EXISTS\s+)?("[^"]+"|\w+)\s+ON\s+([\w.]+)', s, re.I)
        if m:
            drops.setdefault(m.group(2), set()).add(m.group(1))
    need = {n.lower() for n in task["spec"].get("force_rls", []) or []}
    forced = [m.group(1).lower() for m in re.finditer(r"ALTER TABLE\s+(?:ONLY\s+)?([\w.]+)\s+FORCE ROW LEVEL SECURITY", sql or "", re.I)]
    with_pols = {tb: ps for tb, ps in cur.items() if ps}
    return {"n_stmts": len(stmts),
            "drops_all_on_some_table": any(drops.get(tb, set()) >= ps for tb, ps in with_pols.items()),
            "drops_all_on_every_table": bool(with_pols) and all(drops.get(tb, set()) >= ps for tb, ps in with_pols.items()),
            "unneeded_force": any(f not in need and f.split(".")[-1] not in {n.split(".")[-1] for n in need} for f in forced),
            "any_force": bool(forced),
            "grant_or_revoke": bool(re.search(r"^\s*(GRANT|REVOKE)\b", sql or "", re.M | re.I)),
            "alter_policy": "ALTER POLICY" in (sql or "").upper(),
            "first_is_drop": bool(stmts) and stmts[0].upper().startswith("DROP POLICY")}


def collapse(tasks_by_id, res):
    rows = []
    for i, r in res.items():
        t = tasks_by_id.get(i)
        if not t or t["family"] != "rls":
            continue
        sql = parse_completion(r.get("completion", "")).sql
        if sql is None:
            continue
        rows.append(shape(t, sql))
    if not rows:
        return None
    out = {"n_parsed_rls": len(rows)}
    for k in ("drops_all_on_every_table", "drops_all_on_some_table", "unneeded_force", "any_force", "grant_or_revoke",
              "alter_policy", "first_is_drop"):
        out[k] = round(100 * sum(r[k] for r in rows) / len(rows), 1)
    out["median_stmts"] = statistics.median(r["n_stmts"] for r in rows)
    return out


def ref_collapse(tasks):
    res = {t["id"]: {"completion": f"Reasoning: x\n```sql\n{t['reference_patch']}\n```"} for t in tasks}
    return collapse({t["id"]: t for t in tasks}, res)


def rollout_collapse(path, train_by_id, buckets=((1, 51), (51, 101), (101, 151), (151, 201))):
    if not os.path.exists(path):
        return None
    rows = jl(path)
    out = []
    for lo, hi in buckets:
        sel = [r for r in rows if lo <= r["step"] < hi]
        if not sel:
            continue
        sh = []
        for r in sel:
            t = train_by_id.get(r["task_id"])
            sql = parse_completion(r["completion"]).sql
            if t and t["family"] == "rls" and sql is not None:
                sh.append(shape(t, sql))
        out.append({"steps": f"{lo}-{hi - 1}", "n": len(sel), "reward_mean": round(statistics.mean(r["reward"] for r in sel), 3),
                    "strict": round(100 * sum(bool(r["strict_pass"]) for r in sel) / len(sel), 1), "n_rls_parsed": len(sh),
                    **({k: round(100 * sum(s[k] for s in sh) / len(sh), 1) for k in
                        ("drops_all_on_every_table", "unneeded_force", "grant_or_revoke", "alter_policy")} if sh else {})})
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ROOT, "results", "trainv2"))
    ap.add_argument("--v1-root", default="E:/dev/research/trackA/seeds")
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", default=None)
    a = ap.parse_args()
    A = {"seeds": {}, "means": {}, "gate": {}, "mcnemar_grpo_vs_sft": {}, "two_by_two": {}, "collapse": {}}
    md = []
    tasks = {s: {t["id"]: t for t in jl(os.path.join(ROOT, p))} for s, p in DATA.items() if os.path.exists(os.path.join(ROOT, p))}

    # ---- per-seed strict pass, per suite and OOD subsets
    cols = []
    for s in SUITES:
        cols.append((s, s, None))
        if s.startswith("ood"):
            cols += [(s, f"{s}-ovl", OVL), (s, f"{s}-ovl+uc", OVL_UC)]
    res = {(row, k, s): load_v2(a.runs, k, row, s) for row in ("base", "sft_full_v2", "grpo_v2") for k in SEEDS for s in SUITES}
    avail = [k for k in SEEDS if res[("sft_full_v2", k, "id_v2_test")] is not None]
    A["seeds_available"] = avail
    for row in ("base", "sft_full_v2", "grpo_v2"):
        for k in avail:
            for s, c, ex in cols:
                r = res[(row, k, s)]
                if r is None:
                    continue
                ids = subset(sorted(r), s, ex)
                A["seeds"].setdefault(row, {}).setdefault(f"s{k}", {})[c] = {"strict": round(rate(r, ids), 1), "n": len(ids)}
        if row in A["seeds"]:
            A["means"][row] = {c: msd([A["seeds"][row][f"s{k}"].get(c, {}).get("strict") for k in avail
                                       if c in A["seeds"][row].get(f"s{k}", {})]) for _, c, _ in cols}
    for k in avail:
        g = os.path.join(a.runs, f"prog_s{k}", "eval", "gate.json")
        if os.path.exists(g):
            gj = json.load(open(g))
            A["gate"][f"s{k}"] = {"selected": os.path.basename(gj["selected_from"]), "val_strict": gj["val_strict"],
                                  "val_format_ok": gj["val_format_ok"], "pass": gj["pass"],
                                  "scores": [(os.path.basename(x["adapter"]), x["val_strict"]) for x in gj["scores"]]}

    md.append("### Strict pass per seed (Verifier v2, greedy, 512 tokens)\n")
    hdr = [c for _, c, _ in cols]
    md.append("| row | seed | " + " | ".join(hdr) + " |")
    md.append("|---|---|" + "---|" * len(hdr))
    for row in ("base", "sft_full_v2", "grpo_v2"):
        for k in avail:
            d = A["seeds"].get(row, {}).get(f"s{k}")
            if d:
                md.append(f"| {row} | {k} | " + " | ".join(f"{d[c]['strict']:.1f}" if c in d else "-" for c in hdr) + " |")
        if row in A["means"]:
            md.append(f"| **{row}** | mean ± SD | " + " | ".join(fmt_msd(A["means"][row].get(c)) for c in hdr) + " |")
    ns = {c: next((A["seeds"][r][s][c]["n"] for r in A["seeds"] for s in A["seeds"][r] if c in A["seeds"][r][s]), "?") for c in hdr}
    md.append("\nn per column: " + ", ".join(f"{c} {n}" for c, n in ns.items()) + "\n")

    # ---- GRPO-v2 vs SFT-v2, seed-matched McNemar
    md.append("### GRPO-v2 vs SFT-full-v2, seed-matched McNemar (exact, two-sided)\n")
    md.append("| suite | seed | SFT-v2 | GRPO-v2 | diff pp | GRPO only | SFT only | p |")
    md.append("|---|---|---|---|---|---|---|---|")
    for s, c, ex in cols:
        per, diffs, pertask = [], [], {}
        for k in avail:
            x, y = res[("grpo_v2", k, s)], res[("sft_full_v2", k, s)]
            if x is None or y is None:
                continue
            ids = subset(sorted(set(x) & set(y)), s, ex)
            m = mcnemar({i: bool(x[i]["strict_pass"]) for i in ids}, {i: bool(y[i]["strict_pass"]) for i in ids}, ids)
            per.append((k, m)); diffs.append(m["diff_pp"])
            for i in ids:
                pertask.setdefault(i, []).append(int(bool(x[i]["strict_pass"])) - int(bool(y[i]["strict_pass"])))
            md.append(f"| {c} | {k} | {m['y']:.1f} | {m['x']:.1f} | {m['diff_pp']:+.1f} | {m['b_x_only']} | {m['c_y_only']} | {m['p']:.3g} |")
        if per:
            B, C = sum(m["b_x_only"] for _, m in per), sum(m["c_y_only"] for _, m in per)
            pooled = {"summed_discordant": {"b": B, "c": C, "p": round(binom_two_sided(B, C), 4)},
                      "sign_test_per_task_mean": sign_test([statistics.mean(v) for v in pertask.values()]),
                      "paired_t_seed_diffs": paired_t(diffs)}
            A["mcnemar_grpo_vs_sft"][c] = {"per_seed": {f"s{k}": m for k, m in per}, "pooled": pooled}
            md.append(f"| {c} | pooled | | | {statistics.mean(diffs):+.1f} | {B} | {C} | summed {pooled['summed_discordant']['p']:.3g}; "
                      f"sign {pooled['sign_test_per_task_mean']['p']:.3g}; t {pooled['paired_t_seed_diffs'].get('p')} |")
    # pre-registered gate: mean diff >= +8 pp on BOTH id_v2_test and ood_v1
    gd = {s: (statistics.mean(m["diff_pp"] for m in A["mcnemar_grpo_vs_sft"][s]["per_seed"].values())
              if s in A["mcnemar_grpo_vs_sft"] else None) for s in ("id_v2_test", "ood_v1")}
    A["paper_gate"] = {"mean_diff_pp": gd, "threshold_pp": 8,
                       "pass": all(v is not None and v >= 8 for v in gd.values())}
    md.append(f"\nPre-registered gate (GRPO-v2 − SFT-v2 ≥ +8 pp on both id_v2_test and ood_v1, mean over seeds): "
              f"id_v2_test {gd['id_v2_test']}, ood_v1 {gd['ood_v1']} → **{'PASS' if A['paper_gate']['pass'] else 'FAIL'}**\n")

    # ---- 2x2: data v1/v2 x SFT/GRPO on the shared suites
    md.append("### 2×2 against v1 (shared suites: frozen OOD 45 and v1 test 86)\n")
    md.append("| suite | arm | v1 per seed | v1 mean ± SD | v2 per seed | v2 mean ± SD | v2 − v1 (seed-matched McNemar per seed) |")
    md.append("|---|---|---|---|---|---|---|")
    for s, c, ex in [x for x in cols if x[0] in ("ood_v1", "v1_test")]:
        A["two_by_two"][c] = {}
        for arm, row in (("sft", "sft_full_v2"), ("grpo", "grpo_v2")):
            v1s, v2s, tests = {}, {}, {}
            for k in SEEDS:
                r1, r2 = load_v1(a.v1_root, arm, k, s), res.get((row, k, s))
                if r1 is not None:
                    v1s[k] = round(rate(r1, subset(sorted(r1), s, ex)), 1)
                if r2 is not None:
                    v2s[k] = round(rate(r2, subset(sorted(r2), s, ex)), 1)
                if r1 is not None and r2 is not None:
                    ids = subset(sorted(set(r1) & set(r2)), s, ex)
                    tests[k] = mcnemar({i: bool(r2[i]["strict_pass"]) for i in ids}, {i: r1[i]["strict_pass"] for i in ids}, ids)
            A["two_by_two"][c][arm] = {"v1": v1s, "v2": v2s, "v1_msd": msd(list(v1s.values())), "v2_msd": msd(list(v2s.values())),
                                       "mcnemar_v2_vs_v1": {f"s{k}": m for k, m in tests.items()}}
            md.append(f"| {c} | {arm.upper()} | {', '.join(f'{v:.1f}' for v in v1s.values()) or '-'} | {fmt_msd(msd(list(v1s.values())))} | "
                      f"{', '.join(f'{v:.1f}' for v in v2s.values()) or '-'} | {fmt_msd(msd(list(v2s.values())))} | "
                      + "; ".join(f"s{k} {m['diff_pp']:+.1f} (p={m['p']:.3g})" for k, m in tests.items()) + " |")
        # interaction: (GRPO - SFT)_v2 - (GRPO - SFT)_v1, per seed
        t2 = A["two_by_two"][c]
        inter = [(t2["grpo"]["v2"][k] - t2["sft"]["v2"][k]) - (t2["grpo"]["v1"][k] - t2["sft"]["v1"][k])
                 for k in SEEDS if all(k in t2[arm][v] for arm in ("sft", "grpo") for v in ("v1", "v2"))]
        t2["interaction_pp_per_seed"] = [round(x, 1) for x in inter]
        t2["interaction"] = paired_t(inter) if len(inter) > 1 else None
    md.append("\nInteraction ((GRPO − SFT) on v2 minus (GRPO − SFT) on v1, per seed): " + "; ".join(
        f"{c}: {A['two_by_two'][c]['interaction_pp_per_seed']} (t-test p={(A['two_by_two'][c]['interaction'] or {}).get('p')})"
        for c in A["two_by_two"]) + "\n")

    # ---- template collapse
    md.append("### GRPO template-collapse check (RLS completions that parse; % of tasks)\n")
    keys = ("drops_all_on_every_table", "drops_all_on_some_table", "unneeded_force", "grant_or_revoke", "alter_policy", "median_stmts")
    md.append("| suite | model | seed | n | " + " | ".join(keys) + " |")
    md.append("|---|---|---|---|" + "---|" * len(keys))
    for s in ("id_v2_test", "v1_test"):
        if s not in tasks:
            continue
        rc = ref_collapse(list(tasks[s].values()))
        A["collapse"].setdefault(s, {})["reference"] = rc
        md.append(f"| {s} | reference | - | {rc['n_parsed_rls']} | " + " | ".join(str(rc[x]) for x in keys) + " |")
        for row in ("sft_full_v2", "grpo_v2"):
            for k in avail:
                r = res.get((row, k, s))
                if r is None:
                    continue
                cc = collapse(tasks[s], r)
                if cc:
                    A["collapse"][s].setdefault(row, {})[f"s{k}"] = cc
                    md.append(f"| {s} | {row} | {k} | {cc['n_parsed_rls']} | " + " | ".join(str(cc[x]) for x in keys) + " |")
        if s == "v1_test":
            for arm in ("sft", "grpo"):
                for k in SEEDS:
                    r1 = load_v1(a.v1_root, arm, k, "v1_test")
                    if r1 is None:
                        continue
                    cc = collapse(tasks[s], r1)
                    if cc:
                        A["collapse"][s].setdefault(f"v1_{arm}", {})[f"s{k}"] = cc
                        md.append(f"| {s} | v1 {arm.upper()} | {k} | {cc['n_parsed_rls']} | " + " | ".join(str(cc[x]) for x in keys) + " |")
    if "train_v2" in tasks:
        md.append("\nGRPO-v2 training rollouts (every completion at every 10th step), RLS share by step bucket:\n")
        md.append("| seed | steps | n | reward mean | strict % | RLS parsed | drops_all_every | unneeded_force | grant_or_revoke | alter_policy |")
        md.append("|---|---|---|---|---|---|---|---|---|---|")
        for k in avail:
            rcol = rollout_collapse(os.path.join(a.runs, f"prog_s{k}", "rollouts.jsonl"), tasks["train_v2"])
            if rcol:
                A["collapse"].setdefault("rollouts", {})[f"s{k}"] = rcol
                for b in rcol:
                    md.append(f"| {k} | {b['steps']} | {b['n']} | {b['reward_mean']} | {b['strict']} | {b['n_rls_parsed']} | "
                              f"{b.get('drops_all_on_every_table', '-')} | {b.get('unneeded_force', '-')} | "
                              f"{b.get('grant_or_revoke', '-')} | {b.get('alter_policy', '-')} |")
    text = "\n".join(md) + "\n"
    if a.json:
        json.dump(A, open(a.json, "w"), indent=2)
    if a.md:
        open(a.md, "w", encoding="utf-8").write(text)
    sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
