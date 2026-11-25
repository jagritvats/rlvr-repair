"""Option C analysis: SFT-full vs GRPO-from-SFT-full over 3 seeds (1-turn greedy strict pass, Verifier v2).

  python scripts/analyze_seeds.py --json results/seeds/analysis.json

Per-task inputs (field t1_strict), one file per (arm, seed, split):
  SFT  seed 0  results/pilot/sftfull_{split}_2turn.results.jsonl            (L4 SFT-full, train seed 3407)
  SFT  seed k  results/seeds/sftfull_s{k}_{split}_2turn.results.jsonl       (k = 1, 2; seedsft phase)
  GRPO seed 0  results/seeds/grpofull_s0_{split}_2turn.results.jsonl        (copy of the rlvr-grpofull run's eval)
  GRPO seed k  results/seeds/grpofull_s{k}_{split}_2turn.results.jsonl      (GRPO init from SFT seed k, --seed k)
Optional pass@k: results/seeds/grpofull_s{k}-4b.summary.json, results/passk/sftfull-4b.summary.json.

Tests:
  per seed pair  exact two-sided McNemar (binomial on discordant pairs) GRPO seed k vs SFT seed k (k's GRPO is
                 initialised from k's SFT, so the pairing is by task AND by seed)
  pooled         (a) McNemar on discordant counts summed over the 3 seed pairs (treats 3 x n pairs as independent;
                 anti-conservative because the same task appears 3 times); (b) cluster-robust: exact sign test
                 and Wilcoxon signed-rank on the per-task mean difference over seeds (one unit per task);
                 (c) seed-level: paired t on the 3 seed-matched accuracy differences.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from itertools import combinations

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS = ("id", "ood")
SEEDS = (0, 1, 2)


def jl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def path(arm, seed, split):
    if arm == "sft" and seed == 0:
        return os.path.join(ROOT, "results", "pilot", f"sftfull_{split}_2turn.results.jsonl")
    name = "sftfull" if arm == "sft" else "grpofull"
    return os.path.join(ROOT, "results", "seeds", f"{name}_s{seed}_{split}_2turn.results.jsonl")


def binom_two_sided(b, c):
    """Exact McNemar: two-sided binomial p for min(b, c) successes out of b + c at p = 0.5."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def wilcoxon_exact(diffs):
    """Two-sided signed-rank test (zeros dropped, average ranks for ties); exact null by enumeration of the
    rank multiset when n <= 25, normal approximation with tie correction otherwise."""
    d = [x for x in diffs if abs(x) > 1e-12]
    n = len(d)
    if n == 0:
        return {"n": 0, "W+": 0, "p": 1.0}
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(d[order[j + 1]]) - abs(d[order[i]])) < 1e-12:
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2 + 1
        i = j + 1
    wp = sum(r for r, x in zip(ranks, d) if x > 0)
    tot = sum(ranks)
    if n <= 25:   # exact: distribution of the sum of a random subset of the (doubled, integer) ranks
        r2 = [int(round(2 * r)) for r in ranks]
        dist = {0: 1}
        for r in r2:
            nd = dict(dist)
            for s, c in dist.items():
                nd[s + r] = nd.get(s + r, 0) + c
            dist = nd
        w2 = int(round(2 * wp))
        mean2 = sum(r2) / 2
        dev = abs(w2 - mean2)
        p = sum(c for s, c in dist.items() if abs(s - mean2) >= dev - 1e-9) / 2 ** n
    else:
        mu = tot / 2
        var = sum(r * r for r in ranks) / 4
        z = (wp - mu) / math.sqrt(var)
        p = math.erfc(abs(z) / math.sqrt(2))
    return {"n": n, "W+": wp, "W-": tot - wp, "p": min(1.0, p)}


def t_two_sided(t, df):
    """Two-sided p for Student t via the regularized incomplete beta (continued fraction)."""
    if df <= 0 or not math.isfinite(t):
        return float("nan") if not math.isfinite(t) else 1.0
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
            d = 1 + aa * d
            d = 1 / (d if abs(d) > 1e-30 else 1e-30)
            c = 1 + aa / c if abs(1 + aa / c) > 1e-30 else 1e-30
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 + aa * d
            d = 1 / (d if abs(d) > 1e-30 else 1e-30)
            c = 1 + aa / c if abs(1 + aa / c) > 1e-30 else 1e-30
            de = d * c
            h *= de
            if abs(de - 1) < 1e-12:
                break
        return h
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1 - x) - lbeta) / a
    ib = front * betacf(a, b, x) if x < (a + 1) / (a + b + 2) else 1 - math.exp(
        b * math.log(1 - x) + a * math.log(x) - lbeta) / b * betacf(b, a, 1 - x)
    return min(1.0, ib)


def load(arm, seed, split):
    p = path(arm, seed, split)
    if not os.path.exists(p):
        return None
    return {r["task_id"]: bool(r["t1_strict"]) for r in jl(p)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    out = {"splits": {}}
    lines = []
    P = lines.append
    for split in SPLITS:
        data = {(arm, s): load(arm, s, split) for arm in ("sft", "grpo") for s in SEEDS}
        missing = [f"{arm}{s}" for (arm, s), v in data.items() if v is None]
        ids = sorted(next(v for v in data.values() if v is not None))
        for k, v in data.items():
            if v is not None:
                assert sorted(v) == ids, (split, k)
        n = len(ids)
        res = {"n": n, "missing": missing, "acc": {}, "flips": {}, "pairs": {}}
        P(f"\n=== {split.upper()} (n={n}) missing={missing}")
        for arm in ("sft", "grpo"):
            accs = {s: 100 * sum(data[(arm, s)].values()) / n for s in SEEDS if data[(arm, s)] is not None}
            ks = {s: sum(data[(arm, s)].values()) for s in accs}
            vals = list(accs.values())
            mean = statistics.mean(vals) if vals else float("nan")
            sd = statistics.stdev(vals) if len(vals) > 1 else float("nan")
            res["acc"][arm] = {"per_seed_pct": accs, "per_seed_k": ks, "mean": mean, "sd": sd,
                               "min": min(vals) if vals else None, "max": max(vals) if vals else None}
            P(f"{arm:5s} " + "  ".join(f"s{s}={accs[s]:.1f} ({ks[s]})" for s in accs) + f"  mean {mean:.1f} +- {sd:.1f}")
            have = [s for s in SEEDS if data[(arm, s)] is not None]
            if len(have) >= 2:
                cnt = {t: sum(data[(arm, s)][t] for s in have) for t in ids}
                hist = {c: sum(1 for t in ids if cnt[t] == c) for c in range(len(have) + 1)}
                unstable = [t for t in ids if 0 < cnt[t] < len(have)]
                pw = {f"s{x}-s{y}": {"x_only": sum(data[(arm, x)][t] and not data[(arm, y)][t] for t in ids),
                                      "y_only": sum(data[(arm, y)][t] and not data[(arm, x)][t] for t in ids)}
                      for x, y in combinations(have, 2)}
                for v in pw.values():
                    v["discordant"] = v["x_only"] + v["y_only"]
                    v["p"] = binom_two_sided(v["x_only"], v["y_only"])
                res["flips"][arm] = {"seeds": have, "pass_count_hist": hist, "n_unstable": len(unstable),
                                     "unstable_tasks": unstable, "pairwise": pw}
                P(f"      seed-flip: {len(unstable)}/{n} tasks not unanimous; pass-count hist {hist}; pairwise "
                  + ", ".join(f"{k}: {v['x_only']}/{v['y_only']}" for k, v in pw.items()))
        # GRPO vs SFT, seed-matched
        B = C = 0
        diffs_seed = []
        for s in SEEDS:
            g, f = data[("grpo", s)], data[("sft", s)]
            if g is None or f is None:
                continue
            b = sum(g[t] and not f[t] for t in ids)   # GRPO-only passes
            c = sum(f[t] and not g[t] for t in ids)   # SFT-only passes
            B += b
            C += c
            d = 100 * (b - c) / n
            diffs_seed.append(d)
            res["pairs"][f"s{s}"] = {"grpo_only": b, "sft_only": c, "delta_pp": d, "mcnemar_p": binom_two_sided(b, c)}
            P(f"GRPO s{s} vs SFT s{s}: delta {d:+.1f} pp, discordant GRPO-only/SFT-only {b}/{c}, "
              f"exact McNemar p={binom_two_sided(b, c):.3f}")
        if diffs_seed:
            res["pooled_mcnemar"] = {"grpo_only": B, "sft_only": C, "p": binom_two_sided(B, C), "n_pairs": n * len(diffs_seed)}
            P(f"pooled McNemar (summed over {len(diffs_seed)} seed pairs): {B}/{C}, p={binom_two_sided(B, C):.3f}")
        both = [s for s in SEEDS if data[("grpo", s)] is not None and data[("sft", s)] is not None]
        if len(both) >= 2:
            td = [statistics.mean(data[("grpo", s)][t] for s in both) - statistics.mean(data[("sft", s)][t] for s in both)
                  for t in ids]
            pos, neg = sum(x > 0 for x in td), sum(x < 0 for x in td)
            w = wilcoxon_exact(td)
            res["task_cluster"] = {"seeds": both, "tasks_grpo_better": pos, "tasks_sft_better": neg,
                                   "sign_p": binom_two_sided(pos, neg), "wilcoxon": w}
            P(f"per-task mean over seeds {both}: GRPO better on {pos}, SFT better on {neg}; sign p="
              f"{binom_two_sided(pos, neg):.3f}; Wilcoxon p={w['p']:.3f}")
            m = statistics.mean(diffs_seed)
            sd = statistics.stdev(diffs_seed)
            t = m / (sd / math.sqrt(len(diffs_seed))) if sd > 0 else (math.inf if m else 0.0)
            res["seed_paired_t"] = {"diffs_pp": diffs_seed, "mean": m, "sd": sd, "t": t, "df": len(diffs_seed) - 1,
                                    "p": t_two_sided(t, len(diffs_seed) - 1) if math.isfinite(t) else 0.0}
            P(f"seed-level paired t on deltas {[round(x, 1) for x in diffs_seed]}: mean {m:+.1f} +- {sd:.1f}, "
              f"t={t:.2f}, df={len(diffs_seed) - 1}, p={res['seed_paired_t']['p']:.3f}")
        out["splits"][split] = res
    # pass@k (OOD), optional
    pk = {}
    for s in SEEDS:
        f = os.path.join(ROOT, "results", "seeds", f"grpofull_s{s}-4b.summary.json")
        if os.path.exists(f):
            pk[f"grpo_s{s}"] = json.load(open(f))
    f = os.path.join(ROOT, "results", "passk", "sftfull-4b.summary.json")
    if os.path.exists(f):
        pk["sft_s0"] = json.load(open(f))
    out["passk"] = pk
    print("\n".join(lines))
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        json.dump(out, open(a.json, "w"), indent=2, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
