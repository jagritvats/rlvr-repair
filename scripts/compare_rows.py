"""Paired significance for two eval rows scored on the same tasks (per-task results JSONL from eval_ladder).

  python scripts/compare_rows.py A.results.jsonl B.results.jsonl [--metric strict_pass] [--family rls|migration]

Reports, for delta = B - A on a binary per-task metric:
  * exact McNemar test (two-sided binomial on discordant pairs)
  * paired bootstrap 95% CI of the delta (10,000 task resamples, seed 0)
"""
from __future__ import annotations

import argparse
import json
import math
import random


def load(path: str) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["task_id"]: r for r in (json.loads(line) for line in f if line.strip())}


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p-value; b = A-only passes, c = B-only passes."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def paired(a: dict[str, dict], b: dict[str, dict], metric: str = "strict_pass", family: str | None = None,
           n_boot: int = 10000, seed: int = 0) -> dict:
    ids = sorted(set(a) & set(b))
    if family:
        ids = [i for i in ids if a[i].get("family") == family]
    xa = [bool(a[i].get(metric)) for i in ids]
    xb = [bool(b[i].get(metric)) for i in ids]
    n = len(ids)
    if n == 0:
        return {"n": 0}
    only_a = sum(1 for p, q in zip(xa, xb) if p and not q)
    only_b = sum(1 for p, q in zip(xa, xb) if q and not p)
    delta = (sum(xb) - sum(xa)) / n
    rng = random.Random(seed)
    diffs = [int(q) - int(p) for p, q in zip(xa, xb)]
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
    return {"n": n, "rate_a": sum(xa) / n, "rate_b": sum(xb) / n, "delta": delta, "ci95": [lo, hi],
            "a_only": only_a, "b_only": only_b, "mcnemar_p": mcnemar_exact(only_a, only_b)}


def fmt(res: dict) -> str:
    if not res.get("n"):
        return "n=0"
    return (f"{100 * res['rate_a']:.1f} -> {100 * res['rate_b']:.1f} | delta {100 * res['delta']:+.1f} pp "
            f"[{100 * res['ci95'][0]:+.1f}, {100 * res['ci95'][1]:+.1f}] | discordant {res['a_only']}/{res['b_only']} "
            f"| McNemar p={res['mcnemar_p']:.4f} | n={res['n']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--metric", default="strict_pass")
    ap.add_argument("--family", default=None)
    x = ap.parse_args()
    print(fmt(paired(load(x.a), load(x.b), x.metric, x.family)))


if __name__ == "__main__":
    main()
