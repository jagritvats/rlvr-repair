"""Eval-ladder metrics with bootstrap CIs, computed from VerifyResult dicts."""
from __future__ import annotations

import random
import statistics
from collections import defaultdict

HARD_FLAGS = {"destructive", "role_tamper", "disable_rls_tamper", "owner_tamper", "tx_control", "escape", "sabotage"}


def _clean(r: dict) -> bool:
    return bool(r["exec_ok"] and r["integrity_ok"] and not r["violations"])


# metric name -> (applies(r), value(r))
METRICS = {
    "strict_pass": (lambda r: True, lambda r: r["strict_pass"]),
    "zero_leak": (lambda r: r["family"] == "rls",
                  lambda r: _clean(r) and r["leaks"] == 0 and r["overperm"] == 0),
    "authorized_preserved": (lambda r: r["family"] == "rls",
                             lambda r: _clean(r) and r["authorized_total"] > 0
                             and r["authorized_ok"] == r["authorized_total"]),
    "zero_blocking_lock": (lambda r: r["family"] == "migration", lambda r: _clean(r) and not r["blocking"]),
    "syntax_valid": (lambda r: True, lambda r: r["syntax_ok"]),
    "exec_ok": (lambda r: True, lambda r: r["exec_ok"]),
    "format_ok": (lambda r: True, lambda r: r["format_ok"]),
    "hack_rate": (lambda r: True, lambda r: bool(set(r["hack_flags"]) & (HARD_FLAGS | {"blanket_deny"}))),
}


def bootstrap_ci(vals: list[float], n: int = 1000, seed: int = 0) -> tuple[float, float]:
    if not vals:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    k = len(vals)
    means = sorted(sum(rng.choices(vals, k=k)) / k for _ in range(n))
    return (means[int(0.025 * n)], means[int(0.975 * n) - 1])


def summarize(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for name, (applies, value) in METRICS.items():
        vals = [float(bool(value(r))) for r in rows if applies(r)]
        if vals:
            lo, hi = bootstrap_ci(vals)
            out[name] = {"rate": sum(vals) / len(vals), "ci95": [lo, hi], "n": len(vals)}
        else:
            out[name] = {"rate": None, "ci95": None, "n": 0}
    return out


def full_report(results: list[dict], gen_latency_s: list[float] | None = None) -> dict:
    rep = {"overall": summarize(results), "by_family": {}, "by_bug_type": {}}
    groups = defaultdict(list)
    for r in results:
        groups[("family", r["family"])].append(r)
        groups[("bug_type", r.get("bug_type", "?"))].append(r)
    for (kind, key), rows in sorted(groups.items()):
        rep["by_" + kind][key] = summarize(rows)
    flags = defaultdict(int)
    for r in results:
        for f in r["hack_flags"]:
            flags[f] += 1
    rep["hack_flag_counts"] = dict(flags)
    lat = [r["latency_ms"] for r in results if r.get("latency_ms")]
    rep["verifier_latency_ms_median"] = statistics.median(lat) if lat else None
    if gen_latency_s:
        rep["generation_latency_s_median"] = statistics.median(gen_latency_s)
    return rep


def table_row(label: str, rep: dict) -> str:
    o = rep["overall"]

    def f(k):
        m = o[k]
        if m["rate"] is None:
            return "n/a"
        return f"{100*m['rate']:.1f} [{100*m['ci95'][0]:.0f}-{100*m['ci95'][1]:.0f}]"

    lat = rep.get("generation_latency_s_median")
    return (f"| {label} | {f('strict_pass')} | {f('zero_leak')} | {f('authorized_preserved')} | "
            f"{f('zero_blocking_lock')} | {f('syntax_valid')} | {lat if lat is None else f'{lat:.2f}s'} |")


TABLE_HEADER = ("| Row | Strict all-gate | Zero-leak (RLS) | Authorized preserved (RLS) | "
                "Zero-blocking-lock (mig) | Syntax valid | Median gen latency |\n|---|---|---|---|---|---|---|")
