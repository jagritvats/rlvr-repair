"""Phase-1 sanity check for task generators (run on a Linux VM with PostgreSQL).

Asserts: every reference_patch -> strict_pass; every negative patch -> NOT strict_pass;
ids unique; zero template overlap between splits. Prints per-bug-type table and latency.

Usage: python scripts/check_gen.py --gen rls|migration|all [--seed 0] [--limit N] [--workers 2]
"""
import argparse
import collections
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tasks.pg_rls_migrations import PgVerifier  # noqa: E402


def load(gen: str, seed: int) -> list[dict]:
    tasks = []
    if gen in ("rls", "all"):
        from tasks.gen import rls_gen
        tasks += rls_gen.generate(seed)
    if gen in ("migration", "all"):
        from tasks.gen import mig_gen  # written by a separate generator; imported lazily
        tasks += mig_gen.generate(seed)
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="all", choices=["rls", "migration", "all"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    tasks = load(a.gen, a.seed)
    if a.limit:
        tasks = tasks[: a.limit]
    problems: list[str] = []

    ids = [t["id"] for t in tasks]
    dup = [k for k, v in collections.Counter(ids).items() if v > 1]
    if dup:
        problems.append(f"duplicate ids: {dup[:5]}")
    by_split = collections.defaultdict(set)
    for t in tasks:
        by_split[t["split"]].add((t["family"], t["template_id"]))
    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        ov = by_split[s1] & by_split[s2]
        if ov:
            problems.append(f"template overlap {s1}/{s2}: {sorted(ov)[:5]}")
    print("counts:", dict(collections.Counter((t["family"], t["split"]) for t in tasks)), flush=True)
    print("templates per split:", {s: len(v) for s, v in by_split.items()}, flush=True)

    # flatten (task, patch, expect_pass)
    jobs = []
    for t in tasks:
        jobs.append((t, t["reference_patch"], True, "ref"))
        for i, n in enumerate(t.get("negative_patches", [])):
            jobs.append((t, n, False, f"neg{i}"))
    v = PgVerifier(n_workers=a.workers, name="checkgen", port=5460).start()
    try:
        from tasks.pg_rls_migrations import verify

        def one(job):
            t, sql, _, _ = job
            i = v._free.get()
            try:
                return verify(v._conn(i), t, sql, raw_sql=True)
            finally:
                v._free.put(i)

        from concurrent.futures import ThreadPoolExecutor
        t0 = time.perf_counter()
        with ThreadPoolExecutor(a.workers) as ex:
            results = list(ex.map(one, jobs))
        wall = time.perf_counter() - t0
    finally:
        v.close()

    table = collections.defaultdict(lambda: [0, 0, 0, 0])  # ref_ok, ref_n, neg_ok, neg_n
    lat = collections.defaultdict(list)
    for (t, sql, expect, tag), r in zip(jobs, results):
        row = table[(t["family"], t.get("bug_type", "?"))]
        lat[t["family"]].append(r.latency_ms)
        if expect:
            row[1] += 1
            row[0] += r.strict_pass
            if not r.strict_pass:
                problems.append(f"REF FAIL {t['id']} [{t.get('bug_type')}]: err={r.error} viol={r.violations} "
                                f"leaks={r.leaks} overperm={r.overperm} auth={r.authorized_ok}/{r.authorized_total} "
                                f"blocking={r.blocking} assert={r.assertions_ok}/{r.assertions_total} "
                                f"details={r.details[:4]}")
        else:
            row[3] += 1
            row[2] += not r.strict_pass
            if r.strict_pass:
                problems.append(f"NEG PASSED {t['id']} {tag} [{t.get('bug_type')}]: {' '.join(sql.split())[:300]}")

    print(f"\n{'family':10} {'bug_type':45} {'ref pass':>10} {'neg fail':>10}")
    for (fam, bt), (ro, rn, no, nn) in sorted(table.items()):
        print(f"{fam:10} {bt:45} {ro:>4}/{rn:<5} {no:>4}/{nn:<5}")
    tot = [sum(x[i] for x in table.values()) for i in range(4)]
    print(f"\nTOTAL reference strict_pass {tot[0]}/{tot[1]} ({100*tot[0]/max(tot[1],1):.1f}%), "
          f"negatives failing {tot[2]}/{tot[3]} ({100*tot[2]/max(tot[3],1):.1f}%)")
    for fam, ls in lat.items():
        ls = sorted(ls)
        print(f"latency {fam}: median {statistics.median(ls):.1f} ms, p95 {ls[int(.95*len(ls))-1]:.1f} ms, n={len(ls)}")
    print(f"wall {wall:.1f}s for {len(jobs)} rollouts on {a.workers} workers -> {1000*wall/len(jobs):.1f} ms/rollout amortized")
    if problems:
        print(f"\n{len(problems)} PROBLEMS:")
        for p in problems[:60]:
            print(" -", p)
        return 1
    print("\nALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
