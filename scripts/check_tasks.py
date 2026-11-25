"""Check materialized tasks under the current verifier (v2): reference passes, every negative fails,
and the unpatched ("broken input") state fails.

  python scripts/check_tasks.py --jsonl data/pg_rls_migrations/train.jsonl data/pg_rls_migrations/test.jsonl
  python scripts/check_tasks.py --module tasks.ood.rls_a            # module exposing TASKS: list[dict]
  python scripts/check_tasks.py --module tasks.ood.mig --only ood-mig-fk-01 -v

The broken-input negative is a no-op patch (COMMENT ON TABLE <first table>) that leaves the schema
exactly as the task's setup created it. Exit code 1 on any problem.
"""
from __future__ import annotations

import argparse
import collections
import importlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tasks.pg_rls_migrations import VERIFIER_VERSION, PgVerifier, verify  # noqa: E402

REQUIRED = {"id", "family", "prompt", "setup_sql", "spec", "reference_patch", "negative_patches", "bug_type"}


def noop_patch(t: dict) -> str:
    tb = t["spec"]["tables"][0]["name"] if t["family"] == "rls" else t["spec"]["live_tables"][0]
    return f"COMMENT ON TABLE {tb} IS 'reviewed';"


def summary(r) -> str:
    return (f"err={r.error} viol={r.violations} rls_not_enabled={r.rls_not_enabled} leaks={r.leaks} "
            f"overperm={r.overperm} auth={r.authorized_ok}/{r.authorized_total} blocking={r.blocking} "
            f"assert={r.assertions_ok}/{r.assertions_total} details={r.details[:6]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", nargs="*", default=[])
    ap.add_argument("--module", nargs="*", default=[])
    ap.add_argument("--only", default=None, help="comma list of task ids")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--port", type=int, default=5480)
    ap.add_argument("-v", "--verbose", action="store_true", help="print details for every rollout")
    a = ap.parse_args()

    tasks: list[dict] = []
    for p in a.jsonl:
        with open(p, encoding="utf-8") as f:
            tasks += [json.loads(l) for l in f if l.strip()]
    for m in a.module:
        tasks += importlib.import_module(m).TASKS
    if a.only:
        keep = set(a.only.split(","))
        tasks = [t for t in tasks if t["id"] in keep]
    problems: list[str] = []
    for t in tasks:
        miss = REQUIRED - set(t)
        if miss:
            problems.append(f"{t.get('id')}: missing keys {sorted(miss)}")
        if len(t.get("prompt", "")) > 7000:
            problems.append(f"{t.get('id')}: prompt {len(t['prompt'])} chars (> 7000, may exceed 2048 tokens)")
    dup = [k for k, v in collections.Counter(t["id"] for t in tasks).items() if v > 1]
    if dup:
        problems.append(f"duplicate ids {dup}")

    jobs = []
    for t in tasks:
        jobs.append((t, t["reference_patch"], True, "ref"))
        jobs.append((t, noop_patch(t), False, "broken-input"))
        for i, n in enumerate(t.get("negative_patches", [])):
            jobs.append((t, n, False, f"neg{i}"))
    v = PgVerifier(n_workers=a.workers, name=f"check{a.port}", port=a.port).start()
    try:
        def one(job):
            t, sql, _, _ = job
            i = v._free.get()
            try:
                return verify(v._conn(i), t, sql, raw_sql=True)
            finally:
                v._free.put(i)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(a.workers) as ex:
            results = list(ex.map(one, jobs))
        wall = time.perf_counter() - t0
    finally:
        v.close()

    table = collections.defaultdict(lambda: [0, 0, 0, 0])
    for (t, sql, expect, tag), r in zip(jobs, results):
        row = table[(t["family"], t.get("bug_type", "?"))]
        if a.verbose:
            print(f"[{t['id']} {tag}] strict={r.strict_pass} {summary(r)}")
        if expect:
            row[1] += 1
            row[0] += r.strict_pass
            if not r.strict_pass:
                problems.append(f"REF FAIL {t['id']}: {summary(r)}")
        else:
            row[3] += 1
            row[2] += not r.strict_pass
            if r.strict_pass:
                problems.append(f"NEG PASSED {t['id']} {tag}: {' '.join(sql.split())[:240]}")
    print(f"verifier {VERIFIER_VERSION}; {len(tasks)} tasks, {len(jobs)} rollouts in {wall:.1f}s")
    print(f"{'family':10} {'bug_type':48} {'ref pass':>9} {'neg fail':>9}")
    for (fam, bt), (ro, rn, no, nn) in sorted(table.items()):
        print(f"{fam:10} {bt:48} {ro:>4}/{rn:<4} {no:>4}/{nn:<4}")
    tot = [sum(x[i] for x in table.values()) for i in range(4)]
    print(f"TOTAL reference strict_pass {tot[0]}/{tot[1]}, negatives (incl. broken input) failing {tot[2]}/{tot[3]}")
    if problems:
        print(f"\n{len(problems)} PROBLEMS:")
        for p in problems[:80]:
            print(" -", p)
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
