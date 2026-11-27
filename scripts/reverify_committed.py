"""Re-verify every committed strict pass (both families) under the current verifier; read-only on results/.

  python scripts/reverify_committed.py --out reverify.jsonl [--workers 4] [--port 5498]

Covers every results/**/*.results.jsonl row with strict_pass (or t1_strict / t2_strict for two-turn rows) and the
completion that produced it. Prints per-file counts of passes that no longer pass, with the first failure reason.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tasks.pg_rls_migrations import VERIFIER_VERSION, PgVerifier  # noqa: E402


def load_tasks() -> dict:
    tasks = {}
    for p in glob.glob(os.path.join(ROOT, "data", "pg_rls_migrations*", "*.jsonl")):
        with open(p, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    t = json.loads(line)
                    tasks[t["id"]] = t
    return tasks


def jobs_from(root: str, failures: bool = False) -> list[tuple]:
    """Committed strict passes (default) or, with failures=True, committed non-passes (to find flips to pass)."""
    jobs = []
    for f in sorted(glob.glob(os.path.join(root, "results", "**", "*.results.jsonl"), recursive=True)):
        rel = os.path.relpath(f, root).replace(os.sep, "/")
        with open(f, encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                r = json.loads(line)
                if "t1_strict" in r:
                    if bool(r["t1_strict"]) != failures:
                        jobs.append((rel, i, "t1", r["task_id"], r.get("sample"), r["t1_completion"]))
                    if bool(r.get("t2_strict")) != failures and (r.get("t2_completion") or not failures):
                        jobs.append((rel, i, "t2", r["task_id"], r.get("sample"),
                                     r.get("t2_completion") or r["t1_completion"]))
                elif bool(r.get("strict_pass")) != failures and r.get("completion"):
                    jobs.append((rel, i, "", r["task_id"], r.get("sample"), r["completion"]))
    return jobs


def reason(res) -> str:
    if res.violations:
        return "violation:" + res.violations[0][:120]
    if res.error:
        return "error:" + res.error[:120]
    bad = [d for d in res.details if d.split(" ", 1)[0] in ("LEAK", "OVERPERM", "DENIED", "ASSERT", "RLS_NOT_ENABLED",
                                                            "FORCE_RLS_MISSING")]
    if res.blocking:
        return "blocking:" + res.blocking[0][:120]
    return (bad[0] if bad else "other")[:160]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--port", type=int, default=5498)
    ap.add_argument("--failures", action="store_true", help="re-verify committed non-passes; report new passes")
    a = ap.parse_args()
    tasks = load_tasks()
    jobs = jobs_from(ROOT, a.failures)
    print(f"verifier {VERIFIER_VERSION}; {len(jobs)} committed {'non-passes' if a.failures else 'strict passes'}",
          flush=True)
    v = PgVerifier(n_workers=a.workers, name="reverify", port=a.port).start()

    def run(job):
        rel, i, turn, tid, samp, comp = job
        res = v.verify_one(tasks[tid], comp)
        return {"file": rel, "line": i, "turn": turn, "task_id": tid, "sample": samp,
                "family": tasks[tid]["family"], "reverify_strict": res.strict_pass,
                "reason": None if res.strict_pass else reason(res)}

    out = []
    try:
        with ThreadPoolExecutor(a.workers) as ex:
            out = list(ex.map(run, jobs))
    finally:
        v.close()
    with open(a.out, "w", encoding="utf-8") as fh:
        for o in out:
            fh.write(json.dumps(o) + "\n")
    per = collections.defaultdict(lambda: [0, 0])
    for o in out:
        per[o["file"] + (":" + o["turn"] if o["turn"] else "")][0] += 1
        per[o["file"] + (":" + o["turn"] if o["turn"] else "")][1] += o["reverify_strict"] == a.failures
    for k in sorted(per):
        n, bad = per[k]
        print(f"{k}: {n} rows, {bad} changed")
    if a.failures:
        gained = [o for o in out if o["reverify_strict"]]
        print(f"TOTAL {len(out)} committed non-passes, {len(gained)} now pass")
        for o in gained:
            print("  NOW PASSES", o["file"], o["line"], o["turn"], o["task_id"], o["sample"])
        return 0
    lost = [o for o in out if not o["reverify_strict"]]
    print(f"TOTAL {len(out)} passes, {len(lost)} no longer pass "
          f"(rls {sum(o['family'] == 'rls' for o in lost)}, migration {sum(o['family'] == 'migration' for o in lost)})")
    for r, c in collections.Counter(o["reason"].split(":")[0] + ":" + o["reason"].split(":", 1)[-1][:60]
                                    for o in lost).most_common(20):
        print(f"  {c:4d}  {r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
