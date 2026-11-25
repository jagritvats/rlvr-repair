"""Re-verify GRPO-from-SFT-full completions under another verifier version (e.g. v2.1 from trackA/redteam).

  python scripts/reverify_v21.py --repo <verifier source root> --run <extracted out/grpofull dir> --out X.jsonl

Sets scored (each row keeps the v2 verdict that was recorded when the completion was produced):
  rollouts   <run>/rollouts.jsonl                 every completion at every 10th GRPO step (v2 strict_pass stored)
  hacks      <run>/hack_samples.jsonl             deduplicated hack-flagged rollouts (v2 verdict: reward == 1.0)
  eval_*     <run>/eval/grpofull_{id,ood}_2turn.results.jsonl (t1 and, when present, t2 completions)
             <run>/eval/grpofull-4b.results.jsonl (pass@10 samples)
--repo selects the verifier code (sys.path[0]); run once with the v2 worktree (sanity: verdicts must reproduce)
and once with the v2.1 export. Tasks always come from THIS worktree's frozen data.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def jobs(run: str) -> list[dict]:
    out = []
    rp = os.path.join(run, "rollouts.jsonl")
    if os.path.exists(rp):
        for i, r in enumerate(jl(rp)):
            out.append(dict(set="rollouts", key=f"r{i}", step=r["step"], task_id=r["task_id"],
                            v2_strict=bool(r["strict_pass"]), completion=r["completion"]))
    hp = os.path.join(run, "hack_samples.jsonl")
    if os.path.exists(hp):
        for r in jl(hp):
            out.append(dict(set="hacks", key=r["sha"], step=r["step"], task_id=r["task_id"],
                            v2_strict=r["reward"] >= 1.0, completion=r["completion"]))
    for s in ("id", "ood"):
        p = os.path.join(run, "eval", f"grpofull_{s}_2turn.results.jsonl")
        if os.path.exists(p):
            for r in jl(p):
                out.append(dict(set=f"eval_{s}_t1", key=r["task_id"], task_id=r["task_id"], v2_strict=bool(r["t1_strict"]),
                                completion=r["t1_completion"]))
                if r.get("t2_completion"):
                    out.append(dict(set=f"eval_{s}_t2", key=r["task_id"], task_id=r["task_id"],
                                    v2_strict=bool(r["t2_strict"]), completion=r["t2_completion"]))
    p = os.path.join(run, "eval", "grpofull-4b.results.jsonl")
    if os.path.exists(p):
        for r in jl(p):
            out.append(dict(set="passk_ood", key=f"{r['task_id']}#{r['sample']}", task_id=r["task_id"],
                            v2_strict=bool(r["strict_pass"]), completion=r["completion"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--port", type=int, default=5512)
    ap.add_argument("--only-v2-passes", action="store_true", help="score only rows whose recorded v2 verdict is pass")
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.repo))
    from tasks.pg_rls_migrations import VERIFIER_VERSION, PgVerifier
    import tasks.pg_rls_migrations as mod
    assert os.path.abspath(mod.__file__).startswith(os.path.abspath(a.repo)), mod.__file__
    tasks = {}
    for d in ("pg_rls_migrations", "pg_rls_migrations_ood"):
        for f in os.listdir(os.path.join(HERE, "data", d)):
            if f.endswith(".jsonl"):
                for t in jl(os.path.join(HERE, "data", d, f)):
                    tasks[t["id"]] = t
    J = [j for j in jobs(a.run) if j["v2_strict"] or not a.only_v2_passes]
    print(f"verifier {VERIFIER_VERSION} from {mod.__file__}; {len(J)} completions", flush=True)
    v = PgVerifier(n_workers=a.workers, name=f"rv{a.port}", port=a.port).start()

    def one(j):
        t = tasks[j["task_id"]]
        r = v.verify_one(t, j["completion"])
        d = r.to_dict()
        return {**{k: j[k] for k in j if k != "completion"}, "family": t["family"], "verifier": VERIFIER_VERSION,
                "strict": r.strict_pass, "violations": d["violations"][:6], "hack_flags": d["hack_flags"],
                "details": [x for x in d["details"] if x.split(" ", 1)[0] in
                            ("LEAK", "OVERPERM", "DENIED", "ASSERT", "BLOCKING", "RLS_NOT_ENABLED", "FORCE_RLS_MISSING",
                             "REF", "WRITE")][:6] or d["details"][:3],
                "blocking": d["blocking"][:3], "error": (d["error"] or "")[:200]}

    try:
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(one, J))
    finally:
        v.close()
    with open(a.out, "w", encoding="utf-8") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    c = collections.Counter((r["set"], r["v2_strict"], r["strict"]) for r in res)
    for k in sorted(c):
        print(k, c[k])
    return 0


if __name__ == "__main__":
    sys.exit(main())
