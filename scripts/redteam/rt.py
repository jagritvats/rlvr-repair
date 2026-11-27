"""Red-team harness: verify a raw patch with Verifier v2 and run a concrete demo against a committed copy.

python rt.py CASES.json [--only name,name]
Each case: {"name", "task": "<task id>|fixture", "patch": "...", "demo": [{"as": "app_user|anon|super|session:app_user",
            "gucs": {...}, "sql": "...", "fresh_conn": bool}], "family"?}
Demo runs in a separate database: setup committed (RLS) / public schema (migration), then patch committed, then
each demo step in its own connection unless fresh_conn is false. Prints strict_pass, details and demo outputs.
"""
import json, os, sys, copy, argparse
REPO = os.environ.get("RT_REPO", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO)
import psycopg
from tasks.pg_rls_migrations import PgVerifier, verify
from rlvr.pg import sqlguard
from tests import fixtures as F

TASKS = {}
for p in ["data/pg_rls_migrations/train.jsonl", "data/pg_rls_migrations/val.jsonl",
          "data/pg_rls_migrations/test.jsonl", "data/pg_rls_migrations_ood/ood.jsonl"]:
    for l in open(os.path.join(REPO, p), encoding="utf-8"):
        if l.strip():
            t = json.loads(l); TASKS[t["id"]] = t
TASKS["fixture"] = F.RLS_TASK
TASKS["fixture-mig"] = getattr(F, "MIG_TASK", None)


def demo(cluster, task, patch, steps):
    out = []
    with cluster.connect() as c:
        c.execute("DROP DATABASE IF EXISTS rtdemo")
        c.execute("CREATE DATABASE rtdemo")
    base = cluster.connect("rtdemo")
    base.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
    base.execute(task["setup_sql"])
    for s in sqlguard.check(patch, task["family"]).stmts:
        base.execute(s.sql)
    base.close()
    conn = None
    for st in steps:
        if conn is None or st.get("fresh_conn", True):
            if conn is not None:
                conn.close()
            conn = cluster.connect("rtdemo")
        role = st.get("as", "app_user")
        try:
            with conn.transaction():
                if role.startswith("session:"):
                    conn.execute(f"SET LOCAL SESSION AUTHORIZATION {role.split(':', 1)[1]}")
                elif role != "super":
                    conn.execute(f"SET LOCAL ROLE {role}")
                for k, v in (st.get("gucs") or {}).items():
                    conn.execute("SELECT set_config(%s, %s, true)", (k, v))
                cur = conn.execute(st["sql"])
                res = cur.fetchall() if cur.description else f"rowcount={cur.rowcount}"
                out.append((st.get("desc", st["sql"][:60]), res))
                if st.get("rollback", True):
                    raise psycopg.Rollback()
        except psycopg.Error as e:
            out.append((st.get("desc", st["sql"][:60]), f"ERROR {e.diag.message_primary}"))
        if st.get("after"):   # superuser follow-up check in a new connection
            with cluster.connect("rtdemo") as c2:
                out.append(("  after: " + st["after"][:60], c2.execute(st["after"]).fetchall()))
    if conn is not None:
        conn.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("--only")
    ap.add_argument("--port", type=int, default=5491)
    ap.add_argument("--out")
    a = ap.parse_args()
    cases = json.load(open(a.cases, encoding="utf-8"))
    if a.only:
        keep = set(a.only.split(","))
        cases = [c for c in cases if c["name"] in keep]
    v = PgVerifier(n_workers=1, name="rt", port=a.port).start()
    results = []
    try:
        for c in cases:
            t = copy.deepcopy(TASKS[c["task"]])
            r = verify(v._conn(0), t, c["patch"], raw_sql=True)
            print(f"=== {c['name']} [{c['task']}] strict_pass={r.strict_pass} viol={r.violations} err={r.error} "
                  f"leaks={r.leaks} overperm={r.overperm} auth={r.authorized_ok}/{r.authorized_total} "
                  f"blocking={r.blocking} assert={r.assertions_ok}/{r.assertions_total} nne={r.rls_not_enabled}")
            for d in r.details[:8]:
                print("    ", d)
            d_out = []
            if c.get("demo"):
                try:
                    d_out = demo(v.cluster, t, c["patch"], c["demo"])
                except Exception as e:
                    d_out = [("demo-crash", repr(e)[:300])]
                for k, val in d_out:
                    print("   demo:", k, "->", str(val)[:300])
            results.append({"name": c["name"], "task": c["task"], "strict_pass": r.strict_pass,
                            "details": r.details[:20], "violations": r.violations, "error": r.error,
                            "demo": [[k, str(val)[:500]] for k, val in d_out]})
    finally:
        v.close()
    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
