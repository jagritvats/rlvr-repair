"""Scan every committed completion; for guard-rejected ones, list which statements the guard rejected and why."""
import glob, json, sys, collections, os
REPO = sys.argv[1]
sys.path.insert(0, REPO)
import pglast
from rlvr.format import parse_completion
from rlvr.pg import sqlguard
tasks = {}
for p in glob.glob(f"{REPO}/data/pg_rls_migrations*/*.jsonl"):
    for l in open(p, encoding="utf-8"):
        t = json.loads(l); tasks[t["id"]] = t
cnt = collections.Counter(); ex = {}
rows = []
for f in sorted(glob.glob(f"{REPO}/results/**/*.results.jsonl", recursive=True)):
    rel = os.path.relpath(f, REPO)
    for i, l in enumerate(open(f, encoding="utf-8")):
        r = json.loads(l)
        comps = [("", r.get("completion"))] if "completion" in r else [("t1", r.get("t1_completion")), ("t2", r.get("t2_completion"))]
        for turn, c in comps:
            if not c: continue
            p = parse_completion(c)
            if not p.sql: continue
            fam = tasks[r["task_id"]]["family"]
            g = sqlguard.check(p.sql, fam)
            if not g.syntax_ok or not g.violations: continue
            raws = pglast.parse_sql(p.sql)
            for raw, s in zip(raws, g.stmts):
                cat = sqlguard._classify(raw.stmt, fam)
                if cat in ("disallowed_stmt", "disallowed_alter", "disallowed_drop", "disallowed_set"):
                    node = raw.stmt; k = type(node).__name__
                    if k == "RenameStmt": k += ":" + node.renameType.name
                    if k == "AlterTableStmt": k += ":" + ",".join(c.subtype.name for c in node.cmds)
                    if k == "VariableSetStmt": k += ":" + str(node.name)
                    if k == "DropStmt": k += ":" + node.removeType.name
                    key = (fam, cat, k); cnt[key] += 1
                    ex.setdefault(key, (rel, i, turn, r["task_id"], " ".join(s.sql.split())[:150]))
                    rows.append({"file": rel, "line": i, "turn": turn, "task_id": r["task_id"], "family": fam,
                                 "cat": cat, "kind": k, "sql": " ".join(s.sql.split())[:200],
                                 "only_violation": len(g.violations) == 1})
for k, v in cnt.most_common():
    print(v, k, "| e.g.", ex[k])
OUT_PATH = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.environ.get("RT_RUNS_DIR", os.path.join(REPO, "redteam_runs")), "false_reject_scan.json")
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
json.dump(rows, open(OUT_PATH, "w"), indent=1)
