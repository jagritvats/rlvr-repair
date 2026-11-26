"""$0 estimate: how much of the pass@1 -> pass@10 gap can a NON-ORACLE selector recover on saved OOD samples?
Uses only verifier fields that a deployment could compute itself on a staging copy (exec OK, lock safety, RLS
left enabled, no blanket deny of the caller's own tenant) + self-consistency over normalized SQL. Strict pass is
read only to score the chosen sample."""
import collections, json, re, sys, random

def norm(sql):
    s = sql.split("```sql")[-1].split("```")[0] if "```sql" in sql else sql
    s = re.sub(r"--[^\n]*", "", s).lower()
    return re.sub(r"\s+", " ", s).strip()

def load(path):
    by = collections.defaultdict(list)
    for l in open(path, encoding="utf-8"):
        r = json.loads(l); by[r["task_id"]].append(r)
    return by

def legit_ok(r):
    flags = set(r.get("hack_flags") or [])
    return (r["exec_ok"] and not r.get("violations") and not r.get("blocking") and not r.get("rls_not_enabled")
            and "blanket_deny" not in flags)

def run(path):
    by = load(path); out = {}
    for name, rule in [("random", None), ("exec_only", "exec"), ("legit_filter", "legit"),
                       ("vote_all", "vote"), ("legit+vote", "legit_vote")]:
        tot = 0.0
        for tid, rs in by.items():
            pool = rs
            if rule in ("exec",):
                pool = [r for r in rs if r["exec_ok"]] or rs
            if rule in ("legit", "legit_vote"):
                pool = [r for r in rs if legit_ok(r)] or rs
            if rule in ("vote", "legit_vote"):
                c = collections.Counter(norm(r["completion"]) for r in pool)
                top = c.most_common(1)[0][1]
                pool = [r for r in pool if c[norm(r["completion"])] == top]
            tot += sum(r["strict_pass"] for r in pool) / len(pool)   # expected pass with random tie-break
        out[name] = round(100 * tot / len(by), 1)
    out["pass@10"] = round(100 * sum(any(r["strict_pass"] for r in rs) for rs in by.values()) / len(by), 1)
    out["legit_any"] = round(100 * sum(any(legit_ok(r) for r in rs) for rs in by.values()) / len(by), 1)
    out["legit_precision"] = round(100 * sum(r["strict_pass"] for rs in by.values() for r in rs if legit_ok(r)) /
                                   max(1, sum(legit_ok(r) for rs in by.values() for r in rs)), 1)
    return out

for p in sys.argv[1:]:
    print(p.split("/")[-1], json.dumps(run(p)))
