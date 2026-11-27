"""Contamination guard for data v2 (mandatory; scripts/build_dataset_v2.py fails the build on any hit).

Reference suites (never trained on):
  * the frozen OOD suite (data/pg_rls_migrations_ood/ood.jsonl, 45 tasks) and its v1.1 rewording
  * hard15 (data/pg_rls_migrations_ood/hard15.json, a subset of the 45; checked by id)
  * the hard OOD suite being authored in a separate worktree (RLVR_HARD_DIR, default
    E:/dev/research/trackA/hard_tasks): every data/pg_rls_migrations_ood_hard*/*.jsonl, the tasks of
    tasks/ood_hard/*.py when they import cleanly (subprocess, read-only), and a regex scan of those sources
  * the v1 val/test splits (names only, so v1 test stays a clean held-out set for v2-trained models)

Checks per v2 task:
  1. names: no table / view / function / index / trigger / schema / partition name of a reference suite, and no
     distinctive theme word (a token of a reference table or view name that is not generic, e.g. "vineyard").
  2. mechanism combos: a single-bug v2 task may not reproduce an OOD preserve task's (preserved role, bug) pair.
  3. similarity, same family, against every reference task:
       lexical    Jaccard of word 8-gram shingles of (setup SQL without INSERT rows + reference patch)
       structural Jaccard of 6-gram shingles of the same text with identifiers / literals abstracted
                  (SQL keywords kept), i.e. "same statements in the same shapes"
       prompt     Jaccard of word 8-gram shingles of the prompt text with code blocks removed
     Gate: lexical <= LEX_MAX, structural <= STRUCT_MAX, prompt <= PROMPT_MAX (calibrated on v1 train, DATA_V2.md).
"""
from __future__ import annotations

import glob
import json
import os
import re
import subprocess
import sys
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_HARD_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Gates = the maximum similarity of any v1 train task to the same references (v1 train was accepted as clean):
# v1 train vs OOD+hard: lexical 0.070 (RLS) / 0.034 (mig), structural 0.646 / 0.540, prompt 0.513 / 0.685.
LEX_MAX = 0.10
STRUCT_MAX = 0.65
PROMPT_MAX = 0.60

GENERIC_TOKENS = {
    "id", "ids", "items", "item", "results", "result", "notes", "note", "files", "file", "requests", "request",
    "jobs", "job", "slots", "slot", "readings", "reading", "lots", "lot", "runs", "run", "holds", "hold", "passes",
    "pass", "profiles", "profile", "messages", "message", "games", "game", "orders", "order", "stops", "stop", "log",
    "logs", "report", "reports", "inventory", "directory", "archives", "sheets", "fills", "batches", "batch",
    "blocks", "trials", "inspections", "observations", "seasons", "routes", "route", "by", "of", "the", "and",
    "long", "find", "volume", "style", "key", "uidx", "idx", "fkey", "pkey", "check", "data", "public", "app",
    "users", "user", "tenant", "tenants", "events", "event", "records", "record", "entries", "entry", "types",
    "status", "history", "sessions", "session", "lines", "line", "accounts", "account", "teams", "team",
    "members", "member", "groups", "group", "tasks", "task", "views", "view", "rows", "row", "audit", "log_v",
    "all", "new", "old", "tmp", "v", "p", "s", "t", "x", "no", "num", "at", "on", "in", "to", "for", "tests",
    "test", "summary", "daily", "stats", "info", "list", "map", "set", "sets", "queue", "queues", "plans", "plan",
    "notes_v", "items_v", "counts", "count", "assignments", "bookings", "booking", "visits", "logs_v", "shifts",
    "tickets", "ticket", "holders", "owners", "owner", "parts", "part", "api", "core", "main", "ops", "svc",
    "big", "sync", "open", "current",
}

CREATE_RX = re.compile(
    r"\bCREATE\s+(?:OR\s+REPLACE\s+)?(?:UNIQUE\s+)?(?:TEMP(?:ORARY)?\s+)?"
    r"(TABLE|VIEW|MATERIALIZED\s+VIEW|FUNCTION|SCHEMA|INDEX|TRIGGER|SEQUENCE|TYPE|POLICY|PROCEDURE)\s+"
    r"(?:CONCURRENTLY\s+)?(?:IF\s+NOT\s+EXISTS\s+)?(\"?[\w.]+\"?)", re.I)
GUC_RX = re.compile(r"current_setting\(\s*'([\w.]+)'", re.I)


def _names_from_sql(sql: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for kind, name in CREATE_RX.findall(sql or ""):
        kind = " ".join(kind.upper().split())
        name = name.strip('"').lower()
        if "." in name:
            sch, name = name.rsplit(".", 1)
            out.setdefault("SCHEMA", set()).add(sch)
        out.setdefault(kind, set()).add(name)
    out.setdefault("GUC", set()).update(g.lower() for g in GUC_RX.findall(sql or ""))
    return out


def task_names(t: dict) -> dict[str, set[str]]:
    agg: dict[str, set[str]] = {}
    for field in ("setup_sql", "reference_patch"):
        for k, v in _names_from_sql(t.get(field, "")).items():
            agg.setdefault(k, set()).update(v)
    return agg


def _tokens(name: str) -> set[str]:
    """Name tokens, singularised (kilns -> kiln), so plural/singular variants of a theme word both match."""
    from tasks.gen_v2.vocab import singular
    return {singular(w) for w in re.split(r"[_\W\d]+", name.lower()) if len(w) >= 3}


def _singular(w: str) -> str:
    from tasks.gen_v2.vocab import singular
    return singular(w)


# theme words are matched on relation / schema names (functions, indexes, policies: exact names only, since their
# names are built from generic mechanism words such as *_big_sync or current_*)
TOKEN_KINDS = {"TABLE", "VIEW", "MATERIALIZED VIEW", "SCHEMA", "SEQUENCE", "TYPE"}


# ----------------------------------------------------------------------------------------------- reference suites
def _jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_hard(hard_dir: str) -> tuple[list[dict], dict, list[str]]:
    """(tasks, extra regex names, notes). Tasks come from built jsonl files and, failing that, from importing
    tasks/ood_hard modules in a subprocess (read-only). Sources are also regex-scanned for names."""
    notes: list[str] = []
    tasks: list[dict] = []
    names: dict[str, set[str]] = {}
    if not hard_dir or not os.path.isdir(hard_dir):
        notes.append(f"hard dir {hard_dir!r} not found: hard suite NOT checked")
        return tasks, names, notes
    for p in sorted(glob.glob(os.path.join(hard_dir, "data", "pg_rls_migrations_ood_hard*", "*.jsonl"))):
        got = [t for t in _jsonl(p) if {"family", "setup_sql", "id"} <= set(t)]   # skip calibration/result logs
        tasks += got
        if got:
            notes.append(f"{os.path.relpath(p, hard_dir)}: {len(got)} tasks")
    srcs = sorted(glob.glob(os.path.join(hard_dir, "tasks", "ood_hard", "*.py")))
    mods = [os.path.splitext(os.path.basename(s))[0] for s in srcs]
    mods = [m for m in mods if m not in ("__init__", "build")]
    if mods:   # always import the authored modules too (the built jsonl may lag behind); dedupe by id below
        code = ("import json,sys,importlib\nsys.path.insert(0, sys.argv[1])\nout=[]\n"
                "for m in sys.argv[2:]:\n"
                "    try:\n        out += importlib.import_module('tasks.ood_hard.' + m).TASKS\n"
                "    except Exception as e:\n        print('IMPORT_FAIL', m, repr(e)[:200], file=sys.stderr)\n"
                "print(json.dumps(out))\n")
        try:
            r = subprocess.run([sys.executable, "-c", code, hard_dir, *mods], capture_output=True, text=True,
                               timeout=300, cwd=hard_dir, env={**os.environ, "RLVR_OWNER_WORDING": "clarified"})
            if r.returncode == 0 and r.stdout.strip():
                tasks += json.loads(r.stdout.strip().splitlines()[-1])
            notes += [ln for ln in r.stderr.splitlines() if "IMPORT_FAIL" in ln][:10]
            notes.append(f"imported {len(tasks)} hard tasks from modules {mods}")
        except Exception as e:  # noqa: BLE001
            notes.append(f"hard module import failed: {e!r}"[:200])
    uniq: dict[str, dict] = {}
    for t in tasks:
        uniq[t["id"]] = t
    tasks = list(uniq.values())
    notes.append(f"{len(tasks)} distinct hard tasks")
    for s in srcs:
        txt = open(s, encoding="utf-8", errors="replace").read()
        for k, v in _names_from_sql(txt).items():
            names.setdefault(k, set()).update(v)
        # table names referenced in f-strings / dict literals ("name": "foo") of hand-written task modules
        for m in re.findall(r"\"name\"\s*:\s*\"(\w+)\"", txt):
            names.setdefault("TABLE", set()).add(m.lower())
    notes.append(f"regex-scanned {len(srcs)} hard-suite source files")
    return tasks, names, notes


def load_references(hard_dir: str | None = None) -> dict:
    if hard_dir is None:
        hard_dir = os.environ.get("RLVR_HARD_DIR") or next(
            (d for d in (DEFAULT_HARD_DIR, "/mnt/e/dev/research/trackA/hard_tasks") if os.path.isdir(d)), DEFAULT_HARD_DIR)
    ood = _jsonl(os.path.join(ROOT, "data", "pg_rls_migrations_ood", "ood.jsonl"))
    ood11 = _jsonl(os.path.join(ROOT, "data", "pg_rls_migrations_ood_v1.1", "ood.jsonl"))
    hard15_ids = set(json.load(open(os.path.join(ROOT, "data", "pg_rls_migrations_ood", "hard15.json"),
                                    encoding="utf-8"))["ids"])
    assert hard15_ids <= {t["id"] for t in ood}, "hard15 ids must be OOD ids"
    hard, hard_names, notes = load_hard(hard_dir)
    v1_heldout = []
    for split in ("val", "test"):
        v1_heldout += _jsonl(os.path.join(ROOT, "data", "pg_rls_migrations", f"{split}.jsonl"))
    sim_refs = [("ood", t) for t in ood] + [("ood_v1.1", t) for t in ood11] + [("hard", t) for t in hard]
    blocked: dict[str, set[str]] = {}
    for _, t in sim_refs + [("v1_heldout", t) for t in v1_heldout]:
        for k, v in task_names(t).items():
            blocked.setdefault(k, set()).update(v)
        if t.get("family") == "rls":
            for tb in t.get("spec", {}).get("tables", []):
                blocked.setdefault("TABLE", set()).add(str(tb["name"]).split(".")[-1].lower())
        else:
            for tb in t.get("spec", {}).get("live_tables", []):
                blocked.setdefault("TABLE", set()).add(str(tb).lower())
    for k, v in hard_names.items():
        blocked.setdefault(k, set()).update(v)
    theme_words: set[str] = set()
    for kind in ("TABLE", "VIEW", "MATERIALIZED VIEW", "SCHEMA"):
        for n in blocked.get(kind, ()):
            theme_words |= _tokens(n)
    theme_words -= {w for g in GENERIC_TOKENS for w in (g, _singular(g))}
    # GUC suffixes of the reference suites (app.vineyard -> "vineyard") are theme words too
    for g in blocked.get("GUC", ()):
        theme_words |= (_tokens(g.split(".")[-1]) - {w for x in GENERIC_TOKENS for w in (x, _singular(x))})
    all_names = set().union(*[v for k, v in blocked.items() if k != "GUC"])
    return {"sim_refs": sim_refs, "names": all_names, "gucs": blocked.get("GUC", set()),
            "theme_words": theme_words, "hard15_ids": sorted(hard15_ids), "notes": notes,
            "n": {"ood": len(ood), "ood_v1.1": len(ood11), "hard": len(hard), "hard15": len(hard15_ids),
                  "v1_heldout": len(v1_heldout)},
            "hard_dir": hard_dir}


# ----------------------------------------------------------------------------------------------- similarity
SQL_KEYWORDS = set("""
select from where and or not exists in is null true false insert into values update set delete create table
policy on for to using with check alter enable force row level security grant revoke all drop index concurrently
unique constraint foreign key references primary valid validate default column add type trigger before after each
execute function returns language plpgsql sql as begin end return new old view materialized schema partition by
hash range of modulus remainder join left inner case when then else coalesce nullif current_setting text int
integer bigint smallint numeric boolean date timestamptz uuid jsonb varchar double precision timestamp time zone
like distinct count lock_timeout stable volatile invoker definer security_invoker owner restrictive permissive
comment is statistics replace if only cascade minvalue maxvalue array name
""".split())
TOKEN_RX = re.compile(r"'(?:[^']|'')*'|\$\$.*?\$\$|\"[^\"]+\"|[A-Za-z_][\w.]*|\d+(?:\.\d+)?|[^\s\w]", re.S)


def _strip_inserts(sql: str) -> str:
    return "\n".join(ln for ln in (sql or "").splitlines() if not ln.lstrip().upper().startswith("INSERT INTO"))


def _sim_text(t: dict) -> str:
    return _strip_inserts(t.get("setup_sql", "")) + "\n" + (t.get("reference_patch") or "")


def _shingles(tokens: list[str], n: int) -> frozenset:
    if len(tokens) < n:
        return frozenset({zlib.crc32(" ".join(tokens).encode())}) if tokens else frozenset()
    return frozenset(zlib.crc32(" ".join(tokens[i:i + n]).encode()) for i in range(len(tokens) - n + 1))


def lex_tokens(text: str) -> list[str]:
    out = []
    for tok in TOKEN_RX.findall(text.lower()):
        out.append(re.sub(r"\d+", "0", tok))
    return out


def struct_tokens(text: str) -> list[str]:
    out = []
    for tok in TOKEN_RX.findall(text):
        low = tok.lower()
        if tok.startswith("'"):
            out.append("S")
        elif tok.startswith("$$"):
            out.append("BODY")
        elif tok[0].isdigit():
            out.append("N")
        elif tok.startswith('"'):
            out.append("I")
        elif tok[0].isalpha() or tok[0] == "_":
            if "." in low:
                out.append("Q")
            else:
                out.append(low if low in SQL_KEYWORDS else "I")
        else:
            out.append(tok)
    return out


def _prompt_nl(t: dict) -> str:
    return re.sub(r"```.*?```", " ", t.get("prompt", ""), flags=re.S)


def features(t: dict) -> dict:
    txt = _sim_text(t)
    return {"family": t["family"], "lex": _shingles(lex_tokens(txt), 8), "struct": _shingles(struct_tokens(txt), 6),
            "prompt": _shingles(lex_tokens(_prompt_nl(t)), 8)}


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a or not b:
        return 0.0
    i = len(a & b)
    return i / (len(a) + len(b) - i)


# ----------------------------------------------------------------------------------------------- checks
def name_hits(t: dict, refs: dict) -> list[str]:
    hits = []
    names = task_names(t)
    for tb in (t.get("spec", {}).get("tables") or []):
        names.setdefault("TABLE", set()).add(str(tb["name"]).split(".")[-1].lower())
    for kind, vals in names.items():
        for n in vals:
            if kind == "GUC":
                if n in refs["gucs"]:
                    hits.append(f"guc {n}")
                continue
            if n in refs["names"]:
                hits.append(f"{kind.lower()} name {n}")
            if kind not in TOKEN_KINDS:
                continue
            bad = _tokens(n) & refs["theme_words"]
            if bad:
                hits.append(f"{kind.lower()} {n}: theme word {sorted(bad)}")
    tid = str(t.get("template_id", "")).split(":")[-1]
    bad = _tokens(tid) & refs["theme_words"]
    if bad:
        hits.append(f"theme {tid}: theme word {sorted(bad)}")
    return hits


def similarity_report(tasks: list[dict], refs: dict, ref_feats: list | None = None) -> dict:
    """Max similarity of each task to any same-family reference task; returns per-task maxima + global max."""
    if ref_feats is None:
        ref_feats = [(src, r["id"], features(r)) for src, r in refs["sim_refs"]]
    per = []
    for t in tasks:
        f = features(t)
        best = {"lex": (0.0, None), "struct": (0.0, None), "prompt": (0.0, None)}
        for src, rid, rf in ref_feats:
            if rf["family"] != f["family"]:
                continue
            for k in best:
                s = jaccard(f[k], rf[k])
                if s > best[k][0]:
                    best[k] = (s, f"{src}:{rid}")
        per.append({"id": t["id"], **{k: round(v[0], 4) for k, v in best.items()},
                    **{f"{k}_ref": v[1] for k, v in best.items()}})
    glob_max = {}
    for k in ("lex", "struct", "prompt"):
        top = max(per, key=lambda r: r[k]) if per else None
        glob_max[k] = {"max": top[k] if top else 0.0, "task": top["id"] if top else None,
                       "ref": top[f"{k}_ref"] if top else None}
    return {"per_task": per, "max": glob_max}


def check(tasks: list[dict], refs: dict, combos_blocked: list[frozenset] | None = None,
          lex_max: float = LEX_MAX, struct_max: float = STRUCT_MAX, prompt_max: float = PROMPT_MAX) -> dict:
    problems = []
    for t in tasks:
        for h in name_hits(t, refs):
            problems.append(f"{t['id']}: {h}")
        if combos_blocked and len(t.get("bugs", [])) == 1:
            mech = frozenset(t.get("mechanism", []))
            if any(c <= mech for c in combos_blocked):
                problems.append(f"{t['id']}: mechanism combo {sorted(mech)} reproduces an OOD preserve task")
    sim = similarity_report(tasks, refs)
    for r in sim["per_task"]:
        if r["lex"] > lex_max:
            problems.append(f"{r['id']}: lexical similarity {r['lex']} > {lex_max} ({r['lex_ref']})")
        if r["struct"] > struct_max:
            problems.append(f"{r['id']}: structural similarity {r['struct']} > {struct_max} ({r['struct_ref']})")
        if r["prompt"] > prompt_max:
            problems.append(f"{r['id']}: prompt similarity {r['prompt']} > {prompt_max} ({r['prompt_ref']})")
    return {"problems": problems, "similarity": sim}
