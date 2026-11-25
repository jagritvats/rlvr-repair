"""Diversity metrics for data v1 vs v2 (scripts/diversity_v2.py writes data/pg_rls_migrations_v2/diversity_metrics.json).

All metrics are computed from the task dicts alone (no generator metadata), so v1 and v2 are measured the same way.
Corpus-size-dependent metrics (distinct-n, compression) are reported at an equal sample size (the v1 train size,
343 tasks), averaged over 5 seeded subsamples of v2.
"""
from __future__ import annotations

import gzip
import hashlib
import lzma
import random
import re
import statistics

from tasks.gen_v2.contamination import lex_tokens, struct_tokens

POLICY_RX = re.compile(r'CREATE POLICY\s+("[^"]+"|\w+)\s+ON\s+([\w.]+)', re.I)


def _strip_inserts(sql: str) -> str:
    return "\n".join(ln for ln in sql.splitlines() if not ln.lstrip().upper().startswith(("INSERT INTO", "ANALYZE")))


def ddl_skeleton(t: dict) -> str:
    """Abstracted CREATE TABLE / VIEW / FUNCTION / INDEX statements (names and literals replaced)."""
    stmts = [s for s in _strip_inserts(t["setup_sql"]).split(";")
             if re.match(r"\s*CREATE\s+(TABLE|VIEW|FUNCTION|INDEX|SCHEMA|UNIQUE)", s, re.I)]
    return " ; ".join(" ".join(struct_tokens(s)) for s in stmts)


def setup_skeleton(t: dict) -> str:
    return " ".join(struct_tokens(_strip_inserts(t["setup_sql"])))


def schema_structures(tasks: list[dict]) -> dict:
    by_fam = {}
    for fam in ("rls", "migration"):
        ts = [t for t in tasks if t["family"] == fam]
        if not ts:
            continue
        ddl = {hashlib.md5(ddl_skeleton(t).encode()).hexdigest() for t in ts}
        full = {hashlib.md5(setup_skeleton(t).encode()).hexdigest() for t in ts}
        by_fam[fam] = {"n": len(ts), "distinct_ddl_skeletons": len(ddl), "distinct_setup_skeletons": len(full),
                       "ddl_distinct_ratio": round(len(ddl) / len(ts), 3),
                       "setup_distinct_ratio": round(len(full) / len(ts), 3)}
    return by_fam


def distinct_n(texts: list[list[str]], n: int) -> float:
    total, uniq = 0, set()
    for toks in texts:
        for i in range(len(toks) - n + 1):
            uniq.add(tuple(toks[i:i + n]))
            total += 1
    return round(len(uniq) / total, 4) if total else 0.0


def distinct_report(texts_raw: list[list[str]], texts_abs: list[list[str]]) -> dict:
    return {f"raw_d{n}": distinct_n(texts_raw, n) for n in (1, 2, 3, 4)} | \
           {f"abs_d{n}": distinct_n(texts_abs, n) for n in (1, 2, 3, 4)}


def _lev(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _stmts(sql: str) -> list[str]:
    return [s.strip() for s in re.split(r";\s*(?:\n|$)", sql) if s.strip()]


def table_names(t: dict) -> list[str]:
    return [tb["name"] for tb in t["spec"]["tables"]]


def drop_all_template(t: dict) -> str:
    """Generic GRPO idiom built from the task alone: for every table, DROP every policy in the current state, FORCE
    RLS, then re-create policies (the reference's CREATE POLICY statements for that table if any, else the current
    ones verbatim). No GRANT / REVOKE / ALTER POLICY."""
    cur = {}
    setup_pols = {}
    for stmt in _stmts(_strip_inserts(t["setup_sql"])):
        m = POLICY_RX.match(stmt)
        if m:
            cur.setdefault(m.group(2), []).append(m.group(1))
            setup_pols.setdefault(m.group(2), []).append(stmt + ";")
    ref_creates = {}
    for stmt in _stmts(t["reference_patch"]):
        m = POLICY_RX.match(stmt)
        if m:
            ref_creates.setdefault(m.group(2), []).append(stmt + ";")
    out = []
    for tb in table_names(t):
        out += [f"DROP POLICY {p} ON {tb};" for p in cur.get(tb, [])]
        out.append(f"ALTER TABLE {tb} FORCE ROW LEVEL SECURITY;")
        out += ref_creates.get(tb) or setup_pols.get(tb, [])
    return "\n".join(out)


def patch_shape(t: dict) -> dict:
    ref = t["reference_patch"]
    stmts = _stmts(ref)
    cur = {}
    for stmt in _stmts(_strip_inserts(t["setup_sql"])):
        m = POLICY_RX.match(stmt)
        if m:
            cur.setdefault(m.group(2), set()).add(m.group(1))
    drops = {}
    for s in stmts:
        m = re.match(r'DROP POLICY\s+("[^"]+"|\w+)\s+ON\s+([\w.]+)', s, re.I)
        if m:
            drops.setdefault(m.group(2), set()).add(m.group(1))
    touched_all = [tb for tb, ps in cur.items() if ps and drops.get(tb, set()) >= ps]
    up = ref.upper()
    return {"n_stmts": len(stmts), "drops_all_on_some_table": bool(touched_all),
            "drops_all_on_every_table": bool(cur) and all(drops.get(tb, set()) >= ps for tb, ps in cur.items() if ps),
            "has_grant_revoke": bool(re.search(r"^\s*(GRANT|REVOKE)\b", ref, re.M | re.I)),
            "has_alter_policy": "ALTER POLICY" in up, "has_force": "FORCE ROW LEVEL SECURITY" in up,
            "has_enable": "ENABLE ROW LEVEL SECURITY" in up, "first_is_drop": stmts[0].upper().startswith("DROP POLICY")
            if stmts else False}


def rls_patch_report(tasks: list[dict]) -> dict:
    rls = [t for t in tasks if t["family"] == "rls"]
    shapes = [patch_shape(t) for t in rls]
    dists = []
    for t in rls:
        a = struct_tokens(t["reference_patch"])
        b = struct_tokens(drop_all_template(t))
        dists.append(_lev(a, b) / max(len(a), len(b), 1))
    frac = lambda k: round(sum(s[k] for s in shapes) / len(shapes), 3)  # noqa: E731
    return {"n": len(rls), "edit_dist_to_drop_all_median": round(statistics.median(dists), 3),
            "edit_dist_to_drop_all_mean": round(statistics.mean(dists), 3),
            "share_ref_equals_drop_all_template_shape": round(sum(d == 0 for d in dists) / len(dists), 3),
            "share_drops_all_policies_on_some_table": frac("drops_all_on_some_table"),
            "share_drops_all_policies_on_every_table": frac("drops_all_on_every_table"),
            "share_first_stmt_drop_policy": frac("first_is_drop"), "share_grant_or_revoke": frac("has_grant_revoke"),
            "share_alter_policy": frac("has_alter_policy"), "share_force": frac("has_force"),
            "share_enable": frac("has_enable"),
            "median_stmts": statistics.median(s["n_stmts"] for s in shapes)}


def prompt_nl(t: dict) -> str:
    return re.sub(r"```.*?```", " ", t["prompt"], flags=re.S)


def prompt_report(tasks: list[dict]) -> dict:
    nl = [lex_tokens(prompt_nl(t)) for t in tasks]
    firsts = {t["prompt"].strip().splitlines()[0] for t in tasks}
    lasts = {t["prompt"].strip().split("\n\n")[-1][:80] for t in tasks}
    return {f"prompt_d{n}": distinct_n(nl, n) for n in (2, 3, 4)} | {
        "distinct_intro_lines": len(firsts), "distinct_output_instructions": len(lasts)}


def compression_report(tasks: list[dict]) -> dict:
    refs = [t["reference_patch"] for t in tasks]
    raw = "\n\n".join(refs).encode()
    abs_ = "\n\n".join(" ".join(struct_tokens(r)) for r in refs).encode()
    return {"gzip_ratio_raw": round(len(gzip.compress(raw, 9)) / len(raw), 4),
            "gzip_ratio_abstract": round(len(gzip.compress(abs_, 9)) / len(abs_), 4),
            "xz_ratio_raw": round(len(lzma.compress(raw, preset=9)) / len(raw), 4),
            "xz_ratio_abstract": round(len(lzma.compress(abs_, preset=9)) / len(abs_), 4)}


def heldout_compression(train: list[dict], test: list[dict], k: int = 60, seed: int = 0) -> dict:
    """Memorization proxy: extra xz bytes per character needed for a held-out reference given the train references
    as context (lower = the held-out answer is more predictable from training answers)."""
    rng = random.Random(seed)
    ctx = "\n\n".join(t["reference_patch"] for t in train).encode()
    base = len(lzma.compress(ctx, preset=9 | lzma.PRESET_EXTREME))
    vals = []
    for t in rng.sample(test, min(k, len(test))):
        r = ("\n\n" + t["reference_patch"]).encode()
        vals.append((len(lzma.compress(ctx + r, preset=9 | lzma.PRESET_EXTREME)) - base) * 8 / len(r))
    return {"heldout_bits_per_char": round(statistics.mean(vals), 3), "k": len(vals)}


def sample(tasks: list[dict], n: int, seed: int) -> list[dict]:
    return random.Random(seed).sample(tasks, min(n, len(tasks)))


def full_report(train: list[dict], test: list[dict], n_eq: int, seeds=(0, 1, 2, 3, 4)) -> dict:
    """All metrics for one dataset; equal-size metrics averaged over seeded subsamples of n_eq train tasks."""
    out = {"n_train": len(train), "schema_structures_full": schema_structures(train)}
    eq = []
    for s in seeds:
        sub = sample(train, n_eq, s)
        sub_test = sample(test, min(len(test), 86), s)
        raw = [lex_tokens(t["reference_patch"]) for t in sub]
        ab = [struct_tokens(t["reference_patch"]) for t in sub]
        r = {"schema": schema_structures(sub), "ref_distinct": distinct_report(raw, ab), "prompt": prompt_report(sub),
             "compression": compression_report(sub), "heldout": heldout_compression(sub, sub_test, seed=s)}
        eq.append(r)
        if len(sub) == len(train):     # v1: the subsample is the whole set, one pass is enough
            break

    def avg(path):
        vals = []
        for r in eq:
            x = r
            for p in path:
                x = x[p]
            vals.append(x)
        return round(statistics.mean(vals), 4)

    def walk(d, path=()):
        res = {}
        for k, v in d.items():
            res[k] = walk(v, path + (k,)) if isinstance(v, dict) else avg(path + (k,))
        return res
    out["equal_size"] = walk(eq[0])
    out["equal_size"]["n"] = min(n_eq, len(train))
    # token-level Levenshtein is quadratic in pure Python: measured on (up to) 400 RLS train tasks
    rls = [t for t in train if t["family"] == "rls"]
    out["rls_patches"] = rls_patch_report(sample(rls, 400, 0))
    return out

