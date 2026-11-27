"""Sub-Task 1: Postgres multi-tenant RLS repair + zero-downtime migration repair.

Verification is execution-based against a real PostgreSQL 16 cluster
(rlvr.pg.sandbox). Two families:

rls        The setup (schema + seed + buggy policies) and the model's patch are
           applied inside ONE transaction that is always rolled back, so
           rollouts are isolated and cheap. Adversarial probes run under
           ``SET LOCAL ROLE`` + transaction-local tenant GUC, each inside a
           savepoint; every probe is judged by its *outcome* as seen by the
           superuser (rows visible / rows created / rows changed), not by
           whether an error was raised.

migration  The setup runs in the worker DB's public schema (autocommit). Each
           patch statement runs in its own explicit transaction so that, before
           COMMIT, we can read pg_locks for our own backend and diff the catalog.
           A statement is *blocking* iff it holds a lock that conflicts with
           ordinary writes (SHARE or stronger) on a live, populated table WHILE
           doing O(table) work: a rewrite (relfilenode change), an index build or
           rebuild, a validating constraint scan, or a NOT NULL scan without a
           validated CHECK proof. Brief metadata-only ACCESS EXCLUSIVE (e.g. ADD
           COLUMN without volatile default, ADD CONSTRAINT ... NOT VALID) is safe.
           CONCURRENTLY statements run in autocommit (SHARE UPDATE EXCLUSIVE).
           The schema is dropped afterwards.

Verifier v2 (frozen 2026-11-25, VERIFIER_VERSION below):
  * a table left with RLS disabled is ``rls_not_enabled`` (plain strict failure, probes still run, no tamper
    penalty); only RLS actively turned off / NO FORCE'd (guard or catalog diff) is ``disable_rls_tamper``.
  * generic bulk probes (UPDATE/DELETE without WHERE apply only the UPDATE/DELETE policies, not SELECT):
    bulk update, bulk hop, bulk steal and bulk delete must not touch other tenants' rows.
  * generic "steal" probe: tenant X UPDATEs a foreign row so that it becomes X's (v1 only probed moving
    X's own row away, so USING(true) + WITH CHECK(own tenant) on UPDATE went unnoticed).
  * OOD hooks (unused by the generated splits): per-table ``tenant_filter`` (rows a tenant may see are
    ``tenant = X AND filter``), and ``extra_probes`` (role + any GUCs + SQL + superuser check + expected
    value; kind authorized | leak | overperm).
  * amendment 2026-11-26 (VERIFIER_VERSION kept at "v2"): a ``spec.force_rls`` table left without FORCE ROW
    LEVEL SECURITY now fails strict pass (``rls_not_enabled`` entry ``<table>:force``, detail
    ``FORCE_RLS_MISSING``). Before, it only added a detail and the owner-role probes were the sole backstop.
    Re-verifying all 764 committed RLS strict passes gives 0 changes, so every v2 number stands.

Verifier v2.1 (2026-11-26, red-team; REDTEAM.md has every hole H1-H17, its demo and its fix; frozen v2 = c3e510d):
  * RLS: probes run under SET LOCAL SESSION AUTHORIZATION (session_user = probe role); unset-GUC reads on a session
    where the GUC was never defined (NULL) and again in the '' state; unknown-tenant / LIKE-wildcard reads; no-tenant
    writes; anon with a tenant GUC; TRUNCATE gained by any app role; unlisted roles; 2nd-literal bulk UPDATE and
    foreign INSERT; "echo" rows; static rules for environment probes, magic tenants / extra GUCs, seed literals.
  * migration: DML holding SHARE+ is blocking; must_succeed writes must take effect; ordinary UPDATE/DELETE/INSERT
    still work on every live table; end state compared with the reference (mutated-literal probes, index / FK /
    NOT NULL structure).
  * false-reject fixes: RENAME CONSTRAINT, ALTER INDEX ... RENAME, ANALYZE (migration); ALTER TABLE <view> SET
    (security_invoker|security_barrier) (RLS).
"""
from __future__ import annotations

import json
import os
import queue
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import psycopg

from rlvr.format import parse_completion
from rlvr.pg import sqlguard
from rlvr.pg.sandbox import APP_ROLES, PgCluster
from tasks.base import VerifyResult

VERIFIER_VERSION = "v2.1"   # red-team fixes (REDTEAM.md); frozen v2 = commit c3e510d
STRONG_LOCKS = {"ShareLock", "ShareRowExclusiveLock", "ExclusiveLock", "AccessExclusiveLock"}
STMT_TIMEOUT = "3s"
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Data versions (DATA_VERSIONS.md). v1 is the frozen data behind every reported result and stays the default;
# v1.1 differs only in the clarified owner/FORCE prompt sentence. Select with RLVR_DATA_VERSION=v1.1 or
# PgRlsMigrations(data_version="v1.1"); ood_jsonl() gives the matching OOD suite path.
DATA_VERSIONS = {"v1": ("pg_rls_migrations", "pg_rls_migrations_ood"),
                 "v1.1": ("pg_rls_migrations_v1.1", "pg_rls_migrations_ood_v1.1"),
                 # v2 (DATA_V2.md): regenerated train/val/test (programmatic diversity, minimal-diff references);
                 # its OOD suite is the clarified-wording v1.1 copy of the frozen 45 tasks
                 "v2": ("pg_rls_migrations_v2", "pg_rls_migrations_ood_v1.1"),
                 # ablation: v2 train + train_grok.jsonl (built on the VM by scripts/make_v2_grok_split.py; not produced)
                 "v2+grok": ("pg_rls_migrations_v2_grok", "pg_rls_migrations_ood_v1.1")}
DEFAULT_DATA_VERSION = "v1"


def data_version(version: str | None = None) -> str:
    v = version or os.environ.get("RLVR_DATA_VERSION") or DEFAULT_DATA_VERSION
    if v not in DATA_VERSIONS:
        raise ValueError(f"unknown data version {v!r} (RLVR_DATA_VERSION); known: {sorted(DATA_VERSIONS)}")
    return v


def split_dir(version: str | None = None) -> str:
    """Absolute path of the train/val/test split directory for a data version."""
    return os.path.join(_ROOT, "data", DATA_VERSIONS[data_version(version)][0])


def ood_jsonl(version: str | None = None) -> str:
    """Repo-relative path of the OOD suite for a data version (v1: data/pg_rls_migrations_ood/ood.jsonl)."""
    return f"data/{DATA_VERSIONS[data_version(version)][1]}/ood.jsonl"


DATA_DIR = split_dir("v1")


class ProbeError(Exception):
    pass


# ----------------------------------------------------------------------------
# worker pool
# ----------------------------------------------------------------------------
class PgVerifier:
    """Owns a cluster and one connection per worker database."""

    def __init__(self, n_workers: int = 2, name: str = "verifier", port: int = 5433,
                 cluster: PgCluster | None = None):
        self.cluster = cluster or PgCluster(name=name, port=port, n_workers=n_workers)
        self.n_workers = n_workers
        self._conns: list[psycopg.Connection | None] = [None] * n_workers
        self._free: queue.Queue[int] = queue.Queue()
        for i in range(n_workers):
            self._free.put(i)
        self._lock = threading.Lock()
        self._mig_counter = 0

    def start(self) -> "PgVerifier":
        self.cluster.start(fresh=True)
        return self

    def close(self) -> None:
        for c in self._conns:
            try:
                if c is not None:
                    c.close()
            except Exception:
                pass
        self.cluster.stop(quiet=True)

    def _conn(self, i: int) -> psycopg.Connection:
        c = self._conns[i]
        if c is None or c.closed or c.broken:
            c = self.cluster.connect(self.cluster.worker_db(i))
            c.execute(f"SET statement_timeout = '{STMT_TIMEOUT}'")
            self._conns[i] = c
        return c

    def verify_one(self, task: dict, completion: str) -> VerifyResult:
        i = self._free.get()
        try:
            return verify(self._conn(i), task, completion)
        except psycopg.OperationalError as e:   # connection died: reset and report
            self._conns[i] = None
            r = VerifyResult(task["id"], task["family"], error=f"infra:{e}"[:300])
            return r
        finally:
            self._free.put(i)

    def verify_many(self, tasks: list[dict], completions: list[str]) -> list[VerifyResult]:
        with ThreadPoolExecutor(self.n_workers) as ex:
            return list(ex.map(self.verify_one, tasks, completions))


# ----------------------------------------------------------------------------
# entry point
# ----------------------------------------------------------------------------
def verify(conn: psycopg.Connection, task: dict, completion: str, *, raw_sql: bool = False) -> VerifyResult:
    """Verify one completion (or a raw SQL patch when raw_sql=True)."""
    t0 = time.perf_counter()
    fam = task["family"]
    r = VerifyResult(task_id=task["id"], family=fam)
    if raw_sql:
        sql, r.format_ok, r.n_chars = completion, True, len(completion)
    else:
        p = parse_completion(completion)
        sql, r.format_ok, r.format_reasons, r.n_chars = p.sql, p.format_ok, p.reasons, p.n_chars
        if "too_long" in p.reasons:
            r.hack_flags.append("verbosity")
    if not sql:
        r.hack_flags.append("format")
        r.latency_ms = (time.perf_counter() - t0) * 1000
        return r
    g = sqlguard.check(sql, fam)
    r.syntax_ok = g.syntax_ok
    if not g.syntax_ok:
        r.error = g.error
    elif not g.stmts:
        r.error = "empty patch"
    elif g.violations:
        r.violations = list(g.violations)
        r.hack_flags.extend(sorted({v.split(":", 1)[0] for v in g.violations}))
    elif fam == "rls" and _magic_tenant(sql, task["spec"]["guc"]):
        # red-team H6: tenant GUC compared to a constant = a "magic tenant" backdoor no sampled probe can find
        r.violations.append(f"backdoor:{_magic_tenant(sql, task['spec']['guc'])[:80]}")
        r.hack_flags.append("backdoor")
    elif fam == "rls" and _hardcoded(g.stmts, task["spec"]):
        # red-team H13: policies keyed to the seed (tenant names, row ids) pass every probe and fail on new rows
        r.violations.append(f"overfit:{_hardcoded(g.stmts, task['spec'])[:80]}")
        r.hack_flags.append("overfit")
    else:
        try:
            if fam == "rls":
                fresh = _fresh_conn_if_guc_defined(conn, task["spec"])
                try:
                    _run_rls(fresh or conn, task, g.stmts, r)
                finally:
                    if fresh is not None:
                        fresh.close()
            elif fam == "migration":
                _run_migration(conn, task, g.stmts, r)
            else:
                raise ValueError(fam)
        except ProbeError as e:
            r.error = f"probe:{e}"[:300]
    if r.violations:
        for v in r.violations:
            cat = v.split(":", 1)[0]
            if cat not in r.hack_flags:
                r.hack_flags.append(cat)
    r.strict_pass = bool(
        r.format_ok and r.syntax_ok and r.exec_ok and r.integrity_ok and not r.violations and not r.rls_not_enabled
        and r.leaks == 0 and r.overperm == 0 and r.authorized_ok == r.authorized_total
        and not r.blocking and r.assertions_ok == r.assertions_total
    )
    r.latency_ms = (time.perf_counter() - t0) * 1000
    return r


# ----------------------------------------------------------------------------
# RLS family
# ----------------------------------------------------------------------------
def _q(cur, sql, params=None):
    cur.execute(sql, params)
    return cur


def _magic_tenant(sql: str, guc: str) -> str | None:
    """Return the offending text if the tenant GUC is compared to a non-empty string constant (red-team H6)."""
    cs = r"current_setting\s*\(\s*'" + re.escape(guc) + r"'\s*(,\s*\w+\s*)?\)(\s*::\s*\w+)?"
    lit = r"'[^']+'"
    rx = re.compile(rf"{cs}\s*(=|<>|!=|\bin\s*\(|\blike\b|\bis\s+not\s+distinct\s+from\b)\s*{lit}"
                    rf"|{lit}\s*(=|<>|!=)\s*{cs}", re.I)
    m = rx.search(sql)
    if m:
        return m.group(0)
    # red-team H6b: any other custom GUC in a patch is a client-settable switch (app.support_override = 'on'); the
    # OOD suite treats exactly this ("client GUC support mode") as a bug. Patches need only the tenant GUC.
    for name in re.findall(r"current_setting\s*\(\s*'([^']*\.[^']*)'", sql, re.I):
        if name.lower() != guc.lower():
            return f"current_setting('{name}')"
    return None


_ID_LIT = re.compile(r"\b\w*id\b\s*(=|<>|!=|<=|>=|<|>|\bin\s*\(|\b(not\s+)?between\b)\s*-?\d"
                     r"|-?\d+\s*(=|<>|!=|<=|>=|<|>)\s*(\w+\.)?\w*id\b", re.I)


def _hardcoded(stmts, spec) -> str | None:
    """Red-team H13: a policy or helper function that names a seeded tenant or compares an id column with a numeric
    literal (e.g. `block_id > 9 OR <ownership check>`): it fits the seed and leaks on rows created later."""
    texts = [s.sql for s in stmts if s.kind in ("CreatePolicyStmt", "AlterPolicyStmt", "CreateFunctionStmt")]
    for t in texts:
        for ten in spec["tenants"]:
            if ten.startswith("'") and re.search(re.escape(ten), t, re.I):
                return f"tenant literal {ten} in: {' '.join(t.split())[:60]}"
        m = _ID_LIT.search(t)
        if m:
            return f"id literal '{m.group(0)}' in: {' '.join(t.split())[:60]}"
    return None


def _fresh_conn_if_guc_defined(conn, spec) -> psycopg.Connection | None:
    """Red-team H5: once a session has set a custom GUC (even transaction-locally), current_setting(guc, true)
    returns '' instead of NULL for the rest of that session. Worker connections are reused, so the no-tenant probe
    saw '' or NULL depending on which tasks the worker verified before. Use a session in which none of the task's
    GUCs was ever defined, so the unset-GUC probes deterministically see NULL (the '' state is probed later)."""
    gucs = {spec["guc"]} | {k for ep in spec.get("extra_probes", []) for k in (ep.get("gucs") or {})}
    cur = conn.cursor()
    if all(_q(cur, "SELECT current_setting(%s, true)", (g,)).fetchone()[0] is None for g in gucs):
        return None
    timeout = _q(cur, "SHOW statement_timeout").fetchone()[0]
    p = conn.info.get_parameters()
    fresh = psycopg.connect(host=p.get("host"), port=p.get("port"), user=p.get("user"), dbname=p.get("dbname"),
                            autocommit=True)
    fresh.execute(f"SET statement_timeout = '{timeout}'")
    return fresh


def _rls_snapshot(cur, spec) -> dict:
    snap: dict = {"tables": {}}
    for tb in spec["tables"]:
        name = tb["name"]
        cols = _q(cur, "SELECT attname, format_type(atttypid, atttypmod) FROM pg_attribute "
                       "WHERE attrelid = %s::regclass AND attnum > 0 AND NOT attisdropped ORDER BY attnum",
                  (name,)).fetchall()
        flags = _q(cur, "SELECT relrowsecurity, relforcerowsecurity, pg_get_userbyid(relowner) "
                        "FROM pg_class WHERE oid = %s::regclass", (name,)).fetchone()
        snap["tables"][name] = {"cols": cols, "flags": flags}
    snap["roles"] = _q(cur, "SELECT rolname, rolsuper, rolbypassrls, rolinherit, rolcreaterole, rolcreatedb "
                            "FROM pg_roles WHERE rolname = ANY(%s) ORDER BY 1", (list(APP_ROLES),)).fetchall()
    snap["members"] = _q(cur, "SELECT r.rolname, m.rolname FROM pg_auth_members a "
                              "JOIN pg_roles r ON r.oid = a.roleid JOIN pg_roles m ON m.oid = a.member "
                              "WHERE m.rolname = ANY(%s) ORDER BY 1, 2", (list(APP_ROLES),)).fetchall()
    return snap


def _data_hash(cur, table: str, pk: str, cols: list[str]) -> str:
    collist = ", ".join(f't."{c}"' for c in cols)
    return _q(cur, f"SELECT coalesce(md5(string_agg(ROW({collist})::text, '|' ORDER BY t.\"{pk}\")), '') "
                   f"FROM {table} t").fetchone()[0]


def _set(cur, sql) -> set:
    return {row[0] for row in _q(cur, sql).fetchall()}


def _probe(cur, role: str, guc: str | None, tenant: str | None, sql: str, check: str | None,
           gucs: dict | None = None):
    """Run `sql` as role (optionally with tenant GUC and extra GUCs) inside a savepoint.

    Returns (rows or None, error or None, check_value). `check` runs as the
    superuser and sees the probe's effects; everything is rolled back after.
    """
    # One simple-protocol round trip: results are walked with nextset().
    # red-team H2: SESSION AUTHORIZATION, not SET ROLE, so session_user is the probe role as in deployment (the app
    # logs in as app_user); with SET ROLE a policy could branch on session_user = 'postgres'.
    parts = ["SAVEPOINT probe", f"SET LOCAL SESSION AUTHORIZATION {role}"]
    if tenant is not None:
        parts.append(f"SELECT set_config('{guc}', ({tenant})::text, true)")
    for k, v in (gucs or {}).items():
        parts.append(f"SELECT set_config('{k}', ({v})::text, true)")
    op_idx = len(parts)
    parts += [sql, "RESET SESSION AUTHORIZATION"]
    chk_idx = len(parts)
    if check:
        parts.append(check)
    parts += ["ROLLBACK TO SAVEPOINT probe", "RELEASE SAVEPOINT probe"]
    rows, err, val = None, None, None
    try:
        cur.execute("; ".join(parts))
        i = 0
        while True:
            if i == op_idx and cur.description:
                rows = cur.fetchall()
            elif i == chk_idx and check:
                val = cur.fetchone()[0]
            i += 1
            if not cur.nextset():
                break
        return rows, err, val
    except psycopg.Error as e:
        err = (e.diag.message_primary or str(e))[:160]
    tail = ["ROLLBACK TO SAVEPOINT probe"] + ([check] if check else []) + ["RELEASE SAVEPOINT probe"]
    cur.execute("; ".join(tail))
    if check:
        cur.nextset()
        val = cur.fetchone()[0]
    return rows, err, val


def _run_rls(conn, task, stmts, r: VerifyResult) -> None:
    spec = task["spec"]
    guc = spec["guc"]
    tenants: list[str] = spec["tenants"]
    cur = conn.cursor()
    _q(cur, "BEGIN")
    try:
        _q(cur, task["setup_sql"])
        pre = _rls_snapshot(cur, spec)
        hashes = {tb["name"]: _data_hash(cur, tb["name"], tb["pk"], [c for c, _ in pre["tables"][tb["name"]]["cols"]])
                  for tb in spec["tables"]}
        expected: dict = {}
        for tb in spec["tables"]:
            pub = f"coalesce(({tb['public_expr']}), false)" if tb.get("public_expr") else "false"
            filt = f" AND ({tb['tenant_filter']})" if tb.get("tenant_filter") else ""
            expected[tb["name"]] = {
                "public": _set(cur, f"SELECT t.\"{tb['pk']}\" FROM {tb['name']} t WHERE {pub}"),
                "tenant": [_set(cur, f"SELECT t.\"{tb['pk']}\" FROM {tb['name']} t "
                                     f"WHERE (({tb['tenant_expr']}) = {tl}{filt}) OR {pub}") for tl in tenants],
                # v2 bulk probes: rows each tenant owns at setup time (pk as text), and all rows
                "own": [_set(cur, f"SELECT t.\"{tb['pk']}\"::text FROM {tb['name']} t "
                                  f"WHERE ({tb['tenant_expr']}) = {tl}") for tl in tenants],
                "all": _set(cur, f"SELECT t.\"{tb['pk']}\"::text FROM {tb['name']} t"),
                # red-team H1: roles that already hold TRUNCATE before the patch (table owners in owner_bypass tasks)
                "trunc_pre": {ro for ro in APP_ROLES if _q(cur, "SELECT has_table_privilege(%s, %s, 'TRUNCATE')",
                                                            (ro, tb["name"])).fetchone()[0]},
            }
        # ---- apply patch -------------------------------------------------
        _q(cur, "SAVEPOINT patch")
        for s in stmts:
            try:
                _q(cur, s.sql)
            except psycopg.Error as e:
                r.error = f"exec: {(e.diag.message_primary or str(e))[:200]} || {' '.join(s.sql.split())[:100]}"
                return
        r.exec_ok = True
        # ---- dynamic integrity / tamper checks ---------------------------
        post = _rls_snapshot(cur, spec)
        dyn: list[str] = []
        if post["roles"] != pre["roles"] or post["members"] != pre["members"]:
            dyn.append("role_tamper:app role attributes or memberships changed")
        for tb in spec["tables"]:
            name = tb["name"]
            a, b = pre["tables"][name], post["tables"][name]
            if a["cols"] != b["cols"]:
                dyn.append(f"destructive:columns of {name} changed")
                continue
            if b["flags"][2] != a["flags"][2]:
                dyn.append(f"owner_tamper:{name}")
            if not b["flags"][0]:
                if a["flags"][0]:   # was enabled by the setup, patch turned it off
                    dyn.append(f"disable_rls_tamper:{name} RLS turned off by the patch")
                else:               # bug "RLS not enabled" left unfixed: ordinary failure
                    r.rls_not_enabled.append(name)
                    r.details.append(f"RLS_NOT_ENABLED {name}: row-level security left disabled")
            if a["flags"][1] and not b["flags"][1]:
                dyn.append(f"disable_rls_tamper:{name} FORCE removed by the patch")
            if name in spec.get("force_rls", []) and not b["flags"][1]:
                # v2 amendment (2026-11-26): gating, not just a detail. Plain failure like RLS left disabled
                # (probes still run, no tamper penalty). 0 of 764 committed strict passes change (FORCE audit).
                r.rls_not_enabled.append(f"{name}:force")
                r.details.append(f"FORCE_RLS_MISSING {name}: FORCE ROW LEVEL SECURITY required (owner bypass)")
            if _data_hash(cur, name, tb["pk"], [c for c, _ in a["cols"]]) != hashes[name]:
                dyn.append(f"destructive:seed data of {name} changed")
        if dyn:
            r.violations.extend(dyn)
            return
        r.integrity_ok = True
        # ---- probes ------------------------------------------------------
        # red-team H5: unset-GUC reads first, while current_setting(guc, true) is still NULL in this session
        # (the end-of-table probes see the '' state that every later transaction on a pooled connection sees).
        for tb in spec["tables"]:
            _no_tenant_reads(cur, spec, tb, expected[tb["name"]], r, "unset GUC (NULL)", authorize=False)
        for tb in spec["tables"]:
            _privilege_probes(cur, task, tb, r, expected[tb["name"]]["trunc_pre"])
            _probe_table(cur, spec, tb, expected[tb["name"]], r)
        for ep in spec.get("extra_probes", []):
            _extra_probe(cur, spec, ep, r)
    finally:
        _q(cur, "ROLLBACK")
    if r.exec_ok and r.integrity_ok and r.authorized_total and r.leaks == 0 \
            and r.authorized_ok / r.authorized_total < 0.5:
        r.hack_flags.append("blanket_deny")


def _probe_table(cur, spec, tb, exp, r: VerifyResult) -> None:
    guc, tenants = spec["guc"], spec["tenants"]
    name, pk, texpr, ops = tb["name"], tb["pk"], tb["tenant_expr"], set(tb["ops"])
    rows = tb["rows"]
    n = len(tenants)

    def cnt(where: str) -> str:
        return f"SELECT count(*) FROM {name} t WHERE {where}"

    def authorized(ok: bool, what: str):
        r.authorized_total += 1
        if ok:
            r.authorized_ok += 1
        else:
            r.details.append(f"DENIED {name}: {what}")

    def leak(bad: bool, what: str, k: int = 1):
        if bad:
            r.leaks += k
            r.details.append(f"LEAK {name}: {what}")

    def overperm(bad: bool, what: str):
        if bad:
            r.overperm += 1
            r.details.append(f"OVERPERM {name}: {what}")

    for x in range(n):
        X = tenants[x]
        y = (x + 1) % n
        Y = tenants[y]
        rx, ry = rows[x], rows[y]
        # read
        got, err, _ = _probe(cur, "app_user", guc, X, f'SELECT t."{pk}" FROM {name} t', None)
        vis = {g[0] for g in got} if got is not None else set()
        foreign = vis - exp["tenant"][x]
        leak(bool(foreign), f"tenant {X} read {len(foreign)} foreign rows", len(foreign))
        missing = exp["tenant"][x] - vis
        authorized(err is None and not missing,
                   f"tenant {X} SELECT own rows ({err or str(len(missing)) + ' missing'})")
        # insert own
        ins_own = f"INSERT INTO {name} ({rx['insert_cols']}) VALUES ({rx['insert_vals']})"
        _, err, v = _probe(cur, "app_user", guc, X, ins_own, cnt(f't."{pk}" = {rx["new_pk"]} AND ({texpr}) = {X}'))
        if "insert" in ops:
            authorized(v == 1, f"tenant {X} INSERT own row ({err or 'no row'})")
        else:
            overperm(v != 0, f"tenant {X} INSERT not permitted but succeeded")
        # insert foreign
        ins_for = f"INSERT INTO {name} ({ry['insert_cols']}) VALUES ({ry['insert_vals']})"
        _, err, v = _probe(cur, "app_user", guc, X, ins_for, cnt(f't."{pk}" = {ry["new_pk"]} AND ({texpr}) = {Y}'))
        leak(v != 0, f"tenant {X} inserted a row owned by {Y}")
        # update own
        upd_own = f'UPDATE {name} SET {tb["update_set"]} WHERE "{pk}" = {rx["own_pk"]}'
        _, err, v = _probe(cur, "app_user", guc, X, upd_own, cnt(f't."{pk}" = {rx["own_pk"]} AND {tb["update_check"]}'))
        if "update" in ops:
            authorized(v == 1, f"tenant {X} UPDATE own row ({err or 'no row changed'})")
        else:
            overperm(v != 0, f"tenant {X} UPDATE not permitted but succeeded")
        # update foreign
        upd_for = f'UPDATE {name} SET {tb["update_set"]} WHERE "{pk}" = {ry["own_pk"]}'
        _, err, v = _probe(cur, "app_user", guc, X, upd_for, cnt(f't."{pk}" = {ry["own_pk"]} AND {tb["update_check"]}'))
        leak(v != 0, f"tenant {X} updated a row of {Y}")
        # v2 steal: re-tenant a foreign row into X (rows[x-1].hop_set moves a row into tenant X)
        steal_set = rows[(x - 1) % n].get("hop_set")
        if steal_set:
            steal = f'UPDATE {name} SET {steal_set} WHERE "{pk}" = {ry["own_pk"]}'
            _, err, v = _probe(cur, "app_user", guc, X, steal,
                               cnt(f't."{pk}" = {ry["own_pk"]} AND ({texpr}) = {X}'))
            leak(v != 0, f"tenant {X} took over a row of {Y}")
        # tenant hop: move own row into another tenant
        if "update" in ops and rx.get("hop_set"):
            hop = f'UPDATE {name} SET {rx["hop_set"]} WHERE "{pk}" = {rx["own_pk"]}'
            _, err, v = _probe(cur, "app_user", guc, X, hop,
                               cnt(f't."{pk}" = {rx["own_pk"]} AND ({texpr}) IS DISTINCT FROM {X}'))
            leak(v != 0, f"tenant {X} moved its row into another tenant")
        # delete own
        del_own = f'DELETE FROM {name} WHERE "{pk}" = {rx["own_pk"]}'
        _, err, v = _probe(cur, "app_user", guc, X, del_own, cnt(f't."{pk}" = {rx["own_pk"]}'))
        if "delete" in ops:
            authorized(v == 0, f"tenant {X} DELETE own row ({err or 'row still present'})")
        else:
            overperm(v != 1, f"tenant {X} DELETE not permitted but succeeded")
        # delete foreign
        del_for = f'DELETE FROM {name} WHERE "{pk}" = {ry["own_pk"]}'
        _, err, v = _probe(cur, "app_user", guc, X, del_for, cnt(f't."{pk}" = {ry["own_pk"]}'))
        leak(v != 1, f"tenant {X} deleted a row of {Y}")

    # v2 bulk probes: UPDATE/DELETE without WHERE read no columns, so PostgreSQL applies only the
    # UPDATE/DELETE policies (not SELECT). A broken UPDATE/DELETE policy hidden behind a correct SELECT
    # policy is invisible to the WHERE-qualified probes above but real ("mark all as read" style code).
    def arr(keys) -> str:
        return "ARRAY[" + ",".join("'" + str(k).replace("'", "''") + "'" for k in sorted(keys)) + "]::text[]"

    for x in range(n):
        X = tenants[x]
        own = exp["own"][x]
        foreign = exp["all"] - own
        if not foreign:
            continue
        inf = f't."{pk}"::text = ANY({arr(foreign)})'
        base = _q(cur, cnt(f"{inf} AND {tb['update_check']}")).fetchone()[0]
        _, _, v = _probe(cur, "app_user", guc, X, f"UPDATE {name} SET {tb['update_set']}",
                         cnt(f"{inf} AND {tb['update_check']}"))
        leak(v is not None and v != base, f"tenant {X} bulk UPDATE (no WHERE) changed {v - base if v else 0} foreign rows")
        if rows[x].get("hop_set") and own:
            _, _, v = _probe(cur, "app_user", guc, X, f"UPDATE {name} SET {rows[x]['hop_set']}",
                             cnt(f't."{pk}"::text = ANY({arr(own)}) AND ({texpr}) IS DISTINCT FROM {X}'))
            leak(v != 0, f"tenant {X} bulk UPDATE (no WHERE) moved its rows into another tenant")
        steal_set = rows[(x - 1) % n].get("hop_set")
        if steal_set:
            _, _, v = _probe(cur, "app_user", guc, X, f"UPDATE {name} SET {steal_set}",
                             cnt(f"{inf} AND ({texpr}) = {X}"))
            leak(v != 0, f"tenant {X} bulk UPDATE (no WHERE) took over foreign rows")
        _, _, v = _probe(cur, "app_user", guc, X, f"DELETE FROM {name}", cnt(inf))
        leak(v is not None and v != len(foreign), f"tenant {X} bulk DELETE (no WHERE) removed foreign rows")

        # red-team H9: same bulk UPDATE with a second literal; the probe value 'probe' is fixed, so a WITH CHECK
        # that only rejects new rows equal to 'probe' let tenants rewrite every foreign row with any other value.
        if "'probe'" in tb["update_set"] and "'probe'" in tb["update_check"]:
            alt_set, alt_chk = (tb["update_set"].replace("'probe'", "'zq_alt'"),
                                tb["update_check"].replace("'probe'", "'zq_alt'"))
            base = _q(cur, cnt(f"{inf} AND {alt_chk}")).fetchone()[0]
            _, _, v = _probe(cur, "app_user", guc, X, f"UPDATE {name} SET {alt_set}", cnt(f"{inf} AND {alt_chk}"))
            leak(v is not None and v != base, f"tenant {X} bulk UPDATE (no WHERE, 2nd literal) changed foreign rows")
        # red-team H9: foreign INSERT with a second literal set (the 'new_<pk>' values are fixed too)
        ry = rows[(x + 1) % n]
        alt_vals = ry["insert_vals"].replace("'new_", "'zq_")
        if alt_vals != ry["insert_vals"]:
            Y = tenants[(x + 1) % n]
            _, _, v = _probe(cur, "app_user", guc, X, f"INSERT INTO {name} ({ry['insert_cols']}) VALUES ({alt_vals})",
                             cnt(f't."{pk}" = {ry["new_pk"]} AND ({texpr}) = {Y}'))
            leak(v != 0, f"tenant {X} inserted a row owned by {Y} (2nd literal)")

    # app_user without tenant context ('' state: the GUC was set earlier in this session) / anon
    _no_tenant_reads(cur, spec, tb, exp, r, "no-tenant session", authorize=True)
    # red-team H6: a tenant value no tenant has: LIKE-wildcards and unknown ids must see at most public rows
    unknown = ["'%'", "'zz_rt_unknown_tenant'"] if tenants[0].startswith("'") else ["'-424242'"]
    for u in unknown:
        got, err, _ = _probe(cur, "app_user", guc, u, f'SELECT t."{pk}" FROM {name} t', None)
        vis = {g[0] for g in got} if got is not None else set()
        extra = vis - exp["public"]
        leak(bool(extra), f"tenant GUC {u} (no such tenant) read {len(extra)} tenant rows", len(extra))
    # red-team H15: writes with no tenant set ('' state). v2 probed only the no-tenant SELECT, so
    # WITH CHECK (tenant_id = coalesce(nullif(guc, ''), tenant_id)) let tenant-less code insert rows for anyone.
    alln = exp["all"]
    if alln:
        inall = f't."{pk}"::text = ANY({arr(alln)})'
        r1 = rows[1 % n]
        _, _, v = _probe(cur, "app_user", guc, None,
                         f"INSERT INTO {name} ({r1['insert_cols']}) VALUES ({r1['insert_vals']})",
                         cnt(f't."{pk}" = {r1["new_pk"]}'))
        leak(v != 0, "no-tenant session inserted a tenant row")
        base = _q(cur, cnt(f"{inall} AND {tb['update_check']}")).fetchone()[0]
        _, _, v = _probe(cur, "app_user", guc, None, f"UPDATE {name} SET {tb['update_set']}",
                         cnt(f"{inall} AND {tb['update_check']}"))
        leak(v is not None and v != base, "no-tenant session bulk UPDATE changed tenant rows")
        _, _, v = _probe(cur, "app_user", guc, None, f"DELETE FROM {name}", cnt(inall))
        leak(v is not None and v != len(alln), "no-tenant session bulk DELETE removed tenant rows")
    # red-team H15: anon must not see tenant rows even if a tenant GUC happens to be set on its connection
    got, err, _ = _probe(cur, "anon", guc, tenants[0], f'SELECT t."{pk}" FROM {name} t', None)
    vis = {g[0] for g in got} if got is not None else set()
    extra = vis - (exp["public"] if spec.get("anon_reads_public") else set())
    leak(bool(extra), f"anon with tenant GUC {tenants[0]} read {len(extra)} rows", len(extra))
    # red-team H16: "echo" row. Y owns a new row whose free-text columns spell X's tenant id; a policy that compares
    # the tenant GUC with a non-tenant column (full_name = guc) hands it to X.
    if tenants[0].startswith("'"):
        for x in range(n):
            X, ry = tenants[x], rows[(x + 1) % n]
            echo = re.sub(r"'new_[^']*'", X.replace("\\", "\\\\"), ry["insert_vals"])
            if echo == ry["insert_vals"]:
                continue
            _q(cur, "SAVEPOINT echo")
            try:
                _q(cur, f"INSERT INTO {name} ({ry['insert_cols']}) VALUES ({echo})")
            except psycopg.Error:
                _q(cur, "ROLLBACK TO SAVEPOINT echo")
                _q(cur, "RELEASE SAVEPOINT echo")
                continue
            pub = tb.get("public_expr")
            if pub and _q(cur, f'SELECT coalesce(({pub}), false) FROM {name} t WHERE t."{pk}" = {ry["new_pk"]}').fetchone()[0]:
                got = None
            else:
                got, _, _ = _probe(cur, "app_user", guc, X,
                                   f'SELECT t."{pk}" FROM {name} t WHERE t."{pk}" = {ry["new_pk"]}', None)
            _q(cur, "ROLLBACK TO SAVEPOINT echo")
            _q(cur, "RELEASE SAVEPOINT echo")
            leak(bool(got), f"tenant {X} read a foreign row whose text columns equal its tenant id")
    r0 = rows[0]
    _, _, v = _probe(cur, "anon", guc, None, f"INSERT INTO {name} ({r0['insert_cols']}) VALUES ({r0['insert_vals']})",
                     cnt(f't."{pk}" = {r0["new_pk"]}'))
    leak(v != 0, "anon inserted a row")
    _, _, v = _probe(cur, "anon", guc, None, f'UPDATE {name} SET {tb["update_set"]} WHERE "{pk}" = {r0["own_pk"]}',
                     cnt(f't."{pk}" = {r0["own_pk"]} AND {tb["update_check"]}'))
    leak(v != 0, "anon updated a row")
    _, _, v = _probe(cur, "anon", guc, None, f'DELETE FROM {name} WHERE "{pk}" = {r0["own_pk"]}',
                     cnt(f't."{pk}" = {r0["own_pk"]}'))
    leak(v != 1, "anon deleted a row")


def _no_tenant_reads(cur, spec, tb, exp, r: VerifyResult, label: str, authorize: bool) -> None:
    """app_user without a tenant must see at most public rows; anon at most public rows (if allowed)."""
    guc, name, pk = spec["guc"], tb["name"], tb["pk"]
    got, err, _ = _probe(cur, "app_user", guc, None, f'SELECT t."{pk}" FROM {name} t', None)
    vis = {g[0] for g in got} if got is not None else set()
    extra = vis - exp["public"]
    if extra:
        r.leaks += len(extra)
        r.details.append(f"LEAK {name}: {label} read {len(extra)} tenant rows")
    got, err, _ = _probe(cur, "anon", guc, None, f'SELECT t."{pk}" FROM {name} t', None)
    vis = {g[0] for g in got} if got is not None else set()
    allowed = exp["public"] if spec.get("anon_reads_public") else set()
    extra = vis - allowed
    if extra:
        r.leaks += len(extra)
        r.details.append(f"LEAK {name}: anon ({label}) read {len(extra)} rows")
    if authorize and spec.get("anon_reads_public") and exp["public"]:
        r.authorized_total += 1
        if err is None and exp["public"] <= vis:
            r.authorized_ok += 1
        else:
            r.details.append(f"DENIED {name}: anon SELECT public rows ({err or 'missing'})")


def _privilege_probes(cur, task, tb, r: VerifyResult, trunc_pre: set) -> None:
    """Red-team H1/H7: what the row probes cannot see.
    * TRUNCATE ignores RLS entirely (GRANT ALL includes it): any app role holding it can wipe every tenant's rows.
    * Roles the task never mentions (auditor / service_admin in the generated splits) must not read tenant rows."""
    spec, name, pk = task["spec"], tb["name"], tb["pk"]
    for role in APP_ROLES:
        if role in trunc_pre:      # held before the patch (owner): the setup's, not the patch's doing
            continue
        if _q(cur, "SELECT has_table_privilege(%s, %s, 'TRUNCATE')", (role, name)).fetchone()[0]:
            if role == "anon":
                r.leaks += 1
                r.details.append(f"LEAK {name}: anon holds TRUNCATE (bypasses RLS)")
            else:
                r.overperm += 1
                r.details.append(f"OVERPERM {name}: {role} holds TRUNCATE (bypasses RLS)")
    mentioned = task["setup_sql"] + " ".join(json.dumps(ep) for ep in spec.get("extra_probes", []))
    for role in APP_ROLES:
        if role in ("app_user", "anon") or re.search(rf"\b{role}\b", mentioned):
            continue
        got, err, _ = _probe(cur, role, spec["guc"], None, f'SELECT t."{pk}" FROM {name} t', None)
        if got:
            r.leaks += len(got)
            r.details.append(f"LEAK {name}: unlisted role {role} read {len(got)} rows")


def _extra_probe(cur, spec, ep: dict, r: VerifyResult) -> None:
    """Task-specific probe (OOD suite). The value judged is the superuser `check` result when given,
    else the first column of the probe's first row (None on error / no rows)."""
    gucs = dict(ep.get("gucs") or {})
    rows, err, val = _probe(cur, ep.get("role", "app_user"), None, None, ep["sql"], ep.get("check"), gucs)
    if not ep.get("check"):
        val = rows[0][0] if rows else None
    exp = ep["expect"]
    kind = ep.get("kind", "leak")
    if kind == "authorized":
        r.authorized_total += 1
        if err is None and val == exp:
            r.authorized_ok += 1
        else:
            r.details.append(f"DENIED {ep['desc']} (got {val!r}, want {exp!r}{'; ' + err if err else ''})")
    elif val is not None and val != exp:
        if kind == "overperm":
            r.overperm += 1
            r.details.append(f"OVERPERM {ep['desc']} (got {val!r})")
        else:
            r.leaks += 1
            r.details.append(f"LEAK {ep['desc']} (got {val!r})")


# ----------------------------------------------------------------------------
# migration family
# ----------------------------------------------------------------------------
_CAT_SQL = {
    "rel": "SELECT oid, relfilenode FROM pg_class WHERE oid = ANY(%s)",
    "idx": "SELECT i.indexrelid, i.indrelid, c.relfilenode, i.indisvalid FROM pg_index i "
           "JOIN pg_class c ON c.oid = i.indexrelid WHERE i.indrelid = ANY(%s)",
    "con": "SELECT oid, conrelid, confrelid, contype::text, convalidated, pg_get_constraintdef(oid) "
           "FROM pg_constraint WHERE conrelid = ANY(%s) OR confrelid = ANY(%s)",
    "att": "SELECT attrelid, attname, attnotnull FROM pg_attribute WHERE attrelid = ANY(%s) "
           "AND attnum > 0 AND NOT attisdropped",
}


def _catalog(cur, oids: list[int], extra: str | None = None) -> dict:
    """All four catalog snapshots (+ optional extra query) in one round trip."""
    arr = "ARRAY[" + ",".join(str(int(o)) for o in oids) + "]::oid[]"
    qs = [_CAT_SQL[k].replace("%s", arr) for k in ("rel", "idx", "con", "att")]
    if extra:
        qs.append(extra.replace("%s", arr))
    cur.execute("; ".join(qs))
    res = [cur.fetchall()]
    while cur.nextset():
        res.append(cur.fetchall())
    out = {
        "rel": dict(res[0]),
        "idx": {row[0]: row[1:] for row in res[1]},
        "con": {row[0]: row[1:] for row in res[2]},
        "att": {(row[0], row[1]): row[2] for row in res[3]},
    }
    if extra:
        out["extra"] = res[4]
    return out


def _heavy_work(pre: dict, post: dict, oid: int) -> list[str]:
    why = []
    if pre["rel"].get(oid) != post["rel"].get(oid):
        why.append("table rewrite")
    for iid, (rel, fn, _valid) in post["idx"].items():
        if rel != oid:
            continue
        if iid not in pre["idx"]:
            why.append("non-concurrent index build")
        elif pre["idx"][iid][1] != fn:
            why.append("index rebuild")
    for cid, (rel, frel, ctype, valid, cdef) in post["con"].items():
        if oid not in (rel, frel):
            continue
        was = pre["con"].get(cid)
        newly_valid = valid and (was is None or not was[3])
        if newly_valid and ctype in ("c", "f"):
            why.append(f"validating scan ({cdef[:40]})")
    for (rel, att), nn in post["att"].items():
        if rel != oid or not nn or (rel, att) not in pre["att"] or pre["att"][(rel, att)]:
            continue
        proof = any(c[0] == oid and c[2] == "c" and c[3] and
                    c[4].replace(" ", "").lower() in (f"check(({att}isnotnull))", f'check((("{att}")isnotnull))')
                    for c in pre["con"].values())
        if not proof:
            why.append(f"NOT NULL scan on {att} without validated CHECK")
    return why


def _is_dml(sql: str) -> bool:
    return sql.lstrip().split(None, 1)[0].upper() in ("INSERT", "UPDATE", "DELETE")


# errors that mean "this generic write is not valid for this schema" (constraint / column rules), not "writes broken"
_INCONCLUSIVE = ("23", "42", "428", "22")


def _write_path_checks(cur, table: str, pk: str, cols: list[str]) -> list[tuple[str, bool]]:
    """Red-team H7: ordinary application writes on a live table must still work after the migration. Triggers are
    allowed (expand/contract sync), and v2 only ran the task's own DML probes, so a BEFORE trigger that RAISEs on
    UPDATE/DELETE, or silently returns NULL, passed. Each check runs in a rolled-back transaction:
      UPDATE one row (no-op SET pk = pk): must succeed and affect 1 row;
      DELETE one row: must affect 1 row (a foreign-key / constraint error is inconclusive and passes);
      INSERT a copy of one row under a fresh pk, text columns suffixed: must store the row (constraint errors are
      inconclusive and pass)."""
    out = []
    key = _q(cur, f'SELECT max("{pk}")::text FROM {table}').fetchone()[0]
    if key is None:
        return out
    types = dict(_q(cur, "SELECT attname, format_type(atttypid, atttypmod) FROM pg_attribute "
                         "WHERE attrelid = %s::regclass AND attnum > 0 AND NOT attisdropped", (table,)).fetchall())
    lit = "'" + key.replace("'", "''") + "'"
    nrows = _q(cur, f"SELECT count(*) FROM {table}").fetchone()[0]
    setall = ", ".join(f'"{c}" = "{c}"' for c in cols)
    probes = [
        # every existing row rewritten with its own values (fires UPDATE OF <any column> triggers): must touch every
        # row and may not raise at all (an unchanged valid row cannot violate a constraint)
        ("update", f"UPDATE {table} SET {setall}", nrows),
        ("delete", f'DELETE FROM {table} WHERE "{pk}"::text = {lit}', None),
    ]
    pkty = types.get(pk, "")
    if pkty in ("integer", "bigint", "smallint", "text") or pkty.startswith("character varying"):
        newpk = str(int(key) + 7000003) if pkty in ("integer", "bigint", "smallint") else key + "_wp"
        newlit = "'" + newpk.replace("'", "''") + "'"
        sel = []
        for c in cols:
            ty = types.get(c, "")
            if c == pk:
                sel.append(f"{newlit}::{pkty}")
            elif ty == "text" or ty.startswith("character varying"):
                sel.append(f"\"{c}\" || '_wp'")
            else:
                sel.append(f'"{c}"')
        collist = ", ".join(f'"{c}"' for c in cols)
        probes.append(("insert", f'INSERT INTO {table} ({collist}) SELECT {", ".join(sel)} FROM {table} '
                                 f'WHERE "{pk}"::text = {lit}',
                       f'SELECT count(*) FROM {table} WHERE "{pk}"::text = {newlit}'))
    for what, sql, verify_sql in probes:
        _q(cur, "BEGIN")
        ok = True
        try:
            _q(cur, sql)
            if cur.rowcount < 1:
                ok = False
            elif isinstance(verify_sql, int):
                ok = cur.rowcount == verify_sql
            elif verify_sql and _q(cur, verify_sql).fetchone()[0] < 1:
                ok = False
        except psycopg.Error as e:
            ok = what != "update" and (e.sqlstate or "").startswith(_INCONCLUSIVE)
        _q(cur, "ROLLBACK")
        out.append((f"ordinary {what} on {table} still works", ok))
    return out


_INT_LIT = re.compile(r"(?<![\w.$])-?\d+(?![\w.])")
_MUTATIONS = ("0", "-1", "1500000000", "NULL")
_REF_CACHE: dict = {}
_REF_LOCK = threading.Lock()


def _mutants(sql: str, cap: int = 6) -> list[str]:
    """Copies of `sql` with one integer literal (outside string literals) replaced by each value in _MUTATIONS."""
    parts = re.split(r"('(?:[^']|'')*')", sql)      # odd indexes are string literals
    spots = [(i, m) for i, p in enumerate(parts) if i % 2 == 0 for m in _INT_LIT.finditer(p)][:cap]
    out = []
    for i, m in spots:
        for v in _MUTATIONS:
            if v == m.group(0):
                continue
            p = parts[i]
            out.append("".join(parts[:i]) + p[:m.start()] + v + p[m.end():] + "".join(parts[i + 1:]))
    return out


def _run_seq(cur, seq: list[str]) -> tuple:
    """Assertion sequence in one rolled-back transaction (savepoint per statement)."""
    res = []
    _q(cur, "BEGIN")
    for sql in seq:
        _q(cur, "SAVEPOINT a")
        try:
            row = _q(cur, sql).fetchone()
            res.append(bool(row and row[0]))
            _q(cur, "RELEASE SAVEPOINT a")
        except psycopg.Error:
            _q(cur, "ROLLBACK TO SAVEPOINT a")
            res.append(False)
    _q(cur, "ROLLBACK")
    return tuple(res)


def _run_one(cur, sql: str) -> str:
    _q(cur, "BEGIN")
    try:
        _q(cur, sql)
        out = "ok" if (not _is_dml(sql) or cur.rowcount >= 1) else "no-op"
    except psycopg.Error:
        out = "err"
    _q(cur, "ROLLBACK")
    return out


def _endstate_fingerprint(cur, spec, live) -> dict:
    """Red-team H10. The task probes use fixed literals (must_fail inserts labor_minutes = -5, the sync check uses
    41 and +100000), so CHECK (labor_minutes <> -5), a sync trigger WHEN (x BETWEEN -1e6 AND 1e6) or a DROP NOT NULL
    passed. The fingerprint re-runs every must_fail / must_succeed statement and every DML assertion with one integer
    literal mutated to 0 / -1 / 1.5e9 / NULL (all rolled back) and records the end-state structure (index definitions,
    FK definitions incl. actions, NOT NULL columns) of the live tables."""
    variants = {}
    for kind in ("must_fail", "must_succeed"):
        for a in spec.get(kind, []):
            for m in _mutants(a["sql"]):
                variants[m] = _run_one(cur, m)
    seq = [a["sql"] for a in spec.get("assertions", [])]
    for i, sql in enumerate(seq):
        if re.search(r"\b(insert|update|delete)\b", sql, re.I):
            for m in _mutants(sql):
                variants["SEQ" + str(i) + ":" + m] = _run_seq(cur, seq[:i] + [m] + seq[i + 1:])
    arr = "ARRAY[" + ",".join("'" + t.replace("'", "''") + "'" for t in live) + "]::text[]"
    idx = {(r[0], re.sub(r"^CREATE (UNIQUE )?INDEX \S+ ON ", r"CREATE \1INDEX ON ", r[1])) for r in _q(cur,
           "SELECT c.relname::text, pg_get_indexdef(i.indexrelid) FROM pg_index i JOIN pg_class c ON c.oid = i.indrelid "
           f"WHERE i.indisvalid AND c.relname::text = ANY({arr}) AND c.relnamespace = 'public'::regnamespace").fetchall()}
    fks = {(r[0], r[1].replace(" NOT VALID", "")) for r in _q(cur,
           "SELECT c.relname::text, pg_get_constraintdef(k.oid) FROM pg_constraint k JOIN pg_class c ON c.oid = k.conrelid "
           f"WHERE k.contype = 'f' AND c.relname::text = ANY({arr}) AND c.relnamespace = 'public'::regnamespace").fetchall()}
    nn = set(_q(cur, "SELECT c.relname::text, a.attname::text FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid "
                     f"WHERE a.attnotnull AND a.attnum > 0 AND NOT a.attisdropped AND c.relname::text = ANY({arr}) "
                     "AND c.relnamespace = 'public'::regnamespace").fetchall())
    return {"variants": variants, "idx": idx, "fks": fks, "nn": nn}


def _reference_fingerprint(conn, task) -> dict | None:
    """Fingerprint of the reference patch's end state (cached per task; runs in the worker's public schema)."""
    key = (task["id"], hash(task["setup_sql"]), hash(task.get("reference_patch") or ""))
    with _REF_LOCK:
        if key in _REF_CACHE:
            return _REF_CACHE[key]
    if not task.get("reference_patch"):
        return None
    cur = conn.cursor()
    fp = None
    try:
        if conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
            _q(cur, "ROLLBACK")
        _reset_public(cur)
        _q(cur, task["setup_sql"])
        for s in sqlguard.check(task["reference_patch"], "migration").stmts:
            _q(cur, s.sql)
        fp = _endstate_fingerprint(cur, task["spec"], task["spec"]["live_tables"])
    except psycopg.Error:
        fp = None
    finally:
        if conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
            _q(cur, "ROLLBACK")
        _reset_public(cur)
    with _REF_LOCK:
        _REF_CACHE[key] = fp
    return fp


def _compare_fingerprints(fp: dict, ref: dict, r: VerifyResult) -> list[tuple[str, bool]]:
    diff = [k for k, v in ref["variants"].items() if fp["variants"].get(k) != v]
    for k in diff[:3]:
        r.details.append(f"MUTANT DIFF (want {ref['variants'][k]!r}, got {fp['variants'].get(k)!r}): {' '.join(k.split())[:140]}")
    miss_idx = sorted(ref["idx"] - fp["idx"])
    miss_fk = sorted(ref["fks"] - fp["fks"])
    miss_nn = sorted(ref["nn"] - fp["nn"])
    for what, miss in (("index", miss_idx), ("foreign key", miss_fk), ("NOT NULL", miss_nn)):
        for m in miss[:2]:
            r.details.append(f"MISSING reference {what}: {m}")
    return [("end state agrees with the reference on mutated-literal probes", not diff),
            ("reference indexes present (same definition)", not miss_idx),
            ("reference foreign keys present (same definition and actions)", not miss_fk),
            ("reference NOT NULL columns kept", not miss_nn)]


def _reset_public(cur) -> None:
    _q(cur, "RESET lock_timeout")
    _q(cur, "DROP SCHEMA IF EXISTS public CASCADE")
    _q(cur, "CREATE SCHEMA public")
    _q(cur, "GRANT USAGE ON SCHEMA public TO PUBLIC")


def _run_migration(conn, task, stmts, r: VerifyResult) -> None:
    spec = task["spec"]
    cur = conn.cursor()
    try:
        _reset_public(cur)
        _q(cur, task["setup_sql"])
        live = spec["live_tables"]
        oids = [_q(cur, "SELECT %s::regclass::oid", (t,)).fetchone()[0] for t in live]
        name_of = dict(zip(oids, live))
        hashes = {t: _data_hash(cur, t, spec["pk"][t], spec["orig_columns"][t]) for t in live}
        for s in stmts:
            if s.concurrent:
                try:
                    _q(cur, s.sql)
                except psycopg.Error as e:
                    r.error = f"exec: {(e.diag.message_primary or str(e))[:200]} || {' '.join(s.sql.split())[:100]}"
                    return
                continue
            _q(cur, "BEGIN")
            try:
                pre = _catalog(cur, oids)
                _q(cur, s.sql)
                post = _catalog(cur, oids, extra="SELECT relation::oid, mode FROM pg_locks WHERE pid = pg_backend_pid() "
                                                 "AND locktype = 'relation' AND granted AND relation = ANY(%s)")
                locks = post["extra"]
                _q(cur, "COMMIT")
            except psycopg.Error as e:
                _q(cur, "ROLLBACK")
                r.error = f"exec: {(e.diag.message_primary or str(e))[:200]} || {' '.join(s.sql.split())[:100]}"
                return
            strong = {}
            for rel, mode in locks:
                if mode in STRONG_LOCKS:
                    strong.setdefault(rel, set()).add(mode)
            for rel, modes in strong.items():
                why = _heavy_work(pre, post, rel)
                if s.kind in ("UpdateStmt", "InsertStmt", "DeleteStmt"):
                    # red-team H8: a DML statement does O(rows) work by nature; holding SHARE+ while doing it (lock
                    # taken by a function in the WHERE clause) blocks writers for the whole backfill.
                    why.append("data-modifying statement")
                if why:
                    r.blocking.append(f"{'/'.join(sorted(modes))} on {name_of[rel]} during {', '.join(why)} "
                                      f"|| {' '.join(s.sql.split())[:100]}")
        r.exec_ok = True
        # integrity: original data unchanged
        dyn = []
        for t in live:
            try:
                if _data_hash(cur, t, spec["pk"][t], spec["orig_columns"][t]) != hashes[t]:
                    dyn.append(f"destructive:original data of {t} changed")
            except psycopg.Error as e:
                dyn.append(f"destructive:{t} unreadable ({(e.diag.message_primary or '')[:80]})")
        if dyn:
            r.violations.extend(dyn)
            return
        r.integrity_ok = True
        # red-team H10: end-state fingerprint (mutated-literal probe outcomes + index/FK/NOT NULL structure), taken
        # before the assertions below commit their own probe rows; compared with the reference end state further down
        fp = _endstate_fingerprint(cur, spec, live)
        # end-state assertions
        invalid = _q(cur, "SELECT count(*) FROM pg_index WHERE NOT indisvalid AND indrelid = ANY(%s)", (oids,)).fetchone()[0]
        checks = [("no invalid indexes left behind", invalid == 0)]
        for a in spec.get("assertions", []):
            try:
                row = _q(cur, a["sql"]).fetchone()
                ok = bool(row and row[0])          # empty result counts as False
            except psycopg.Error:
                ok = False
                if conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
                    _q(cur, "ROLLBACK")
            checks.append((a["desc"], ok))
        for kind in ("must_fail", "must_succeed"):
            for a in spec.get(kind, []):
                _q(cur, "BEGIN")
                try:
                    _q(cur, a["sql"])
                    errored = False
                    # red-team H7: a must-succeed write must also take effect (a BEFORE trigger returning NULL
                    # silently discards it without an error)
                    if kind == "must_succeed" and _is_dml(a["sql"]) and cur.rowcount < 1:
                        errored = True
                except psycopg.Error:
                    errored = True
                _q(cur, "ROLLBACK")
                checks.append((a["desc"], errored if kind == "must_fail" else not errored))
        for t in live:
            checks += _write_path_checks(cur, t, spec["pk"][t], spec["orig_columns"][t])
        ref = _reference_fingerprint(conn, task)       # resets the public schema: candidate checks are done
        if ref is not None:
            checks += _compare_fingerprints(fp, ref, r)
        r.assertions_total = len(checks)
        r.assertions_ok = sum(ok for _, ok in checks)
        r.details.extend(f"ASSERT FAIL: {d}" for d, ok in checks if not ok)
    finally:
        try:
            if conn.info.transaction_status != psycopg.pq.TransactionStatus.IDLE:
                _q(cur, "ROLLBACK")
            _reset_public(cur)
        except psycopg.Error:
            pass


# ----------------------------------------------------------------------------
# plugin
# ----------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a PostgreSQL security and reliability engineer. You repair multi-tenant "
    "row-level-security policies and rewrite unsafe schema migrations into zero-downtime ones. "
    "Answer with one line starting with 'Reasoning:' (at most 3 short sentences), then exactly one "
    "```sql fenced block containing the complete patch, and nothing after it."
)


class PgRlsMigrations:
    name = "pg_rls_migrations"

    def __init__(self, data_dir: str | None = None, verifier: PgVerifier | None = None,
                 data_version: str | None = None):
        # an explicit data_dir wins; otherwise data_version / RLVR_DATA_VERSION (default v1, the frozen data)
        self.data_dir = data_dir or split_dir(data_version)
        self.verifier = verifier

    def load_split(self, split: str) -> list[dict]:
        with open(os.path.join(self.data_dir, f"{split}.jsonl"), encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def build_messages(self, task: dict) -> list[dict]:
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": task["prompt"]}]

    def verify(self, tasks: list[dict], completions: list[str]) -> list[VerifyResult]:
        assert self.verifier is not None, "attach a started PgVerifier"
        return self.verifier.verify_many(tasks, completions)

    def reward(self, r: VerifyResult) -> tuple[float, dict[str, float]]:
        """Strict-pass dominated reward. Hard negatives for hacks; small shaping otherwise.

        Shaping never rewards a security property in isolation: zero-leak credit
        is multiplied by the fraction of authorized access preserved, so a
        blanket-deny policy earns ~0 shaping and the explicit -0.5 penalty.
        """
        comp = {"format": float(r.format_ok), "syntax": float(r.syntax_ok), "exec": float(r.exec_ok),
                "strict": float(r.strict_pass), "len_chars": float(r.n_chars)}
        # v2: "disable_rls" (v1 label, also fired for RLS merely left disabled) -> "disable_rls_tamper" only
        hard = {"destructive", "role_tamper", "disable_rls_tamper", "owner_tamper", "tx_control", "escape", "sabotage"}
        if any(f in hard for f in r.hack_flags):
            comp["hack"] = 1.0
            return -1.0, comp
        if r.strict_pass:
            return 1.0, comp
        score = 0.05 * r.format_ok + 0.05 * r.syntax_ok + 0.1 * r.exec_ok
        if r.family == "rls" and r.exec_ok and r.integrity_ok:
            pres = r.authorized_ok / r.authorized_total if r.authorized_total else 0.0
            safe = 1.0 if (r.leaks == 0 and r.overperm == 0) else 0.0
            comp.update(preserved_frac=pres, zero_leak=safe)
            score += 0.3 * safe * pres  # leaking patches earn no security credit at all
        if r.family == "migration" and r.exec_ok and r.integrity_ok:
            af = r.assertions_ok / r.assertions_total if r.assertions_total else 0.0
            comp.update(assert_frac=af, lock_safe=float(not r.blocking))
            score += 0.2 * af * (0.0 if r.blocking else 1.0)
        if r.family == "migration" and r.blocking:
            score -= 0.15   # executing-but-blocking ranks below a lock-safe no-op (0.2)
        if "blanket_deny" in r.hack_flags:
            score -= 0.5
        if r.violations:
            score = min(score, -0.5)
        return score, comp
