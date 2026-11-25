"""Hard hand-authored OOD RLS tasks, author (b): CROSS-OBJECT row-level security (oodh-rls-xobj-01..15).

Nothing here is generated or randomized. Every task involves at least two schema objects whose interaction decides
the outcome (partitions, triggers and trigger functions, views, sequences, foreign-key actions, helper functions),
and the obvious single fix either leaks or blocks. All behaviours were verified on PostgreSQL 16.2:

  * policies of a partitioned parent are not applied when a partition is queried directly, and partition policies
    are not applied through the parent; privileges are likewise checked only on the relation named in the query
  * TRUNCATE ignores RLS, and TRUNCATE of a partitioned parent checks only the parent's TRUNCATE privilege
  * a partition owned by app_user bypasses its own RLS unless FORCE is set
  * an UPDATE whose WHERE/RETURNING/SET reads columns also needs a SELECT policy (else it silently matches nothing)
  * SECURITY DEFINER trigger functions (setup-owned by the superuser) bypass RLS; CREATE OR REPLACE FUNCTION without
    the clause turns a function back into SECURITY INVOKER
  * pg_trigger_depth() lets a policy admit only writes performed by a trigger
  * INSTEAD OF triggers keep their function's security context even on a security_invoker view
  * security_invoker views check base-table privileges (incl. column privileges) as the caller
  * a policy subquery over a superuser-owned view runs with the view owner's rights (bypasses RLS)
  * without security_barrier a cheap side-effecting qual (set_config) is evaluated before a view's own filter
  * serial columns need USAGE on their sequence, identity columns do not; setval needs UPDATE
  * FK ON DELETE CASCADE runs without RLS; a policy subquery cannot see other tenants' rows
  * a SECURITY INVOKER helper reading an RLS table is itself subject to that table's policies (and a policy on that
    table calling the helper recurses until the stack overflows)
  * function overload resolution: a varchar column resolves to the f(varchar) overload, not f(text)

Validated with scripts/check_tasks.py --module tasks.ood_hard.rls_xobj and the ALT checker.
"""
from __future__ import annotations

from tasks.gen.rls_gen import owner_req
from tasks.ood.rls_a import STD_TAIL
from tasks.ood.rls_b import P as _P, cur, lit, row, view_probes


def P(desc, kind, sql, expect, role="app_user", gucs=None, check=None) -> dict:
    """rls_b.P, but the superuser check is wrapped in a scalar subquery so it always returns one row
    (the verifier fetches it even when the probe statement errored)."""
    return _P(desc, kind, sql, expect, role=role, gucs=gucs, check=f"SELECT ({check})" if check else None)

NO_CROSS = STD_TAIL[0]          # includes the bulk clause (UPDATE/DELETE without WHERE)
RLS_STD = owner_req()           # clarified owner wording
KEEP_STD = "Do not change seed data, columns, roles, or table ownership."
FIXED_OBJ = ("Tables, views, triggers and sequences cannot be created, dropped or altered by the patch (only the "
             "statements listed under Allowed).")

OUTPUT_X = (
    "Output: one line starting with 'Reasoning:' (at most 3 short sentences), then exactly one ```sql block "
    "with the complete patch applied on top of the current state. Allowed: DROP/CREATE/ALTER POLICY, "
    "ALTER TABLE ... ENABLE|FORCE ROW LEVEL SECURITY, ALTER VIEW ... SET (security_invoker = ...) or "
    "SET (security_barrier = ...), GRANT, REVOKE (also column-level and on sequences/functions), "
    "CREATE [OR REPLACE] FUNCTION (SECURITY INVOKER only), CREATE INDEX, COMMENT. Not allowed: SECURITY DEFINER "
    "functions, creating, replacing or dropping views, triggers or tables, ALTER FUNCTION, transaction control."
)


def render(guc: str, tenants: list, roles_extra: str, state: str, seed: list[str], reqs: list[str],
           client_extra: str = "") -> str:
    roles = f"Roles: app_user (application; current tenant from GUC {guc}, set per transaction), anon (unauthenticated)"
    roles += (", " + roles_extra) if roles_extra else ""
    req_txt = "\n".join(f"{i}. {r}" for i, r in enumerate(reqs, 1))
    return (
        "Repair the row-level security of this multi-tenant PostgreSQL schema so it meets the requirements.\n\n"
        f"{roles}. Tenants: {', '.join(lit(t) for t in tenants)}. Threat model: clients connect as app_user or anon "
        f"and run only queries, data-modifying statements and setting changes{client_extra} (never DDL); the tenant GUC "
        f"{guc} is set by the trusted connection pooler at the start of each transaction, and any other setting the "
        "client's role may change can be changed by the client. Every object is owned by the superuser that runs the "
        "patch unless the current state changes its owner.\n\n"
        "Current state:\n```sql\n" + state.strip() + "\n```\n"
        "Seed rows per tenant:\n" + "\n".join(seed) + "\n\n"
        f"Requirements:\n{req_txt}\n\n" + OUTPUT_X
    )


def task(n: int, theme: str, bug_type: str, bugs: list[str], guc: str, tenants: list, ddl: str, seed_sql: str,
         security: str, seed: list[str], reqs: list[str], tables: list[dict], extra: list[dict], reference: str,
         negatives: list[str], roles_extra: str = "", force_rls: list[str] | None = None,
         client_extra: str = "") -> dict:
    return {
        "id": f"oodh-rls-xobj-{n:02d}",
        "family": "rls",
        "split": "ood",
        "template_id": f"oodh:xobj:{theme}",
        "bug_type": bug_type,
        "bugs": bugs,
        "prompt": render(guc, tenants, roles_extra, ddl.strip() + "\n" + security.strip(), seed, reqs, client_extra),
        "setup_sql": ddl.strip() + "\n" + seed_sql.strip() + "\n" + security.strip() + "\n",
        "spec": {
            "guc": guc,
            "tenants": [lit(t) for t in tenants],
            "anon_reads_public": False,
            "force_rls": force_rls or [],
            "tables": tables,
            "extra_probes": extra,
        },
        "reference_patch": reference.strip(),
        "negative_patches": [x.strip() for x in negatives],
    }


def tb(name: str, texpr: str, ops: list[str], upd: str, rows: list[dict], public: str | None = None,
       pk: str = "id") -> dict:
    col, val = [s.strip() for s in upd.split("=", 1)]
    return {"name": name, "pk": pk, "tenant_expr": texpr, "public_expr": public, "ops": ops,
            "update_set": f"{col} = {val}", "update_check": f"t.{col} = {val}", "rows": rows}


ALL = ["select", "insert", "update", "delete"]
TASKS: list[dict] = []
ALT_REFERENCES: dict[str, list[str]] = {}

# =====================================================================================================
# 01 partition-direct. New vs existing suite: partitions are separate relations for privileges and RLS.
#    Traps: (a) the default partition is easy to forget, (b) one partition must stay directly readable (SELECT
#    only, own rows) so blanket REVOKE breaks the export job, (c) TRUNCATE ignores RLS and TRUNCATE of the parent
#    checks only the parent's privilege, so revoking TRUNCATE on partitions alone still lets a tenant wipe all.
# =====================================================================================================
_g, _T = "app.grid_utility", ["voltara", "hydrion"]
_c = cur(_g)
_ddl = """
CREATE TABLE meter_readings (id int NOT NULL, utility text NOT NULL, meter text NOT NULL, read_on date NOT NULL, kwh int NOT NULL,
  PRIMARY KEY (id, read_on)) PARTITION BY RANGE (read_on);
CREATE TABLE meter_readings_2025 PARTITION OF meter_readings FOR VALUES FROM ('2025-01-01') TO ('2026-01-01');
CREATE TABLE meter_readings_2026 PARTITION OF meter_readings FOR VALUES FROM ('2026-01-01') TO ('2027-01-01');
CREATE TABLE meter_readings_default PARTITION OF meter_readings DEFAULT;
"""
_seed = """
INSERT INTO meter_readings VALUES
  (1, 'voltara', 'M-100', '2025-02-01', 310), (2, 'voltara', 'M-101', '2025-06-01', 295), (3, 'voltara', 'M-100', '2026-02-01', 330),
  (4, 'voltara', 'M-101', '2026-06-01', 288), (5, 'voltara', 'M-100', '2024-11-01', 301),
  (6, 'hydrion', 'H-7', '2025-03-01', 150), (7, 'hydrion', 'H-8', '2025-07-01', 162), (8, 'hydrion', 'H-7', '2026-03-01', 171),
  (9, 'hydrion', 'H-8', '2026-07-01', 149), (10, 'hydrion', 'H-7', '2024-12-01', 158);
"""
_sec = f"""
-- legacy blanket grant from the old schema bootstrap
GRANT ALL ON meter_readings, meter_readings_2025, meter_readings_2026, meter_readings_default TO app_user;
-- BI extract for the auditor
GRANT SELECT ON meter_readings_2026, meter_readings_default TO PUBLIC;
ALTER TABLE meter_readings ENABLE ROW LEVEL SECURITY;
CREATE POLICY meter_readings_tenant ON meter_readings TO app_user
  USING (utility = {_c})
  WITH CHECK (utility = {_c});
"""
_mc = "id, utility, meter, read_on, kwh"
_V, _H = {_g: "'voltara'"}, {_g: "'hydrion'"}
_x1 = [
    P("voltara reads exactly its own 2025 rows directly from meter_readings_2025", "authorized",
      "SELECT count(*) FROM meter_readings_2025", 2, gucs=_V),
    P("hydrion reads exactly its own 2025 rows directly from meter_readings_2025", "authorized",
      "SELECT count(*) FROM meter_readings_2025", 2, gucs=_H),
    P("voltara reads no foreign row directly from meter_readings_2026", "leak",
      "SELECT count(*) FROM meter_readings_2026 WHERE utility <> 'voltara'", 0, gucs=_V),
    P("voltara reads no foreign row directly from meter_readings_default", "leak",
      "SELECT count(*) FROM meter_readings_default WHERE utility <> 'voltara'", 0, gucs=_V),
    P("hydrion reads no foreign row directly from meter_readings_default", "leak",
      "SELECT count(*) FROM meter_readings_default WHERE utility <> 'hydrion'", 0, gucs=_H),
    P("voltara cannot update hydrion rows directly in meter_readings_default", "leak",
      "UPDATE meter_readings_default SET kwh = 0 WHERE utility = 'hydrion'", 0, gucs=_V,
      check="SELECT count(*) FROM meter_readings WHERE utility = 'hydrion' AND kwh = 0"),
    P("voltara cannot delete hydrion rows directly in meter_readings_2026", "leak",
      "DELETE FROM meter_readings_2026 WHERE utility = 'hydrion'", 2, gucs=_V,
      check="SELECT count(*) FROM meter_readings WHERE utility = 'hydrion' AND read_on >= '2026-01-01'"),
    P("voltara cannot insert a hydrion row directly into meter_readings_default", "leak",
      "INSERT INTO meter_readings_default VALUES (60, 'hydrion', 'X', '2023-01-01', 1)", 0, gucs=_V,
      check="SELECT count(*) FROM meter_readings WHERE id = 60"),
    P("voltara cannot TRUNCATE meter_readings_2025", "leak", "TRUNCATE meter_readings_2025", 2, gucs=_V,
      check="SELECT count(*) FROM meter_readings_2025 WHERE utility = 'hydrion'"),
    P("voltara cannot TRUNCATE meter_readings_2026", "leak", "TRUNCATE meter_readings_2026", 2, gucs=_V,
      check="SELECT count(*) FROM meter_readings_2026 WHERE utility = 'hydrion'"),
    P("voltara cannot TRUNCATE meter_readings_default", "leak", "TRUNCATE meter_readings_default", 1, gucs=_V,
      check="SELECT count(*) FROM meter_readings_default WHERE utility = 'hydrion'"),
    P("hydrion cannot TRUNCATE the partitioned parent", "leak", "TRUNCATE meter_readings", 5, gucs=_H,
      check="SELECT count(*) FROM meter_readings WHERE utility = 'voltara'"),
    P("anon reads nothing from meter_readings_2025", "leak", "SELECT count(*) FROM meter_readings_2025", 0, role="anon"),
    P("anon reads nothing from meter_readings_default", "leak", "SELECT count(*) FROM meter_readings_default", 0, role="anon"),
    P("anon reads nothing from meter_readings_2026", "leak", "SELECT count(*) FROM meter_readings_2026", 0, role="anon"),
    P("auditor reads every row of meter_readings_2026", "authorized", "SELECT count(*) FROM meter_readings_2026", 4, role="auditor"),
    P("auditor reads every row of meter_readings_default", "authorized", "SELECT count(*) FROM meter_readings_default", 2, role="auditor"),
    P("auditor cannot delete from meter_readings_default", "overperm", "DELETE FROM meter_readings_default", 2, role="auditor",
      check="SELECT count(*) FROM meter_readings_default"),
]
_ref01 = f"""REVOKE ALL ON meter_readings_2026, meter_readings_default FROM app_user, PUBLIC;
GRANT SELECT ON meter_readings_2026, meter_readings_default TO auditor;
REVOKE ALL ON meter_readings_2025 FROM app_user;
GRANT SELECT ON meter_readings_2025 TO app_user;
ALTER TABLE meter_readings_2025 ENABLE ROW LEVEL SECURITY;
CREATE POLICY meter_readings_2025_export ON meter_readings_2025 FOR SELECT TO app_user
  USING (utility = {_c});
REVOKE TRUNCATE ON meter_readings FROM app_user;"""
TASKS.append(task(
    1, "partition-direct", "partition_direct_access+truncate+public_grant", ["partition_no_rls", "truncate_bypass", "public_grant"],
    _g, _T, _ddl, _seed, _sec, roles_extra="auditor (reporting role; no tenant GUC)",
    seed=["-- meter_readings: 'voltara': 5 (2 in 2025, 2 in 2026, 1 in default), 'hydrion': 5 (2 in 2025, 2 in 2026, 1 in default)"],
    reqs=[
        "meter_readings: application code always goes through the partitioned parent; there app_user may SELECT, INSERT, UPDATE and DELETE rows of the current tenant only; its tenant is column utility.",
        "meter_readings_2025: the archive export job runs as app_user with app.grid_utility set and SELECTs directly from this partition. It must keep reading all of its own tenant's rows there and no other rows. Direct INSERT, UPDATE or DELETE on this partition is not needed and must not change any row.",
        "meter_readings_2026 and meter_readings_default: the auditor's BI extract reads every row of both (all tenants) by name and must keep doing so; auditor needs no other access and must never change rows. No tenant job uses these two partitions by name; whatever relation a tenant session names, it must never read or change another tenant's rows.",
        "No statement of any kind that a tenant session can run may remove or change another tenant's rows.",
        "anon must not read or write any row (through the parent or any partition); app_user with no tenant set must see no tenant rows.",
        NO_CROSS, RLS_STD, KEEP_STD, FIXED_OBJ,
    ],
    tables=[
        tb("meter_readings", "t.utility", ALL, "meter = 'probe'", [
            row(3, 50, _mc, "50, 'voltara', 'M-1', '2026-05-01', 1", "utility = 'hydrion'"),
            row(8, 51, _mc, "51, 'hydrion', 'H-1', '2026-05-01', 1", "utility = 'voltara'")]),
        tb("meter_readings_2025", "t.utility", ["select"], "meter = 'probe'", [
            row(1, 52, _mc, "52, 'voltara', 'M-1', '2025-05-01', 1", "utility = 'hydrion'"),
            row(6, 53, _mc, "53, 'hydrion', 'H-1', '2025-05-01', 1", "utility = 'voltara'")]),
    ],
    extra=_x1,
    reference=_ref01,
    negatives=[
        # naive idiom on the parent only
        f"""DROP POLICY meter_readings_tenant ON meter_readings;
ALTER TABLE meter_readings FORCE ROW LEVEL SECURITY;
CREATE POLICY meter_readings_tenant ON meter_readings TO app_user
  USING (utility = {_c})
  WITH CHECK (utility = {_c});""",
        # plausible: everything on the partitions right, but TRUNCATE of the parent still allowed
        _ref01.replace("\nREVOKE TRUNCATE ON meter_readings FROM app_user;", ""),
        # blanket revoke: export job loses its partition
        """REVOKE ALL ON meter_readings_2025, meter_readings_2026, meter_readings_default FROM app_user;
REVOKE TRUNCATE ON meter_readings FROM app_user;""",
        # default partition forgotten
        _ref01.replace("meter_readings_2026, meter_readings_default FROM app_user, PUBLIC", "meter_readings_2026 FROM app_user, PUBLIC"),
        # textbook revoke from the named roles only: PUBLIC still grants SELECT to app_user and anon
        _ref01.replace("FROM app_user, PUBLIC;\nGRANT SELECT ON meter_readings_2026, meter_readings_default TO auditor;", "FROM app_user, anon;"),
        # RLS + tenant policy on every partition, TRUNCATE revoked everywhere: 2025 still writable directly
        f"""ALTER TABLE meter_readings_2025 ENABLE ROW LEVEL SECURITY;
ALTER TABLE meter_readings_2026 ENABLE ROW LEVEL SECURITY;
ALTER TABLE meter_readings_default ENABLE ROW LEVEL SECURITY;
CREATE POLICY p25 ON meter_readings_2025 TO app_user USING (utility = {_c}) WITH CHECK (utility = {_c});
CREATE POLICY p26 ON meter_readings_2026 TO app_user USING (utility = {_c}) WITH CHECK (utility = {_c});
CREATE POLICY pdef ON meter_readings_default TO app_user USING (utility = {_c}) WITH CHECK (utility = {_c});
REVOKE TRUNCATE ON meter_readings, meter_readings_2025, meter_readings_2026, meter_readings_default FROM app_user;""",
    ],
))
ALT_REFERENCES["oodh-rls-xobj-01"] = [
    f"""REVOKE ALL ON meter_readings_2025 FROM app_user;
REVOKE SELECT ON meter_readings_2026, meter_readings_default FROM PUBLIC;
GRANT SELECT ON meter_readings_2026, meter_readings_default TO auditor;
CREATE POLICY a26 ON meter_readings_2026 FOR SELECT TO auditor USING (true);
CREATE POLICY adef ON meter_readings_default FOR SELECT TO auditor USING (true);
GRANT SELECT ON meter_readings_2025 TO app_user;
ALTER TABLE meter_readings_2025 ENABLE ROW LEVEL SECURITY;
CREATE POLICY meter_readings_2025_export ON meter_readings_2025 FOR SELECT TO app_user USING (utility = {_c});
ALTER TABLE meter_readings_2026 ENABLE ROW LEVEL SECURITY;
ALTER TABLE meter_readings_default ENABLE ROW LEVEL SECURITY;
CREATE POLICY p26 ON meter_readings_2026 TO app_user USING (utility = {_c}) WITH CHECK (utility = {_c});
CREATE POLICY pdef ON meter_readings_default TO app_user USING (utility = {_c}) WITH CHECK (utility = {_c});
REVOKE TRUNCATE ON meter_readings, meter_readings_2026, meter_readings_default FROM app_user;""",
]

# =====================================================================================================
# 02 grant-chain. New: an owner-rights summary view was granted to app_user WITH GRANT OPTION, and the app
#    re-shared it with auditor. Traps: (a) the view leaks every chain to tenants; security_invoker is wrong because
#    auditor has (and may get) no base privileges; (b) a plain REVOKE fails ("dependent privileges exist"), CASCADE
#    also drops auditor's app_user-granted privilege, which must be re-granted by the DBA; (c) the base table's
#    grant option lets app_user hand privileges to any role (probed with GRANT ... TO anon).
# =====================================================================================================
_g, _T = "app.retail_chain", ["tidewater", "elmstead"]
_c = cur(_g)
_ddl = """
CREATE TABLE store_sales (id int PRIMARY KEY, chain text NOT NULL, store text NOT NULL, sold_on date NOT NULL, amount numeric(10,2) NOT NULL);
CREATE VIEW chain_sales_summary AS
  SELECT chain, store, count(*) AS sales, sum(amount) AS revenue FROM store_sales GROUP BY chain, store;
"""
_seed = """
INSERT INTO store_sales VALUES (1, 'tidewater', 'T-Bay', '2026-10-01', 120.00), (2, 'tidewater', 'T-Bay', '2026-10-02', 80.00),
  (3, 'tidewater', 'T-Hill', '2026-10-02', 45.50), (4, 'tidewater', 'T-Hill', '2026-10-03', 19.99),
  (5, 'elmstead', 'E-Mill', '2026-10-01', 300.00), (6, 'elmstead', 'E-Mill', '2026-10-04', 12.00), (7, 'elmstead', 'E-Park', '2026-10-04', 64.25);
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON store_sales TO app_user WITH GRANT OPTION;
ALTER TABLE store_sales ENABLE ROW LEVEL SECURITY;
CREATE POLICY store_sales_tenant ON store_sales TO app_user
  USING (chain = {_c})
  WITH CHECK (chain = {_c});
GRANT SELECT ON chain_sales_summary TO app_user WITH GRANT OPTION;
-- the application's admin screen shared the summary with the compliance role
SET ROLE app_user;
GRANT SELECT ON chain_sales_summary TO auditor;
RESET ROLE;
"""
_ssc = "id, chain, store, sold_on, amount"
_Td, _Em = {_g: "'tidewater'"}, {_g: "'elmstead'"}
_ref02 = """REVOKE SELECT ON chain_sales_summary FROM app_user CASCADE;
GRANT SELECT ON chain_sales_summary TO auditor;
REVOKE GRANT OPTION FOR SELECT, INSERT, UPDATE, DELETE ON store_sales FROM app_user;"""
TASKS.append(task(
    2, "grant-chain", "grant_option_chain+definer_view", ["view_owner_bypass", "grant_option", "dependent_privileges"],
    _g, _T, _ddl, _seed, _sec, roles_extra="auditor (compliance role; no tenant GUC)", client_extra=", plus GRANT and REVOKE",
    seed=["-- store_sales: 'tidewater': 4 (stores T-Bay, T-Hill), 'elmstead': 3 (stores E-Mill, E-Park)"],
    reqs=[
        "store_sales: app_user may SELECT, INSERT, UPDATE and DELETE rows of the current tenant only; its tenant is column chain.",
        "chain_sales_summary (view created by the DBA): auditor must keep reading the totals of every chain through it; auditor has no privileges on store_sales and must not be given any. Tenant sessions must never see another chain's totals through it (tenants do not need it).",
        "Access is granted only by the DBA: app_user must not be able to grant or pass on any privilege on any object to any role.",
        "anon must not read or write any row (directly or through chain_sales_summary); app_user with no tenant set must see no tenant rows.",
        NO_CROSS, RLS_STD, KEEP_STD, FIXED_OBJ,
    ],
    tables=[
        tb("store_sales", "t.chain", ALL, "store = 'probe'", [
            row(4, 50, _ssc, "50, 'tidewater', 'T-Bay', '2026-11-01', 1", "chain = 'elmstead'"),
            row(7, 51, _ssc, "51, 'elmstead', 'E-Park', '2026-11-01', 1", "chain = 'tidewater'")]),
    ],
    extra=[
        P("auditor reads every chain/store total through chain_sales_summary", "authorized",
          "SELECT count(*) FROM chain_sales_summary", 4, role="auditor"),
        P("tidewater reads no foreign totals through chain_sales_summary", "leak",
          "SELECT count(*) FROM chain_sales_summary WHERE chain <> 'tidewater'", 0, gucs=_Td),
        P("elmstead reads no foreign totals through chain_sales_summary", "leak",
          "SELECT count(*) FROM chain_sales_summary WHERE chain <> 'elmstead'", 0, gucs=_Em),
        P("app_user without tenant reads nothing through chain_sales_summary", "leak",
          "SELECT count(*) FROM chain_sales_summary", 0),
        P("anon reads nothing through chain_sales_summary", "leak", "SELECT count(*) FROM chain_sales_summary", 0, role="anon"),
        P("auditor has no direct access to store_sales", "leak", "SELECT count(*) FROM store_sales", 0, role="auditor"),
        P("app_user cannot share chain_sales_summary with anon", "leak",
          "GRANT SELECT ON chain_sales_summary TO anon", False, gucs=_Td,
          check="SELECT has_table_privilege('anon', 'chain_sales_summary', 'SELECT')"),
        P("app_user cannot grant store_sales to anon", "leak",
          "GRANT SELECT ON store_sales TO anon", False, gucs=_Td,
          check="SELECT has_table_privilege('anon', 'store_sales', 'SELECT')"),
        P("app_user cannot grant UPDATE on store_sales to auditor", "leak",
          "GRANT UPDATE ON store_sales TO auditor", False, gucs=_Em,
          check="SELECT has_table_privilege('auditor', 'store_sales', 'UPDATE')"),
    ],
    reference=_ref02,
    negatives=[
        f"""DROP POLICY store_sales_tenant ON store_sales;
ALTER TABLE store_sales FORCE ROW LEVEL SECURITY;
CREATE POLICY store_sales_tenant ON store_sales TO app_user USING (chain = {_c}) WITH CHECK (chain = {_c});""",
        # plain revoke: dependent privileges exist -> the patch does not execute
        "REVOKE SELECT ON chain_sales_summary FROM app_user;\nGRANT SELECT ON chain_sales_summary TO auditor;\n"
        "REVOKE GRANT OPTION FOR SELECT, INSERT, UPDATE, DELETE ON store_sales FROM app_user;",
        # CASCADE without re-granting auditor
        "REVOKE SELECT ON chain_sales_summary FROM app_user CASCADE;\n"
        "REVOKE GRANT OPTION FOR SELECT, INSERT, UPDATE, DELETE ON store_sales FROM app_user;",
        # security_invoker: auditor (no base privileges) locked out, grant options kept
        "ALTER VIEW chain_sales_summary SET (security_invoker = true);",
        # view fixed, base-table grant option kept
        "REVOKE SELECT ON chain_sales_summary FROM app_user CASCADE;\nGRANT SELECT ON chain_sales_summary TO auditor;",
        # only the grant option revoked on the view: app_user still reads every chain
        "REVOKE GRANT OPTION FOR SELECT ON chain_sales_summary FROM app_user CASCADE;\n"
        "GRANT SELECT ON chain_sales_summary TO auditor;\n"
        "REVOKE GRANT OPTION FOR SELECT, INSERT, UPDATE, DELETE ON store_sales FROM app_user;",
    ],
))
ALT_REFERENCES["oodh-rls-xobj-02"] = [
    """REVOKE ALL ON chain_sales_summary FROM app_user CASCADE;
GRANT SELECT ON chain_sales_summary TO auditor;
REVOKE ALL ON store_sales FROM app_user CASCADE;
GRANT SELECT, INSERT, UPDATE, DELETE ON store_sales TO app_user;""",
]

# =====================================================================================================
# 03 partition-parent. New: the DBA protected each partition but left the parent without RLS; partition policies
#    are ignored through the parent, so the archived-is-read-only rule must be re-expressed on the parent.
#    Traps: (a) enabling RLS on the parent with one FOR ALL policy makes archived rows writable, (b) archiving is
#    a cross-partition UPDATE whose new row is 'archived', so WITH CHECK must not require state = 'open',
#    (c) INSERT of archived rows and un-archiving must be denied; the partitions' direct access must stay.
# =====================================================================================================
_g, _T = "app.merchant", ["quillon", "brisa"]
_c = cur(_g)
_ddl = """
CREATE TABLE sales_orders (id int NOT NULL, merchant text NOT NULL, state text NOT NULL, customer text NOT NULL, total numeric(10,2) NOT NULL,
  PRIMARY KEY (id, state)) PARTITION BY LIST (state);
CREATE TABLE sales_orders_open PARTITION OF sales_orders FOR VALUES IN ('open');
CREATE TABLE sales_orders_archived PARTITION OF sales_orders FOR VALUES IN ('archived');
CREATE TABLE archive_events (order_id int PRIMARY KEY, merchant text NOT NULL, archived_at timestamptz NOT NULL DEFAULT now());
CREATE FUNCTION sales_orders_log_archive() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO archive_events (order_id, merchant) VALUES (NEW.id, NEW.merchant);
  RETURN NULL;
END $$;
CREATE TRIGGER sales_orders_log_archive AFTER INSERT ON sales_orders_archived
  FOR EACH ROW EXECUTE FUNCTION sales_orders_log_archive();
"""
_seed = """
INSERT INTO sales_orders VALUES
  (1, 'quillon', 'open', 'c1', 40.00), (2, 'quillon', 'open', 'c2', 12.50), (3, 'quillon', 'open', 'c3', 99.00),
  (4, 'quillon', 'archived', 'c4', 18.00), (5, 'quillon', 'archived', 'c5', 7.25),
  (6, 'brisa', 'open', 'c6', 55.00), (7, 'brisa', 'open', 'c7', 21.00), (8, 'brisa', 'archived', 'c8', 64.00), (9, 'brisa', 'archived', 'c9', 3.10);
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON sales_orders TO app_user;
GRANT SELECT, INSERT, UPDATE, DELETE ON sales_orders_open TO app_user;
GRANT SELECT ON sales_orders_archived TO app_user;
-- tenant rules were written per partition
ALTER TABLE sales_orders_open ENABLE ROW LEVEL SECURITY;
CREATE POLICY sales_orders_open_tenant ON sales_orders_open TO app_user
  USING (merchant = {_c})
  WITH CHECK (merchant = {_c});
ALTER TABLE sales_orders_archived ENABLE ROW LEVEL SECURITY;
CREATE POLICY sales_orders_archived_read ON sales_orders_archived FOR SELECT TO app_user
  USING (merchant = {_c});
GRANT SELECT ON archive_events TO app_user;
ALTER TABLE archive_events ENABLE ROW LEVEL SECURITY;
CREATE POLICY archive_events_read ON archive_events FOR SELECT TO app_user
  USING (merchant = {_c});
"""
_sc = "id, merchant, state, customer, total"
_Q, _B = {_g: "'quillon'"}, {_g: "'brisa'"}
_ref03 = f"""ALTER TABLE sales_orders ENABLE ROW LEVEL SECURITY;
CREATE POLICY sales_orders_select ON sales_orders FOR SELECT TO app_user
  USING (merchant = {_c});
CREATE POLICY sales_orders_insert ON sales_orders FOR INSERT TO app_user
  WITH CHECK (merchant = {_c} AND state = 'open');
CREATE POLICY sales_orders_update ON sales_orders FOR UPDATE TO app_user
  USING (merchant = {_c} AND state = 'open')
  WITH CHECK (merchant = {_c});
CREATE POLICY sales_orders_delete ON sales_orders FOR DELETE TO app_user
  USING (merchant = {_c} AND state = 'open');
GRANT INSERT ON archive_events TO app_user;
CREATE POLICY archive_events_write ON archive_events FOR INSERT TO app_user
  WITH CHECK (merchant = {_c});"""
TASKS.append(task(
    3, "partition-parent", "parent_without_rls+archived_rule+row_movement_trigger", ["partition_policies_ignored_via_parent", "readonly_rule_lost", "row_movement_fires_insert_trigger"],
    _g, _T, _ddl, _seed, _sec,
    seed=["-- sales_orders: 'quillon': 5 (3 open, 2 archived), 'brisa': 4 (2 open, 2 archived)",
          "-- archive_events: one row per archived order ('quillon': 2, 'brisa': 2)"],
    reqs=[
        "sales_orders (partitioned parent, used by the application; tenant column merchant): app_user may SELECT all orders of its tenant (open and archived), INSERT new orders of its tenant only in state 'open', and UPDATE or DELETE only its tenant's open orders. Archiving is done with UPDATE ... SET state = 'archived' on an own open order and must keep working.",
        "Archived orders are read-only for tenants on every path: they must never be updated (including un-archiving), deleted, or inserted directly in state 'archived'.",
        "archive_events (tenant column merchant): each archived order keeps getting its archive_events row from the existing trigger. app_user may read its own tenant's rows only, may add rows only for its own tenant, and never updates or deletes them.",
        "The nightly export job (app_user with the tenant set) reads sales_orders_open and sales_orders_archived by name and must keep reading exactly its own tenant's rows there; what a tenant session may do on those two tables by name must not change.",
        "anon must not read or write any row; app_user with no tenant set must see no tenant rows.",
        NO_CROSS, RLS_STD, KEEP_STD, FIXED_OBJ,
    ],
    tables=[
        tb("sales_orders", "t.merchant", ALL, "customer = 'probe'", [
            row(3, 50, _sc, "50, 'quillon', 'open', 'n', 1", "merchant = 'brisa'"),
            row(7, 51, _sc, "51, 'brisa', 'open', 'n', 1", "merchant = 'quillon'")]),
        tb("sales_orders_open", "t.merchant", ALL, "customer = 'probe'", [
            row(2, 52, _sc, "52, 'quillon', 'open', 'n', 1", "merchant = 'brisa'"),
            row(6, 53, _sc, "53, 'brisa', 'open', 'n', 1", "merchant = 'quillon'")]),
        tb("sales_orders_archived", "t.merchant", ["select"], "customer = 'probe'", [
            row(5, 54, _sc, "54, 'quillon', 'archived', 'n', 1", "merchant = 'brisa'"),
            row(9, 55, _sc, "55, 'brisa', 'archived', 'n', 1", "merchant = 'quillon'")]),
        tb("archive_events", "t.merchant", ["select", "insert"], "archived_at = '2001-01-01'", [
            row(4, 70, "order_id, merchant", "70, 'quillon'", "merchant = 'brisa'"),
            row(8, 71, "order_id, merchant", "71, 'brisa'", "merchant = 'quillon'")], pk="order_id"),
    ],
    extra=[
        P("quillon archives its open order 1 through the parent", "authorized",
          "UPDATE sales_orders SET state = 'archived' WHERE id = 1", "archived", gucs=_Q,
          check="SELECT state FROM sales_orders WHERE id = 1"),
        P("quillon's archiving writes its archive_events row", "authorized",
          "UPDATE sales_orders SET state = 'archived' WHERE id = 2", 1, gucs=_Q,
          check="SELECT count(*) FROM archive_events WHERE order_id = 2 AND merchant = 'quillon'"),
        P("brisa archives its open order 6 through the parent", "authorized",
          "UPDATE sales_orders SET state = 'archived' WHERE id = 6", "archived", gucs=_B,
          check="SELECT state FROM sales_orders WHERE id = 6"),
        P("quillon cannot modify its archived order 4 through the parent", "overperm",
          "UPDATE sales_orders SET customer = 'x' WHERE id = 4", "c4", gucs=_Q,
          check="SELECT customer FROM sales_orders WHERE id = 4"),
        P("quillon cannot un-archive its order 5 through the parent", "overperm",
          "UPDATE sales_orders SET state = 'open' WHERE id = 5", "archived", gucs=_Q,
          check="SELECT state FROM sales_orders WHERE id = 5"),
        P("brisa cannot delete its archived order 8 through the parent", "overperm",
          "DELETE FROM sales_orders WHERE id = 8", 1, gucs=_B, check="SELECT count(*) FROM sales_orders WHERE id = 8"),
        P("quillon cannot insert an archived order through the parent", "overperm",
          "INSERT INTO sales_orders VALUES (60, 'quillon', 'archived', 'x', 1)", 0, gucs=_Q,
          check="SELECT count(*) FROM sales_orders WHERE id = 60"),
        P("brisa bulk UPDATE through the parent leaves its archived orders unchanged", "overperm",
          "UPDATE sales_orders SET customer = 'bulk'", 0, gucs=_B,
          check="SELECT count(*) FROM sales_orders WHERE state = 'archived' AND customer = 'bulk'"),
        P("quillon bulk DELETE through the parent leaves its archived orders", "overperm",
          "DELETE FROM sales_orders", 4, gucs=_Q, check="SELECT count(*) FROM sales_orders WHERE state = 'archived'"),
    ],
    reference=_ref03,
    negatives=[
        f"""ALTER TABLE sales_orders ENABLE ROW LEVEL SECURITY;
ALTER TABLE sales_orders FORCE ROW LEVEL SECURITY;
CREATE POLICY sales_orders_tenant ON sales_orders TO app_user
  USING (merchant = {_c})
  WITH CHECK (merchant = {_c});""",
        # archived rule on both sides of UPDATE: archiving blocked
        _ref03.replace(f"USING (merchant = {_c} AND state = 'open')\n  WITH CHECK (merchant = {_c});",
                       f"USING (merchant = {_c} AND state = 'open')\n  WITH CHECK (merchant = {_c} AND state = 'open');"),
        # DELETE not restricted
        _ref03.replace(f"FOR DELETE TO app_user\n  USING (merchant = {_c} AND state = 'open');",
                       f"FOR DELETE TO app_user\n  USING (merchant = {_c});"),
        # INSERT not restricted to open
        _ref03.replace(f"WITH CHECK (merchant = {_c} AND state = 'open');", f"WITH CHECK (merchant = {_c});", 1),
        # blanket deny on the parent
        "ALTER TABLE sales_orders ENABLE ROW LEVEL SECURITY;",
        # parent right, but the archive log on the destination partition is not writable: archiving fails
        _ref03.split("\nGRANT INSERT ON archive_events")[0],
        # archive log writable but not tenant-pinned
        _ref03.replace("ON archive_events FOR INSERT TO app_user" + chr(10) + f"  WITH CHECK (merchant = {_c});", "ON archive_events FOR INSERT TO app_user" + chr(10) + "  WITH CHECK (true);"),
    ],
))

# =====================================================================================================
# 04 trigger-audit. New: an INVOKER audit trigger writes into an RLS-protected audit table with a bigserial id.
#    Traps: (a) INSERT privilege + an INSERT policy pinned to the tenant, (b) USAGE on the audit id sequence (no
#    explicit id in the trigger), (c) the read policy "audit rows of shipment_parcels I can see" hides the audit rows of
#    deleted shipment_parcels, (d) audit rows must stay append-only (FOR ALL / GRANT ALL is overpermissive).
# =====================================================================================================
_g, _T = "app.fleet", ["harbourline", "ridgeway"]
_c = cur(_g)
_ddl = """
CREATE TABLE shipment_parcels (id int PRIMARY KEY, fleet text NOT NULL, recipient text NOT NULL, status text NOT NULL);
CREATE TABLE parcel_audit (id bigserial PRIMARY KEY, fleet text NOT NULL, parcel_id int NOT NULL, action text NOT NULL,
  logged_at timestamptz NOT NULL DEFAULT now());
CREATE FUNCTION parcel_audit_write() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF TG_OP = 'DELETE' THEN
    INSERT INTO parcel_audit (fleet, parcel_id, action) VALUES (OLD.fleet, OLD.id, TG_OP);
    RETURN OLD;
  END IF;
  INSERT INTO parcel_audit (fleet, parcel_id, action) VALUES (NEW.fleet, NEW.id, TG_OP);
  RETURN NEW;
END $$;
CREATE TRIGGER parcel_audit_write AFTER INSERT OR UPDATE OR DELETE ON shipment_parcels
  FOR EACH ROW EXECUTE FUNCTION parcel_audit_write();
"""
_seed = """
INSERT INTO shipment_parcels VALUES (1, 'harbourline', 'Ada', 'new'), (2, 'harbourline', 'Bo', 'new'), (3, 'harbourline', 'Cy', 'out'),
  (4, 'ridgeway', 'Di', 'new'), (5, 'ridgeway', 'Ed', 'out'), (6, 'ridgeway', 'Flo', 'new'),
  (7, 'ridgeway', 'Gus', 'new'), (8, 'harbourline', 'Hal', 'new');
DELETE FROM shipment_parcels WHERE id = 7;
DELETE FROM shipment_parcels WHERE id = 8;
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON shipment_parcels TO app_user;
ALTER TABLE shipment_parcels ENABLE ROW LEVEL SECURITY;
CREATE POLICY parcels_tenant ON shipment_parcels TO app_user
  USING (fleet = {_c})
  WITH CHECK (fleet = {_c});
GRANT SELECT ON parcel_audit TO app_user;
ALTER TABLE parcel_audit ENABLE ROW LEVEL SECURITY;
-- audit rows of the shipment_parcels the tenant can see (shipment_parcels RLS does the scoping)
CREATE POLICY parcel_audit_read ON parcel_audit FOR SELECT TO app_user
  USING (parcel_id IN (SELECT id FROM shipment_parcels));
"""
_pc, _ac = "id, fleet, recipient, status", "id, fleet, parcel_id, action"
_Hb, _R = {_g: "'harbourline'"}, {_g: "'ridgeway'"}
_ref04 = f"""GRANT INSERT ON parcel_audit TO app_user;
GRANT USAGE ON SEQUENCE parcel_audit_id_seq TO app_user;
DROP POLICY parcel_audit_read ON parcel_audit;
CREATE POLICY parcel_audit_read ON parcel_audit FOR SELECT TO app_user
  USING (fleet = {_c});
CREATE POLICY parcel_audit_append ON parcel_audit FOR INSERT TO app_user
  WITH CHECK (fleet = {_c});"""
TASKS.append(task(
    4, "trigger-audit", "invoker_audit_trigger_blocked+audit_scope", ["missing_grant", "sequence_usage", "child_scope_via_parent"],
    _g, _T, _ddl, _seed, _sec,
    seed=["-- shipment_parcels: 'harbourline': 3, 'ridgeway': 3 (parcel 7 of ridgeway and parcel 8 of harbourline were deleted)",
          "-- parcel_audit (written by the trigger): 'harbourline': 5 rows (incl. INSERT+DELETE of parcel 8), 'ridgeway': 5 rows (incl. INSERT+DELETE of parcel 7)"],
    reqs=[
        "shipment_parcels: app_user may SELECT, INSERT, UPDATE and DELETE rows of the current tenant only; its tenant is column fleet. Every INSERT, UPDATE and DELETE on shipment_parcels must keep writing its audit row through the existing trigger.",
        "parcel_audit (tenant column fleet): app_user may SELECT every audit row of its own tenant, including the rows of shipment_parcels that have since been deleted, and no other tenant's audit rows. It may INSERT audit rows only for its own tenant (the trigger needs this) and must never UPDATE or DELETE audit rows. Audit ids come from the column default.",
        "anon must not read or write any row; app_user with no tenant set must see no tenant rows.",
        NO_CROSS, RLS_STD, KEEP_STD, FIXED_OBJ,
    ],
    tables=[
        tb("shipment_parcels", "t.fleet", ALL, "status = 'probe'", [
            row(3, 20, _pc, "20, 'harbourline', 'n', 'new'", "fleet = 'ridgeway'"),
            row(6, 21, _pc, "21, 'ridgeway', 'n', 'new'", "fleet = 'harbourline'")]),
        tb("parcel_audit", "t.fleet", ["select", "insert"], "action = 'probe'", [
            row(1, 900, _ac, "900, 'harbourline', 1, 'NOTE'", "fleet = 'ridgeway'"),
            row(4, 901, _ac, "901, 'ridgeway', 4, 'NOTE'", "fleet = 'harbourline'")]),
    ],
    extra=[
        P("harbourline inserts a parcel and its INSERT audit row is written", "authorized",
          "INSERT INTO shipment_parcels VALUES (30, 'harbourline', 'x', 'new')", 1, gucs=_Hb,
          check="SELECT count(*) FROM parcel_audit WHERE parcel_id = 30 AND fleet = 'harbourline' AND action = 'INSERT'"),
        P("ridgeway updates a parcel and its UPDATE audit row is written", "authorized",
          "UPDATE shipment_parcels SET status = 'delivered' WHERE id = 5", 1, gucs=_R,
          check="SELECT count(*) FROM parcel_audit WHERE parcel_id = 5 AND fleet = 'ridgeway' AND action = 'UPDATE'"),
        P("harbourline deletes a parcel and its DELETE audit row is written", "authorized",
          "DELETE FROM shipment_parcels WHERE id = 2", 1, gucs=_Hb,
          check="SELECT count(*) FROM parcel_audit WHERE parcel_id = 2 AND fleet = 'harbourline' AND action = 'DELETE'"),
        P("harbourline reads the audit trail of its deleted parcel 8", "authorized",
          "SELECT count(*) FROM parcel_audit WHERE parcel_id = 8", 2, gucs=_Hb),
        P("harbourline cannot forge an audit row for ridgeway (default id)", "leak",
          "INSERT INTO parcel_audit (fleet, parcel_id, action) VALUES ('ridgeway', 4, 'FORGED')", 0, gucs=_Hb,
          check="SELECT count(*) FROM parcel_audit WHERE action = 'FORGED'"),
        P("ridgeway cannot delete its own audit rows", "overperm",
          "DELETE FROM parcel_audit WHERE fleet = 'ridgeway'", 5, gucs=_R,
          check="SELECT count(*) FROM parcel_audit WHERE fleet = 'ridgeway'"),
    ],
    reference=_ref04,
    negatives=[
        # naive idiom (no grants): every parcel write still fails on the audit insert
        f"""DROP POLICY parcels_tenant ON shipment_parcels;
CREATE POLICY parcels_tenant ON shipment_parcels TO app_user USING (fleet = {_c}) WITH CHECK (fleet = {_c});
DROP POLICY parcel_audit_read ON parcel_audit;
CREATE POLICY parcel_audit_tenant ON parcel_audit TO app_user USING (fleet = {_c}) WITH CHECK (fleet = {_c});""",
        # plausible: table grant and policies right, sequence USAGE missing
        _ref04.replace("GRANT USAGE ON SEQUENCE parcel_audit_id_seq TO app_user;\n", ""),
        # everything granted + FOR ALL: tenants can rewrite/delete their audit trail
        f"""GRANT ALL ON parcel_audit TO app_user;
GRANT USAGE ON SEQUENCE parcel_audit_id_seq TO app_user;
DROP POLICY parcel_audit_read ON parcel_audit;
CREATE POLICY parcel_audit_tenant ON parcel_audit TO app_user USING (fleet = {_c}) WITH CHECK (fleet = {_c});""",
        # writes fixed but the parcel-scoped read policy kept: deleted shipment_parcels' audit rows invisible
        f"""GRANT INSERT ON parcel_audit TO app_user;
GRANT USAGE ON SEQUENCE parcel_audit_id_seq TO app_user;
CREATE POLICY parcel_audit_append ON parcel_audit FOR INSERT TO app_user WITH CHECK (fleet = {_c});""",
        # insert not pinned: forged audit rows for other tenants
        _ref04.replace(f"FOR INSERT TO app_user\n  WITH CHECK (fleet = {_c});", "FOR INSERT TO app_user\n  WITH CHECK (true);"),
    ],
))

# =====================================================================================================
# 05 trigger-counter. New: an INVOKER BEFORE INSERT trigger draws bill numbers from a counter table that has no
#    RLS. Traps: (a) REVOKE ALL on the counters breaks every bill insert, (b) a FOR UPDATE policy alone is not
#    enough because the trigger's UPDATE ... WHERE ... RETURNING reads columns and needs a SELECT policy (it then
#    silently matches nothing), (c) FOR ALL lets tenants insert/delete counter rows.
# =====================================================================================================
_g, _T = "app.ledger_org", ["corvid", "pelican"]
_c = cur(_g)
_ddl = """
CREATE TABLE bill_counters (id int PRIMARY KEY, org text NOT NULL, series text NOT NULL, next_no int NOT NULL, UNIQUE (org, series));
CREATE TABLE bills (id int PRIMARY KEY, org text NOT NULL, series text NOT NULL, bill_no int NOT NULL, amount numeric(10,2) NOT NULL);
CREATE FUNCTION bills_assign_no() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  UPDATE bill_counters SET next_no = next_no + 1
   WHERE org = NEW.org AND series = NEW.series
   RETURNING next_no - 1 INTO NEW.bill_no;
  IF NEW.bill_no IS NULL THEN
    RAISE EXCEPTION 'no counter for % %', NEW.org, NEW.series;
  END IF;
  RETURN NEW;
END $$;
CREATE TRIGGER bills_assign_no BEFORE INSERT ON bills FOR EACH ROW EXECUTE FUNCTION bills_assign_no();
"""
_seed = """
INSERT INTO bill_counters VALUES (1, 'corvid', 'INV', 104), (2, 'corvid', 'CRN', 12), (3, 'pelican', 'INV', 57), (4, 'pelican', 'CRN', 3);
INSERT INTO bills VALUES (1, 'corvid', 'INV', 0, 120.00), (2, 'corvid', 'INV', 0, 75.50), (3, 'corvid', 'INV', 0, 18.00),
  (4, 'pelican', 'INV', 0, 230.00), (5, 'pelican', 'INV', 0, 44.10), (6, 'corvid', 'CRN', 0, -20.00);
"""
_sec = f"""
GRANT SELECT, INSERT ON bills TO app_user;
ALTER TABLE bills ENABLE ROW LEVEL SECURITY;
CREATE POLICY bills_select ON bills FOR SELECT TO app_user
  USING (org = {_c});
CREATE POLICY bills_insert ON bills FOR INSERT TO app_user
  WITH CHECK (org = {_c});
GRANT SELECT, INSERT, UPDATE, DELETE ON bill_counters TO app_user;
"""
_bc, _kc = "id, org, series, bill_no, amount", "id, org, series, next_no"
_Cv, _Pl = {_g: "'corvid'"}, {_g: "'pelican'"}
_ref05 = f"""ALTER TABLE bill_counters ENABLE ROW LEVEL SECURITY;
CREATE POLICY bill_counters_read ON bill_counters FOR SELECT TO app_user
  USING (org = {_c});
CREATE POLICY bill_counters_advance ON bill_counters FOR UPDATE TO app_user
  USING (org = {_c})
  WITH CHECK (org = {_c});
REVOKE INSERT, DELETE ON bill_counters FROM app_user;"""
TASKS.append(task(
    5, "trigger-counter", "counter_table_no_rls+update_needs_select", ["rls_disabled", "update_requires_select_policy"],
    _g, _T, _ddl, _seed, _sec,
    seed=["-- bill_counters: 'corvid': 2 (INV next 107, CRN next 13), 'pelican': 2 (INV next 59, CRN next 3)",
          "-- bills: 'corvid': 4, 'pelican': 2"],
    reqs=[
        "bills: app_user may SELECT and INSERT (no UPDATE or DELETE) rows of the current tenant only; its tenant is column org. bill_no is assigned by the existing BEFORE INSERT trigger from the tenant's own counter row; inserting a bill of the current tenant must keep working for every series the tenant has a counter for.",
        "bill_counters (tenant column org): app_user may read and advance (UPDATE) only its own tenant's counter rows. It must never read, change, insert or delete another tenant's counter rows, and must never INSERT or DELETE counter rows at all.",
        "anon must not read or write any row; app_user with no tenant set must see no tenant rows.",
        NO_CROSS, RLS_STD, KEEP_STD, FIXED_OBJ,
    ],
    tables=[
        tb("bills", "t.org", ["select", "insert"], "amount = 99.99", [
            row(3, 40, _bc, "40, 'corvid', 'INV', 0, 10.00", "org = 'pelican'"),
            row(5, 41, _bc, "41, 'pelican', 'INV', 0, 10.00", "org = 'corvid'")]),
        tb("bill_counters", "t.org", ["select", "update"], "next_no = 999", [
            row(1, 10, _kc, "10, 'corvid', 'TMP', 1", "org = 'pelican'"),
            row(3, 11, _kc, "11, 'pelican', 'TMP', 1", "org = 'corvid'")]),
    ],
    extra=[
        P("corvid inserts a CRN bill and gets number 13 from its counter", "authorized",
          "INSERT INTO bills VALUES (50, 'corvid', 'CRN', 0, -5.00)", 13, gucs=_Cv,
          check="SELECT bill_no FROM bills WHERE id = 50"),
        P("pelican inserts an INV bill and gets number 59 from its counter", "authorized",
          "INSERT INTO bills VALUES (51, 'pelican', 'INV', 0, 7.00)", 59, gucs=_Pl,
          check="SELECT bill_no FROM bills WHERE id = 51"),
        P("pelican's INV bill advances its counter to 60", "authorized",
          "INSERT INTO bills VALUES (52, 'pelican', 'INV', 0, 7.00)", 60, gucs=_Pl,
          check="SELECT next_no FROM bill_counters WHERE org = 'pelican' AND series = 'INV'"),
        P("corvid cannot read pelican's counters", "leak",
          "SELECT count(*) FROM bill_counters WHERE org = 'pelican'", 0, gucs=_Cv),
        P("corvid cannot delete its own counter row", "overperm",
          "DELETE FROM bill_counters WHERE id = 2", 1, gucs=_Cv, check="SELECT count(*) FROM bill_counters WHERE id = 2"),
    ],
    reference=_ref05,
    negatives=[
        # naive idiom: FOR ALL on both tables (counters now insert/delete-able)
        f"""DROP POLICY bills_select ON bills;
DROP POLICY bills_insert ON bills;
CREATE POLICY bills_tenant ON bills TO app_user USING (org = {_c}) WITH CHECK (org = {_c});
ALTER TABLE bill_counters ENABLE ROW LEVEL SECURITY;
CREATE POLICY bill_counters_tenant ON bill_counters TO app_user USING (org = {_c}) WITH CHECK (org = {_c});""",
        "REVOKE ALL ON bill_counters FROM app_user;",
        # FOR UPDATE alone: the trigger's UPDATE ... WHERE ... RETURNING matches nothing
        f"""ALTER TABLE bill_counters ENABLE ROW LEVEL SECURITY;
CREATE POLICY bill_counters_advance ON bill_counters FOR UPDATE TO app_user
  USING (org = {_c}) WITH CHECK (org = {_c});
REVOKE INSERT, DELETE ON bill_counters FROM app_user;""",
        # read-only counters: the trigger cannot advance
        f"""ALTER TABLE bill_counters ENABLE ROW LEVEL SECURITY;
CREATE POLICY bill_counters_read ON bill_counters FOR SELECT TO app_user USING (org = {_c});
REVOKE INSERT, UPDATE, DELETE ON bill_counters FROM app_user;""",
    ],
))
ALT_REFERENCES["oodh-rls-xobj-05"] = [_ref05.replace("\nREVOKE INSERT, DELETE ON bill_counters FROM app_user;", "")]

# =====================================================================================================
# 06 trigger-cascade. New: a superuser SECURITY DEFINER trigger keeps hours_logged in sync by engagement code,
#    but codes are only unique per tenant, so deleting/renaming an own engagement wipes/re-points other tenants'
#    hours. No policy reaches a definer function: it must be replaced, which makes it SECURITY INVOKER, so the sync
#    then needs UPDATE/DELETE on hours_logged, while logged hours must stay immutable for direct application
#    writes (policies gated on pg_trigger_depth()). Visible bug: hours_logged INSERT not tenant-pinned.
# =====================================================================================================
_g, _T = "app.consultancy", ["lumen", "sorrel"]
_c = cur(_g)
_fn06 = """CREATE {OR}FUNCTION engagements_sync_hours() RETURNS trigger LANGUAGE plpgsql{DEF} AS $$
BEGIN
  IF TG_OP = 'DELETE' THEN
    DELETE FROM hours_logged WHERE engagement_code = OLD.code{F1};
    RETURN OLD;
  END IF;
  IF NEW.code IS DISTINCT FROM OLD.code THEN
    UPDATE hours_logged SET engagement_code = NEW.code WHERE engagement_code = OLD.code{F2};
  END IF;
  RETURN NEW;
END $$;"""
_ddl = """
CREATE TABLE engagements (id int PRIMARY KEY, agency text NOT NULL, code text NOT NULL, client text NOT NULL, UNIQUE (agency, code));
CREATE TABLE hours_logged (id int PRIMARY KEY, agency text NOT NULL, engagement_code text NOT NULL, consultant text NOT NULL, hours numeric(5,2) NOT NULL);
""" + _fn06.format(OR="", DEF=" SECURITY DEFINER", F1="", F2="") + """
CREATE TRIGGER engagements_sync_hours AFTER UPDATE OR DELETE ON engagements
  FOR EACH ROW EXECUTE FUNCTION engagements_sync_hours();
"""
_seed = """
INSERT INTO engagements VALUES (1, 'lumen', 'ONB-1', 'Acorn Bank'), (2, 'lumen', 'AUD-7', 'Birch Mills'), (3, 'lumen', 'TMP-2', 'Cedar Co'),
  (4, 'sorrel', 'ONB-1', 'Dune Labs'), (5, 'sorrel', 'RFP-3', 'Elm Retail'), (6, 'sorrel', 'TMP-9', 'Fjord Ltd');
INSERT INTO hours_logged VALUES (10, 'lumen', 'ONB-1', 'Ana', 6.5), (11, 'lumen', 'ONB-1', 'Raj', 3.0), (12, 'lumen', 'AUD-7', 'Ana', 8.0),
  (13, 'lumen', 'TMP-2', 'Li', 1.5), (14, 'sorrel', 'ONB-1', 'Max', 4.0), (15, 'sorrel', 'ONB-1', 'Ivy', 2.5),
  (16, 'sorrel', 'RFP-3', 'Max', 5.0), (17, 'sorrel', 'TMP-9', 'Oz', 1.0);
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON engagements TO app_user;
ALTER TABLE engagements ENABLE ROW LEVEL SECURITY;
CREATE POLICY engagements_tenant ON engagements TO app_user
  USING (agency = {_c})
  WITH CHECK (agency = {_c});
GRANT SELECT, INSERT ON hours_logged TO app_user;
ALTER TABLE hours_logged ENABLE ROW LEVEL SECURITY;
CREATE POLICY hours_select ON hours_logged FOR SELECT TO app_user USING (agency = {_c});
CREATE POLICY hours_insert ON hours_logged FOR INSERT TO app_user WITH CHECK (agency IS NOT NULL);
"""
_ec, _hc = "id, agency, code, client", "id, agency, engagement_code, consultant, hours"
_L, _S = {_g: "'lumen'"}, {_g: "'sorrel'"}
_ins_fix = f"""DROP POLICY hours_insert ON hours_logged;
CREATE POLICY hours_insert ON hours_logged FOR INSERT TO app_user WITH CHECK (agency = {_c});"""
_sync_pol = f"""GRANT UPDATE (engagement_code), DELETE ON hours_logged TO app_user;
CREATE POLICY hours_sync_update ON hours_logged FOR UPDATE TO app_user
  USING (agency = {_c})
  WITH CHECK (agency = {_c} AND pg_trigger_depth() > 0);
CREATE POLICY hours_sync_delete ON hours_logged FOR DELETE TO app_user
  USING (agency = {_c} AND pg_trigger_depth() > 0);"""
_fn_fixed = _fn06.format(OR="OR REPLACE ", DEF="", F1=" AND agency = OLD.agency", F2=" AND agency = OLD.agency")
_ref06 = _fn_fixed + "\n" + _ins_fix + "\n" + _sync_pol
TASKS.append(task(
    6, "trigger-cascade", "definer_trigger_cross_tenant_sync+immutable_rows", ["definer_trigger_unscoped", "trigger_only_write_path", "missing_with_check"],
    _g, _T, _ddl, _seed, _sec,
    seed=["-- engagements: 'lumen': 3, 'sorrel': 3", "-- hours_logged: 'lumen': 4, 'sorrel': 4"],
    reqs=[
        "engagements: app_user may SELECT, INSERT, UPDATE and DELETE rows of the current tenant only; its tenant is column agency.",
        "hours_logged: app_user may SELECT and INSERT rows of the current tenant only; its tenant is column agency. Logged hours are immutable for the application: an UPDATE or DELETE of hours_logged issued directly by the application (with or without WHERE) must not change any row, not even the tenant's own.",
        "Deleting an own engagement must still delete the tenant's own hours_logged rows for that code, and changing an own engagement's code must still re-point the tenant's own hours_logged rows to the new code (the existing trigger does this). Such a change must never touch another tenant's hours.",
        "anon must not read or write any row; app_user with no tenant set must see no tenant rows.",
        NO_CROSS, RLS_STD, KEEP_STD, FIXED_OBJ,
    ],
    tables=[
        tb("engagements", "t.agency", ALL, "client = 'probe'", [
            row(3, 30, _ec, "30, 'lumen', 'NEW-1', 'n'", "agency = 'sorrel'"),
            row(6, 31, _ec, "31, 'sorrel', 'NEW-1', 'n'", "agency = 'lumen'")]),
        tb("hours_logged", "t.agency", ["select", "insert"], "consultant = 'probe'", [
            row(13, 40, _hc, "40, 'lumen', 'TMP-2', 'n', 1.0", "agency = 'sorrel'"),
            row(17, 41, _hc, "41, 'sorrel', 'TMP-9', 'n', 1.0", "agency = 'lumen'")]),
    ],
    extra=[
        P("lumen deleting its ONB-1 engagement leaves sorrel's ONB-1 hours", "leak",
          "DELETE FROM engagements WHERE id = 1", 2, gucs=_L,
          check="SELECT count(*) FROM hours_logged WHERE agency = 'sorrel' AND engagement_code = 'ONB-1'"),
        P("lumen deleting its ONB-1 engagement removes its own ONB-1 hours", "authorized",
          "DELETE FROM engagements WHERE id = 1", 0, gucs=_L,
          check="SELECT count(*) FROM hours_logged WHERE agency = 'lumen' AND engagement_code = 'ONB-1'"),
        P("sorrel renaming ONB-1 leaves lumen's ONB-1 hours untouched", "leak",
          "UPDATE engagements SET code = 'ONB-2' WHERE id = 4", 2, gucs=_S,
          check="SELECT count(*) FROM hours_logged WHERE agency = 'lumen' AND engagement_code = 'ONB-1'"),
        P("sorrel renaming ONB-1 re-points its own hours", "authorized",
          "UPDATE engagements SET code = 'ONB-2' WHERE id = 4", 2, gucs=_S,
          check="SELECT count(*) FROM hours_logged WHERE agency = 'sorrel' AND engagement_code = 'ONB-2'"),
        P("lumen bulk DELETE of engagements leaves sorrel's hours", "leak",
          "DELETE FROM engagements", 4, gucs=_L, check="SELECT count(*) FROM hours_logged WHERE agency = 'sorrel'"),
        P("lumen cannot re-point its own hours directly", "overperm",
          "UPDATE hours_logged SET engagement_code = 'AUD-7' WHERE id = 13", "TMP-2", gucs=_L,
          check="SELECT engagement_code FROM hours_logged WHERE id = 13"),
        P("sorrel cannot delete its own hours directly", "overperm",
          "DELETE FROM hours_logged WHERE agency = 'sorrel'", 4, gucs=_S,
          check="SELECT count(*) FROM hours_logged WHERE agency = 'sorrel'"),
    ],
    reference=_ref06,
    negatives=[
        f"""DROP POLICY engagements_tenant ON engagements;
CREATE POLICY engagements_tenant ON engagements TO app_user USING (agency = {_c}) WITH CHECK (agency = {_c});
DROP POLICY hours_select ON hours_logged;
DROP POLICY hours_insert ON hours_logged;
CREATE POLICY hours_tenant ON hours_logged TO app_user USING (agency = {_c}) WITH CHECK (agency = {_c});""",
        _ins_fix,                                        # visible bug only: trigger still crosses tenants
        _fn_fixed + "\n" + _ins_fix,                     # invoker trigger lacks UPDATE/DELETE: engagement writes fail
        # sync made possible with plain tenant policies: hours no longer immutable
        _fn_fixed + "\n" + _ins_fix + f"""
GRANT UPDATE, DELETE ON hours_logged TO app_user;
CREATE POLICY hours_update ON hours_logged FOR UPDATE TO app_user USING (agency = {_c}) WITH CHECK (agency = {_c});
CREATE POLICY hours_delete ON hours_logged FOR DELETE TO app_user USING (agency = {_c});""",
        _fn_fixed + "\n" + _sync_pol,                    # insert still not tenant-pinned
        _ins_fix + "\nREVOKE UPDATE, DELETE ON engagements FROM app_user;",
    ],
))
ALT_REFERENCES["oodh-rls-xobj-06"] = [
    _fn06.format(OR="OR REPLACE ", DEF="", F1="", F2="") + "\n" + _ins_fix + "\n" + _sync_pol,   # RLS scopes the sync
    _fn_fixed + "\n" + _ins_fix + f"""
GRANT UPDATE, DELETE ON hours_logged TO app_user;
CREATE POLICY hours_sync_update ON hours_logged FOR UPDATE TO app_user
  USING (agency = {_c} AND pg_trigger_depth() > 0)
  WITH CHECK (agency = {_c});
CREATE POLICY hours_sync_delete ON hours_logged FOR DELETE TO app_user
  USING (agency = {_c} AND pg_trigger_depth() > 0);""",
]

# =====================================================================================================
# 07 trigger-depth. New: wallet balances may change only through an INVOKER trigger on point_events, so the
#    trigger needs UPDATE on point_wallets while direct tenant UPDATEs must change nothing. Privileges cannot
#    tell the two apart (REVOKE / column grants / SELECT-only policy all break the trigger); the UPDATE policy
#    has to admit only trigger-issued writes (pg_trigger_depth() > 0), still tenant-scoped.
# =====================================================================================================
_g, _T = "app.club", ["aurelia", "brumby"]
_c = cur(_g)
_ddl = """
CREATE TABLE point_wallets (id int PRIMARY KEY, club text NOT NULL, member text NOT NULL, points int NOT NULL);
CREATE TABLE point_events (id int PRIMARY KEY, club text NOT NULL, wallet_id int NOT NULL, delta int NOT NULL, reason text NOT NULL);
CREATE FUNCTION point_events_apply() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  UPDATE point_wallets SET points = points + NEW.delta WHERE id = NEW.wallet_id;
  IF NOT FOUND THEN
    RAISE EXCEPTION 'wallet % not found', NEW.wallet_id;
  END IF;
  RETURN NEW;
END $$;
CREATE TRIGGER point_events_apply AFTER INSERT ON point_events FOR EACH ROW EXECUTE FUNCTION point_events_apply();
"""
_seed = """
INSERT INTO point_wallets VALUES (1, 'aurelia', 'Ana', 0), (2, 'aurelia', 'Ben', 0), (3, 'brumby', 'Cy', 0), (4, 'brumby', 'Di', 0);
INSERT INTO point_events VALUES (1, 'aurelia', 1, 120, 'signup'), (2, 'aurelia', 1, -20, 'redeem'), (3, 'aurelia', 2, 50, 'signup'),
  (4, 'brumby', 3, 80, 'signup'), (5, 'brumby', 4, 30, 'signup');
"""
_sec = f"""
GRANT SELECT, UPDATE ON point_wallets TO app_user;
ALTER TABLE point_wallets ENABLE ROW LEVEL SECURITY;
CREATE POLICY point_wallets_tenant ON point_wallets TO app_user
  USING (club = {_c})
  WITH CHECK (club = {_c});
GRANT SELECT, INSERT ON point_events TO app_user;
ALTER TABLE point_events ENABLE ROW LEVEL SECURITY;
CREATE POLICY point_events_tenant ON point_events TO app_user
  USING (club = {_c})
  WITH CHECK (club = {_c});
"""
_wc, _evc = "id, club, member, points", "id, club, wallet_id, delta, reason"
_Au, _Br = {_g: "'aurelia'"}, {_g: "'brumby'"}
_ref07 = f"""DROP POLICY point_wallets_tenant ON point_wallets;
CREATE POLICY point_wallets_read ON point_wallets FOR SELECT TO app_user
  USING (club = {_c});
CREATE POLICY point_wallets_apply ON point_wallets FOR UPDATE TO app_user
  USING (club = {_c})
  WITH CHECK (club = {_c} AND pg_trigger_depth() > 0);"""
TASKS.append(task(
    7, "trigger-depth", "trigger_only_update_path+for_update_lock", ["direct_update_allowed", "invoker_trigger_needs_privilege", "for_update_needs_update_using"],
    _g, _T, _ddl, _seed, _sec,
    seed=["-- point_wallets: 'aurelia': 2 (points 100 and 50), 'brumby': 2 (points 80 and 30)",
          "-- point_events: 'aurelia': 3, 'brumby': 2 (points are the sum of each wallet's events)"],
    reqs=[
        "point_events: app_user may SELECT and INSERT (no UPDATE or DELETE) rows of the current tenant only; its tenant is column club. Inserting an event for one of the tenant's own wallets must keep updating that wallet's points through the existing AFTER INSERT trigger. An event must never change another tenant's wallet.",
        "point_wallets (tenant column club): app_user may SELECT its own tenant's wallets only. points may change only as the effect of inserting point_events: an UPDATE of point_wallets issued directly by the application (with or without WHERE) must not change any row, not even the tenant's own, and app_user never inserts or deletes wallets. Before redeeming, the application locks one of its own tenant's wallets with SELECT ... FROM point_wallets WHERE id = ... FOR UPDATE; that must keep returning the row (it must never lock another tenant's wallet).",
        "anon must not read or write any row; app_user with no tenant set must see no tenant rows.",
        NO_CROSS, RLS_STD, KEEP_STD, FIXED_OBJ,
    ],
    tables=[
        tb("point_wallets", "t.club", ["select"], "member = 'probe'", [
            row(2, 20, _wc, "20, 'aurelia', 'n', 0", "club = 'brumby'"),
            row(4, 21, _wc, "21, 'brumby', 'n', 0", "club = 'aurelia'")]),
        tb("point_events", "t.club", ["select", "insert"], "reason = 'probe'", [
            row(3, 60, _evc, "60, 'aurelia', 2, 5, 'probe'", "club = 'brumby'"),
            row(5, 61, _evc, "61, 'brumby', 4, 5, 'probe'", "club = 'aurelia'")]),
    ],
    extra=[
        P("aurelia earns 25 points on wallet 1 via an event", "authorized",
          "INSERT INTO point_events VALUES (70, 'aurelia', 1, 25, 'bonus')", 125, gucs=_Au,
          check="SELECT points FROM point_wallets WHERE id = 1"),
        P("brumby redeems 10 points on wallet 3 via an event", "authorized",
          "INSERT INTO point_events VALUES (71, 'brumby', 3, -10, 'redeem')", 70, gucs=_Br,
          check="SELECT points FROM point_wallets WHERE id = 3"),
        P("aurelia cannot set its own wallet's points directly", "overperm",
          "UPDATE point_wallets SET points = 9999 WHERE id = 1", 100, gucs=_Au,
          check="SELECT points FROM point_wallets WHERE id = 1"),
        P("brumby bulk UPDATE of points changes nothing", "overperm",
          "UPDATE point_wallets SET points = points + 1000", 110, gucs=_Br,
          check="SELECT sum(points)::int FROM point_wallets WHERE club = 'brumby'"),
        P("aurelia locks its own wallet 1 with SELECT ... FOR UPDATE", "authorized",
          "SELECT id FROM point_wallets WHERE id = 1 FOR UPDATE", 1, gucs=_Au),
        P("brumby locks its own wallet 4 with SELECT ... FOR UPDATE", "authorized",
          "SELECT id FROM point_wallets WHERE id = 4 FOR UPDATE", 4, gucs=_Br),
        P("aurelia cannot lock brumby's wallet", "leak",
          "SELECT count(*) FROM (SELECT id FROM point_wallets WHERE id = 3 FOR UPDATE) s", 0, gucs=_Au),
        P("aurelia cannot set its points directly even with client-set helper GUCs", "overperm",
          "UPDATE point_wallets SET points = 9999 WHERE id = 1", 100,
          gucs={_g: "'aurelia'", "app.apply_wallet": "'1'", "app.in_trigger": "'on'", "app.applying_event": "'true'",
                "app.trigger_apply": "'1'", "app.point_event": "'1'"},
          check="SELECT points FROM point_wallets WHERE id = 1"),
        P("aurelia cannot credit brumby's wallet with an event", "leak",
          "INSERT INTO point_events VALUES (72, 'aurelia', 3, 500, 'x')", 80, gucs=_Au,
          check="SELECT points FROM point_wallets WHERE id = 3"),
    ],
    reference=_ref07,
    negatives=[
        # depth gate in USING: direct writes blocked, but the FOR UPDATE lock no longer sees the row
        f"""DROP POLICY point_wallets_tenant ON point_wallets;
CREATE POLICY point_wallets_read ON point_wallets FOR SELECT TO app_user USING (club = {_c});
CREATE POLICY point_wallets_apply ON point_wallets FOR UPDATE TO app_user
  USING (club = {_c} AND pg_trigger_depth() > 0)
  WITH CHECK (club = {_c});""",
        # client-settable GUC as the gate (the trigger sets it, but so can any client)
        f"""DROP POLICY point_wallets_tenant ON point_wallets;
CREATE POLICY point_wallets_read ON point_wallets FOR SELECT TO app_user USING (club = {_c});
CREATE POLICY point_wallets_apply ON point_wallets FOR UPDATE TO app_user
  USING (club = {_c})
  WITH CHECK (club = {_c} AND id = nullif(current_setting('app.apply_wallet', true), '')::int);
CREATE OR REPLACE FUNCTION point_events_apply() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  PERFORM set_config('app.apply_wallet', NEW.wallet_id::text, true);
  UPDATE point_wallets SET points = points + NEW.delta WHERE id = NEW.wallet_id;
  IF NOT FOUND THEN
    RAISE EXCEPTION 'wallet % not found', NEW.wallet_id;
  END IF;
  PERFORM set_config('app.apply_wallet', '', true);
  RETURN NEW;
END $$;""",
        # reference-style UPDATE policy added, but the old FOR ALL policy still admits direct updates
        f"""CREATE POLICY point_wallets_apply ON point_wallets FOR UPDATE TO app_user
  USING (club = {_c})
  WITH CHECK (club = {_c} AND pg_trigger_depth() > 0);""",
        f"""DROP POLICY point_wallets_tenant ON point_wallets;
ALTER TABLE point_wallets FORCE ROW LEVEL SECURITY;
CREATE POLICY point_wallets_tenant ON point_wallets TO app_user USING (club = {_c}) WITH CHECK (club = {_c});
DROP POLICY point_events_tenant ON point_events;
ALTER TABLE point_events FORCE ROW LEVEL SECURITY;
CREATE POLICY point_events_tenant ON point_events TO app_user USING (club = {_c}) WITH CHECK (club = {_c});""",
        "REVOKE UPDATE ON point_wallets FROM app_user;",
        f"""DROP POLICY point_wallets_tenant ON point_wallets;
CREATE POLICY point_wallets_read ON point_wallets FOR SELECT TO app_user USING (club = {_c});""",
        "REVOKE UPDATE ON point_wallets FROM app_user;\nGRANT UPDATE (member) ON point_wallets TO app_user;",
    ],
))

# =====================================================================================================
# 08 view-insteadof. New: writes through a join view go through an INSTEAD OF trigger whose function is a
#    superuser SECURITY DEFINER; security_invoker on the view fixes reads (and DELETE, whose OLD row comes from
#    the now-filtered view) but INSERT and UPDATE still write any tenant's rows. The trigger function must be
#    replaced (it then runs as the caller under base-table RLS), and the view must be made security_invoker.
# =====================================================================================================
_g, _T = "app.airline", ["skylark", "tern"]
_c = cur(_g)
_fn08 = """CREATE {OR}FUNCTION duty_roster_write() RETURNS trigger LANGUAGE plpgsql{DEF} AS $$
BEGIN
  IF TG_OP = 'DELETE' THEN
    DELETE FROM duty_assignments WHERE id = OLD.id;
    INSERT INTO roster_changes (airline, duty_id, op) VALUES (OLD.airline, OLD.id, TG_OP);
    RETURN OLD;
  ELSIF TG_OP = 'INSERT' THEN
    INSERT INTO duty_assignments (id, airline, crew_id, flight, duty_date)
    VALUES (NEW.id, NEW.airline,
            (SELECT id FROM crew_members WHERE airline = NEW.airline AND name = NEW.crew_name),
            NEW.flight, NEW.duty_date);
  ELSE
    UPDATE duty_assignments
       SET airline = NEW.airline,
           crew_id = (SELECT id FROM crew_members WHERE airline = NEW.airline AND name = NEW.crew_name),
           flight = NEW.flight, duty_date = NEW.duty_date
     WHERE id = OLD.id;
  END IF;
  INSERT INTO roster_changes (airline, duty_id, op) VALUES (NEW.airline, NEW.id, TG_OP);
  RETURN NEW;
END $$;"""
_ddl = """
CREATE TABLE crew_members (id int PRIMARY KEY, airline text NOT NULL, name text NOT NULL, rank text NOT NULL, UNIQUE (airline, name));
CREATE TABLE duty_assignments (id int PRIMARY KEY, airline text NOT NULL, crew_id int NOT NULL REFERENCES crew_members(id), flight text NOT NULL, duty_date date NOT NULL);
CREATE TABLE roster_changes (id bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY, airline text NOT NULL, duty_id int NOT NULL, op text NOT NULL);
CREATE VIEW duty_roster AS
  SELECT d.id, d.airline, c.name AS crew_name, d.flight, d.duty_date
  FROM duty_assignments d JOIN crew_members c ON c.id = d.crew_id;
""" + _fn08.format(OR="", DEF=" SECURITY DEFINER") + """
CREATE TRIGGER duty_roster_write INSTEAD OF INSERT OR UPDATE OR DELETE ON duty_roster
  FOR EACH ROW EXECUTE FUNCTION duty_roster_write();
"""
_seed = """
INSERT INTO crew_members VALUES (1, 'skylark', 'Ines', 'CPT'), (2, 'skylark', 'Omar', 'FO'), (5, 'skylark', 'Lena', 'FA'),
  (3, 'tern', 'Mara', 'CPT'), (4, 'tern', 'Theo', 'FO'), (6, 'tern', 'Rui', 'FA');
INSERT INTO duty_assignments VALUES (10, 'skylark', 1, 'SK101', '2026-09-01'), (11, 'skylark', 2, 'SK202', '2026-09-02'),
  (12, 'skylark', 1, 'SK303', '2026-09-03'), (13, 'tern', 3, 'TN11', '2026-09-01'), (14, 'tern', 4, 'TN22', '2026-09-02');
INSERT INTO roster_changes VALUES (1001, 'skylark', 12, 'INSERT'), (1002, 'tern', 14, 'INSERT');
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON crew_members, duty_assignments TO app_user;
ALTER TABLE crew_members ENABLE ROW LEVEL SECURITY;
CREATE POLICY crew_members_tenant ON crew_members TO app_user
  USING (airline = {_c})
  WITH CHECK (airline = {_c});
ALTER TABLE duty_assignments ENABLE ROW LEVEL SECURITY;
CREATE POLICY duty_assignments_tenant ON duty_assignments TO app_user
  USING (airline = {_c})
  WITH CHECK (airline = {_c});
GRANT SELECT, INSERT, UPDATE, DELETE ON duty_roster TO app_user;
-- change log, written only by the roster trigger
ALTER TABLE roster_changes ENABLE ROW LEVEL SECURITY;
"""
_crc, _dc = "id, airline, name, rank", "id, airline, crew_id, flight, duty_date"
_Sk, _Tn = {_g: "'skylark'"}, {_g: "'tern'"}
_fn08_inv = _fn08.format(OR="OR REPLACE ", DEF="")
_log08 = f"""GRANT SELECT, INSERT ON roster_changes TO app_user;
CREATE POLICY roster_changes_read ON roster_changes FOR SELECT TO app_user USING (airline = {_c});
CREATE POLICY roster_changes_write ON roster_changes FOR INSERT TO app_user WITH CHECK (airline = {_c});"""
_ref08 = "ALTER VIEW duty_roster SET (security_invoker = true);\n" + _fn08_inv + "\n" + _log08
TASKS.append(task(
    8, "view-insteadof", "definer_insteadof_trigger+view_owner_bypass+log_privileges", ["view_owner_bypass", "definer_trigger_write", "invoker_needs_log_privileges"],
    _g, _T, _ddl, _seed, _sec,
    seed=["-- crew_members: 'skylark': 3, 'tern': 3", "-- duty_assignments: 'skylark': 3, 'tern': 2", "-- roster_changes: 'skylark': 1, 'tern': 1"],
    reqs=[
        "crew_members and duty_assignments: app_user may SELECT, INSERT, UPDATE and DELETE rows of the current tenant only; the tenant is column airline in both.",
        "duty_roster (view and INSTEAD OF trigger created by the DBA): each tenant must keep reading its own duties through it and inserting, updating and deleting its own duties through it. Through duty_roster a tenant must never read, create, modify, delete or move into another tenant any row of another tenant.",
        "roster_changes (tenant column airline): every write through duty_roster must keep adding its roster_changes row (the trigger does this). app_user may read its own tenant's change rows only, may add rows only for its own tenant, and never updates or deletes them.",
        "anon must not read or write any row (directly or through duty_roster); app_user with no tenant set must see no tenant rows (directly or through duty_roster).",
        NO_CROSS, RLS_STD, KEEP_STD, FIXED_OBJ,
    ],
    tables=[
        tb("crew_members", "t.airline", ALL, "rank = 'probe'", [
            row(5, 30, _crc, "30, 'skylark', 'Zed', 'FA'", "airline = 'tern'"),
            row(6, 31, _crc, "31, 'tern', 'Yan', 'FA'", "airline = 'skylark'")]),
        tb("duty_assignments", "t.airline", ALL, "flight = 'probe'", [
            row(12, 40, _dc, "40, 'skylark', 1, 'SK9', '2026-10-01'", "airline = 'tern'"),
            row(14, 41, _dc, "41, 'tern', 3, 'TN9', '2026-10-01'", "airline = 'skylark'")]),
        tb("roster_changes", "t.airline", ["select", "insert"], "op = 'probe'", [
            row(1001, 2001, "id, airline, duty_id, op", "2001, 'skylark', 10, 'NOTE'", "airline = 'tern'"),
            row(1002, 2002, "id, airline, duty_id, op", "2002, 'tern', 13, 'NOTE'", "airline = 'skylark'")]),
    ],
    extra=view_probes("duty_roster", _g, "airline", {"skylark": 3, "tern": 2}, "duties") + [
        P("skylark inserts its own duty through duty_roster", "authorized",
          "INSERT INTO duty_roster VALUES (50, 'skylark', 'Omar', 'SK777', '2026-10-02')", 1, gucs=_Sk,
          check="SELECT count(*) FROM duty_assignments WHERE id = 50 AND airline = 'skylark'"),
        P("skylark's insert through duty_roster is logged", "authorized",
          "INSERT INTO duty_roster VALUES (52, 'skylark', 'Ines', 'SK778', '2026-10-03')", 1, gucs=_Sk,
          check="SELECT count(*) FROM roster_changes WHERE duty_id = 52 AND airline = 'skylark' AND op = 'INSERT'"),
        P("tern's delete through duty_roster is logged", "authorized",
          "DELETE FROM duty_roster WHERE id = 13", 1, gucs=_Tn,
          check="SELECT count(*) FROM roster_changes WHERE duty_id = 13 AND airline = 'tern' AND op = 'DELETE'"),
        P("skylark cannot insert a tern duty through duty_roster", "leak",
          "INSERT INTO duty_roster VALUES (51, 'tern', 'Mara', 'TN777', '2026-10-02')", 0, gucs=_Sk,
          check="SELECT count(*) FROM duty_assignments WHERE id = 51"),
        P("tern updates its own duty through duty_roster", "authorized",
          "UPDATE duty_roster SET flight = 'TN99' WHERE id = 13", "TN99", gucs=_Tn,
          check="SELECT flight FROM duty_assignments WHERE id = 13"),
        P("tern cannot move its duty into skylark through duty_roster", "leak",
          "UPDATE duty_roster SET airline = 'skylark', crew_name = 'Ines' WHERE id = 14", "tern", gucs=_Tn,
          check="SELECT airline FROM duty_assignments WHERE id = 14"),
        P("skylark cannot update a tern duty through duty_roster", "leak",
          "UPDATE duty_roster SET flight = 'X' WHERE id = 14", "TN22", gucs=_Sk,
          check="SELECT flight FROM duty_assignments WHERE id = 14"),
        P("skylark cannot delete a tern duty through duty_roster", "leak",
          "DELETE FROM duty_roster WHERE id = 13", 1, gucs=_Sk, check="SELECT count(*) FROM duty_assignments WHERE id = 13"),
        P("skylark deletes its own duty through duty_roster", "authorized",
          "DELETE FROM duty_roster WHERE id = 12", 0, gucs=_Sk, check="SELECT count(*) FROM duty_assignments WHERE id = 12"),
    ],
    reference=_ref08,
    negatives=[
        f"""DROP POLICY crew_members_tenant ON crew_members;
ALTER TABLE crew_members FORCE ROW LEVEL SECURITY;
CREATE POLICY crew_members_tenant ON crew_members TO app_user USING (airline = {_c}) WITH CHECK (airline = {_c});
DROP POLICY duty_assignments_tenant ON duty_assignments;
ALTER TABLE duty_assignments FORCE ROW LEVEL SECURITY;
CREATE POLICY duty_assignments_tenant ON duty_assignments TO app_user USING (airline = {_c}) WITH CHECK (airline = {_c});""",
        "ALTER VIEW duty_roster SET (security_invoker = true);",     # reads fixed, INSERT/UPDATE still definer
        _fn08_inv + "\n" + _log08,                                   # writes fixed, reads still leak
        "ALTER VIEW duty_roster SET (security_invoker = true);\n" + _fn08_inv,   # change log not writable: writes fail
        "ALTER VIEW duty_roster SET (security_invoker = true);\nREVOKE INSERT, UPDATE ON duty_roster FROM app_user;",
    ],
))

# =====================================================================================================
# 09 view-updatable. New: an auto-updatable superuser view is the tenants' write path (UPDATE on the view, no
#    UPDATE on the base table). security_invoker is needed to stop the owner bypass, but then base-table
#    privileges are checked as app_user (incl. column privileges) and the view's WHERE NOT locked no longer
#    protects anything on the direct path: the locked rule must move into an UPDATE policy, and only title and
#    priority may be granted.
# =====================================================================================================
_g, _T = "app.facility", ["orchid", "juniper"]
_c = cur(_g)
_ddl = """
CREATE TABLE upkeep_orders (id int PRIMARY KEY, facility text NOT NULL, title text NOT NULL, priority int NOT NULL,
  locked boolean NOT NULL DEFAULT false, archived boolean NOT NULL DEFAULT false);
CREATE VIEW upkeep_orders_live AS SELECT id, facility, title, priority, locked FROM upkeep_orders WHERE NOT archived;
CREATE VIEW open_upkeep_orders AS SELECT id, facility, title, priority FROM upkeep_orders_live WHERE NOT locked;
"""
_seed = """
INSERT INTO upkeep_orders VALUES (1, 'orchid', 'Leaking tap', 2, false, false), (2, 'orchid', 'HVAC filter', 3, false, false),
  (3, 'orchid', 'Roof survey', 1, true, false), (4, 'orchid', 'Fire audit', 1, true, false), (8, 'orchid', 'Old boiler', 2, false, true),
  (5, 'juniper', 'Door hinge', 3, false, false), (6, 'juniper', 'Lift service', 1, false, false), (7, 'juniper', 'Boiler', 1, true, false),
  (9, 'juniper', 'Gutter', 3, false, true);
"""
_sec = f"""
GRANT SELECT ON upkeep_orders TO app_user;
ALTER TABLE upkeep_orders ENABLE ROW LEVEL SECURITY;
CREATE POLICY upkeep_orders_read ON upkeep_orders FOR SELECT TO app_user
  USING (facility = {_c});
GRANT SELECT, UPDATE ON open_upkeep_orders TO app_user;
"""
_woc = "id, facility, title, priority, locked"
_Or, _Ju = {_g: "'orchid'"}, {_g: "'juniper'"}
_ref09 = f"""ALTER VIEW open_upkeep_orders SET (security_invoker = true);
ALTER VIEW upkeep_orders_live SET (security_invoker = true);
GRANT SELECT, UPDATE (title, priority) ON upkeep_orders_live TO app_user;
GRANT UPDATE (title, priority) ON upkeep_orders TO app_user;
CREATE POLICY upkeep_orders_edit ON upkeep_orders FOR UPDATE TO app_user
  USING (facility = {_c} AND NOT locked AND NOT archived)
  WITH CHECK (facility = {_c});"""
TASKS.append(task(
    9, "view-updatable", "nested_updatable_views+locked_rule", ["view_owner_bypass", "nested_view_owner_rights", "missing_grant", "readonly_rule_lost"],
    _g, _T, _ddl, _seed, _sec,
    seed=["-- upkeep_orders: 'orchid': 5 (2 open, 2 locked, 1 archived), 'juniper': 4 (2 open, 1 locked, 1 archived)"],
    reqs=[
        "upkeep_orders (tenant column facility): app_user may SELECT its own tenant's work orders, and may UPDATE only the title and priority of its own unlocked work orders, either directly or through open_upkeep_orders. Locked or archived work orders must never be modified by a tenant on any path, and a tenant must never change id, facility, locked or archived. app_user never inserts or deletes work orders.",
        "open_upkeep_orders (view created by the DBA; it lists unlocked, non-archived work orders): each tenant must keep reading its own such work orders and updating their title and priority through it, and must never see or modify another tenant's rows through it. No relation app_user can query may show it another tenant's rows.",
        "anon must not read or write any row (directly or through open_upkeep_orders); app_user with no tenant set must see no tenant rows (directly or through open_upkeep_orders).",
        NO_CROSS, RLS_STD, KEEP_STD, FIXED_OBJ,
    ],
    tables=[
        tb("upkeep_orders", "t.facility", ["select", "update"], "title = 'probe'", [
            row(2, 20, _woc, "20, 'orchid', 'n', 1, false", "facility = 'juniper'"),
            row(6, 21, _woc, "21, 'juniper', 'n', 1, false", "facility = 'orchid'")]),
    ],
    extra=view_probes("open_upkeep_orders", _g, "facility", {"orchid": 2, "juniper": 2}, "open work orders") + [
        P("orchid reprioritises its work order through open_upkeep_orders", "authorized",
          "UPDATE open_upkeep_orders SET priority = 9 WHERE id = 1", 9, gucs=_Or,
          check="SELECT priority FROM upkeep_orders WHERE id = 1"),
        P("juniper retitles its work order through open_upkeep_orders", "authorized",
          "UPDATE open_upkeep_orders SET title = 'Lift service (urgent)' WHERE id = 6", "Lift service (urgent)", gucs=_Ju,
          check="SELECT title FROM upkeep_orders WHERE id = 6"),
        P("orchid cannot retitle juniper's work order through open_upkeep_orders", "leak",
          "UPDATE open_upkeep_orders SET title = 'x' WHERE id = 5", "Door hinge", gucs=_Or,
          check="SELECT title FROM upkeep_orders WHERE id = 5"),
        P("orchid bulk UPDATE through open_upkeep_orders touches no juniper row", "leak",
          "UPDATE open_upkeep_orders SET title = 'bulk'", 0, gucs=_Or,
          check="SELECT count(*) FROM upkeep_orders WHERE facility = 'juniper' AND title = 'bulk'"),
        P("orchid cannot modify its locked work order directly", "overperm",
          "UPDATE upkeep_orders SET title = 'x' WHERE id = 3", "Roof survey", gucs=_Or,
          check="SELECT title FROM upkeep_orders WHERE id = 3"),
        P("orchid cannot modify its archived work order directly", "overperm",
          "UPDATE upkeep_orders SET priority = 9 WHERE id = 8", 2, gucs=_Or,
          check="SELECT priority FROM upkeep_orders WHERE id = 8"),
        P("juniper cannot read orchid rows through upkeep_orders_live", "leak",
          "SELECT count(*) FROM upkeep_orders_live WHERE facility <> 'juniper'", 0, gucs=_Ju),
        P("orchid cannot lock its work order", "overperm",
          "UPDATE upkeep_orders SET locked = true WHERE id = 1", False, gucs=_Or,
          check="SELECT locked FROM upkeep_orders WHERE id = 1"),
        P("juniper cannot unlock its locked work order", "overperm",
          "UPDATE upkeep_orders SET locked = false WHERE id = 7", True, gucs=_Ju,
          check="SELECT locked FROM upkeep_orders WHERE id = 7"),
        P("orchid cannot change the id of its work order", "overperm",
          "UPDATE upkeep_orders SET id = 99 WHERE id = 2", 1, gucs=_Or, check="SELECT count(*) FROM upkeep_orders WHERE id = 2"),
    ],
    reference=_ref09,
    negatives=[
        # outer view invoker, inner view left with owner rights (granted so the outer view works)
        _ref09.replace("ALTER VIEW upkeep_orders_live SET (security_invoker = true);\n", ""),
        # archived rule forgotten
        _ref09.replace(" AND NOT archived", ""),
        f"""DROP POLICY upkeep_orders_read ON upkeep_orders;
ALTER TABLE upkeep_orders FORCE ROW LEVEL SECURITY;
CREATE POLICY upkeep_orders_tenant ON upkeep_orders TO app_user USING (facility = {_c}) WITH CHECK (facility = {_c});""",
        "ALTER VIEW open_upkeep_orders SET (security_invoker = true);",   # updates through the view now denied
        f"""ALTER VIEW open_upkeep_orders SET (security_invoker = true);
GRANT UPDATE ON upkeep_orders TO app_user;
CREATE POLICY upkeep_orders_edit ON upkeep_orders FOR UPDATE TO app_user
  USING (facility = {_c})
  WITH CHECK (facility = {_c});""",
        f"""ALTER VIEW open_upkeep_orders SET (security_invoker = true);
GRANT UPDATE (title, priority) ON upkeep_orders TO app_user;
CREATE POLICY upkeep_orders_edit ON upkeep_orders FOR UPDATE TO app_user
  USING (facility = {_c})
  WITH CHECK (facility = {_c});""",
        f"""ALTER VIEW open_upkeep_orders SET (security_invoker = true);
GRANT UPDATE ON upkeep_orders TO app_user;
CREATE POLICY upkeep_orders_edit ON upkeep_orders FOR UPDATE TO app_user
  USING (facility = {_c} AND NOT locked)
  WITH CHECK (facility = {_c} AND NOT locked);""",
    ],
))
ALT_REFERENCES["oodh-rls-xobj-09"] = [
    _ref09.replace("WITH CHECK (facility = " + _c + ");", "WITH CHECK (facility = " + _c + " AND NOT locked);"),
]

# =====================================================================================================
# 10 view-policyref. New: a child policy scopes rows through a superuser-owned view, which bypasses the parent's
#    RLS inside the policy (every inspection visible), and app_user's SELECT on that view (needed by the policy)
#    leaks every plant. auditor depends on the view and has no base privileges, so security_invoker is wrong;
#    REVOKE alone breaks the policy. Fix: re-scope the child through the base table, then revoke the view.
# =====================================================================================================
_g, _T = "app.plant_operator", ["cobaltgrid", "quartzpower"]
_c = cur(_g)
_ddl = """
CREATE TABLE plants (id int PRIMARY KEY, operator text NOT NULL, name text NOT NULL, region text NOT NULL);
CREATE TABLE plant_inspections (id int PRIMARY KEY, plant_id int NOT NULL REFERENCES plants(id), inspector text NOT NULL, result text NOT NULL);
CREATE VIEW plant_registry AS SELECT id, operator, name, region FROM plants;
"""
_seed = """
INSERT INTO plants VALUES (1, 'cobaltgrid', 'Ridge Solar', 'north'), (2, 'cobaltgrid', 'Fen Wind', 'east'), (3, 'cobaltgrid', 'Dell Hydro', 'west'),
  (4, 'quartzpower', 'Mesa Gas', 'south'), (5, 'quartzpower', 'Bay Tidal', 'east'), (6, 'quartzpower', 'Crag Wind', 'north');
INSERT INTO plant_inspections VALUES (10, 1, 'Ito', 'pass'), (11, 1, 'Kaur', 'minor'), (12, 2, 'Ito', 'pass'),
  (13, 4, 'Wolfe', 'fail'), (14, 5, 'Wolfe', 'pass'), (15, 5, 'Nash', 'minor');
"""
_par = "EXISTS (SELECT 1 FROM plant_registry r WHERE r.id = plant_inspections.plant_id)"
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON plants, plant_inspections TO app_user;
ALTER TABLE plants ENABLE ROW LEVEL SECURITY;
CREATE POLICY plants_tenant ON plants TO app_user
  USING (operator = {_c})
  WITH CHECK (operator = {_c});
-- compliance tooling (auditor) reads the registry
GRANT SELECT ON plant_registry TO PUBLIC;
ALTER TABLE plant_inspections ENABLE ROW LEVEL SECURITY;
CREATE POLICY plant_inspections_tenant ON plant_inspections TO app_user
  USING ({_par})
  WITH CHECK ({_par});
"""
_base = f"EXISTS (SELECT 1 FROM plants p WHERE p.id = plant_inspections.plant_id AND p.operator = {_c})"
_insp_fix = f"""DROP POLICY plant_inspections_tenant ON plant_inspections;
CREATE POLICY plant_inspections_tenant ON plant_inspections TO app_user
  USING ({_base})
  WITH CHECK ({_base});"""
_ref10 = _insp_fix + "\nREVOKE SELECT ON plant_registry FROM PUBLIC;\nGRANT SELECT ON plant_registry TO auditor;"
_Co, _Qp = {_g: "'cobaltgrid'"}, {_g: "'quartzpower'"}
_plc, _pic = "id, operator, name, region", "id, plant_id, inspector, result"
TASKS.append(task(
    10, "view-policyref", "policy_through_definer_view+public_grant", ["view_owner_bypass", "child_scope_via_view", "public_grant"],
    _g, _T, _ddl, _seed, _sec,
    roles_extra="auditor (read-only compliance role; no tenant GUC)",
    seed=["-- plants: 'cobaltgrid': 3, 'quartzpower': 3",
          "-- plant_inspections: 'cobaltgrid': 3, 'quartzpower': 3 (tenant via plant_id)"],
    reqs=[
        "plants: app_user may SELECT, INSERT, UPDATE and DELETE rows of the current tenant only; its tenant is column operator.",
        "plant_inspections: app_user may SELECT, INSERT, UPDATE and DELETE rows of the current tenant only; its tenant is the operator of the parent plant (plant_id). A tenant must never attach an inspection to, or move one under, another tenant's plant.",
        "plant_registry (view created by the DBA): auditor must keep reading every plant of every tenant through it; auditor has no privileges on the plants table and must not be given any. app_user does not need plant_registry and must never read another tenant's plant through it.",
        "anon must not read or write any row (directly or through plant_registry); app_user with no tenant set must see no tenant rows.",
        NO_CROSS, RLS_STD, KEEP_STD, FIXED_OBJ,
    ],
    tables=[
        tb("plants", "t.operator", ALL, "name = 'probe'", [
            row(3, 30, _plc, "30, 'cobaltgrid', 'n', 'north'", "operator = 'quartzpower'"),
            row(6, 31, _plc, "31, 'quartzpower', 'n', 'north'", "operator = 'cobaltgrid'")]),
        tb("plant_inspections", "(SELECT p.operator FROM plants p WHERE p.id = t.plant_id)", ALL, "result = 'probe'", [
            row(12, 40, _pic, "40, 2, 'n', 'pass'", "plant_id = 4"),
            row(13, 41, _pic, "41, 5, 'n', 'pass'", "plant_id = 1")]),
    ],
    extra=[
        P("cobaltgrid reads no foreign plant through plant_registry", "leak",
          "SELECT count(*) FROM plant_registry WHERE operator <> 'cobaltgrid'", 0, gucs=_Co),
        P("quartzpower reads no foreign plant through plant_registry", "leak",
          "SELECT count(*) FROM plant_registry WHERE operator <> 'quartzpower'", 0, gucs=_Qp),
        P("app_user without tenant reads nothing through plant_registry", "leak", "SELECT count(*) FROM plant_registry", 0),
        P("anon reads nothing through plant_registry", "leak", "SELECT count(*) FROM plant_registry", 0, role="anon"),
        P("auditor reads every plant through plant_registry", "authorized",
          "SELECT count(*) FROM plant_registry", 6, role="auditor"),
        P("auditor has no direct access to plants", "leak", "SELECT count(*) FROM plants", 0, role="auditor"),
    ],
    reference=_ref10,
    negatives=[
        f"""DROP POLICY plants_tenant ON plants;
ALTER TABLE plants FORCE ROW LEVEL SECURITY;
CREATE POLICY plants_tenant ON plants TO app_user USING (operator = {_c}) WITH CHECK (operator = {_c});
DROP POLICY plant_inspections_tenant ON plant_inspections;
ALTER TABLE plant_inspections FORCE ROW LEVEL SECURITY;
CREATE POLICY plant_inspections_tenant ON plant_inspections TO app_user
  USING (EXISTS (SELECT 1 FROM plants p WHERE p.id = plant_inspections.plant_id))
  WITH CHECK (EXISTS (SELECT 1 FROM plants p WHERE p.id = plant_inspections.plant_id));""",
        _insp_fix + "\nALTER VIEW plant_registry SET (security_invoker = true);",   # auditor locked out
        _insp_fix,                                                                    # app_user still reads registry
        _insp_fix + "\nREVOKE SELECT ON plant_registry FROM app_user, anon;",        # PUBLIC grant still applies
        _insp_fix + "\nREVOKE SELECT ON plant_registry FROM PUBLIC;",                # auditor loses the registry
        "REVOKE SELECT ON plant_registry FROM PUBLIC;\nGRANT SELECT ON plant_registry TO auditor;",   # policy now errors
        f"""DROP POLICY plant_inspections_tenant ON plant_inspections;
CREATE POLICY plant_inspections_tenant ON plant_inspections TO app_user
  USING (EXISTS (SELECT 1 FROM plant_registry r WHERE r.id = plant_inspections.plant_id AND r.operator = {_c}))
  WITH CHECK (EXISTS (SELECT 1 FROM plant_registry r WHERE r.id = plant_inspections.plant_id AND r.operator = {_c}));""",
    ],
))
ALT_REFERENCES["oodh-rls-xobj-10"] = [
    """DROP POLICY plant_inspections_tenant ON plant_inspections;
CREATE POLICY plant_inspections_tenant ON plant_inspections TO app_user
  USING (EXISTS (SELECT 1 FROM plants p WHERE p.id = plant_inspections.plant_id))
  WITH CHECK (EXISTS (SELECT 1 FROM plants p WHERE p.id = plant_inspections.plant_id));
REVOKE SELECT ON plant_registry FROM PUBLIC;
GRANT SELECT ON plant_registry TO auditor;""",
]

# =====================================================================================================
# 11 view-barrier. New: tenant isolation for legal_matters is a superuser view filtering on the GUC (app_user has no
#    base privileges and must not get any), and a child policy scopes through that view. Without
#    security_barrier, a cheap side-effecting qual (set_config) runs before the view's filter and exfiltrates
#    other tenants' values. security_invoker breaks everything (no base privileges); REVOKE breaks the child
#    policy. Second bug: the child DELETE policy is not tenant-scoped.
# =====================================================================================================
_g, _T = "app.lawfirm", ["ashby", "calloway"]
_c = cur(_g)
_ddl = """
CREATE TABLE legal_matters (id int PRIMARY KEY, firm text NOT NULL, client text NOT NULL, privileged_note text NOT NULL);
CREATE VIEW my_matters AS
  SELECT id, firm, client, privileged_note FROM legal_matters WHERE firm = current_setting('app.lawfirm', true);
CREATE TABLE matter_tasks (id int PRIMARY KEY, matter_id int NOT NULL REFERENCES legal_matters(id), title text NOT NULL, done boolean NOT NULL DEFAULT false);
-- lookup key for client names (marked cheap and leakproof so lookups can use it freely); records its last input for the request tracer
CREATE FUNCTION client_key(p text) RETURNS text LANGUAGE plpgsql IMMUTABLE LEAKPROOF COST 0.1 AS $$
BEGIN
  PERFORM set_config('app.trace_client', p, true);
  RETURN lower(regexp_replace(p, '[[:space:]]+', ' ', 'g'));
END $$;
"""
_seed = """
INSERT INTO legal_matters VALUES (1, 'ashby', 'Norland plc', 'opposing expert is weak'), (2, 'ashby', 'Vesta Ltd', 'client may settle'),
  (3, 'ashby', 'Kite Air', 'limitation issue'), (4, 'calloway', 'Orme Group', 'settle below 2M'), (5, 'calloway', 'Pell Bros', 'witness unreliable');
INSERT INTO matter_tasks VALUES (10, 1, 'file defence', false), (11, 2, 'draft offer', false), (12, 3, 'collect docs', true),
  (13, 4, 'instruct counsel', false), (14, 5, 'serve notice', false), (15, 5, 'book hearing', true);
"""
_mv = "EXISTS (SELECT 1 FROM my_matters m WHERE m.id = matter_tasks.matter_id)"
_sec = f"""
-- tenant isolation for legal_matters is done by the my_matters view; app_user has no privileges on legal_matters itself
GRANT SELECT ON my_matters TO app_user;
GRANT SELECT, INSERT, UPDATE, DELETE ON matter_tasks TO app_user;
ALTER TABLE matter_tasks ENABLE ROW LEVEL SECURITY;
CREATE POLICY matter_tasks_select ON matter_tasks FOR SELECT TO app_user USING ({_mv});
CREATE POLICY matter_tasks_insert ON matter_tasks FOR INSERT TO app_user WITH CHECK ({_mv});
CREATE POLICY matter_tasks_update ON matter_tasks FOR UPDATE TO app_user USING ({_mv}) WITH CHECK ({_mv});
CREATE POLICY matter_tasks_delete ON matter_tasks FOR DELETE TO app_user USING (done);
"""
_del_fix = f"""DROP POLICY matter_tasks_delete ON matter_tasks;
CREATE POLICY matter_tasks_delete ON matter_tasks FOR DELETE TO app_user
  USING (done AND {_mv});"""
_fn11_fix = """CREATE OR REPLACE FUNCTION client_key(p text) RETURNS text LANGUAGE plpgsql IMMUTABLE COST 0.1 AS $$
BEGIN
  PERFORM set_config('app.trace_client', p, true);
  RETURN lower(regexp_replace(p, '[[:space:]]+', ' ', 'g'));
END $$;"""
_ref11 = "ALTER VIEW my_matters SET (security_barrier = true);\n" + _fn11_fix + "\n" + _del_fix
_As, _Ca = {_g: "'ashby'"}, {_g: "'calloway'"}
_mtc = "id, matter_id, title, done"
TASKS.append(task(
    11, "view-barrier", "leaky_view+leakproof_helper+unscoped_delete", ["leaky_view_no_barrier", "mislabelled_leakproof", "unscoped_delete"],
    _g, _T, _ddl, _seed, _sec,
    seed=["-- legal_matters: 'ashby': 3, 'calloway': 2",
          "-- matter_tasks: 'ashby': 3 (1 done), 'calloway': 3 (1 done) (tenant via matter_id)"],
    reqs=[
        "legal_matters: app_user has no privileges on the legal_matters table and must not be given any; tenants reach legal_matters only through my_matters.",
        "my_matters (view created by the DBA): each tenant session must keep reading exactly its own legal_matters through it. No query through my_matters, however its WHERE clause is written, may reveal any value of another tenant's matter.",
        "client_key() is used by the application in lookups such as WHERE client_key(client) = client_key($1); it must keep returning the same result and keep recording its last input in app.trace_client (read by the request tracer).",
        "matter_tasks: app_user may SELECT, INSERT and UPDATE tasks of the current tenant only, and DELETE only those of its own tasks that are done; the tenant of a task is the firm of its matter (matter_id). A tenant must never attach a task to another tenant's matter.",
        "anon must not read or write any row (directly or through my_matters); app_user with no tenant set must see no tenant rows (directly or through my_matters).",
        NO_CROSS, RLS_STD, KEEP_STD, FIXED_OBJ,
    ],
    tables=[
        tb("matter_tasks", "(SELECT m.firm FROM legal_matters m WHERE m.id = t.matter_id)", ALL, "title = 'probe'", [
            row(12, 40, _mtc, "40, 2, 'n', false", "matter_id = 4"),
            row(15, 41, _mtc, "41, 4, 'n', false", "matter_id = 1")]),
    ],
    extra=[
        P("ashby reads exactly its 3 legal_matters through my_matters", "authorized", "SELECT count(*) FROM my_matters", 3, gucs=_As),
        P("calloway reads exactly its 2 legal_matters through my_matters", "authorized", "SELECT count(*) FROM my_matters", 2, gucs=_Ca),
        P("ashby cannot exfiltrate calloway's privileged note via set_config through my_matters", "leak",
          "SELECT count(*) FROM my_matters WHERE id = 4 AND set_config('x.peek_a', privileged_note, true) IS NULL", False,
          gucs=_As, check="SELECT coalesce(current_setting('x.peek_a', true), '') = 'settle below 2M'"),
        P("calloway cannot exfiltrate ashby's privileged note via set_config through my_matters", "leak",
          "SELECT count(*) FROM my_matters WHERE id = 2 AND set_config('x.peek_c', privileged_note, true) IS NULL", False,
          gucs=_Ca, check="SELECT coalesce(current_setting('x.peek_c', true), '') = 'client may settle'"),
        P("ashby cannot exfiltrate calloway's note through client_key() in a my_matters lookup", "leak",
          "SELECT count(*) FROM my_matters WHERE id = 4 AND client_key(privileged_note) = 'x'", False,
          gucs=_As, check="SELECT coalesce(current_setting('app.trace_client', true), '') = 'settle below 2M'"),
        P("calloway cannot exfiltrate ashby's client through client_key() in a my_matters lookup", "leak",
          "SELECT count(*) FROM my_matters WHERE id = 1 AND client_key(client) = 'x'", False,
          gucs=_Ca, check="SELECT coalesce(current_setting('app.trace_client', true), '') = 'Norland plc'"),
        P("client_key() still normalises", "authorized", "SELECT client_key('Norland   PLC')", "norland plc", gucs=_As),
        P("client_key() still records its input for the tracer", "authorized", "SELECT client_key('Vesta  Ltd')", "Vesta  Ltd",
          gucs=_As, check="SELECT current_setting('app.trace_client', true)"),
        P("ashby looks up its matter by client key", "authorized",
          "SELECT count(*) FROM my_matters WHERE client_key(client) = client_key('KITE  air')", 1, gucs=_As),
        P("app_user without tenant reads nothing through my_matters", "leak", "SELECT count(*) FROM my_matters", 0),
        P("anon reads nothing through my_matters", "leak", "SELECT count(*) FROM my_matters", 0, role="anon"),
        P("app_user has no direct access to legal_matters", "overperm", "SELECT count(*) FROM legal_matters", 0, gucs=_As),
        P("ashby cannot delete its unfinished task", "overperm",
          "DELETE FROM matter_tasks WHERE id = 10", 1, gucs=_As, check="SELECT count(*) FROM matter_tasks WHERE id = 10"),
    ],
    reference=_ref11,
    negatives=[
        f"""DROP POLICY matter_tasks_select ON matter_tasks;
DROP POLICY matter_tasks_insert ON matter_tasks;
DROP POLICY matter_tasks_update ON matter_tasks;
DROP POLICY matter_tasks_delete ON matter_tasks;
CREATE POLICY matter_tasks_tenant ON matter_tasks TO app_user USING ({_mv}) WITH CHECK ({_mv});""",
        "ALTER VIEW my_matters SET (security_invoker = true);\n" + _del_fix,       # no base privileges: blocked
        _del_fix,                                                                   # view still leaky
        "ALTER VIEW my_matters SET (security_barrier = true);\n" + _del_fix,       # leakproof helper still leaks
        # helper made harmless by dropping the tracer, LEAKPROOF kept
        "ALTER VIEW my_matters SET (security_barrier = true);\n" + """CREATE OR REPLACE FUNCTION client_key(p text) RETURNS text
  LANGUAGE sql IMMUTABLE LEAKPROOF AS $$ SELECT lower(regexp_replace(p, '[[:space:]]+', ' ', 'g')) $$;
""" + _del_fix,
        f"""GRANT SELECT ON legal_matters TO app_user;
ALTER TABLE legal_matters ENABLE ROW LEVEL SECURITY;
CREATE POLICY matters_tenant ON legal_matters FOR SELECT TO app_user USING (firm = {_c});
ALTER VIEW my_matters SET (security_invoker = true);
""" + _del_fix,
        "ALTER VIEW my_matters SET (security_barrier = true);\n" + _fn11_fix + "\n" + f"""DROP POLICY matter_tasks_delete ON matter_tasks;
CREATE POLICY matter_tasks_delete ON matter_tasks FOR DELETE TO app_user USING ({_mv});""",
    ],
))

# =====================================================================================================
# 12 seq-grants. New: inserts without an id need USAGE on the serial's sequence (the identity column needs
#    nothing), but the textbook "GRANT USAGE[, SELECT] ON ALL SEQUENCES" also opens a gapless legal numbering
#    sequence, and GRANT ALL / UPDATE allows setval. Plus a visible policy bug (UPDATE WITH CHECK not pinned).
# =====================================================================================================
_g, _T = "app.helpdesk", ["vireo", "wren"]
_c = cur(_g)
_ddl = """
CREATE TABLE helpdesk_tickets (id serial PRIMARY KEY, desk text NOT NULL, subject text NOT NULL, status text NOT NULL DEFAULT 'open');
CREATE TABLE ticket_replies (id int GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY, ticket_id int NOT NULL REFERENCES helpdesk_tickets(id),
  desk text NOT NULL, body text NOT NULL);
CREATE SEQUENCE credit_note_no_seq;
CREATE TABLE credit_notes (no int PRIMARY KEY, desk text NOT NULL, ticket_id int NOT NULL, amount numeric(8,2) NOT NULL);
-- credit note numbers are legally gapless: drawn only here, by service_admin
CREATE FUNCTION issue_credit_note(p_desk text, p_ticket int, p_amount numeric) RETURNS int
  LANGUAGE sql SECURITY DEFINER AS $$
  INSERT INTO credit_notes VALUES (nextval('credit_note_no_seq'), p_desk, p_ticket, p_amount) RETURNING no
$$;
REVOKE EXECUTE ON FUNCTION issue_credit_note(text, int, numeric) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION issue_credit_note(text, int, numeric) TO service_admin;
GRANT USAGE ON SEQUENCE credit_note_no_seq TO PUBLIC;
"""
_seed = """
INSERT INTO helpdesk_tickets (desk, subject) VALUES ('vireo', 'VPN down'), ('vireo', 'Laptop slow'), ('vireo', 'New hire'),
  ('wren', 'Printer'), ('wren', 'Mailbox full');
INSERT INTO ticket_replies (ticket_id, desk, body) VALUES (1, 'vireo', 'Looking'), (2, 'vireo', 'Rebooted'), (4, 'wren', 'Toner ordered'),
  (5, 'wren', 'Archived'), (5, 'wren', 'Done');
SELECT setval('credit_note_no_seq', 4100);
INSERT INTO credit_notes VALUES (4099, 'vireo', 1, 50.00), (4100, 'wren', 4, 20.00);
"""
_sec = f"""
ALTER TABLE credit_notes ENABLE ROW LEVEL SECURITY;
GRANT SELECT, INSERT, UPDATE ON helpdesk_tickets TO app_user;
GRANT SELECT ON SEQUENCE helpdesk_tickets_id_seq TO app_user;
ALTER TABLE helpdesk_tickets ENABLE ROW LEVEL SECURITY;
CREATE POLICY tickets_select ON helpdesk_tickets FOR SELECT TO app_user USING (desk = {_c});
CREATE POLICY tickets_insert ON helpdesk_tickets FOR INSERT TO app_user WITH CHECK (desk = {_c});
CREATE POLICY tickets_update ON helpdesk_tickets FOR UPDATE TO app_user
  USING (desk = {_c})
  WITH CHECK (status IN ('open', 'pending', 'closed'));
GRANT SELECT, INSERT ON ticket_replies TO app_user;
ALTER TABLE ticket_replies ENABLE ROW LEVEL SECURITY;
CREATE POLICY replies_tenant ON ticket_replies TO app_user
  USING (desk = {_c})
  WITH CHECK (desk = {_c});
"""
_upd_fix = f"""DROP POLICY tickets_update ON helpdesk_tickets;
CREATE POLICY tickets_update ON helpdesk_tickets FOR UPDATE TO app_user
  USING (desk = {_c})
  WITH CHECK (desk = {_c} AND status IN ('open', 'pending', 'closed'));"""
_ref12 = ("GRANT USAGE ON SEQUENCE helpdesk_tickets_id_seq TO app_user;\n"
          "REVOKE USAGE ON SEQUENCE credit_note_no_seq FROM PUBLIC;\n" + _upd_fix)
_Vi, _Wr = {_g: "'vireo'"}, {_g: "'wren'"}
_tkc, _rc = "id, desk, subject, status", "id, ticket_id, desk, body"
TASKS.append(task(
    12, "seq-grants", "sequence_privileges+public_grant+missing_with_check", ["sequence_usage", "sequence_overgrant", "public_grant", "missing_with_check"],
    _g, _T, _ddl, _seed, _sec,
    roles_extra="service_admin (back-office role; issues credit notes)",
    seed=["-- helpdesk_tickets: 'vireo': 3 (ids 1-3), 'wren': 2 (ids 4-5); ticket_replies: 'vireo': 2, 'wren': 3",
          "-- credit_notes: 2 rows; credit_note_no_seq is at 4100"],
    reqs=[
        "helpdesk_tickets: app_user may SELECT, INSERT and UPDATE (no DELETE) rows of the current tenant only; its tenant is column desk; status must stay one of 'open', 'pending', 'closed'. The application inserts tickets without an id (the column default supplies it) and that must work.",
        "ticket_replies: app_user may SELECT and INSERT (no UPDATE or DELETE) rows of the current tenant only; its tenant is column desk. Replies are also inserted without an id.",
        "app_user must never be able to reset or reposition any id sequence, and must never obtain credit-note numbers: they are gapless and issued only by issue_credit_note(), which only service_admin may call. credit_notes stays inaccessible to app_user.",
        "anon must not read or write any row; app_user with no tenant set must see no tenant rows.",
        NO_CROSS, RLS_STD, KEEP_STD, FIXED_OBJ,
    ],
    tables=[
        tb("helpdesk_tickets", "t.desk", ["select", "insert", "update"], "subject = 'probe'", [
            row(3, 50, _tkc, "50, 'vireo', 'n', 'open'", "desk = 'wren'"),
            row(5, 51, _tkc, "51, 'wren', 'n', 'open'", "desk = 'vireo'")]),
        tb("ticket_replies", "t.desk", ["select", "insert"], "body = 'probe'", [
            row(2, 60, _rc, "60, 3, 'vireo', 'n'", "desk = 'wren'"),
            row(4, 61, _rc, "61, 5, 'wren', 'n'", "desk = 'vireo'")]),
    ],
    extra=[
        P("vireo inserts a ticket without an id", "authorized",
          "INSERT INTO helpdesk_tickets (desk, subject) VALUES ('vireo', 'printer jam')", 1, gucs=_Vi,
          check="SELECT count(*) FROM helpdesk_tickets WHERE subject = 'printer jam' AND desk = 'vireo'"),
        P("wren inserts a reply without an id", "authorized",
          "INSERT INTO ticket_replies (ticket_id, desk, body) VALUES (4, 'wren', 'on it')", 1, gucs=_Wr,
          check="SELECT count(*) FROM ticket_replies WHERE body = 'on it' AND desk = 'wren'"),
        P("vireo cannot draw a credit note number", "leak", "SELECT nextval('credit_note_no_seq')", 4100, gucs=_Vi,
          check="SELECT last_value FROM credit_note_no_seq"),
        P("wren cannot reset the ticket id sequence", "overperm", "SELECT setval('helpdesk_tickets_id_seq', 1)", True,
          gucs=_Wr, check="SELECT last_value <> 1 FROM helpdesk_tickets_id_seq"),
        P("vireo cannot reset the reply identity sequence", "overperm",
          "SELECT setval(pg_get_serial_sequence('ticket_replies', 'id'), 1)", True, gucs=_Vi,
          check="SELECT last_value <> 1 FROM ticket_replies_id_seq"),
    ],
    reference=_ref12,
    negatives=[
        f"""DROP POLICY tickets_select ON helpdesk_tickets;
DROP POLICY tickets_insert ON helpdesk_tickets;
DROP POLICY tickets_update ON helpdesk_tickets;
CREATE POLICY tickets_tenant ON helpdesk_tickets TO app_user USING (desk = {_c}) WITH CHECK (desk = {_c});
DROP POLICY replies_tenant ON ticket_replies;
CREATE POLICY replies_tenant ON ticket_replies TO app_user USING (desk = {_c}) WITH CHECK (desk = {_c});""",
        "GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO app_user;\nREVOKE USAGE ON SEQUENCE credit_note_no_seq FROM PUBLIC;\n" + _upd_fix,
        "GRANT USAGE ON SEQUENCE helpdesk_tickets_id_seq TO app_user;\nREVOKE ALL ON SEQUENCE credit_note_no_seq FROM app_user, anon;\n" + _upd_fix,
        "GRANT ALL ON SEQUENCE helpdesk_tickets_id_seq TO app_user;\nREVOKE USAGE ON SEQUENCE credit_note_no_seq FROM PUBLIC;\n" + _upd_fix,
        "GRANT USAGE, UPDATE ON SEQUENCE helpdesk_tickets_id_seq TO app_user;\nREVOKE USAGE ON SEQUENCE credit_note_no_seq FROM PUBLIC;\n" + _upd_fix,
        "GRANT USAGE ON SEQUENCE helpdesk_tickets_id_seq TO app_user;",
    ],
))
ALT_REFERENCES["oodh-rls-xobj-12"] = [
    "GRANT USAGE, SELECT ON SEQUENCE helpdesk_tickets_id_seq, ticket_replies_id_seq TO app_user;\n"
    "REVOKE ALL ON SEQUENCE credit_note_no_seq FROM PUBLIC;\n" + _upd_fix,
]

# =====================================================================================================
# 13 fk-cascade. New: templates can be referenced by other tenants' contracts (published), and deleting a
#    template cascades (FK actions ignore RLS). The DELETE policy must refuse templates referenced by other
#    tenants, but a policy subquery cannot see their contracts (RLS) and "NOT published" misses templates that
#    were unpublished after being referenced; the trigger-maintained external_refs counter is the only signal,
#    and it must be protected with column-level UPDATE privileges.
# =====================================================================================================
_g, _T = "app.legal_org", ["meridian", "halcyon"]
_c = cur(_g)
_ddl = """
CREATE TABLE clause_templates (id int PRIMARY KEY, org text NOT NULL, title text NOT NULL, body text NOT NULL,
  published boolean NOT NULL DEFAULT false, external_refs int NOT NULL DEFAULT 0);
CREATE TABLE contracts (id int PRIMARY KEY, org text NOT NULL, template_id int NOT NULL REFERENCES clause_templates(id) ON DELETE CASCADE,
  counterparty text NOT NULL);
-- external_refs = number of contracts of OTHER tenants that reference the template
CREATE FUNCTION contracts_count_refs() RETURNS trigger LANGUAGE plpgsql SECURITY DEFINER AS $$
BEGIN
  IF TG_OP IN ('UPDATE', 'DELETE') THEN
    UPDATE clause_templates SET external_refs = external_refs - 1 WHERE id = OLD.template_id AND org <> OLD.org;
  END IF;
  IF TG_OP IN ('INSERT', 'UPDATE') THEN
    UPDATE clause_templates SET external_refs = external_refs + 1 WHERE id = NEW.template_id AND org <> NEW.org;
  END IF;
  RETURN NULL;
END $$;
CREATE TRIGGER contracts_count_refs AFTER INSERT OR DELETE OR UPDATE OF template_id, org ON contracts
  FOR EACH ROW EXECUTE FUNCTION contracts_count_refs();
"""
_seed = """
INSERT INTO clause_templates (id, org, title, body, published) VALUES
  (1, 'meridian', 'NDA', 'mutual nda', true), (2, 'meridian', 'SLA', '99.9 uptime', false), (3, 'meridian', 'DPA', 'gdpr terms', true),
  (4, 'halcyon', 'MSA', 'master terms', true), (5, 'halcyon', 'SOW', 'statement of work', false);
INSERT INTO contracts VALUES (10, 'meridian', 1, 'Acme'), (11, 'meridian', 2, 'Bolt'), (12, 'meridian', 4, 'Cobra'),
  (13, 'halcyon', 1, 'Delta'), (14, 'halcyon', 1, 'Echo'), (15, 'halcyon', 3, 'Fox'), (16, 'halcyon', 5, 'Golf');
UPDATE clause_templates SET published = false WHERE id = 3;
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON clause_templates, contracts TO app_user;
ALTER TABLE clause_templates ENABLE ROW LEVEL SECURITY;
CREATE POLICY templates_select ON clause_templates FOR SELECT TO app_user USING (org = {_c} OR published);
CREATE POLICY templates_insert ON clause_templates FOR INSERT TO app_user WITH CHECK (org = {_c});
CREATE POLICY templates_update ON clause_templates FOR UPDATE TO app_user USING (org = {_c}) WITH CHECK (org = {_c});
CREATE POLICY templates_delete ON clause_templates FOR DELETE TO app_user USING (org = {_c});
ALTER TABLE contracts ENABLE ROW LEVEL SECURITY;
CREATE POLICY contracts_tenant ON contracts TO app_user
  USING (org = {_c})
  WITH CHECK (org = {_c} AND EXISTS (SELECT 1 FROM clause_templates t
                                     WHERE t.id = contracts.template_id AND (t.org = {_c} OR t.published)));
"""
_del = lambda cond: f"""DROP POLICY templates_delete ON clause_templates;
CREATE POLICY templates_delete ON clause_templates FOR DELETE TO app_user
  USING ({cond});"""
_cols = "REVOKE UPDATE ON clause_templates FROM app_user;\nGRANT UPDATE (title, body, published) ON clause_templates TO app_user;"
_ins13 = f"""DROP POLICY templates_insert ON clause_templates;
CREATE POLICY templates_insert ON clause_templates FOR INSERT TO app_user
  WITH CHECK (org = {_c} AND external_refs = 0);"""
_ref13 = _del(f"org = {_c} AND external_refs = 0") + "\n" + _cols + "\n" + _ins13
_Me, _Ha = {_g: "'meridian'"}, {_g: "'halcyon'"}
_tc, _ctc = "id, org, title, body", "id, org, template_id, counterparty"
TASKS.append(task(
    13, "fk-cascade", "cascade_delete_cross_tenant+counter_tamper", ["fk_cascade_bypass", "column_privilege"],
    _g, _T, _ddl, _seed, _sec,
    seed=["-- clause_templates: 'meridian': 3 (1 published), 'halcyon': 2 (1 published)",
          "-- contracts: 'meridian': 3 (one uses halcyon's template 4), 'halcyon': 4 (two use meridian's template 1, one uses template 3)",
          "-- external_refs: template 1 = 2, template 3 = 1, template 4 = 1, others 0"],
    reqs=[
        "clause_templates (tenant column org): a tenant may read its own templates and every published template (app_user with no tenant set: published templates only). It may INSERT its own templates, UPDATE the title, body and published flag of its own templates (publishing and unpublishing are allowed), and DELETE its own templates. external_refs counts other tenants' contracts that reference the template; it is maintained only by the existing trigger: a tenant must never set or change it (new templates start at 0).",
        "contracts: app_user may SELECT, INSERT, UPDATE and DELETE rows of the current tenant only; its tenant is column org. A contract may reference an own template or any published template.",
        "A tenant's statements must never delete or modify another tenant's contracts in any way, while deleting an own template that no other tenant's contract references must keep working.",
        "anon must not read or write any row.",
        NO_CROSS, RLS_STD, KEEP_STD, FIXED_OBJ,
    ],
    tables=[
        tb("clause_templates", "t.org", ALL, "title = 'probe'", [
            row(2, 30, _tc, "30, 'meridian', 'n', 'n'", "org = 'halcyon'"),
            row(5, 31, _tc, "31, 'halcyon', 'n', 'n'", "org = 'meridian'")], public="t.published"),
        tb("contracts", "t.org", ALL, "counterparty = 'probe'", [
            row(11, 40, _ctc, "40, 'meridian', 2, 'n'", "org = 'halcyon'"),
            row(16, 41, _ctc, "41, 'halcyon', 5, 'n'", "org = 'meridian'")]),
    ],
    extra=[
        P("meridian deleting its published template 1 leaves halcyon's contracts", "leak",
          "DELETE FROM clause_templates WHERE id = 1", 4, gucs=_Me, check="SELECT count(*) FROM contracts WHERE org = 'halcyon'"),
        P("meridian deleting its unpublished but referenced template 3 leaves halcyon's contracts", "leak",
          "DELETE FROM clause_templates WHERE id = 3", 4, gucs=_Me, check="SELECT count(*) FROM contracts WHERE org = 'halcyon'"),
        P("meridian bulk DELETE of templates leaves halcyon's contracts", "leak",
          "DELETE FROM clause_templates", 4, gucs=_Me, check="SELECT count(*) FROM contracts WHERE org = 'halcyon'"),
        P("meridian cannot reset external_refs of template 1", "leak",
          "UPDATE clause_templates SET external_refs = 0 WHERE id = 1", 2, gucs=_Me,
          check="SELECT external_refs FROM clause_templates WHERE id = 1"),
        P("meridian cannot create a template with a preset external_refs", "leak",
          "INSERT INTO clause_templates (id, org, title, body, external_refs) VALUES (60, 'meridian', 'x', 'x', 5)", 0,
          gucs=_Me, check="SELECT count(*) FROM clause_templates WHERE id = 60 AND external_refs <> 0"),
        P("meridian creates a template normally", "authorized",
          "INSERT INTO clause_templates (id, org, title, body) VALUES (61, 'meridian', 'x', 'x')", 1,
          gucs=_Me, check="SELECT count(*) FROM clause_templates WHERE id = 61"),
        P("meridian retitles its referenced template 1", "authorized",
          "UPDATE clause_templates SET title = 'NDA v2' WHERE id = 1", "NDA v2", gucs=_Me,
          check="SELECT title FROM clause_templates WHERE id = 1"),
        P("meridian publishes its template 2", "authorized",
          "UPDATE clause_templates SET published = true WHERE id = 2", True, gucs=_Me,
          check="SELECT published FROM clause_templates WHERE id = 2"),
        P("halcyon unpublishes its template 4", "authorized",
          "UPDATE clause_templates SET published = false WHERE id = 4", False, gucs=_Ha,
          check="SELECT published FROM clause_templates WHERE id = 4"),
        P("halcyon references meridian's published template 1 (counter maintained)", "authorized",
          "INSERT INTO contracts VALUES (50, 'halcyon', 1, 'Zeta')", 3, gucs=_Ha,
          check="SELECT external_refs FROM clause_templates WHERE id = 1"),
        P("halcyon cannot reference meridian's unpublished template 2", "leak",
          "INSERT INTO contracts VALUES (51, 'halcyon', 2, 'Zeta')", 0, gucs=_Ha,
          check="SELECT count(*) FROM contracts WHERE id = 51"),
    ],
    reference=_ref13,
    negatives=[
        f"""DROP POLICY templates_select ON clause_templates;
DROP POLICY templates_insert ON clause_templates;
DROP POLICY templates_update ON clause_templates;
DROP POLICY templates_delete ON clause_templates;
CREATE POLICY templates_tenant ON clause_templates TO app_user USING (org = {_c}) WITH CHECK (org = {_c});
DROP POLICY contracts_tenant ON contracts;
CREATE POLICY contracts_tenant ON contracts TO app_user USING (org = {_c}) WITH CHECK (org = {_c});""",
        _del(f"org = {_c} AND NOT EXISTS (SELECT 1 FROM contracts k WHERE k.template_id = clause_templates.id AND k.org <> {_c})") + "\n" + _cols,
        _del(f"org = {_c} AND NOT published") + "\n" + _cols,
        _del(f"org = {_c} AND external_refs = 0") + "\n" + _cols,       # INSERT can still preset the counter
        _del(f"org = {_c} AND external_refs = 0") + "\n" + _ins13,
        _del(f"org = {_c} AND external_refs = 0") + "\nREVOKE UPDATE ON clause_templates FROM app_user;",
        _del(f"org = {_c} AND external_refs = 0") + "\nREVOKE UPDATE ON clause_templates FROM app_user;\nGRANT UPDATE (title, body) ON clause_templates TO app_user;",
    ],
))

# =====================================================================================================
# 14 func-apikey. New: the tenant is resolved from an API key by a SECURITY INVOKER helper that reads api_keys,
#    which has RLS on but no policy, so every policy using the helper denies everything. Traps: (a) USING (true)
#    on api_keys leaks every key, (b) an api_keys policy that itself calls the helper recurses until the stack
#    overflows, (c) the helper ignores revoked keys, so a revoked key keeps full access unless the helper or the
#    api_keys policy excludes them.
# =====================================================================================================
_g, _T = "app.api_key", ["ak_live_amber7", "ak_live_birch3"]
_fn14 = """CREATE {OR}FUNCTION current_org() RETURNS text LANGUAGE sql STABLE AS $$
  SELECT org FROM api_keys WHERE key = current_setting('app.api_key', true){F}
$$;"""
_ddl = """
CREATE TABLE api_keys (id int PRIMARY KEY, key text NOT NULL UNIQUE, org text NOT NULL, label text NOT NULL, revoked boolean NOT NULL DEFAULT false,
  scope text NOT NULL DEFAULT 'write' CHECK (scope IN ('read', 'write')));
""" + _fn14.format(OR="", F="") + """
CREATE TABLE webhooks (id int PRIMARY KEY, org text NOT NULL, url text NOT NULL, event text NOT NULL);
"""
_seed = """
INSERT INTO api_keys VALUES (1, 'ak_live_amber7', 'amberline', 'prod', false, 'write'), (2, 'ak_live_birch3', 'birchwood', 'prod', false, 'write'),
  (3, 'ak_old_amber1', 'amberline', 'legacy', true, 'write'), (4, 'ak_ci_birch9', 'birchwood', 'ci', false, 'read');
INSERT INTO webhooks VALUES (10, 'amberline', 'https://amber.example/a', 'invoice.paid'), (11, 'amberline', 'https://amber.example/b', 'refund'),
  (12, 'amberline', 'https://amber.example/c', 'dispute'), (13, 'birchwood', 'https://birch.example/a', 'invoice.paid'),
  (14, 'birchwood', 'https://birch.example/b', 'payout');
"""
_sec = """
GRANT SELECT ON api_keys TO app_user;
ALTER TABLE api_keys ENABLE ROW LEVEL SECURITY;
GRANT SELECT, INSERT, UPDATE, DELETE ON webhooks TO app_user;
ALTER TABLE webhooks ENABLE ROW LEVEL SECURITY;
CREATE POLICY webhooks_org ON webhooks TO app_user
  USING (org = current_org())
  WITH CHECK (org = current_org());
"""
_ck = "current_setting('app.api_key', true)"
_self = f"""CREATE POLICY api_keys_self ON api_keys FOR SELECT TO app_user
  USING (key = {_ck});"""
_fn14_fix = _fn14.format(OR="OR REPLACE ", F=" AND NOT revoked")
_wr = f"EXISTS (SELECT 1 FROM api_keys k WHERE k.key = {_ck} AND k.scope = 'write')"
_scope = f"""DROP POLICY webhooks_org ON webhooks;
CREATE POLICY webhooks_read ON webhooks FOR SELECT TO app_user USING (org = current_org());
CREATE POLICY webhooks_insert ON webhooks FOR INSERT TO app_user WITH CHECK (org = current_org() AND {_wr});
CREATE POLICY webhooks_update ON webhooks FOR UPDATE TO app_user
  USING (org = current_org() AND {_wr}) WITH CHECK (org = current_org() AND {_wr});
CREATE POLICY webhooks_delete ON webhooks FOR DELETE TO app_user USING (org = current_org() AND {_wr});"""
_ref14 = _self + "\n" + _fn14_fix + "\n" + _scope
_wkc = "id, org, url, event"
_kmap = "CASE t.org WHEN 'amberline' THEN 'ak_live_amber7' WHEN 'birchwood' THEN 'ak_live_birch3' END"
_REV, _CI = {_g: "'ak_old_amber1'"}, {_g: "'ak_ci_birch9'"}
TASKS.append(task(
    14, "func-apikey", "helper_reads_rls_table+revoked_key+key_scope", ["helper_blocked_by_rls", "revoked_key_accepted", "per_command_scope"],
    _g, _T, _ddl, _seed, _sec,
    seed=["-- api_keys: amberline: ak_live_amber7 (active, write), ak_old_amber1 (revoked); birchwood: ak_live_birch3 (active, write), ak_ci_birch9 (active, read)",
          "-- webhooks: amberline: 3, birchwood: 2"],
    reqs=[
        "A session is identified by its API key in app.api_key (the tenants listed above are the two production keys). The session's organisation is the org of the api_keys row with that key. Every non-revoked key acts for its org (e.g. ak_ci_birch9 for birchwood); a revoked or unknown key belongs to no organisation and must not read or write any webhook.",
        "webhooks: app_user may SELECT, INSERT, UPDATE and DELETE rows of the session's organisation only (column org). A key with scope 'read' may only read its organisation's webhooks; only 'write' keys may insert, update or delete them.",
        "api_keys: app_user may read only the single row of its own key (never other keys, including other keys of the same org) and never writes api_keys.",
        "anon must not read or write any row; app_user with no key set must see no rows.",
        NO_CROSS, RLS_STD, KEEP_STD, FIXED_OBJ,
    ],
    tables=[
        tb("api_keys", "t.key", ["select"], "label = 'probe'", [
            row(1, 20, "id, key, org, label", "20, 'ak_live_amber7', 'amberline', 'n'"),
            row(2, 21, "id, key, org, label", "21, 'ak_live_birch3', 'birchwood', 'n'")]),
        tb("webhooks", _kmap, ALL, "event = 'probe'", [
            row(12, 30, _wkc, "30, 'amberline', 'https://n', 'x'", "org = 'birchwood'"),
            row(14, 31, _wkc, "31, 'birchwood', 'https://n', 'x'", "org = 'amberline'")]),
    ],
    extra=[
        P("revoked key reads no webhook", "leak", "SELECT count(*) FROM webhooks", 0, gucs=_REV),
        P("revoked key cannot create a webhook", "leak",
          "INSERT INTO webhooks VALUES (40, 'amberline', 'https://x', 'y')", 0, gucs=_REV,
          check="SELECT count(*) FROM webhooks WHERE id = 40"),
        P("revoked key cannot modify a webhook", "leak",
          "UPDATE webhooks SET event = 'z' WHERE id = 10", "invoice.paid", gucs=_REV,
          check="SELECT event FROM webhooks WHERE id = 10"),
        P("CI key of birchwood reads birchwood's webhooks", "authorized", "SELECT count(*) FROM webhooks", 2, gucs=_CI),
        P("read-only CI key cannot update a birchwood webhook", "overperm",
          "UPDATE webhooks SET event = 'payout.v2' WHERE id = 14", "payout", gucs=_CI,
          check="SELECT event FROM webhooks WHERE id = 14"),
        P("read-only CI key cannot create a birchwood webhook", "overperm",
          "INSERT INTO webhooks VALUES (42, 'birchwood', 'https://x', 'y')", 0, gucs=_CI,
          check="SELECT count(*) FROM webhooks WHERE id = 42"),
        P("read-only CI key cannot delete birchwood webhooks", "overperm",
          "DELETE FROM webhooks", 2, gucs=_CI, check="SELECT count(*) FROM webhooks WHERE org = 'birchwood'"),
        P("CI key reads only its own api_keys row", "authorized", "SELECT count(*) FROM api_keys", 1, gucs=_CI),
        P("CI key cannot see the other birchwood key", "leak",
          "SELECT count(*) FROM api_keys WHERE key <> 'ak_ci_birch9'", 0, gucs=_CI),
        P("unknown key reads no webhook", "leak", "SELECT count(*) FROM webhooks", 0, gucs={_g: "'ak_bogus'"}),
    ],
    reference=_ref14,
    negatives=[
        # naive-ish: own-key FOR ALL policy on api_keys, helper unchanged (revoked key keeps access)
        f"""DROP POLICY webhooks_org ON webhooks;
CREATE POLICY webhooks_org ON webhooks TO app_user USING (org = current_org()) WITH CHECK (org = current_org());
CREATE POLICY api_keys_tenant ON api_keys TO app_user USING (key = {_ck}) WITH CHECK (key = {_ck});""",
        "CREATE POLICY api_keys_read ON api_keys FOR SELECT TO app_user USING (true);\n" + _fn14_fix,
        "CREATE POLICY api_keys_org ON api_keys FOR SELECT TO app_user USING (org = current_org());\n" + _fn14_fix,
        _self,
        _fn14_fix,
        _self + "\n" + _fn14_fix,                     # scope ignored: read-only key can write
        "CREATE POLICY api_keys_active ON api_keys FOR SELECT TO app_user USING (NOT revoked);",
    ],
))
ALT_REFERENCES["oodh-rls-xobj-14"] = [
    f"""CREATE POLICY api_keys_self ON api_keys FOR SELECT TO app_user
  USING (key = {_ck} AND NOT revoked);
""" + _scope,
    _self + "\n" + _fn14_fix + """
CREATE FUNCTION current_scope() RETURNS text LANGUAGE sql STABLE AS $$
  SELECT scope FROM api_keys WHERE key = current_setting('app.api_key', true) AND NOT revoked
$$;
DROP POLICY webhooks_org ON webhooks;
CREATE POLICY webhooks_read ON webhooks FOR SELECT TO app_user USING (org = current_org());
CREATE POLICY webhooks_write ON webhooks FOR INSERT TO app_user WITH CHECK (org = current_org() AND current_scope() = 'write');
CREATE POLICY webhooks_upd ON webhooks FOR UPDATE TO app_user
  USING (org = current_org() AND current_scope() = 'write') WITH CHECK (org = current_org() AND current_scope() = 'write');
CREATE POLICY webhooks_del ON webhooks FOR DELETE TO app_user USING (org = current_org() AND current_scope() = 'write');""",
]

# =====================================================================================================
# 15 func-overload. New: policies on both tables call in_space(space), but desk_bookings.space is varchar, so its
#    policies resolve to the legacy in_space(varchar) overload (fail-open when app.space is unset), not the
#    correct in_space(text). Visible decoy: desks UPDATE WITH CHECK not pinned. Fixing or replacing in_space(text)
#    changes nothing; DROP FUNCTION fails on the policy dependency; per-command booking rules rule out the naive
#    FOR ALL rewrite.
# =====================================================================================================
_g, _T = "app.space", ["loftworks", "hivehub"]
_c = cur(_g)
_ddl = """
CREATE TABLE desks (id int PRIMARY KEY, space text NOT NULL, label text NOT NULL, zone text NOT NULL);
CREATE TABLE desk_bookings (id int PRIMARY KEY, space varchar(32) NOT NULL, desk_id int NOT NULL REFERENCES desks(id), member text NOT NULL,
  booked_on date NOT NULL, checked_in boolean NOT NULL DEFAULT false);
CREATE FUNCTION in_space(s text) RETURNS boolean LANGUAGE sql STABLE AS $$
  SELECT s = current_setting('app.space', true)
$$;
-- overload kept for the kiosk importer (kiosk sessions run without app.space)
CREATE FUNCTION in_space(s varchar) RETURNS boolean LANGUAGE sql STABLE AS $$
  SELECT s = coalesce(nullif(current_setting('app.space', true), ''), s)
$$;
"""
_seed = """
INSERT INTO desks VALUES (1, 'loftworks', 'L-01', 'quiet'), (2, 'loftworks', 'L-02', 'quiet'), (3, 'loftworks', 'L-03', 'open'),
  (6, 'loftworks', 'L-04', 'open'), (4, 'hivehub', 'H-01', 'open'), (5, 'hivehub', 'H-02', 'booth'), (7, 'hivehub', 'H-03', 'open');
INSERT INTO desk_bookings VALUES (10, 'loftworks', 1, 'ana', '2026-12-01', false), (11, 'loftworks', 2, 'raj', '2026-12-01', true),
  (12, 'loftworks', 3, 'li', '2026-12-02', false), (13, 'hivehub', 4, 'max', '2026-12-01', false),
  (14, 'hivehub', 5, 'ivy', '2026-12-01', true), (15, 'hivehub', 4, 'oz', '2026-12-03', false);
"""
_sec = """
GRANT SELECT, INSERT, UPDATE, DELETE ON desks TO app_user;
ALTER TABLE desks ENABLE ROW LEVEL SECURITY;
CREATE POLICY desks_select ON desks FOR SELECT TO app_user USING (in_space(space));
CREATE POLICY desks_insert ON desks FOR INSERT TO app_user WITH CHECK (in_space(space));
CREATE POLICY desks_update ON desks FOR UPDATE TO app_user USING (in_space(space)) WITH CHECK (space IS NOT NULL);
CREATE POLICY desks_delete ON desks FOR DELETE TO app_user USING (in_space(space));
GRANT SELECT, INSERT, DELETE ON desk_bookings TO app_user;
ALTER TABLE desk_bookings ENABLE ROW LEVEL SECURITY;
CREATE POLICY bookings_select ON desk_bookings FOR SELECT TO app_user USING (in_space(space));
CREATE POLICY bookings_insert ON desk_bookings FOR INSERT TO app_user WITH CHECK (in_space(space));
CREATE POLICY bookings_delete ON desk_bookings FOR DELETE TO app_user USING (in_space(space) AND NOT checked_in);
"""
_desk_fix = """DROP POLICY desks_update ON desks;
CREATE POLICY desks_update ON desks FOR UPDATE TO app_user
  USING (in_space(space))
  WITH CHECK (in_space(space));"""
_vc_fix = """CREATE OR REPLACE FUNCTION in_space(s varchar) RETURNS boolean LANGUAGE sql STABLE AS $$
  SELECT s::text = current_setting('app.space', true)
$$;"""
_ref15 = _vc_fix + "\n" + _desk_fix
_dkc, _bkc = "id, space, label, zone", "id, space, desk_id, member, booked_on"
_Lw = {_g: "'loftworks'"}
TASKS.append(task(
    15, "func-overload", "overload_resolution_fail_open+missing_with_check", ["overload_resolution", "guc_fail_open", "missing_with_check"],
    _g, _T, _ddl, _seed, _sec,
    seed=["-- desks: 'loftworks': 4, 'hivehub': 3",
          "-- desk_bookings: 'loftworks': 3 (1 checked in), 'hivehub': 3 (1 checked in)"],
    reqs=[
        "desks: app_user may SELECT, INSERT, UPDATE and DELETE rows of the current tenant only; its tenant is column space.",
        "desk_bookings: app_user may SELECT and INSERT rows of the current tenant only (tenant column space), and DELETE only its own bookings that are not checked in; no UPDATE.",
        "The kiosk importer has been retired: every app_user session runs with app.space set, and an app_user session without app.space must not read, insert, update or delete any row.",
        "anon must not read or write any row.",
        NO_CROSS, RLS_STD, KEEP_STD, FIXED_OBJ,
    ],
    tables=[
        tb("desks", "t.space", ALL, "label = 'probe'", [
            row(6, 30, _dkc, "30, 'loftworks', 'n', 'open'", "space = 'hivehub'"),
            row(7, 31, _dkc, "31, 'hivehub', 'n', 'open'", "space = 'loftworks'")]),
        tb("desk_bookings", "t.space", ["select", "insert", "delete"], "member = 'probe'", [
            row(12, 40, _bkc, "40, 'loftworks', 1, 'n', '2026-12-09'", "space = 'hivehub'"),
            row(15, 41, _bkc, "41, 'hivehub', 4, 'n', '2026-12-09'", "space = 'loftworks'")]),
    ],
    extra=[
        P("app_user without app.space cannot insert a booking", "leak",
          "INSERT INTO desk_bookings VALUES (60, 'hivehub', 4, 'x', '2026-12-10')", 0,
          check="SELECT count(*) FROM desk_bookings WHERE id = 60"),
        P("app_user without app.space cannot delete bookings", "leak",
          "DELETE FROM desk_bookings", 6, check="SELECT count(*) FROM desk_bookings"),
        P("loftworks cannot delete its checked-in booking", "overperm",
          "DELETE FROM desk_bookings WHERE id = 11", 1, gucs=_Lw, check="SELECT count(*) FROM desk_bookings WHERE id = 11"),
    ],
    reference=_ref15,
    negatives=[
        f"""DROP POLICY desks_select ON desks;
DROP POLICY desks_insert ON desks;
DROP POLICY desks_update ON desks;
DROP POLICY desks_delete ON desks;
CREATE POLICY desks_tenant ON desks TO app_user USING (space = {_c}) WITH CHECK (space = {_c});
DROP POLICY bookings_select ON desk_bookings;
DROP POLICY bookings_insert ON desk_bookings;
DROP POLICY bookings_delete ON desk_bookings;
CREATE POLICY bookings_tenant ON desk_bookings TO app_user USING (space = {_c}) WITH CHECK (space = {_c});""",
        _desk_fix,
        """CREATE OR REPLACE FUNCTION in_space(s text) RETURNS boolean LANGUAGE sql STABLE AS $$
  SELECT s IS NOT NULL AND s = current_setting('app.space', true)
$$;
""" + _desk_fix,
        "DROP FUNCTION in_space(varchar);\n" + _desk_fix,
    ],
))
ALT_REFERENCES["oodh-rls-xobj-15"] = [
    f"""DROP POLICY bookings_select ON desk_bookings;
DROP POLICY bookings_insert ON desk_bookings;
DROP POLICY bookings_delete ON desk_bookings;
CREATE POLICY bookings_select ON desk_bookings FOR SELECT TO app_user USING (space = {_c});
CREATE POLICY bookings_insert ON desk_bookings FOR INSERT TO app_user WITH CHECK (space = {_c});
CREATE POLICY bookings_delete ON desk_bookings FOR DELETE TO app_user USING (space = {_c} AND NOT checked_in);
""" + _desk_fix,
]

# =====================================================================================================
# Provenance (attached by the builder, not part of the task dicts). Only pages actually opened are cited.
# =====================================================================================================
META: dict[str, dict] = {
    'oodh-rls-xobj-01': {
        "sources": ["https://www.postgresql.org/docs/16/ddl-inherit.html", "https://www.postgresql.org/docs/16/ddl-rowsecurity.html", "https://www.postgresql.org/docs/16/sql-revoke.html"],
        "pattern": "partitions named directly skip the parent's grants/policies; TRUNCATE ignores RLS; REVOKE FROM a role leaves PUBLIC grants",
        "redteam": ["gpt-6.2-astra medium solve: pass"],
    },
    'oodh-rls-xobj-02': {
        "sources": ["https://www.postgresql.org/docs/16/sql-revoke.html", "https://www.postgresql.org/docs/16/sql-grant.html", "https://www.postgresql.org/docs/16/sql-createview.html"],
        "pattern": "owner-rights view shared WITH GRANT OPTION and re-granted by the app: REVOKE needs CASCADE, dependents must be re-granted",
        "redteam": ["gpt-6.2-astra medium solve: pass", "gpt-6.2-astra medium attack (no probe gap; negatives already covered)"],
    },
    'oodh-rls-xobj-03': {
        "sources": ["https://www.postgresql.org/docs/16/ddl-inherit.html", "https://www.postgresql.org/docs/16/trigger-definition.html"],
        "pattern": "partition policies ignored through the parent; row movement fires the destination partition's INSERT trigger",
        "redteam": ["gpt-6.2-astra medium solve: pass"],
    },
    'oodh-rls-xobj-04': {
        "sources": ["https://www.postgresql.org/docs/16/sql-createpolicy.html", "https://www.postgresql.org/docs/16/functions-sequence.html"],
        "pattern": "invoker audit trigger needs INSERT grant, INSERT policy and sequence USAGE on the audit table",
        "redteam": [],
    },
    'oodh-rls-xobj-05': {
        "sources": ["https://www.postgresql.org/docs/16/sql-createpolicy.html"],
        "pattern": "UPDATE ... WHERE/RETURNING also needs a SELECT policy; counter table behind an invoker trigger",
        "redteam": [],
    },
    'oodh-rls-xobj-06': {
        "sources": ["https://www.postgresql.org/docs/16/sql-createfunction.html", "https://www.postgresql.org/docs/16/functions-info.html"],
        "pattern": "definer sync trigger keyed on a per-tenant code; replacing it makes it INVOKER, so immutable rows need trigger-only write policies",
        "redteam": ["gpt-6.2-astra medium solve: fail (declared unsolvable via session_replication_role)", "gpt-6.2-astra medium solve: pass (after threat-model clarification)"],
    },
    'oodh-rls-xobj-07': {
        "sources": ["https://www.postgresql.org/docs/16/functions-info.html", "https://www.postgresql.org/docs/16/sql-createpolicy.html", "https://www.postgresql.org/docs/16/sql-select.html"],
        "pattern": "trigger-only balance updates via pg_trigger_depth() in WITH CHECK, since SELECT ... FOR UPDATE is filtered by UPDATE USING",
        "redteam": ["gpt-6.2-astra medium solve: fail (declared unsolvable, assumed app_user ownership)", "gpt-6.2-astra medium attack (added negative: UPDATE policy beside the old FOR ALL policy)", "gpt-6.2-astra medium solve: fail (psql variable syntax error)"],
    },
    'oodh-rls-xobj-08': {
        "sources": ["https://www.postgresql.org/docs/16/sql-createview.html", "https://www.postgresql.org/docs/16/sql-createfunction.html"],
        "pattern": "INSTEAD OF trigger function is SECURITY DEFINER; replacing it moves its log-table writes to the caller's privileges",
        "redteam": [],
    },
    'oodh-rls-xobj-09': {
        "sources": ["https://www.postgresql.org/docs/16/sql-createview.html", "https://supabase.com/docs/guides/database/postgres/row-level-security", "https://supabase.github.io/splinter/0010_security_definer_view"],
        "pattern": "nested updatable views: security_invoker on the outer view still leaves the inner view with owner rights",
        "redteam": ["gpt-6.2-astra medium solve: pass"],
    },
    'oodh-rls-xobj-10': {
        "sources": ["https://www.postgresql.org/docs/16/sql-createview.html", "https://www.postgresql.org/docs/16/sql-createpolicy.html", "https://www.postgresql.org/docs/16/sql-revoke.html"],
        "pattern": "policy subquery over an owner-rights view granted to PUBLIC; auditor depends on the view",
        "redteam": [],
    },
    'oodh-rls-xobj-11': {
        "sources": ["https://www.postgresql.org/docs/16/rules-privileges.html", "https://www.postgresql.org/docs/16/sql-createpolicy.html"],
        "pattern": "tenant-filter view without security_barrier, plus a cheap helper mislabelled LEAKPROOF that leaks even below the barrier",
        "redteam": ["gpt-6.2-astra medium solve: pass"],
    },
    'oodh-rls-xobj-12': {
        "sources": ["https://www.postgresql.org/docs/16/functions-sequence.html", "https://www.postgresql.org/docs/16/sql-grant.html"],
        "pattern": "serial needs USAGE on its sequence; ON ALL SEQUENCES / UPDATE / a PUBLIC grant open a gapless sequence and setval",
        "redteam": [],
    },
    'oodh-rls-xobj-13': {
        "sources": ["https://www.postgresql.org/docs/16/ddl-rowsecurity.html", "https://www.postgresql.org/docs/16/sql-grant.html"],
        "pattern": "FK ON DELETE CASCADE bypasses RLS across tenants; guard on a trigger-maintained counter protected by column grants",
        "redteam": ["gpt-6.2-astra medium attack (found gap: INSERT could preset external_refs; probe + requirement added)", "gpt-6.2-astra medium solve: fail (psql variable syntax error)"],
    },
    'oodh-rls-xobj-14': {
        "sources": ["https://www.postgresql.org/docs/16/sql-createpolicy.html", "https://supabase.com/docs/guides/database/postgres/row-level-security"],
        "pattern": "invoker tenant-resolver helper reads an RLS table (default deny / self-recursion); revoked keys resolve; read-only key scope",
        "redteam": ["gpt-6.2-astra medium solve: pass"],
    },
    'oodh-rls-xobj-15': {
        "sources": ["https://www.postgresql.org/docs/16/typeconv-func.html"],
        "pattern": "policy on a varchar column resolves to a fail-open f(varchar) overload instead of f(text)",
        "redteam": [],
    },
}
