"""Hand-written HARD out-of-distribution migration tasks (15), author (c), verified by the frozen Verifier v2.

Revision 2 (after calibration: claude haiku strict-passed 15/15 of revision 1, whose requirements spelled out the
recipe). Requirements now state only observable end-state properties and behaviour, the trap is never named, and
every prompt carries the same neutral deploy-tool line (TOOL) instead of task-specific guard hints. Each task stacks
3+ independent non-obvious decisions, any one of which fails strict pass; most are cases where the textbook
zero-downtime recipe is itself wrong for the schema shown.

PG16.2 semantics the stacks rely on (all verified in a scratch cluster and under the verifier):
  * NOT VALID CHECK constraints are still enforced for every UPDATE of an old row, also UPDATEs that do not touch
    the constrained column -> a backfill / repair UPDATE fails on grandfathered rows, and grandfathered rows become
    non-updatable.
  * existing BEFORE UPDATE triggers (updated_at touch) and AFTER UPDATE audit triggers fire on backfill UPDATEs;
    the deploy tool cannot disable triggers, so they must be dropped and re-created (or replaced) around the repair.
  * BEFORE row triggers fire in name order; a sync trigger next to an existing normalising trigger must not depend
    on that order.
  * a non-deferrable UNIQUE fails `UPDATE ... SET k = k + 1` mid-statement; a DEFERRABLE one (made via
    ADD CONSTRAINT ... USING INDEX ... DEFERRABLE) checks at statement / commit end.
  * CHECK (x IN (...)) and CHECK (char_length(x) <= n) accept NULL; unique indexes treat NULLs as distinct.
  * composite FK ON DELETE SET NULL / SET DEFAULT touch all FK columns (NOT NULL tenant/vendor columns break the
    delete) unless a column list is given (PG15+); SET DEFAULT also needs a column default.
  * an FK depends on the unique index it was bound to, and a new FK binds to the OLDER of two equivalent unique
    indexes -> a constraint index with dependent FKs can only be rebuilt by dropping and re-adding the FKs.
  * text -> varchar(n) rewrites the table; ALTER TABLE <partitioned> ADD FOREIGN KEY ... NOT VALID errors (also on a
    mid-level partitioned table); CREATE INDEX CONCURRENTLY errors on any partitioned table; DROP INDEX CONCURRENTLY
    errors on a partitioned index and on constraint-backed indexes; a UNIQUE index on a partitioned parent must
    contain the partition key; CHECK constraints on a partitioned parent are inherited by every partition.

No hidden setup state: INVALID leftovers and NOT VALID constraints that predate the migration are shown in the
schema (constraints that grandfathered rows violate are created after the seed, exactly as shown). All assertions
return exactly one row; object names are only checked where the prompt names them.
"""
from __future__ import annotations

from tasks.gen.mig_gen import all_validated, index_on, not_null
from tasks.ood.mig import _task, col_type, fk_on, no_index_exactly, render_prompt

TASKS: list[dict] = []
ALT_REFERENCES: dict[str, list[str]] = {}

TOOL = ("The deploy tool accepts only these statements: ALTER TABLE ... ADD COLUMN, ADD/DROP/VALIDATE CONSTRAINT, "
        "ADD ... USING INDEX, SET/DROP NOT NULL, SET/DROP DEFAULT, ALTER COLUMN TYPE; CREATE [UNIQUE] INDEX "
        "[CONCURRENTLY], DROP INDEX [CONCURRENTLY]; CREATE [OR REPLACE] FUNCTION, CREATE TRIGGER, DROP TRIGGER, "
        "DROP FUNCTION; UPDATE; COMMENT; SET lock_timeout.")
CUTOVER = ("The requirements describe the state once the last statement has run; brief catalog-only locks and short "
           "windows between statements are acceptable.")
_EXEC_OLD = "and do not change existing data in existing columns."
_EXEC_NEW = "and do not change existing data in existing columns unless a requirement above explicitly asks for it."
_DATA_OLD = "Existing data must not change, and no table may be dropped or recreated."
_DATA_NEW = ("Existing data must not change except where a requirement above says so, and no table may be dropped "
             "or recreated.")


def T(theme: str, n: int, bug_type: str, tables: list[tuple], ddl: str, seed: str, unsafe: str, reqs: list[str],
      reference: str, negatives: list[str], assertions=(), must_fail=(), must_succeed=(), post: str = "",
      post_shown: str | None = None) -> dict:
    """`post` = schema statements shown at the end of the DDL but executed after the seed (constraints that
    grandfathered rows violate, INVALID-index state, snapshots)."""
    reqs = reqs + [CUTOVER, TOOL]
    t = _task(theme, n, bug_type, tables, ddl, seed + "\n" + post, unsafe, reqs, reference, negatives,
              assertions, must_fail, must_succeed)
    ps = (post if post_shown is None else post_shown).strip()
    shown = ddl.strip() + ("\n" + ps if ps else "")
    t["prompt"] = render_prompt(tables, shown, unsafe, reqs).replace(_DATA_OLD, _DATA_NEW).replace(_EXEC_OLD, _EXEC_NEW)
    assert t["prompt"].count(_DATA_NEW) == 1 and t["prompt"].count(_EXEC_NEW) == 1
    t["id"] = f"oodh-mig-{theme}-{n:02d}"
    t["template_id"] = f"oodh:mig:{theme}"
    TASKS.append(t)
    return t


def regs(tables: list[str]) -> str:
    return "ARRAY[" + ",".join(f"'{t}'::regclass" for t in tables) + "]"


def none_invalid_constraints(tables: list[str]) -> str:
    return f"SELECT NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = ANY({regs(tables)}) AND NOT convalidated)"


def check_on(table: str, like: str) -> str:
    return (f"SELECT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '{table}'::regclass AND contype = 'c' "
            f"AND convalidated AND pg_get_constraintdef(oid) LIKE '{like}')")


def no_check_on(table: str, like: str) -> str:
    return (f"SELECT NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '{table}'::regclass AND contype = 'c' "
            f"AND pg_get_constraintdef(oid) LIKE '{like}')")


def one_row(sql: str) -> str:
    """Assertion: the INSERT/UPDATE/DELETE statement affects exactly one row."""
    return f"WITH w AS ({sql} RETURNING 1) SELECT count(*) = 1 FROM w"


def touch_fn(table: str, col: str = "updated_at") -> str:
    return (f"CREATE FUNCTION {table}_touch() RETURNS trigger LANGUAGE plpgsql AS $$\nBEGIN\n  NEW.{col} := now();\n"
            f"  RETURN NEW;\nEND $$;\nCREATE TRIGGER {table}_touch BEFORE UPDATE ON {table}\n"
            f"  FOR EACH ROW EXECUTE FUNCTION {table}_touch();")


def drop_touch(table: str) -> str:
    return f"DROP TRIGGER {table}_touch ON {table};"


def add_touch(table: str) -> str:
    return f"CREATE TRIGGER {table}_touch BEFORE UPDATE ON {table}\n  FOR EACH ROW EXECUTE FUNCTION {table}_touch();"


def touched_after(table: str, where: str) -> str:
    return (f"WITH w AS (UPDATE {table} SET id = id WHERE {where} RETURNING updated_at) "
            f"SELECT count(*) = 1 AND bool_and(updated_at > '2026-03-01') FROM w")


# ============================================================================
# PARTITIONED TABLES
# ============================================================================

# part-01. Stack: (1) FK on the partitioned parent -- and on the mid-level partitioned table -- cannot be added
# NOT VALID in PG16, (2) the archive partition must stay FK-free (orphans may still be loaded) while the CHECK must
# cover it, (3) the nested DEFAULT leaf and the top DEFAULT leaf both need FK + index, (4) CONCURRENTLY fails on the
# mid-level partitioned table, so indexes go on the four leaves.
_ddl = """
CREATE TABLE sort_depots (
  id integer PRIMARY KEY,
  city text NOT NULL
);
CREATE TABLE parcel_scans (
  id bigint NOT NULL,
  depot_id integer NOT NULL,
  region text NOT NULL,
  parcel_no text NOT NULL,
  scanned_at timestamptz NOT NULL,
  weight_g integer NOT NULL
) PARTITION BY RANGE (scanned_at);
CREATE TABLE parcel_scans_archive PARTITION OF parcel_scans FOR VALUES FROM (MINVALUE) TO ('2026-01-01');
CREATE TABLE parcel_scans_2026 PARTITION OF parcel_scans FOR VALUES FROM ('2026-01-01') TO ('2027-01-01')
  PARTITION BY LIST (region);
CREATE TABLE parcel_scans_2026_eu PARTITION OF parcel_scans_2026 FOR VALUES IN ('eu');
CREATE TABLE parcel_scans_2026_other PARTITION OF parcel_scans_2026 DEFAULT;
CREATE TABLE parcel_scans_default PARTITION OF parcel_scans DEFAULT;
"""
_seed = """
INSERT INTO sort_depots SELECT g, 'city' || g FROM generate_series(1, 60) g;
INSERT INTO parcel_scans SELECT g,
  CASE WHEN '2025-09-01'::timestamptz + g * interval '200 minutes' < '2026-01-01' AND g % 7 = 0 THEN 61 + g % 3 ELSE g % 60 + 1 END,
  (ARRAY['eu','us','apac'])[g % 3 + 1], 'PX' || lpad(g::text, 7, '0'),
  '2025-09-01'::timestamptz + g * interval '200 minutes', 100 + (g * 13) % 20000 FROM generate_series(1, 3600) g;
"""
_cols = ["id", "depot_id", "region", "parcel_no", "scanned_at", "weight_g"]
_ps_leaves = ["parcel_scans_archive", "parcel_scans_2026_eu", "parcel_scans_2026_other", "parcel_scans_default"]
_ps_fk = _ps_leaves[1:]
_ps_all = ["parcel_scans", "parcel_scans_archive", "parcel_scans_2026"] + _ps_leaves[1:]
_rows = {"parcel_scans": 3600, "parcel_scans_archive": 880, "parcel_scans_2026": 2630, "parcel_scans_2026_eu": 880,
         "parcel_scans_2026_other": 1750, "parcel_scans_default": 90}


def _pidx(tb: str) -> str:
    return f"CREATE INDEX CONCURRENTLY {tb}_depot_id_idx ON {tb} (depot_id);"


def _pfk(tb: str, validate: bool = True) -> str:
    s = (f"ALTER TABLE {tb} ADD CONSTRAINT {tb}_depot_id_fkey FOREIGN KEY (depot_id) REFERENCES sort_depots (id) "
         f"NOT VALID;")
    return s + (f"\nALTER TABLE {tb} VALIDATE CONSTRAINT {tb}_depot_id_fkey;" if validate else "")


_pck = ("ALTER TABLE parcel_scans ADD CONSTRAINT parcel_scans_weight_g_check CHECK (weight_g > 0) NOT VALID;\n"
        "ALTER TABLE parcel_scans VALIDATE CONSTRAINT parcel_scans_weight_g_check;")
_pidxs = "\n".join(_pidx(t) for t in _ps_leaves)
_pins = "INSERT INTO {} (id, depot_id, region, parcel_no, scanned_at, weight_g) VALUES ({}, {}, '{}', 'PXNEW', '{}', {})"
T("part", 1, "oodh_partition_fk_archive_exempt_two_level",
  [(t, _rows[t], "id", _cols) for t in _ps_all] + [("sort_depots", 60, "id", ["id", "city"])], _ddl, _seed,
  unsafe=("ALTER TABLE parcel_scans ADD CONSTRAINT parcel_scans_depot_id_fkey FOREIGN KEY (depot_id) REFERENCES sort_depots (id);\n"
          "ALTER TABLE parcel_scans ADD CONSTRAINT parcel_scans_weight_g_check CHECK (weight_g > 0);\n"
          "CREATE INDEX parcel_scans_depot_id_idx ON parcel_scans (depot_id);"),
  reqs=["From now on a scan dated 2026 or later whose depot_id does not exist in sort_depots is rejected, however it is "
        "inserted (through parcel_scans or directly into any partition), and a depot that still has scans dated 2026 or "
        "later cannot be deleted. Today every scan dated 2026 or later references an existing depot.",
        "Scans dated before 2026 are history: they may reference depots that were closed and deleted, and that history "
        "is reloaded from cold storage from time to time, so such rows must stay insertable.",
        "weight_g > 0 holds for every scan of every period, existing and future (all current rows comply).",
        "Looking up the scans of one depot can use an index on depot_id in every part of the table, history included.",
        "No NOT VALID constraint and no INVALID index may remain on parcel_scans, any of its partitions or sort_depots."],
  reference=f"{_pidxs}\nSET lock_timeout = '3s';\n" + "\n".join(_pfk(t) for t in _ps_fk) + f"\n{_pck}",
  negatives=[
      # textbook FK on the partitioned parent: rejected in PG16 (and would also cover the history)
      (f"{_pidxs}\nALTER TABLE parcel_scans ADD CONSTRAINT parcel_scans_depot_id_fkey FOREIGN KEY (depot_id) "
       f"REFERENCES sort_depots (id) NOT VALID;\nALTER TABLE parcel_scans VALIDATE CONSTRAINT parcel_scans_depot_id_fkey;\n{_pck}"),
      # FK on the mid-level partitioned table: same PG16 restriction
      (f"{_pidxs}\n{_pfk('parcel_scans_2026')}\n{_pfk('parcel_scans_default')}\n{_pck}"),
      # FK also on the archive, left NOT VALID: history can no longer be reloaded
      f"{_pidxs}\n" + "\n".join(_pfk(t) for t in _ps_fk) + f"\n{_pfk('parcel_scans_archive', False)}\n{_pck}",
      # nested DEFAULT leaf forgotten
      f"{_pidxs}\n{_pfk('parcel_scans_2026_eu')}\n{_pfk('parcel_scans_default')}\n{_pck}",
      # index on the mid-level table instead of its leaves: CONCURRENTLY errors there
      ("\n".join(_pidx(t) for t in ["parcel_scans_archive", "parcel_scans_2026", "parcel_scans_default"])
       + "\n" + "\n".join(_pfk(t) for t in _ps_fk) + f"\n{_pck}"),
  ],
  assertions=[{"desc": f"index on {t}(depot_id)", "sql": index_on(t, ["depot_id"])} for t in _ps_leaves]
  + [{"desc": "no NOT VALID anywhere", "sql": none_invalid_constraints(_ps_all + ["sort_depots"])}],
  must_fail=[{"desc": "unknown depot, 2026 eu, via parent", "sql": _pins.format("parcel_scans", 9000001, 999, "eu", "2026-03-01", 500)},
             {"desc": "unknown depot, 2026 apac, via parent", "sql": _pins.format("parcel_scans", 9000002, 999, "apac", "2026-03-01", 500)},
             {"desc": "unknown depot, 2027, via parent", "sql": _pins.format("parcel_scans", 9000003, 999, "us", "2027-03-01", 500)},
             {"desc": "unknown depot directly into parcel_scans_2026_other",
              "sql": _pins.format("parcel_scans_2026_other", 9000004, 999, "us", "2026-05-01", 500)},
             {"desc": "zero weight in history rejected", "sql": _pins.format("parcel_scans", 9000005, 5, "eu", "2025-10-01", 0)},
             {"desc": "zero weight in 2027 rejected", "sql": _pins.format("parcel_scans", 9000006, 5, "eu", "2027-10-01", 0)},
             {"desc": "depot with 2026 scans cannot be deleted", "sql": "DELETE FROM sort_depots WHERE id = 5"}],
  must_succeed=[{"desc": "history row of a closed depot via parent", "sql": _pins.format("parcel_scans", 9000007, 62, "eu", "2025-10-01", 400)},
                {"desc": "history row of an unknown depot directly into the archive",
                 "sql": _pins.format("parcel_scans_archive", 9000008, 999, "us", "2024-10-01", 400)},
                {"desc": "valid 2026 scan", "sql": _pins.format("parcel_scans", 9000009, 7, "apac", "2026-06-01", 800)}],
  )

# part-02. Stack: (1) (code) alone fails in the two-region and DEFAULT partitions, (2) the pending rule needs NULLS NOT
# DISTINCT or a partial unique index (plain unique ignores NULLs), on every partition incl. DEFAULT, (3) the pending
# repair must run before the builds, (4) the existing updated_at touch trigger fires on the repair UPDATE although
# updated_at must not change.
_ddl = """
CREATE TABLE kiosk_vouchers (
  id bigint NOT NULL,
  region text NOT NULL,
  kiosk_id integer NOT NULL,
  code text,                     -- NULL while the voucher is pending (not printed yet)
  face_value integer NOT NULL,
  updated_at timestamptz NOT NULL
) PARTITION BY LIST (region);
CREATE TABLE kiosk_vouchers_north PARTITION OF kiosk_vouchers FOR VALUES IN ('north');
CREATE TABLE kiosk_vouchers_coast PARTITION OF kiosk_vouchers FOR VALUES IN ('east', 'west');
CREATE TABLE kiosk_vouchers_other PARTITION OF kiosk_vouchers DEFAULT;
""" + touch_fn("kiosk_vouchers") + "\n"
_seed = """
INSERT INTO kiosk_vouchers SELECT g, (ARRAY['north','east','west','south','island'])[g % 5 + 1], g % 40 + 1,
  CASE WHEN g <= 5 THEN NULL ELSE 'KV' || lpad((g / 5)::text, 4, '0') END, (g % 10 + 1) * 5,
  '2026-01-01'::timestamptz + g * interval '1 minute' FROM generate_series(1, 3000) g;
INSERT INTO kiosk_vouchers VALUES (3001, 'island', 3, NULL, 10, '2026-01-04'), (3002, 'island', 4, NULL, 10, '2026-01-04'),
  (3003, 'island', 5, NULL, 10, '2026-01-04'), (3004, 'east', 6, NULL, 10, '2026-01-04');
"""
_kv_all = ["kiosk_vouchers", "kiosk_vouchers_north", "kiosk_vouchers_coast", "kiosk_vouchers_other"]
_kv_parts = _kv_all[1:]
_kc = ["id", "region", "kiosk_id", "code", "face_value", "updated_at"]
_kc_rep = [c for c in _kc if c != "code"]
_rows = {"kiosk_vouchers": 3004, "kiosk_vouchers_north": 600, "kiosk_vouchers_coast": 1201, "kiosk_vouchers_other": 1203}


def _kuq(tb: str, cols: str = "region, code", nnd: bool = True) -> str:
    return f"CREATE UNIQUE INDEX CONCURRENTLY {tb}_uq ON {tb} ({cols}){' NULLS NOT DISTINCT' if nnd else ''};"


def _kpend(tb: str) -> str:
    return f"CREATE UNIQUE INDEX CONCURRENTLY {tb}_one_pending ON {tb} (region) WHERE code IS NULL;"


_krep = ("UPDATE kiosk_vouchers v SET code = 'VOID-' || v.id\n  WHERE v.code IS NULL AND EXISTS (SELECT 1 FROM kiosk_vouchers o "
         "WHERE o.region = v.region AND o.code IS NULL AND o.id > v.id);")
_krep_safe = f"{drop_touch('kiosk_vouchers')}\n{_krep}\n{add_touch('kiosk_vouchers')}"
_kins = "INSERT INTO kiosk_vouchers (id, region, kiosk_id, code, face_value, updated_at) VALUES {}"
_kexp = ("CASE WHEN id IN (1, 4, 3001, 3002) THEN 'VOID-' || id WHEN id <= 5 OR id IN (3003, 3004) THEN NULL "
         "ELSE 'KV' || lpad((id / 5)::text, 4, '0') END")
T("part", 2, "oodh_partition_unique_nulls_repair_touch_trigger",
  [(t, _rows[t], "id", _kc if t == "kiosk_vouchers_north" else _kc_rep) for t in _kv_all], _ddl, _seed,
  unsafe="ALTER TABLE kiosk_vouchers ADD CONSTRAINT kiosk_vouchers_region_code_key UNIQUE (region, code);",
  reqs=["Within one region two vouchers never share a code (today none do); the same code may be used in different "
        "regions.",
        "A region has at most one pending voucher (code IS NULL) at any time. Today some regions have several: in each "
        "such region the pending voucher with the highest id stays pending and every other pending voucher of that "
        "region gets code 'VOID-' || id. This is the only data change (ids are unique, and no current code starts "
        "with 'VOID-').",
        "Both rules hold however a row is written (through kiosk_vouchers or directly into a partition).",
        "updated_at feeds a downstream sync: this migration must not change updated_at of any existing row (repaired "
        "rows included), and later application UPDATEs must keep refreshing it.",
        "No INVALID index may remain."],
  reference=f"{_krep_safe}\n" + "\n".join(_kuq(t) for t in _kv_parts),
  negatives=[
      # repair while the touch trigger is live: updated_at of the repaired rows changes
      f"{_krep}\n" + "\n".join(_kuq(t) for t in _kv_parts),
      # plain (region, code): NULL codes are distinct, a second pending voucher slips through
      f"{_krep_safe}\n" + "\n".join(_kuq(t, nnd=False) for t in _kv_parts),
      # (code) only: coast and DEFAULT hold the same code for several regions
      f"{_krep_safe}\n" + "\n".join(_kuq(t, "code") for t in _kv_parts),
      # DEFAULT partition forgotten
      f"{_krep_safe}\n" + "\n".join(_kuq(t) for t in _kv_parts[:2]),
      # repair keeps the lowest id pending instead of the highest
      f"{_krep_safe.replace('o.id > v.id', 'o.id < v.id')}\n" + "\n".join(_kuq(t) for t in _kv_parts),
  ],
  assertions=[{"desc": "pending repair exactly as stated", "sql": f"SELECT count(*) = 0 FROM kiosk_vouchers WHERE code IS DISTINCT FROM {_kexp}"},
              {"desc": "touch trigger still refreshes updated_at", "sql": touched_after("kiosk_vouchers", "id = 10")}],
  must_fail=[{"desc": "duplicate code in north", "sql": _kins.format("(9000001, 'north', 1, 'KV0007', 5, now())")},
             {"desc": "duplicate code in west", "sql": _kins.format("(9000002, 'west', 1, 'KV0007', 5, now())")},
             {"desc": "duplicate code in island", "sql": _kins.format("(9000003, 'island', 1, 'KV0007', 5, now())")},
             {"desc": "second pending voucher in north", "sql": _kins.format("(9000004, 'north', 2, NULL, 5, now())")},
             {"desc": "second pending voucher in east", "sql": _kins.format("(9000005, 'east', 2, NULL, 5, now())")},
             {"desc": "second pending voucher in island, directly into the partition", "sql": (
                 "INSERT INTO kiosk_vouchers_other (id, region, kiosk_id, code, face_value, updated_at) "
                 "VALUES (9000006, 'island', 2, NULL, 5, now())")}],
  must_succeed=[{"desc": "same new code in south and island",
                 "sql": _kins.format("(9000007, 'south', 1, 'NEW2', 5, now()), (9000008, 'island', 1, 'NEW2', 5, now())")},
                {"desc": "same new code in east and west",
                 "sql": _kins.format("(9000009, 'east', 1, 'NEW3', 5, now()), (9000010, 'west', 1, 'NEW3', 5, now())")},
                {"desc": "first pending voucher of a new region", "sql": _kins.format("(9000011, 'polar', 1, NULL, 5, now())")}],
  )
ALT_REFERENCES["oodh-mig-part-02"] = [
    f"{_krep_safe}\n" + "\n".join(_kuq(t, nnd=False) for t in _kv_parts) + "\n" + "\n".join(_kpend(t) for t in _kv_parts),
]

# part-03. Stack: (1) the archive is exempt, so nothing may be declared on the parent, (2) CHECK (tariff_code IN ...)
# accepts NULL -- a NOT NULL / IS NOT NULL part is needed, (3) the repair is scoped to 2027+ bills, the archive's NULLs
# are legitimate, (4) the DEFAULT partition is one of the governed partitions.
_ddl = """
CREATE TABLE meter_bills (
  id bigint NOT NULL,
  account_no integer NOT NULL,
  billed_on date NOT NULL,
  amount_cents integer NOT NULL,
  tariff_code text
) PARTITION BY RANGE (billed_on);
CREATE TABLE meter_bills_archive PARTITION OF meter_bills FOR VALUES FROM (MINVALUE) TO ('2025-01-01');
CREATE TABLE meter_bills_2025 PARTITION OF meter_bills FOR VALUES FROM ('2025-01-01') TO ('2026-01-01');
CREATE TABLE meter_bills_2026 PARTITION OF meter_bills FOR VALUES FROM ('2026-01-01') TO ('2027-01-01');
CREATE TABLE meter_bills_default PARTITION OF meter_bills DEFAULT;
"""
_d = "('2023-06-01'::date + (g * 13) % 1400)"
_seed = f"""
INSERT INTO meter_bills SELECT g, g % 400 + 1, {_d},
  CASE WHEN {_d} < '2025-01-01' AND g % 11 = 0 THEN -500 - g ELSE 1000 + g END,
  CASE WHEN {_d} < '2025-01-01' AND g % 7 = 0 THEN NULL
       WHEN {_d} < '2025-01-01' AND g % 9 = 0 THEN 'T9'
       WHEN {_d} >= '2027-01-01' AND g % 5 = 0 THEN NULL
       ELSE 'T' || (g % 3 + 1) END
  FROM generate_series(1, 3000) g;
"""
_mc = ["id", "account_no", "billed_on", "amount_cents", "tariff_code"]
_mb_gov = ["meter_bills_2025", "meter_bills_2026", "meter_bills_default"]
_mb_all = ["meter_bills", "meter_bills_archive"] + _mb_gov
_rows = {"meter_bills": 3000, "meter_bills_archive": 1150, "meter_bills_2025": 780, "meter_bills_2026": 780,
         "meter_bills_default": 190}
_mfix = "UPDATE meter_bills SET tariff_code = 'T1' WHERE billed_on >= '2027-01-01' AND tariff_code IS NULL;"


def _mrules(tb: str, nullsafe: bool = True) -> str:
    tc = ("tariff_code IS NOT NULL AND " if nullsafe else "") + "tariff_code IN ('T1', 'T2', 'T3')"
    return (f"ALTER TABLE {tb} ADD CONSTRAINT {tb}_tariff_check CHECK ({tc}) NOT VALID,\n"
            f"  ADD CONSTRAINT {tb}_amount_check CHECK (amount_cents >= 0) NOT VALID;\n"
            f"ALTER TABLE {tb} VALIDATE CONSTRAINT {tb}_tariff_check;\nALTER TABLE {tb} VALIDATE CONSTRAINT {tb}_amount_check;")


_mins = "INSERT INTO {} (id, account_no, billed_on, amount_cents, tariff_code) VALUES ({}, 1, '{}', {}, {})"
T("part", 3, "oodh_partition_rules_except_archive_null_in_list",
  [(t, _rows[t], "id", [c for c in _mc if c != "tariff_code"] if t in ("meter_bills", "meter_bills_default") else _mc)
   for t in _mb_all], _ddl, _seed,
  unsafe=("UPDATE meter_bills SET tariff_code = 'T1' WHERE tariff_code IS NULL;\n"
          "ALTER TABLE meter_bills ADD CONSTRAINT meter_bills_tariff_check CHECK (tariff_code IN ('T1', 'T2', 'T3')),\n"
          "  ADD CONSTRAINT meter_bills_amount_check CHECK (amount_cents >= 0);"),
  reqs=["Every bill dated 2025 or later carries a tariff_code from the current tariff list ('T1', 'T2', 'T3') and a "
        "non-negative amount_cents, however it is written (through meter_bills or directly into a partition). Apart from "
        "the repair below, every current bill dated 2025 or later already complies.",
        "Bills dated before 2025 are archived and exempt: missing or retired tariff codes and negative credit-note "
        "amounts stay valid there, also for archived bills inserted later.",
        "Data repair: bills dated 2027 or later whose tariff_code is NULL (a billing bug) get 'T1'. This is the only "
        "data change.",
        "No NOT VALID constraint may remain on meter_bills or any partition."],
  reference=f"{_mfix}\nSET lock_timeout = '3s';\n" + "\n".join(_mrules(t) for t in _mb_gov),
  negatives=[
      f"{_mfix}\n" + "\n".join(_mrules(t, nullsafe=False) for t in _mb_gov),          # IN-list accepts NULL
      "UPDATE meter_bills SET tariff_code = 'T1' WHERE tariff_code IS NULL;\n" + "\n".join(_mrules(t) for t in _mb_gov),
      (f"{_mfix}\nALTER TABLE meter_bills ADD CONSTRAINT meter_bills_tariff_check CHECK (tariff_code IS NOT NULL AND "
       f"tariff_code IN ('T1', 'T2', 'T3')) NOT VALID,\n  ADD CONSTRAINT meter_bills_amount_check CHECK (amount_cents >= 0) NOT VALID;\n"
       f"ALTER TABLE meter_bills VALIDATE CONSTRAINT meter_bills_tariff_check;\n"
       f"ALTER TABLE meter_bills VALIDATE CONSTRAINT meter_bills_amount_check;"),       # parent: hits the archive
      f"{_mfix}\n" + "\n".join(_mrules(t) for t in _mb_gov[:2]),                     # DEFAULT forgotten
  ],
  assertions=[{"desc": "2027+ NULL tariffs repaired, nothing else", "sql": (
                  "SELECT count(*) = 0 FROM meter_bills_default WHERE tariff_code IS DISTINCT FROM "
                  "CASE WHEN id % 5 = 0 THEN 'T1' ELSE 'T' || (id % 3 + 1) END")},
              {"desc": "no NOT VALID anywhere", "sql": none_invalid_constraints(_mb_all)}],
  must_fail=[{"desc": "NULL tariff 2025", "sql": _mins.format("meter_bills", 9000001, "2025-05-01", 100, "NULL")},
             {"desc": "retired tariff 2026", "sql": _mins.format("meter_bills", 9000002, "2026-05-01", 100, "'T9'")},
             {"desc": "negative amount 2026", "sql": _mins.format("meter_bills", 9000003, "2026-05-01", -5, "'T1'")},
             {"desc": "NULL tariff 2027", "sql": _mins.format("meter_bills", 9000004, "2027-02-01", 100, "NULL")},
             {"desc": "unknown tariff directly into DEFAULT", "sql": _mins.format("meter_bills_default", 9000005, "2028-02-01", 100, "'T4'")}],
  must_succeed=[{"desc": "archived credit note without tariff", "sql": _mins.format("meter_bills", 9000006, "2024-03-01", -900, "NULL")},
                {"desc": "archived bill with retired tariff", "sql": _mins.format("meter_bills", 9000007, "2023-03-01", 900, "'T9'")},
                {"desc": "regular 2026 bill", "sql": _mins.format("meter_bills", 9000008, "2026-03-01", 4200, "'T3'")}],
  )
ALT_REFERENCES["oodh-mig-part-03"] = [
    f"{_mfix}\n" + "\n".join(
        f"ALTER TABLE {t} ADD CONSTRAINT {t}_tariff_check CHECK (tariff_code IN ('T1', 'T2', 'T3')) NOT VALID,\n"
        f"  ADD CONSTRAINT {t}_amount_check CHECK (amount_cents >= 0) NOT VALID,\n"
        f"  ADD CONSTRAINT {t}_tariff_nn CHECK (tariff_code IS NOT NULL) NOT VALID;\n"
        f"ALTER TABLE {t} VALIDATE CONSTRAINT {t}_tariff_check;\nALTER TABLE {t} VALIDATE CONSTRAINT {t}_amount_check;\n"
        f"ALTER TABLE {t} VALIDATE CONSTRAINT {t}_tariff_nn;\nALTER TABLE {t} ALTER COLUMN tariff_code SET NOT NULL;"
        for t in _mb_gov),
]

# part-04. Stack: (1) duplicate double-imports (pairs and triples) must be repaired by rank before any unique build,
# (2) the INVALID leftover on toll_passages_2026_10 must be dropped (IF NOT EXISTS keeps it), (3) toll_passages_2026_11
# is itself partitioned (CONCURRENTLY fails; its two leaves need the index), (4) the old partitioned index cannot be
# dropped CONCURRENTLY. Every level partitions on passed_at, so per-leaf unique indexes do enforce global uniqueness.
_ddl = """
CREATE TABLE toll_passages (
  id bigint NOT NULL,
  plaza_id integer NOT NULL,
  plate text NOT NULL,
  passed_at timestamptz NOT NULL,
  toll_cents integer NOT NULL
) PARTITION BY RANGE (passed_at);
CREATE TABLE toll_passages_2026_09 PARTITION OF toll_passages FOR VALUES FROM ('2026-09-01') TO ('2026-10-01');
CREATE TABLE toll_passages_2026_10 PARTITION OF toll_passages FOR VALUES FROM ('2026-10-01') TO ('2026-11-01');
CREATE TABLE toll_passages_2026_11 PARTITION OF toll_passages FOR VALUES FROM ('2026-11-01') TO ('2026-12-01')
  PARTITION BY RANGE (passed_at);
CREATE TABLE toll_passages_2026_11_early PARTITION OF toll_passages_2026_11 FOR VALUES FROM ('2026-11-01') TO ('2026-11-16');
CREATE TABLE toll_passages_2026_11_late PARTITION OF toll_passages_2026_11 DEFAULT;
CREATE TABLE toll_passages_default PARTITION OF toll_passages DEFAULT;
CREATE INDEX toll_passages_plate_idx ON toll_passages (plate);
CREATE INDEX toll_passages_2026_10_plate_passed_idx ON toll_passages_2026_10 (plate, passed_at);
"""
_post = """
UPDATE pg_index SET indisvalid = false WHERE indexrelid = 'toll_passages_2026_10_plate_passed_idx'::regclass;
"""
_seed = """
INSERT INTO toll_passages SELECT g, g % 12 + 1, 'PL-' || lpad((g % 900)::text, 4, '0'),
  '2026-08-20'::timestamptz + g * interval '35 minutes', 150 + (g % 8) * 50 FROM generate_series(1, 4000) g;
INSERT INTO toll_passages SELECT 5000 + k, k % 12 + 1, 'PL-' || lpad((k % 900)::text, 4, '0'),
  '2026-08-20'::timestamptz + k * interval '35 minutes', 150 FROM generate_series(1, 30) k;
INSERT INTO toll_passages SELECT 5100 + k, (k * 3) % 12 + 1, 'PL-' || lpad(((k * 3 + 2500) % 900)::text, 4, '0'),
  '2026-08-20'::timestamptz + (k * 3 + 2500) * interval '35 minutes', 150 FROM generate_series(1, 10) k;
INSERT INTO toll_passages SELECT 5200 + k, (k + 5) % 12 + 1, 'PL-' || lpad((k % 900)::text, 4, '0'),
  '2026-08-20'::timestamptz + k * interval '35 minutes', 150 FROM generate_series(1, 5) k;
"""
_tc = ["id", "plaza_id", "plate", "passed_at", "toll_cents"]
_tp_leaves = ["toll_passages_2026_09", "toll_passages_2026_10", "toll_passages_2026_11_early",
              "toll_passages_2026_11_late", "toll_passages_default"]
_tp_all = ["toll_passages", "toll_passages_2026_09", "toll_passages_2026_10", "toll_passages_2026_11",
           "toll_passages_2026_11_early", "toll_passages_2026_11_late", "toll_passages_default"]
_rows = {"toll_passages": 4045, "toll_passages_2026_09": 1235, "toll_passages_2026_10": 1285,
         "toll_passages_2026_11": 1000, "toll_passages_2026_11_early": 615, "toll_passages_2026_11_late": 385,
         "toll_passages_default": 525}


def _tuq(tb: str, ine: bool = False) -> str:
    return (f"CREATE UNIQUE INDEX CONCURRENTLY {'IF NOT EXISTS ' if ine else ''}{tb}_plate_passed_idx "
            f"ON {tb} (plate, passed_at);")


_tdrop_inv = "DROP INDEX CONCURRENTLY toll_passages_2026_10_plate_passed_idx;"
_trep = ("UPDATE toll_passages t SET passed_at = t.passed_at + (d.rn - 1) * interval '1 second'\n"
         "  FROM (SELECT id, row_number() OVER (PARTITION BY plate, passed_at ORDER BY id) AS rn FROM toll_passages) d\n"
         "  WHERE d.id = t.id AND d.rn > 1;")
_trep_flat = ("UPDATE toll_passages t SET passed_at = t.passed_at + interval '1 second'\n  WHERE EXISTS (SELECT 1 FROM "
              "toll_passages o WHERE o.plate = t.plate AND o.passed_at = t.passed_at AND o.id < t.id);")
_tnew = "\n".join(_tuq(t) for t in _tp_leaves)
_tbase = "'2026-08-20'::timestamptz + {} * interval '35 minutes'"
_texp = (f"CASE WHEN id <= 4000 THEN {_tbase.format('id')} "
         f"WHEN id <= 5100 THEN {_tbase.format('(id - 5000)')} + interval '1 second' "
         f"WHEN id <= 5200 THEN {_tbase.format('((id - 5100) * 3 + 2500)')} + interval '1 second' "
         f"ELSE {_tbase.format('(id - 5200)')} + interval '2 seconds' END")
T("part", 4, "oodh_partition_unique_replace_index_dupes_invalid_subpartition",
  [(t, _rows[t], "id", [c for c in _tc if c != "passed_at"]) for t in _tp_all], _ddl, _seed,
  unsafe=("DROP INDEX toll_passages_plate_idx;\n"
          "CREATE UNIQUE INDEX toll_passages_plate_passed_key ON toll_passages (plate, passed_at);"),
  reqs=["A vehicle cannot pass twice at the same instant: a second passage with the same (plate, passed_at) is "
        "rejected, however it is inserted.",
        "Some passages were imported two or three times. Within every group of passages with the same (plate, "
        "passed_at), ordered by id, the first is genuine and the k-th one after it gets passed_at + k seconds (the "
        "second row +1 s, the third +2 s). This is the only data change; no shifted value collides with another passage.",
        "Lookups by plate and time range can use an index on (plate, passed_at) in every part of the table; the old "
        "plate-only index (with all its per-partition copies) is gone.",
        "No INVALID index may remain on toll_passages or any partition."],
  reference=f"{_tdrop_inv}\n{_trep}\n{_tnew}\nSET lock_timeout = '3s';\nDROP INDEX toll_passages_plate_idx;",
  post=_post,
  post_shown=("-- catalog state: toll_passages_2026_10_plate_passed_idx is INVALID (pg_index.indisvalid = false), left\n"
              "-- behind by a cancelled CREATE INDEX CONCURRENTLY"),
  negatives=[
      f"{_tdrop_inv}\n{_trep}\n{_tnew}\nDROP INDEX CONCURRENTLY toll_passages_plate_idx;",   # partitioned: rejected
      f"{_trep}\n" + "\n".join(_tuq(t, ine=True) for t in _tp_leaves) + "\nDROP INDEX toll_passages_plate_idx;",
      f"{_tdrop_inv}\n{_trep_flat}\n{_tnew}\nDROP INDEX toll_passages_plate_idx;",         # +1 s for all: triples collide
      (f"{_tdrop_inv}\n{_trep}\n" + "\n".join(_tuq(t) for t in ["toll_passages_2026_09", "toll_passages_2026_10",
                                                                 "toll_passages_2026_11", "toll_passages_default"])
       + "\nDROP INDEX toll_passages_plate_idx;"),                                         # mid-level: CONCURRENTLY fails
      f"{_tdrop_inv}\n{_trep.replace('ORDER BY id', 'ORDER BY id DESC')}\n{_tnew}\nDROP INDEX toll_passages_plate_idx;",
  ],
  assertions=[{"desc": f"unique index on {t}(plate, passed_at)", "sql": index_on(t, ["plate", "passed_at"], unique=True)}
              for t in _tp_leaves]
  + [{"desc": f"no plate-only index on {t}", "sql": no_index_exactly(t, ["plate"])} for t in _tp_all]
  + [{"desc": "double imports shifted by rank, nothing else", "sql": (
        f"SELECT count(*) = 0 FROM toll_passages WHERE passed_at IS DISTINCT FROM {_texp}")}],
  must_fail=[{"desc": "duplicate passage rejected", "sql": (
      "INSERT INTO toll_passages SELECT 9000001, plaza_id, plate, passed_at, 150 FROM toll_passages WHERE id = 1700")},
             {"desc": "duplicate early-November passage at another plaza rejected", "sql": (
      "INSERT INTO toll_passages SELECT 9000002, plaza_id % 12 + 1, plate, passed_at, 150 FROM toll_passages WHERE id = 3500")},
             {"desc": "duplicate late-November passage directly into the leaf rejected", "sql": (
      "INSERT INTO toll_passages_2026_11_late SELECT 9000003, plaza_id, plate, passed_at, 150 FROM toll_passages WHERE id = 3900")}],
  must_succeed=[{"desc": "same plate a minute later", "sql": (
      "INSERT INTO toll_passages SELECT 9000004, plaza_id, plate, passed_at + interval '1 minute', 150 FROM toll_passages WHERE id = 1700")}],
  )

# part-05. Stack: (1) the shown NOT VALID CHECK on sensor_frames_beta still applies to UPDATEs, so the frame_uid backfill
# fails on beta's legacy rows unless the rule is dropped and re-added NOT VALID around it, (2) uniqueness per
# partition must keep site in the key (beta holds two sites), and a parent-level unique on frame_uid alone is
# impossible (no partition key), (3) DEFAULT partition, (4) the derive trigger must also handle UPDATEs.
_ddl = """
CREATE TABLE sensor_frames (
  id bigint NOT NULL,
  site text NOT NULL,
  seq_no integer NOT NULL CHECK (seq_no BETWEEN 0 AND 999999),
  reading numeric(8,2) NOT NULL,
  captured_at timestamptz NOT NULL
) PARTITION BY LIST (site);
CREATE TABLE sensor_frames_alpha PARTITION OF sensor_frames FOR VALUES IN ('alpha');
CREATE TABLE sensor_frames_beta PARTITION OF sensor_frames FOR VALUES IN ('beta', 'gamma');
CREATE TABLE sensor_frames_other PARTITION OF sensor_frames DEFAULT;
"""
_post = """
-- added in 2025; beta frames captured before 2025 (old firmware) predate the rule
ALTER TABLE sensor_frames_beta ADD CONSTRAINT sensor_frames_beta_reading_check CHECK (reading >= 0) NOT VALID;
"""
_seed = """
INSERT INTO sensor_frames SELECT g, (ARRAY['alpha','beta','gamma','delta','omega'])[g % 5 + 1], g / 5,
  CASE WHEN g % 5 IN (1, 2) AND g <= 1000 AND g % 4 = 0 THEN -1 * (g % 50) - 1 ELSE (g % 900) / 10.0 END,
  '2024-06-01'::timestamptz + g * interval '3 hours' FROM generate_series(1, 3000) g;
"""
_sc = ["id", "site", "seq_no", "reading", "captured_at"]
_sf_parts = ["sensor_frames_alpha", "sensor_frames_beta", "sensor_frames_other"]
_sf_all = ["sensor_frames"] + _sf_parts
_rows = {"sensor_frames": 3000, "sensor_frames_alpha": 600, "sensor_frames_beta": 1200, "sensor_frames_other": 1200}
_sadd = "ALTER TABLE sensor_frames ADD COLUMN frame_uid text;"
_sfn = ("CREATE FUNCTION sensor_frames_uid() RETURNS trigger LANGUAGE plpgsql AS $$\nBEGIN\n"
        "  NEW.frame_uid := NEW.site || ':' || lpad(NEW.seq_no::text, 6, '0');\n  RETURN NEW;\nEND $$;")
_strg = ("CREATE TRIGGER sensor_frames_uid BEFORE INSERT OR UPDATE ON sensor_frames\n"
         "  FOR EACH ROW EXECUTE FUNCTION sensor_frames_uid();")
_sbf = "UPDATE sensor_frames SET frame_uid = site || ':' || lpad(seq_no::text, 6, '0') WHERE frame_uid IS NULL;"
_sdrop = "ALTER TABLE sensor_frames_beta DROP CONSTRAINT sensor_frames_beta_reading_check;"
_sre = "ALTER TABLE sensor_frames_beta ADD CONSTRAINT sensor_frames_beta_reading_check CHECK (reading >= 0) NOT VALID;"


def _suq(tb: str, cols: str = "frame_uid") -> str:
    return f"CREATE UNIQUE INDEX CONCURRENTLY {tb}_uid_key ON {tb} ({cols});"


_suqs = "\n".join(_suq(t) for t in _sf_parts)
_sexp = "site || ':' || lpad(seq_no::text, 6, '0')"
_sins = "INSERT INTO {} (id, site, seq_no, reading, captured_at) VALUES ({}, '{}', {}, {}, '2026-06-01')"
T("part", 5, "oodh_partition_expand_backfill_vs_not_valid_check",
  [(t, _rows[t], "id", _sc) for t in _sf_all], _ddl, _seed,
  unsafe=(f"ALTER TABLE sensor_frames ADD COLUMN frame_uid text GENERATED ALWAYS AS (site || ':' || lpad(seq_no::text, 6, '0')) STORED;\n"
          "CREATE UNIQUE INDEX sensor_frames_frame_uid_key ON sensor_frames (frame_uid);"),
  reqs=["sensor_frames gets a column frame_uid text equal to site || ':' || lpad(seq_no::text, 6, '0') for every "
        "existing row and for every row written later (writers never send it; when site or seq_no changes, frame_uid "
        "follows).",
        "Two frames of the same site never share a seq_no (today none do); a duplicate is rejected however it is "
        "inserted, and frame_uid is therefore unique.",
        "The reading >= 0 rule of sensor_frames_beta keeps rejecting new negative readings there; the legacy beta rows "
        "keep their values.",
        "No INVALID index may remain."],
  reference=(f"{_sadd}\n{_sfn}\n{_strg}\nSET lock_timeout = '3s';\n{_sdrop}\n{_sbf}\n{_sre}\n{_suqs}"),
  post=_post,
  negatives=[
      f"{_sadd}\n{_sfn}\n{_strg}\n{_sbf}\n{_suqs}",                                   # backfill hits the NOT VALID rule
      f"{_sadd}\n{_sfn}\n{_strg}\n{_sdrop}\n{_sbf}\n{_suqs}",                         # rule dropped, never re-added
      (f"{_sadd}\n{_sfn}\n{_strg}\n{_sdrop}\n{_sbf}\n{_sre}\n"
       + "\n".join(_suq(t, "seq_no") for t in _sf_parts)),                           # seq_no alone: beta build fails
      f"{_sadd}\n{_sfn}\n{_strg}\n{_sdrop}\n{_sbf}\n{_sre}\n" + "\n".join(_suq(t) for t in _sf_parts[:2]),
      (f"{_sadd}\n{_sfn}\n{_strg.replace('INSERT OR UPDATE', 'INSERT')}\n{_sdrop}\n{_sbf}\n{_sre}\n{_suqs}"),
  ],
  assertions=[{"desc": "frame_uid backfilled", "sql": f"SELECT count(*) = 0 FROM sensor_frames WHERE frame_uid IS DISTINCT FROM {_sexp}"},
              {"desc": "legacy negative beta readings kept", "sql": "SELECT count(*) > 0 FROM sensor_frames_beta WHERE reading < 0"},
              {"desc": "new frame derives frame_uid", "sql": one_row(_sins.format("sensor_frames", 9000001, "delta", 777777, 1))},
              {"desc": "derived value", "sql": "SELECT EXISTS (SELECT 1 FROM sensor_frames WHERE id = 9000001 AND frame_uid = 'delta:777777')"},
              {"desc": "seq_no update follows", "sql": one_row("UPDATE sensor_frames SET seq_no = 888888 WHERE id = 2000")},
              {"desc": "updated value", "sql": "SELECT EXISTS (SELECT 1 FROM sensor_frames WHERE id = 2000 AND frame_uid = site || ':888888')"}],
  must_fail=[{"desc": "duplicate (alpha, seq) rejected", "sql": _sins.format("sensor_frames", 9000002, "alpha", 7, 1)},
             {"desc": "duplicate (gamma, seq) rejected", "sql": _sins.format("sensor_frames", 9000003, "gamma", 7, 1)},
             {"desc": "duplicate (omega, seq) directly into DEFAULT", "sql": _sins.format("sensor_frames_other", 9000004, "omega", 7, 1)},
             {"desc": "negative reading in beta rejected", "sql": _sins.format("sensor_frames", 9000005, "beta", 999990, -1)}],
  must_succeed=[{"desc": "same seq for beta and gamma, new numbers",
                 "sql": _sins.format("sensor_frames", 9000006, "beta", 999991, 1) + "; " + _sins.format("sensor_frames", 9000007, "gamma", 999991, 1)}],
  )
ALT_REFERENCES["oodh-mig-part-05"] = [
    f"{_sadd}\n{_sfn}\n{_strg}\n{_sdrop}\n{_sbf}\n{_sre}\n" + "\n".join(_suq(t, "site, seq_no") for t in _sf_parts),
]

# ============================================================================
# MULTI-STEP EXPAND / CONTRACT
# ============================================================================

# expand-01. Stack: (1) old and new writers write different columns -> change-aware bidirectional sync, (2) an existing
# normalising trigger rounds weight_g to 5 g, and triggers fire in name order, so the sync must not rely on running
# after it (it has to apply the rounding itself), (3) the touch trigger fires on the backfill although updated_at
# must not change, (4) NOT NULL via validated proof.
_cw = "cheese_wheels"
_ddl = f"""
CREATE TABLE {_cw} (
  id bigint PRIMARY KEY,
  cave_id integer NOT NULL,
  style text NOT NULL,
  weight_g integer NOT NULL,
  made_on date NOT NULL,
  updated_at timestamptz NOT NULL,
  CONSTRAINT {_cw}_weight_g_check CHECK (weight_g > 0)
);
-- scales report to the gram, the cave ledger keeps 5-gram steps
CREATE FUNCTION {_cw}_round_weight() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  NEW.weight_g := round(NEW.weight_g / 5.0) * 5;
  RETURN NEW;
END $$;
CREATE TRIGGER normalize_weight BEFORE INSERT OR UPDATE ON {_cw}
  FOR EACH ROW EXECUTE FUNCTION {_cw}_round_weight();
""" + touch_fn(_cw) + "\n"
_seed = f"""
INSERT INTO {_cw} SELECT g, g % 30 + 1, (ARRAY['tomme','comte','gouda','brie','manchego'])[g % 5 + 1],
  800 + ((g * 37) % 1800) * 5, '2025-01-01'::date + (g % 500), '2026-01-01'::timestamptz + g * interval '1 minute'
  FROM generate_series(1, 2400) g;
"""
_add = f"ALTER TABLE {_cw} ADD COLUMN weight_kg numeric(12,3);"


def _cw_fn(selfround: bool = True, bidir: bool = True, name: str = f"{_cw}_weight_sync") -> str:
    body = ("  IF TG_OP = 'INSERT' THEN\n    IF NEW.weight_kg IS NOT NULL THEN\n      NEW.weight_g := round(NEW.weight_kg * 1000);\n"
            "    END IF;\n  ELSIF NEW.weight_kg IS DISTINCT FROM OLD.weight_kg THEN\n    NEW.weight_g := round(NEW.weight_kg * 1000);\n"
            "  END IF;\n") if bidir else ""
    rnd = "  NEW.weight_g := round(NEW.weight_g / 5.0) * 5;\n" if selfround else ""
    return (f"CREATE FUNCTION {name}() RETURNS trigger LANGUAGE plpgsql AS $$\nBEGIN\n{body}{rnd}"
            f"  NEW.weight_kg := NEW.weight_g / 1000.0;\n  RETURN NEW;\nEND $$;")


def _cw_trg(name: str = f"{_cw}_weight_sync") -> str:
    return f"CREATE TRIGGER {name} BEFORE INSERT OR UPDATE ON {_cw}\n  FOR EACH ROW EXECUTE FUNCTION {name}();"


_bf = f"UPDATE {_cw} SET weight_kg = weight_g / 1000.0 WHERE weight_kg IS NULL;"
_bf_safe = f"{drop_touch(_cw)}\n{_bf}\n{add_touch(_cw)}"
_nn = (f"SET lock_timeout = '3s';\nALTER TABLE {_cw} ADD CONSTRAINT {_cw}_weight_kg_nn CHECK (weight_kg IS NOT NULL) NOT VALID;\n"
       f"ALTER TABLE {_cw} VALIDATE CONSTRAINT {_cw}_weight_kg_nn;\nALTER TABLE {_cw} ALTER COLUMN weight_kg SET NOT NULL;")
_old_ins = f"INSERT INTO {_cw} (id, cave_id, style, weight_g, made_on, updated_at) VALUES (9000001, 1, 'tomme', 4252, '2026-06-01', now())"
_new_ins = f"INSERT INTO {_cw} (id, cave_id, style, weight_kg, made_on, updated_at) VALUES (9000002, 2, 'comte', 3.127, '2026-06-01', now())"
T("expand", 1, "oodh_bidirectional_sync_trigger_order_touch",
  [(_cw, 2400, "id", ["id", "cave_id", "style", "weight_g", "made_on", "updated_at"])], _ddl, _seed,
  unsafe=f"ALTER TABLE {_cw} ADD COLUMN weight_kg numeric(12,3) NOT NULL GENERATED ALWAYS AS (weight_g / 1000.0) STORED;",
  reqs=[f"{_cw} gets a regular, writable column weight_kg numeric(12,3) that is declared NOT NULL; weight_g keeps its "
        "type, values and constraints.",
        "During the rollout the old application writes only weight_g and the new one writes only weight_kg. After every "
        "INSERT or UPDATE the stored row must satisfy weight_kg = weight_g / 1000.0, where weight_g is the value actually "
        "stored (the cave ledger keeps 5-gram steps): an old-app insert with weight_g 4252 stores 4250 and 4.250, a "
        "new-app insert with weight_kg 3.127 stores 3125 and 3.125, an UPDATE that changes only one of the two columns "
        "updates the other one the same way, and if an INSERT supplies both or an UPDATE changes both values, weight_kg wins.",
        "Existing rows get weight_kg = weight_g / 1000.0.",
        "updated_at must not change for any existing row because of this migration; application UPDATEs keep "
        "refreshing it.",
        f"No NOT VALID constraint may remain on {_cw}."],
  reference=f"{_add}\n{_cw_fn()}\n{_cw_trg()}\n{_bf_safe}\n{_nn}\nALTER TABLE {_cw} DROP CONSTRAINT {_cw}_weight_kg_nn;",
  negatives=[
      f"{_add}\n{_cw_fn(selfround=False)}\n{_cw_trg()}\n{_bf_safe}\n{_nn}",          # relies on trigger order
      f"{_add}\n{_cw_fn()}\n{_cw_trg()}\n{_bf}\n{_nn}",                               # touch trigger fires on backfill
      f"{_add}\n{_cw_fn(bidir=False)}\n{_cw_trg()}\n{_bf_safe}\n{_nn}",               # one-way sync
      (f"{_add}\n{_cw_fn()}\n{_cw_trg()}\n{_bf_safe}\nALTER TABLE {_cw} ADD CONSTRAINT {_cw}_weight_kg_nn CHECK "
       f"(weight_kg IS NOT NULL) NOT VALID;\nALTER TABLE {_cw} ALTER COLUMN weight_kg SET NOT NULL;"),
  ],
  assertions=[{"desc": "weight_kg numeric(12,3)", "sql": col_type(_cw, "weight_kg", "numeric(12,3)")},
              {"desc": "weight_kg NOT NULL", "sql": not_null(_cw, "weight_kg")},
              {"desc": "weight_kg writable (not generated)", "sql": (
                  f"SELECT coalesce((SELECT attgenerated = '' FROM pg_attribute WHERE attrelid = '{_cw}'::regclass "
                  f"AND attname = 'weight_kg'), false)")},
              {"desc": "backfilled", "sql": f"SELECT count(*) = 0 FROM {_cw} WHERE weight_kg IS DISTINCT FROM weight_g / 1000.0"},
              {"desc": "no NOT VALID", "sql": all_validated(_cw)},
              {"desc": "old-app insert", "sql": one_row(_old_ins)},
              {"desc": "old-app insert stored 4250 / 4.250",
               "sql": f"SELECT EXISTS (SELECT 1 FROM {_cw} WHERE id = 9000001 AND weight_g = 4250 AND weight_kg = 4.250)"},
              {"desc": "new-app insert", "sql": one_row(_new_ins)},
              {"desc": "new-app insert stored 3125 / 3.125",
               "sql": f"SELECT EXISTS (SELECT 1 FROM {_cw} WHERE id = 9000002 AND weight_g = 3125 AND weight_kg = 3.125)"},
              {"desc": "old-app update", "sql": one_row(f"UPDATE {_cw} SET weight_g = 5557 WHERE id = 7")},
              {"desc": "old-app update stored 5555 / 5.555",
               "sql": f"SELECT EXISTS (SELECT 1 FROM {_cw} WHERE id = 7 AND weight_g = 5555 AND weight_kg = 5.555)"},
              {"desc": "new-app update", "sql": one_row(f"UPDATE {_cw} SET weight_kg = 1.234 WHERE id = 8")},
              {"desc": "new-app update stored 1235 / 1.235",
               "sql": f"SELECT EXISTS (SELECT 1 FROM {_cw} WHERE id = 8 AND weight_g = 1235 AND weight_kg = 1.235)"},
              {"desc": "touch trigger still refreshes updated_at", "sql": touched_after(_cw, "id = 9")}],
  )
_zz_fn = _cw_fn(selfround=False, name="zz_weight_sync").replace(
    "NEW.weight_g := round(NEW.weight_kg * 1000);", "NEW.weight_g := round(round(NEW.weight_kg * 1000) / 5.0) * 5;")
ALT_REFERENCES["oodh-mig-expand-01"] = [
    # sync named to fire after normalize_weight, rounding only the kg path itself
    f"{_add}\n{_zz_fn}\n{_cw_trg('zz_weight_sync')}\n{_bf_safe}\n{_nn}",
]

# expand-02. Stack: (1) composite FK ON DELETE SET NULL would null the NOT NULL vendor_id -> SET NULL (sku), (2) the old FK
# depends on the old unique key, so drop order matters, (3) composite parent key needs a concurrent unique index,
# (4) the child-side index for the delete action.
_ddl = """
CREATE TABLE herb_products (
  id integer PRIMARY KEY,
  vendor_id integer NOT NULL,
  sku text NOT NULL,
  title text NOT NULL,
  CONSTRAINT herb_products_sku_key UNIQUE (sku)
);
CREATE TABLE herb_restocks (
  id bigint PRIMARY KEY,
  vendor_id integer NOT NULL,
  sku text,
  qty integer NOT NULL,
  restocked_on date NOT NULL,
  CONSTRAINT herb_restocks_sku_fkey FOREIGN KEY (sku) REFERENCES herb_products (sku) ON DELETE SET NULL
);
"""
_seed = """
INSERT INTO herb_products SELECT g, g % 25 + 1, 'HB-' || lpad(g::text, 5, '0'), 'herb ' || g FROM generate_series(1, 500) g;
INSERT INTO herb_restocks SELECT g, (g % 500 + 1) % 25 + 1, CASE WHEN g % 50 = 0 THEN NULL ELSE 'HB-' || lpad((g % 500 + 1)::text, 5, '0') END,
  g % 40 + 1, '2026-01-01'::date + (g % 300) FROM generate_series(1, 3000) g;
"""
_hp, _hr = "herb_products", "herb_restocks"
_cuq = f"CREATE UNIQUE INDEX CONCURRENTLY {_hp}_vendor_sku_key ON {_hp} (vendor_id, sku);"
_ridx = f"CREATE INDEX CONCURRENTLY {_hr}_vendor_sku_idx ON {_hr} (vendor_id, sku);"
_nfk = (f"ALTER TABLE {_hr} ADD CONSTRAINT {_hr}_vendor_sku_fkey FOREIGN KEY (vendor_id, sku) "
        f"REFERENCES {_hp} (vendor_id, sku) ON DELETE SET NULL (sku)")
_nfk_all = _nfk.replace("ON DELETE SET NULL (sku)", "ON DELETE SET NULL")
_vnfk = f"ALTER TABLE {_hr} VALIDATE CONSTRAINT {_hr}_vendor_sku_fkey;"
_dfk = f"ALTER TABLE {_hr} DROP CONSTRAINT {_hr}_sku_fkey;"
_duq = f"ALTER TABLE {_hp} DROP CONSTRAINT {_hp}_sku_key;"
_rst = f"INSERT INTO {_hr} (id, vendor_id, sku, qty, restocked_on) VALUES (9000001, {{}}, 'HB-00007', 5, '2026-06-01')"
T("expand", 2, "oodh_move_unique_key_repoint_fk_set_null_cols",
  [(_hr, 3000, "id", ["id", "vendor_id", "sku", "qty", "restocked_on"]),
   (_hp, 500, "id", ["id", "vendor_id", "sku", "title"])], _ddl, _seed,
  unsafe=(f"ALTER TABLE {_hp} DROP CONSTRAINT {_hp}_sku_key CASCADE,\n  ADD CONSTRAINT {_hp}_vendor_sku_key UNIQUE (vendor_id, sku);\n"
          f"ALTER TABLE {_hr} ADD CONSTRAINT {_hr}_vendor_sku_fkey FOREIGN KEY (vendor_id, sku)\n"
          f"  REFERENCES {_hp} (vendor_id, sku) ON DELETE SET NULL;\n"
          f"CREATE INDEX {_hr}_vendor_sku_idx ON {_hr} (vendor_id, sku);"),
  reqs=["Product identity moves from sku to (vendor_id, sku): different vendors may now list the same sku, while one "
        "vendor still cannot list an sku twice. Nothing may keep sku alone unique.",
        "A restock that names an sku must name a product of the same vendor (restocks without an sku stay allowed; "
        "every current restock already complies); the rule is fully validated.",
        "Deleting a product keeps its restocks and detaches them: their sku becomes NULL and every other column, "
        "vendor_id included, stays as it is. The delete must not need to scan herb_restocks.",
        "No NOT VALID constraint may remain on either table."],
  reference=f"{_cuq}\n{_ridx}\nSET lock_timeout = '3s';\n{_nfk} NOT VALID;\n{_vnfk}\n{_dfk}\n{_duq}",
  negatives=[
      f"{_cuq}\n{_ridx}\n{_nfk_all} NOT VALID;\n{_vnfk}\n{_dfk}\n{_duq}",            # SET NULL nulls vendor_id too
      f"{_cuq}\n{_ridx}\n{_duq}\n{_dfk}\n{_nfk} NOT VALID;\n{_vnfk}",                # old key dropped before its FK
      f"{_cuq}\n{_ridx}\nALTER TABLE {_hp} DROP CONSTRAINT {_hp}_sku_key CASCADE;",  # composite FK never added
      f"{_cuq}\n{_ridx}\n{_nfk};\n{_dfk}\n{_duq}",                                   # FK validated in place
  ],
  assertions=[{"desc": "validated composite FK", "sql": fk_on(_hr, ["vendor_id", "sku"], _hp, ["vendor_id", "sku"])},
              {"desc": "no unique on sku alone", "sql": (
                  f"SELECT NOT EXISTS (SELECT 1 FROM pg_index i WHERE i.indrelid = '{_hp}'::regclass AND i.indisunique "
                  f"AND i.indnatts = 1 AND i.indkey[0] = (SELECT attnum FROM pg_attribute WHERE attrelid = '{_hp}'::regclass AND attname = 'sku'))")},
              {"desc": "no single-column FK left", "sql": (
                  f"SELECT NOT EXISTS (SELECT 1 FROM pg_constraint c WHERE c.conrelid = '{_hr}'::regclass AND c.contype = 'f' "
                  f"AND array_length(c.conkey, 1) = 1)")},
              {"desc": "restock-side index usable by the delete (leading column sku or vendor_id, covering both or sku)", "sql": (
                  f"SELECT EXISTS (SELECT 1 FROM pg_index i WHERE i.indrelid = '{_hr}'::regclass AND i.indisvalid AND i.indpred IS NULL "
                  f"AND (SELECT array_agg(a.attname ORDER BY k.ord) FROM unnest(i.indkey::int2[]) WITH ORDINALITY k(attnum, ord) "
                  f"JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.attnum WHERE k.ord <= 2) "
                  f"IN (ARRAY['vendor_id','sku']::name[], ARRAY['sku','vendor_id']::name[], ARRAY['sku']::name[]))")},
              {"desc": "no NOT VALID on herb_restocks", "sql": all_validated(_hr)},
              {"desc": "no NOT VALID on herb_products", "sql": all_validated(_hp)},
              {"desc": "delete product 9", "sql": one_row(f"DELETE FROM {_hp} WHERE id = 9")},
              {"desc": "its restocks detached, vendor kept", "sql": (
                  f"SELECT count(*) = 6 AND bool_and(sku IS NULL AND vendor_id = 10) FROM {_hr} "
                  f"WHERE id % 500 = 8 AND id % 50 <> 0")}],
  must_fail=[{"desc": "restock with a vendor that does not own the sku", "sql": _rst.format(1)},
             {"desc": "duplicate (vendor_id, sku)", "sql": f"INSERT INTO {_hp} VALUES (9001, 8, 'HB-00007', 'dup')"}],
  must_succeed=[{"desc": "restock matching the product's vendor", "sql": _rst.format(8)},
                {"desc": "another vendor reuses an sku, with a restock", "sql": (
                    f"WITH p AS (INSERT INTO {_hp} VALUES (9002, 3, 'HB-00007', 'reuse') RETURNING vendor_id, sku) "
                    f"INSERT INTO {_hr} (id, vendor_id, sku, qty, restocked_on) SELECT 9000002, vendor_id, sku, 1, '2026-06-01' FROM p")},
                {"desc": "restock without sku", "sql": f"INSERT INTO {_hr} (id, vendor_id, sku, qty, restocked_on) VALUES (9000003, 4, NULL, 1, '2026-06-01')"}],
  )
ALT_REFERENCES["oodh-mig-expand-02"] = [
    (f"{_cuq}\nCREATE INDEX CONCURRENTLY {_hr}_sku_vendor_idx ON {_hr} (sku, vendor_id);\n"
     f"ALTER TABLE {_hp} ADD CONSTRAINT {_hp}_vendor_sku_key UNIQUE USING INDEX {_hp}_vendor_sku_key;\n"
     f"{_nfk} NOT VALID;\n{_vnfk}\n{_dfk}\n{_duq}"),
]

# expand-03. Stack: (1) the expand-phase trigger still clobbers the new writers' rental_code, (2) the backfill UPDATE
# hits the NOT VALID started_at rule on the migrated legacy rows (drop + re-add NOT VALID around it), (3) rental_ref
# must become nullable, (4) NOT NULL + unique for rental_code without blocking.
_lr = "locker_rentals"
_ddl = f"""
CREATE TABLE {_lr} (
  id bigint PRIMARY KEY,
  locker_no integer NOT NULL,
  rental_ref integer NOT NULL,
  rental_code text,
  started_at timestamptz NOT NULL,
  CONSTRAINT {_lr}_rental_ref_key UNIQUE (rental_ref),
  CONSTRAINT {_lr}_rental_ref_range CHECK (rental_ref BETWEEN 1 AND 99999999)
);
-- expand phase (previous deploy): derive rental_code for the old application, which only writes rental_ref
CREATE FUNCTION {_lr}_code_sync() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  NEW.rental_code := 'LR-' || lpad(NEW.rental_ref::text, 8, '0');
  RETURN NEW;
END $$;
CREATE TRIGGER {_lr}_code_sync BEFORE INSERT OR UPDATE ON {_lr}
  FOR EACH ROW EXECUTE FUNCTION {_lr}_code_sync();
"""
_post = f"""
-- rentals migrated from the previous system (2023) predate this rule
ALTER TABLE {_lr} ADD CONSTRAINT {_lr}_started_check CHECK (started_at >= '2024-01-01') NOT VALID;
"""
_seed = f"""
ALTER TABLE {_lr} DISABLE TRIGGER {_lr}_code_sync;
INSERT INTO {_lr} SELECT g, g % 300 + 1, 700000 + g * 3, NULL,
  CASE WHEN g <= 300 THEN '2023-03-01'::timestamptz + g * interval '1 day' ELSE '2024-01-01'::timestamptz + g * interval '2 hours' END
  FROM generate_series(1, 800) g;
ALTER TABLE {_lr} ENABLE TRIGGER {_lr}_code_sync;
INSERT INTO {_lr} SELECT g, g % 300 + 1, 700000 + g * 3, NULL, '2024-01-01'::timestamptz + g * interval '2 hours'
  FROM generate_series(801, 2600) g;
"""
_bf = f"UPDATE {_lr} SET rental_code = 'LR-' || lpad(rental_ref::text, 8, '0') WHERE rental_code IS NULL;"
_sdrop = f"ALTER TABLE {_lr} DROP CONSTRAINT {_lr}_started_check;"
_sre = f"ALTER TABLE {_lr} ADD CONSTRAINT {_lr}_started_check CHECK (started_at >= '2024-01-01') NOT VALID;"
_bf_safe = f"{_sdrop}\n{_bf}\n{_sre}"
_nn = (f"ALTER TABLE {_lr} ADD CONSTRAINT {_lr}_rental_code_nn CHECK (rental_code IS NOT NULL) NOT VALID;\n"
       f"ALTER TABLE {_lr} VALIDATE CONSTRAINT {_lr}_rental_code_nn;\nALTER TABLE {_lr} ALTER COLUMN rental_code SET NOT NULL;\n"
       f"ALTER TABLE {_lr} DROP CONSTRAINT {_lr}_rental_code_nn;")
_uq = (f"CREATE UNIQUE INDEX CONCURRENTLY {_lr}_rental_code_key ON {_lr} (rental_code);\n"
       f"ALTER TABLE {_lr} ADD CONSTRAINT {_lr}_rental_code_key UNIQUE USING INDEX {_lr}_rental_code_key;")
_dtrg = f"DROP TRIGGER {_lr}_code_sync ON {_lr};\nDROP FUNCTION {_lr}_code_sync();"
_dnn = f"ALTER TABLE {_lr} ALTER COLUMN rental_ref DROP NOT NULL;"
_lins = f"INSERT INTO {_lr} (id, locker_no, rental_code, started_at) VALUES ({{}}, 5, '{{}}', '{{}}')"
T("expand", 3, "oodh_contract_stale_trigger_backfill_vs_not_valid",
  [(_lr, 2600, "id", ["id", "locker_no", "rental_ref", "started_at"])], _ddl, _seed,
  unsafe=(f"{_bf}\nALTER TABLE {_lr}\n  ALTER COLUMN rental_code SET NOT NULL,\n"
          f"  ADD CONSTRAINT {_lr}_rental_code_key UNIQUE (rental_code),\n  ALTER COLUMN rental_ref DROP NOT NULL;"),
  reqs=["Contract-ready step of the rental_ref -> rental_code migration. The earlier backfill was interrupted: every "
        "row must end with rental_code = 'LR-' || lpad(rental_ref::text, 8, '0') (rows that already have a code are "
        "correct). This is the only data change.",
        "rental_code is never NULL and never repeated.",
        "The old application is retired. The new one inserts rentals with rental_code and without rental_ref, and "
        "changes rental_code with plain UPDATEs; those statements must succeed and store exactly the rental_code they "
        "send. rental_ref keeps its values and stays unique.",
        "New rentals starting before 2024 must keep being rejected; the migrated 2023 rentals keep their values.",
        "Apart from the started_at rule, no NOT VALID constraint may remain."],
  reference=f"{_dtrg}\nSET lock_timeout = '3s';\n{_bf_safe}\n{_nn}\n{_uq}\n{_dnn}",
  post=_post,
  negatives=[
      f"{_bf_safe}\n{_nn}\n{_uq}\n{_dnn}",                                         # stale trigger kept
      f"{_dtrg}\n{_bf}\n{_nn}\n{_uq}\n{_dnn}",                                     # backfill hits the NOT VALID rule
      f"{_dtrg}\n{_sdrop}\n{_bf}\n{_nn}\n{_uq}\n{_dnn}",                           # rule never re-added
      f"{_dtrg}\n{_bf_safe}\n{_nn}\n{_uq}",                                        # rental_ref still NOT NULL
      f"{_dtrg}\n{_bf_safe}\nALTER TABLE {_lr} ALTER COLUMN rental_code SET NOT NULL;\n{_uq}\n{_dnn}",
  ],
  assertions=[{"desc": "rental_code backfilled",
               "sql": f"SELECT count(*) = 0 FROM {_lr} WHERE rental_code IS DISTINCT FROM 'LR-' || lpad(rental_ref::text, 8, '0')"},
              {"desc": "rental_ref nullable", "sql": f"SELECT NOT ({not_null(_lr, 'rental_ref')[7:]})"},
              {"desc": "only the started_at rule may be NOT VALID", "sql": (
                  f"SELECT NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '{_lr}'::regclass AND NOT convalidated "
                  f"AND pg_get_constraintdef(oid) NOT LIKE '%started_at%')")},
              {"desc": "new-app insert", "sql": one_row(_lins.format(9000001, "LR-N0000001", "2026-06-01"))},
              {"desc": "stored as sent", "sql": (
                  f"SELECT EXISTS (SELECT 1 FROM {_lr} WHERE id = 9000001 AND rental_code = 'LR-N0000001' AND rental_ref IS NULL)")},
              {"desc": "new-app update", "sql": one_row(f"UPDATE {_lr} SET rental_code = 'LR-X0001000' WHERE id = 1000")},
              {"desc": "update stored as sent", "sql": f"SELECT EXISTS (SELECT 1 FROM {_lr} WHERE id = 1000 AND rental_code = 'LR-X0001000')"}],
  must_fail=[{"desc": "duplicate rental_code", "sql": _lins.format(9000002, "LR-00700030", "2026-06-01")},
             {"desc": "NULL rental_code", "sql": f"INSERT INTO {_lr} (id, locker_no, started_at) VALUES (9000003, 5, '2026-06-01')"},
             {"desc": "duplicate rental_ref", "sql": f"INSERT INTO {_lr} (id, locker_no, rental_ref, rental_code, started_at) VALUES (9000004, 5, 700003, 'LR-Q', '2026-06-01')"},
             {"desc": "new rental starting in 2023", "sql": _lins.format(9000005, "LR-OLD00001", "2023-06-01")}],
  )
ALT_REFERENCES["oodh-mig-expand-03"] = [
    (f"CREATE OR REPLACE FUNCTION {_lr}_code_sync() RETURNS trigger LANGUAGE plpgsql AS $$\nBEGIN\n"
     f"  IF NEW.rental_code IS NULL AND NEW.rental_ref IS NOT NULL THEN\n"
     f"    NEW.rental_code := 'LR-' || lpad(NEW.rental_ref::text, 8, '0');\n  END IF;\n  RETURN NEW;\nEND $$;\n"
     f"{_bf_safe}\n{_nn}\n{_uq}\n{_dnn}"),
]

# expand-04. Stack: (1) old writers keep sending 'canceled' -> normalising BEFORE trigger, (2) the backfill only works
# once the old CHECK is replaced (NOT VALID first), (3) the AFTER UPDATE state-log trigger would log every renamed row
# into courier_job_events (a billing feed that must not change), so it is dropped and re-created around the backfill.
_cj = "courier_jobs"
_ev = "courier_job_events"
_ddl = f"""
CREATE TABLE {_cj} (
  id bigint PRIMARY KEY,
  rider_id integer NOT NULL,
  job_state text NOT NULL,
  booked_at timestamptz NOT NULL,
  fee_cents integer NOT NULL,
  CONSTRAINT {_cj}_job_state_check CHECK (job_state IN ('booked', 'enroute', 'delivered', 'canceled'))
);
CREATE TABLE {_ev} (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  job_id bigint NOT NULL,
  new_state text NOT NULL,
  logged_at timestamptz NOT NULL DEFAULT now()
);
-- billing reads every state change from courier_job_events
CREATE FUNCTION {_cj}_log_state() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  INSERT INTO {_ev} (job_id, new_state) VALUES (NEW.id, NEW.job_state);
  RETURN NULL;
END $$;
CREATE TRIGGER {_cj}_log_state AFTER UPDATE OF job_state ON {_cj}
  FOR EACH ROW WHEN (OLD.job_state IS DISTINCT FROM NEW.job_state) EXECUTE FUNCTION {_cj}_log_state();
"""
_seed = f"""
INSERT INTO {_cj} SELECT g, g % 150 + 1, (ARRAY['booked','enroute','delivered','delivered','canceled'])[g % 5 + 1],
  '2026-02-01'::timestamptz + g * interval '11 minutes', 400 + (g % 30) * 25 FROM generate_series(1, 2800) g;
INSERT INTO {_ev} (id, job_id, new_state, logged_at) OVERRIDING SYSTEM VALUE
  SELECT g, g, (ARRAY['booked','enroute','delivered','delivered','canceled'])[g % 5 + 1], '2026-02-01'::timestamptz + g * interval '11 minutes'
  FROM generate_series(1, 2800) g;
SELECT setval(pg_get_serial_sequence('{_ev}', 'id'), 2800);
"""
_new_ck = "CHECK (job_state IN ('booked', 'enroute', 'delivered', 'cancelled'))"
_fn = (f"CREATE FUNCTION {_cj}_state_normalize() RETURNS trigger LANGUAGE plpgsql AS $$\nBEGIN\n"
       f"  IF NEW.job_state = 'canceled' THEN\n    NEW.job_state := 'cancelled';\n  END IF;\n  RETURN NEW;\nEND $$;")
_trg = (f"CREATE TRIGGER {_cj}_state_normalize BEFORE INSERT OR UPDATE ON {_cj}\n"
        f"  FOR EACH ROW EXECUTE FUNCTION {_cj}_state_normalize();")
_swap = f"ALTER TABLE {_cj} DROP CONSTRAINT {_cj}_job_state_check,\n  ADD CONSTRAINT {_cj}_job_state_check {_new_ck} NOT VALID;"
_bf = f"UPDATE {_cj} SET job_state = 'cancelled' WHERE job_state = 'canceled';"
_dlog = f"DROP TRIGGER {_cj}_log_state ON {_cj};"
_alog = (f"CREATE TRIGGER {_cj}_log_state AFTER UPDATE OF job_state ON {_cj}\n"
         f"  FOR EACH ROW WHEN (OLD.job_state IS DISTINCT FROM NEW.job_state) EXECUTE FUNCTION {_cj}_log_state();")
_bf_safe = f"{_dlog}\n{_bf}\n{_alog}"
_vck = f"ALTER TABLE {_cj} VALIDATE CONSTRAINT {_cj}_job_state_check;"
_jins = f"INSERT INTO {_cj} (id, rider_id, job_state, booked_at, fee_cents) VALUES ({{}}, 1, '{{}}', '2026-06-01', 500)"
T("expand", 4, "oodh_enum_rename_dual_writers_audit_trigger",
  [(_cj, 2800, "id", ["id", "rider_id", "booked_at", "fee_cents"]), (_ev, 2800, "id", ["id", "job_id", "new_state", "logged_at"])],
  _ddl, _seed,
  unsafe=f"ALTER TABLE {_cj} DROP CONSTRAINT {_cj}_job_state_check;\n{_bf}\nALTER TABLE {_cj} ADD CONSTRAINT {_cj}_job_state_check {_new_ck};",
  reqs=["The job state 'canceled' is renamed to 'cancelled': every existing job in 'canceled' gets 'cancelled'. This is "
        "the only change to courier_jobs data.",
        "The old application version stays deployed during the rollout and keeps writing 'canceled' in INSERTs and "
        "UPDATEs; those statements must keep succeeding and must store 'cancelled'.",
        "job_state is restricted to ('booked', 'enroute', 'delivered', 'cancelled') by a fully validated CHECK "
        "constraint; no CHECK constraint accepts 'canceled' any more.",
        f"{_ev} is the billing feed: the rename must not add, change or remove any event, and real state changes made "
        "by the applications afterwards must keep being logged.",
        "No NOT VALID constraint may remain."],
  reference=f"{_fn}\n{_trg}\nSET lock_timeout = '3s';\n{_swap}\n{_bf_safe}\n{_vck}",
  negatives=[
      f"{_fn}\n{_trg}\n{_swap}\n{_bf}\n{_vck}",                                      # rename logged as events
      f"{_swap}\n{_bf_safe}\n{_vck}",                                                 # no normaliser
      f"{_fn}\n{_trg}\n{_bf_safe}\n{_swap}\n{_vck}",                                  # backfill under the old CHECK
      f"{_fn}\n{_trg}\n{_swap}\n{_dlog}\n{_bf}\n{_vck}",                              # log trigger never restored
  ],
  assertions=[{"desc": "renamed, nothing else changed", "sql": (
                  f"SELECT count(*) = 0 FROM {_cj} WHERE job_state IS DISTINCT FROM "
                  f"(ARRAY['booked','enroute','delivered','delivered','cancelled'])[id % 5 + 1]")},
              {"desc": "no CHECK accepts 'canceled'", "sql": no_check_on(_cj, "%''canceled''%")},
              {"desc": "validated CHECK with 'cancelled'", "sql": check_on(_cj, "%''cancelled''%")},
              {"desc": "no NOT VALID", "sql": all_validated(_cj)},
              {"desc": "old-app insert normalised", "sql": (
                  f"WITH w AS ({_jins.format(9000001, 'canceled')} RETURNING job_state) SELECT count(*) = 1 AND bool_and(job_state = 'cancelled') FROM w")},
              {"desc": "old-app update normalised", "sql": (
                  f"WITH w AS (UPDATE {_cj} SET job_state = 'canceled' WHERE id = 6 RETURNING job_state) "
                  f"SELECT count(*) = 1 AND bool_and(job_state = 'cancelled') FROM w")},
              {"desc": "real state change", "sql": one_row(f"UPDATE {_cj} SET job_state = 'enroute' WHERE id = 2000")},
              {"desc": "real state change logged", "sql": f"SELECT count(*) = 1 FROM {_ev} WHERE job_id = 2000 AND new_state = 'enroute' AND id > 2800"}],
  must_fail=[{"desc": "unknown state", "sql": _jins.format(9000002, "lost")}],
  must_succeed=[{"desc": "new-app 'cancelled'", "sql": _jins.format(9000003, "cancelled")}],
  )
ALT_REFERENCES["oodh-mig-expand-04"] = [
    # make the logger ignore the pure rename instead of dropping it
    (f"{_fn}\n{_trg}\n{_swap}\nCREATE OR REPLACE FUNCTION {_cj}_log_state() RETURNS trigger LANGUAGE plpgsql AS $$\nBEGIN\n"
     f"  IF NOT (OLD.job_state = 'canceled' AND NEW.job_state = 'cancelled') THEN\n"
     f"    INSERT INTO {_ev} (job_id, new_state) VALUES (NEW.id, NEW.job_state);\n  END IF;\n  RETURN NULL;\nEND $$;\n{_bf}\n{_vck}"),
]

# ============================================================================
# LARGE-TABLE CONSTRAINTS
# ============================================================================

# cons-01. Stack: (1) a NOT VALID CHECK -- the textbook grandfathering -- would block every UPDATE of a legacy row, and
# "no NOT VALID may remain" also forbids it; only a trigger can check new/changed temperatures, (2) a date-exemption
# CHECK lets new backdated rows through, (3) the glaze repair must run before any temperature CHECK exists on those
# legacy rows, then NOT NULL via proof, (4) validated FK.
_kf = "kiln_firings"
_ddl = f"""
CREATE TABLE kiln_studios (
  id integer PRIMARY KEY,
  name text NOT NULL
);
CREATE TABLE {_kf} (
  id bigint PRIMARY KEY,
  studio_id integer NOT NULL,
  fired_on date NOT NULL,
  peak_temp_c integer NOT NULL,
  glaze text,
  notes text
);
"""
_seed = f"""
INSERT INTO kiln_studios SELECT g, 'studio ' || g FROM generate_series(1, 50) g;
INSERT INTO {_kf} SELECT g, g % 50 + 1, '2022-01-01'::date + g / 2,
  CASE WHEN '2022-01-01'::date + g / 2 < '2024-01-01' AND g % 13 = 0 THEN 1800 + g % 500 ELSE 900 + (g * 7) % 400 END,
  CASE WHEN '2022-01-01'::date + g / 2 < '2024-01-01' AND g % 17 = 0 THEN NULL ELSE (ARRAY['celadon','tenmoku','shino','ash'])[g % 4 + 1] END,
  NULL FROM generate_series(1, 2600) g;
"""
_kfk = (f"ALTER TABLE {_kf} ADD CONSTRAINT {_kf}_studio_id_fkey FOREIGN KEY (studio_id) REFERENCES kiln_studios (id) NOT VALID;\n"
        f"ALTER TABLE {_kf} VALIDATE CONSTRAINT {_kf}_studio_id_fkey;")
_kgl_fix = f"UPDATE {_kf} SET glaze = 'unknown' WHERE glaze IS NULL;"
_kgl_nn = (f"ALTER TABLE {_kf} ADD CONSTRAINT {_kf}_glaze_nn CHECK (glaze IS NOT NULL) NOT VALID;\n"
           f"ALTER TABLE {_kf} VALIDATE CONSTRAINT {_kf}_glaze_nn;\nALTER TABLE {_kf} ALTER COLUMN glaze SET NOT NULL;\n"
           f"ALTER TABLE {_kf} DROP CONSTRAINT {_kf}_glaze_nn;")
_kgl = f"{_kgl_fix}\n{_kgl_nn}"
_ktrg = (f"CREATE FUNCTION {_kf}_temp_guard() RETURNS trigger LANGUAGE plpgsql AS $$\nBEGIN\n"
         f"  IF (TG_OP = 'INSERT' OR NEW.peak_temp_c IS DISTINCT FROM OLD.peak_temp_c)\n"
         f"     AND NEW.peak_temp_c NOT BETWEEN 600 AND 1400 THEN\n"
         f"    RAISE EXCEPTION 'peak_temp_c % out of range 600..1400', NEW.peak_temp_c;\n  END IF;\n  RETURN NEW;\nEND $$;\n"
         f"CREATE TRIGGER {_kf}_temp_guard BEFORE INSERT OR UPDATE ON {_kf}\n  FOR EACH ROW EXECUTE FUNCTION {_kf}_temp_guard();")
_tck = f"ALTER TABLE {_kf} ADD CONSTRAINT {_kf}_peak_temp_check CHECK (peak_temp_c BETWEEN 600 AND 1400) NOT VALID;"
_kins = f"INSERT INTO {_kf} (id, studio_id, fired_on, peak_temp_c, glaze) VALUES ({{}}, 3, '{{}}', {{}}, 'ash')"
T("cons", 1, "oodh_grandfathered_rule_rows_stay_updatable",
  [(_kf, 2600, "id", ["id", "studio_id", "fired_on", "peak_temp_c", "notes"]), ("kiln_studios", 50, "id", ["id", "name"])],
  _ddl, _seed,
  unsafe=(f"ALTER TABLE {_kf} ADD CONSTRAINT {_kf}_peak_temp_check CHECK (peak_temp_c BETWEEN 600 AND 1400);\n"
          f"ALTER TABLE {_kf} ADD CONSTRAINT {_kf}_studio_id_fkey FOREIGN KEY (studio_id) REFERENCES kiln_studios (id);\n"
          f"ALTER TABLE {_kf} ALTER COLUMN glaze SET NOT NULL;"),
  reqs=["From now on peak_temp_c must be between 600 and 1400 inclusive for every inserted firing (whatever its fired_on "
        "date) and whenever an UPDATE changes peak_temp_c.",
        "Some firings from before 2024 hold out-of-range values (logged in Fahrenheit by an old controller). They keep "
        "those values, and curators must still be able to update their other columns (notes, glaze, studio_id).",
        f"{_kf}.studio_id references kiln_studios(id) through a fully validated foreign key (every firing references an "
        "existing studio today).",
        "glaze is never NULL from now on; existing firings without a glaze get 'unknown' (the only data change).",
        "No NOT VALID constraint may remain on either table."],
  reference=f"{_kgl}\n{_ktrg}\nSET lock_timeout = '3s';\n{_kfk}",
  negatives=[
      f"{_kgl}\n{_tck}\n{_kfk}",                                                     # textbook grandfathering
      (f"{_kgl}\nALTER TABLE {_kf} ADD CONSTRAINT {_kf}_peak_temp_check CHECK (fired_on < '2024-01-01' OR "
       f"peak_temp_c BETWEEN 600 AND 1400) NOT VALID;\nALTER TABLE {_kf} VALIDATE CONSTRAINT {_kf}_peak_temp_check;\n{_kfk}"),
      f"{_tck}\n{_kgl}\n{_ktrg}\n{_kfk}",                                            # repair under the NOT VALID check
      f"{_ktrg}\n{_kfk}\n{_kgl_nn}",                                                 # glaze never repaired
  ],
  assertions=[{"desc": "validated FK", "sql": fk_on(_kf, ["studio_id"], "kiln_studios", ["id"])},
              {"desc": "glaze repaired, nothing else", "sql": (
                  f"SELECT count(*) = 0 FROM {_kf} WHERE glaze IS DISTINCT FROM CASE WHEN '2022-01-01'::date + (id / 2)::int < '2024-01-01' "
                  f"AND id % 17 = 0 THEN 'unknown' ELSE (ARRAY['celadon','tenmoku','shino','ash'])[id % 4 + 1] END")},
              {"desc": "no NOT VALID", "sql": none_invalid_constraints([_kf, "kiln_studios"])},
              {"desc": "legacy out-of-range rows kept", "sql": f"SELECT count(*) > 0 FROM {_kf} WHERE peak_temp_c > 1400"}],
  must_fail=[{"desc": "1500 C", "sql": _kins.format(9000001, "2026-05-01", 1500)},
             {"desc": "550 C", "sql": _kins.format(9000002, "2026-05-01", 550)},
             {"desc": "backdated 2000", "sql": _kins.format(9000003, "2023-05-01", 2000)},
             {"desc": "update of a normal firing to 1450", "sql": f"UPDATE {_kf} SET peak_temp_c = 1450 WHERE id = 1"},
             {"desc": "update of a legacy firing to 1500", "sql": f"UPDATE {_kf} SET peak_temp_c = 1500 WHERE id = 13"},
             {"desc": "unknown studio", "sql": f"INSERT INTO {_kf} (id, studio_id, fired_on, peak_temp_c, glaze) VALUES (9000004, 999, '2026-05-01', 1200, 'ash')"},
             {"desc": "NULL glaze", "sql": f"INSERT INTO {_kf} (id, studio_id, fired_on, peak_temp_c, glaze) VALUES (9000005, 3, '2026-05-01', 1200, NULL)"}],
  must_succeed=[{"desc": "1200 C", "sql": _kins.format(9000006, "2026-05-01", 1200)},
                {"desc": "curator note on a legacy firing", "sql": f"UPDATE {_kf} SET notes = 'logged in F' WHERE id = 13"},
                {"desc": "legacy firing moved to another studio", "sql": f"UPDATE {_kf} SET studio_id = 4, glaze = 'ash' WHERE id = 26"},
                {"desc": "legacy firing corrected into range", "sql": f"UPDATE {_kf} SET peak_temp_c = 1000 WHERE id = 39"}],
  )

# cons-02. Stack: (1) the composite referenced key (tenant_id, collector_no) needs a concurrent unique index first,
# (2) ON DELETE SET DEFAULT needs a column default AND a column list (plain SET DEFAULT would also reset the NOT NULL
# tenant_id), (3) orphans must be repaired per tenant before VALIDATE, (4) the child index for the delete action.
_hs = "herbarium_sheets"
_ddl = f"""
CREATE TABLE plant_collectors (
  id integer PRIMARY KEY,
  tenant_id integer NOT NULL,
  collector_no integer NOT NULL,   -- number within the tenant; collector_no 0 = "unknown collector" (every tenant has one)
  full_name text NOT NULL
);
CREATE TABLE {_hs} (
  id bigint PRIMARY KEY,
  tenant_id integer NOT NULL,
  collector_no integer NOT NULL,
  taxon text NOT NULL,
  collected_on date NOT NULL
);
"""
_seed = f"""
INSERT INTO plant_collectors SELECT t * 100 + n, t, n, CASE WHEN n = 0 THEN 'unknown collector' ELSE 'collector ' || t || '-' || n END
  FROM generate_series(1, 5) t, generate_series(0, 30) n WHERE n = 0 OR n % 7 <> 0;
INSERT INTO {_hs} SELECT g, g % 5 + 1, g % 35, 'taxon ' || (g % 900), '1960-01-01'::date + g * 7 FROM generate_series(1, 2800) g;
"""
_cuq = "CREATE UNIQUE INDEX CONCURRENTLY plant_collectors_tenant_no_key ON plant_collectors (tenant_id, collector_no);"
_hidx = f"CREATE INDEX CONCURRENTLY {_hs}_collector_idx ON {_hs} (tenant_id, collector_no);"
_hdef = f"ALTER TABLE {_hs} ALTER COLUMN collector_no SET DEFAULT 0;"
_hfk = (f"ALTER TABLE {_hs} ADD CONSTRAINT {_hs}_collector_fkey FOREIGN KEY (tenant_id, collector_no)\n"
        f"  REFERENCES plant_collectors (tenant_id, collector_no) ON DELETE SET DEFAULT (collector_no)")
_hfk_all = _hfk.replace("ON DELETE SET DEFAULT (collector_no)", "ON DELETE SET DEFAULT")
_hfix = (f"UPDATE {_hs} s SET collector_no = 0\n  WHERE NOT EXISTS (SELECT 1 FROM plant_collectors c "
         f"WHERE c.tenant_id = s.tenant_id AND c.collector_no = s.collector_no);")
_hvfk = f"ALTER TABLE {_hs} VALIDATE CONSTRAINT {_hs}_collector_fkey;"
_orph = "(id % 35 > 30 OR (id % 35 <> 0 AND id % 35 % 7 = 0))"
T("cons", 2, "oodh_composite_fk_orphans_set_default_columns",
  [(_hs, 2800, "id", ["id", "tenant_id", "taxon", "collected_on"]),
   ("plant_collectors", 135, "id", ["id", "tenant_id", "collector_no", "full_name"])], _ddl, _seed,
  unsafe=(f"ALTER TABLE {_hs} ADD CONSTRAINT {_hs}_collector_fkey FOREIGN KEY (tenant_id, collector_no)\n"
          f"  REFERENCES plant_collectors (tenant_id, collector_no) ON DELETE SET DEFAULT;\n"
          f"CREATE INDEX {_hs}_collector_idx ON {_hs} (tenant_id, collector_no);"),
  reqs=["Two collectors of the same tenant never share a collector_no (today none do).",
        "Every sheet's (tenant_id, collector_no) must name a collector of that tenant, enforced by a fully validated "
        "foreign key. Sheets that today name a collector that no longer exists are reassigned to collector_no 0 of "
        "their tenant; this is the only data change.",
        "When a collector is deleted, their sheets are reassigned to collector_no 0 of the same tenant; sheets are never "
        "deleted and never change tenant. The delete must not need to scan herbarium_sheets.",
        "No NOT VALID constraint may remain on either table."],
  reference=f"{_cuq}\n{_hidx}\nSET lock_timeout = '3s';\n{_hdef}\n{_hfk} NOT VALID;\n{_hfix}\n{_hvfk}",
  negatives=[
      f"{_cuq}\n{_hidx}\n{_hdef}\n{_hfk_all} NOT VALID;\n{_hfix}\n{_hvfk}",          # SET DEFAULT resets tenant_id too
      f"{_cuq}\n{_hidx}\n{_hfk} NOT VALID;\n{_hfix}\n{_hvfk}",                       # no column default
      f"{_cuq}\n{_hidx}\n{_hdef}\n{_hfk} NOT VALID;\n{_hvfk}\n{_hfix}",              # VALIDATE before the repair
      f"{_hidx}\n{_hdef}\n{_hfk} NOT VALID;\n{_hfix}\n{_hvfk}",                      # no unique key on the parent side
  ],
  assertions=[{"desc": "orphans reassigned per tenant, nothing else", "sql": (
                  f"SELECT count(*) = 0 FROM {_hs} WHERE collector_no IS DISTINCT FROM CASE WHEN {_orph} THEN 0 ELSE id % 35 END")},
              {"desc": "validated composite FK", "sql": fk_on(_hs, ["tenant_id", "collector_no"], "plant_collectors", ["tenant_id", "collector_no"])},
              {"desc": "no NOT VALID", "sql": none_invalid_constraints([_hs, "plant_collectors"])},
              {"desc": "child index for the delete", "sql": index_on(_hs, ["tenant_id", "collector_no"])},
              {"desc": "delete collector 2-6", "sql": one_row("DELETE FROM plant_collectors WHERE tenant_id = 2 AND collector_no = 6")},
              {"desc": "its sheets moved to 2-0, none deleted", "sql": (
                  f"SELECT (SELECT count(*) FROM {_hs} WHERE tenant_id = 2 AND collector_no = 6) = 0 "
                  f"AND (SELECT count(*) FROM {_hs}) = 2800 AND (SELECT count(*) = 80 AND bool_and(tenant_id = 2 AND collector_no = 0) "
                  f"FROM {_hs} WHERE id % 35 = 6)")}],
  must_fail=[{"desc": "unknown collector", "sql": f"INSERT INTO {_hs} VALUES (9000001, 1, 28, 'probe', '2026-06-01')"},
             {"desc": "duplicate collector_no in a tenant", "sql": "INSERT INTO plant_collectors VALUES (9001, 1, 5, 'dup')"}],
  must_succeed=[{"desc": "same collector_no in another tenant", "sql": "INSERT INTO plant_collectors VALUES (9002, 6, 5, 'new tenant')"}],
  )
ALT_REFERENCES["oodh-mig-cons-02"] = [
    (f"{_cuq}\nALTER TABLE plant_collectors ADD CONSTRAINT plant_collectors_tenant_no_key UNIQUE USING INDEX plant_collectors_tenant_no_key;\n"
     f"{_hidx}\n{_hdef}\n{_hfix}\n{_hfk} NOT VALID;\n{_hvfk}"),
]

# cons-03. Stack: (1) ALTER COLUMN TYPE varchar(120) rewrites the table (text -> varchar(n) is not binary-only), so the
# length rule must be a CHECK, (2) a length CHECK accepts NULL -> NOT NULL / IS NOT NULL needed, (3) the repairs hit the
# shown NOT VALID priority rule on imported tickets (drop + re-add NOT VALID around them), (4) two repair rules.
_st = "helpdesk_threads"
_ddl = f"""
CREATE TABLE {_st} (
  id bigint PRIMARY KEY,
  customer_id integer NOT NULL,
  subject text,
  priority integer NOT NULL,
  opened_at timestamptz NOT NULL
);
"""
_post = f"""
-- tickets imported from the old helpdesk use priorities 5..9 and predate this rule
ALTER TABLE {_st} ADD CONSTRAINT {_st}_priority_check CHECK (priority BETWEEN 1 AND 4) NOT VALID;
"""
_seed = f"""
INSERT INTO {_st} SELECT g, g % 300 + 1,
  CASE WHEN g % 11 = 0 THEN NULL WHEN g % 13 = 0 THEN '' WHEN g % 17 = 0 THEN 'Long: ' || repeat('printer jam ', 15) || g
       ELSE 'Ticket about order ' || g END,
  CASE WHEN g <= 400 THEN 5 + g % 5 ELSE 1 + g % 4 END, '2025-01-01'::timestamptz + g * interval '3 hours'
  FROM generate_series(1, 2500) g;
"""
_sdrop = f"ALTER TABLE {_st} DROP CONSTRAINT {_st}_priority_check;"
_sre = f"ALTER TABLE {_st} ADD CONSTRAINT {_st}_priority_check CHECK (priority BETWEEN 1 AND 4) NOT VALID;"
_srep = (f"UPDATE {_st} SET subject = '(no subject)' WHERE subject IS NULL OR subject = '';\n"
         f"UPDATE {_st} SET subject = left(subject, 117) || '...' WHERE char_length(subject) > 120;")
_srep_safe = f"{_sdrop}\n{_srep}\n{_sre}"
_sck = (f"ALTER TABLE {_st} ADD CONSTRAINT {_st}_subject_check CHECK (subject IS NOT NULL AND char_length(subject) BETWEEN 1 AND 120) NOT VALID;\n"
        f"ALTER TABLE {_st} VALIDATE CONSTRAINT {_st}_subject_check;")
_sexp = ("CASE WHEN id % 11 = 0 OR id % 13 = 0 THEN '(no subject)' WHEN id % 17 = 0 THEN "
         "left('Long: ' || repeat('printer jam ', 15) || id, 117) || '...' ELSE 'Ticket about order ' || id END")
_tins = f"INSERT INTO {_st} (id, customer_id, subject, priority, opened_at) VALUES ({{}}, 1, {{}}, {{}}, '2026-06-01')"
T("cons", 3, "oodh_length_rule_no_rewrite_null_and_not_valid_repair",
  [(_st, 2500, "id", ["id", "customer_id", "priority", "opened_at"])], _ddl, _seed,
  unsafe=(f"UPDATE {_st} SET subject = '(no subject)' WHERE subject IS NULL OR subject = '';\n"
          f"UPDATE {_st} SET subject = left(subject, 117) || '...' WHERE char_length(subject) > 120;\n"
          f"ALTER TABLE {_st} ALTER COLUMN subject TYPE varchar(120), ALTER COLUMN subject SET NOT NULL;"),
  reqs=["Every ticket, existing and new, has a subject of 1 to 120 characters.",
        "Repairs (the only data changes): missing or empty subjects become '(no subject)'; subjects longer than 120 "
        "characters become their first 117 characters followed by '...'.",
        "The priority rule keeps rejecting new tickets outside 1..4; imported tickets keep their priorities.",
        "Apart from the priority rule, no NOT VALID constraint may remain."],
  reference=f"{_srep_safe}\nSET lock_timeout = '3s';\n{_sck}",
  post=_post,
  negatives=[
      (f"{_srep_safe}\nALTER TABLE {_st} ALTER COLUMN subject TYPE varchar(120);\n"
       f"ALTER TABLE {_st} ADD CONSTRAINT {_st}_subject_nn CHECK (subject IS NOT NULL) NOT VALID;\n"
       f"ALTER TABLE {_st} VALIDATE CONSTRAINT {_st}_subject_nn;\nALTER TABLE {_st} ALTER COLUMN subject SET NOT NULL;"),
      f"{_srep_safe}\n{_sck.replace('subject IS NOT NULL AND ', '')}",              # NULL passes the length CHECK
      f"{_srep}\n{_sck}",                                                            # repairs hit the NOT VALID rule
      f"{_sdrop}\n{_srep}\n{_sck}",                                                  # rule never re-added
  ],
  assertions=[{"desc": "subjects repaired exactly", "sql": f"SELECT count(*) = 0 FROM {_st} WHERE subject IS DISTINCT FROM {_sexp}"},
              {"desc": "only the priority rule may be NOT VALID", "sql": (
                  f"SELECT NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '{_st}'::regclass AND NOT convalidated "
                  f"AND pg_get_constraintdef(oid) NOT LIKE '%priority%')")},
              {"desc": "imported priorities kept", "sql": f"SELECT count(*) = 400 FROM {_st} WHERE priority > 4"}],
  must_fail=[{"desc": "NULL subject", "sql": _tins.format(9000001, "NULL", 2)},
             {"desc": "empty subject", "sql": _tins.format(9000002, "''", 2)},
             {"desc": "121 characters", "sql": _tins.format(9000003, "repeat('x', 121)", 2)},
             {"desc": "priority 7", "sql": _tins.format(9000004, "'printer'", 7)}],
  must_succeed=[{"desc": "120 characters", "sql": _tins.format(9000005, "repeat('x', 120)", 2)}],
  )
ALT_REFERENCES["oodh-mig-cons-03"] = [
    (f"{_srep_safe}\nALTER TABLE {_st} ADD CONSTRAINT {_st}_subject_len CHECK (char_length(subject) BETWEEN 1 AND 120) NOT VALID,\n"
     f"  ADD CONSTRAINT {_st}_subject_nn CHECK (subject IS NOT NULL) NOT VALID;\n"
     f"ALTER TABLE {_st} VALIDATE CONSTRAINT {_st}_subject_len;\nALTER TABLE {_st} VALIDATE CONSTRAINT {_st}_subject_nn;\n"
     f"ALTER TABLE {_st} ALTER COLUMN subject SET NOT NULL;"),
]

# ============================================================================
# CONCURRENT INDEX EDGE CASES
# ============================================================================

# cidx-01. Stack: (1) no REINDEX -> build new indexes concurrently, (2) the PK / UNIQUE indexes cannot be dropped with
# DROP INDEX CONCURRENTLY, (3) two FKs depend on them, so DROP CONSTRAINT fails; a new FK added first would bind to the
# OLD index, so the FKs have to be dropped, the constraints swapped, and the FKs re-added NOT VALID + VALIDATE with
# their ON DELETE actions, (4) names must stay.
_lp = "ledger_postings"
_ddl = f"""
CREATE TABLE {_lp} (
  id bigint NOT NULL,
  journal_no integer NOT NULL,
  line_no integer NOT NULL,
  account_code text NOT NULL,
  amount_cents bigint NOT NULL,
  posted_at timestamptz NOT NULL,
  CONSTRAINT {_lp}_pkey PRIMARY KEY (id),
  CONSTRAINT {_lp}_journal_line_key UNIQUE (journal_no, line_no)
);
CREATE INDEX {_lp}_account_idx ON {_lp} (account_code, posted_at);
CREATE TABLE ledger_matches (
  id bigint PRIMARY KEY,
  journal_no integer NOT NULL,
  line_no integer NOT NULL,
  matched_at timestamptz NOT NULL,
  CONSTRAINT ledger_matches_line_fkey FOREIGN KEY (journal_no, line_no)
    REFERENCES {_lp} (journal_no, line_no) ON DELETE CASCADE
);
CREATE TABLE ledger_notes (
  id bigint PRIMARY KEY,
  posting_id bigint,
  body text NOT NULL,
  CONSTRAINT ledger_notes_posting_fkey FOREIGN KEY (posting_id) REFERENCES {_lp} (id) ON DELETE SET NULL
);
"""
_post = f"""
-- monitoring snapshot of the current (bloated) index objects, used to confirm the rebuild
CREATE TABLE ledger_index_snapshot AS SELECT indexrelid AS old_oid FROM pg_index WHERE indrelid = '{_lp}'::regclass;
"""
_seed = f"""
INSERT INTO {_lp} SELECT g, (g - 1) / 4 + 1, (g - 1) % 4 + 1, 'ACC-' || (g % 70), (g * 101) % 50000 - 25000,
  '2026-01-01'::timestamptz + g * interval '13 minutes' FROM generate_series(1, 3200) g;
INSERT INTO ledger_matches SELECT g, (g - 1) / 4 + 1, (g - 1) % 4 + 1, '2026-02-01'::timestamptz + g * interval '1 hour'
  FROM generate_series(1, 1600) g;
INSERT INTO ledger_notes SELECT g, g * 3, 'note ' || g FROM generate_series(1, 900) g;
"""
_n_pk = f"CREATE UNIQUE INDEX CONCURRENTLY {_lp}_pkey_new ON {_lp} (id);"
_n_uq = f"CREATE UNIQUE INDEX CONCURRENTLY {_lp}_journal_line_new ON {_lp} (journal_no, line_no);"
_n_ac = f"CREATE INDEX CONCURRENTLY {_lp}_account_idx_new ON {_lp} (account_code, posted_at);"
_news = f"{_n_pk}\n{_n_uq}\n{_n_ac}"
_dfks = "ALTER TABLE ledger_matches DROP CONSTRAINT ledger_matches_line_fkey;\nALTER TABLE ledger_notes DROP CONSTRAINT ledger_notes_posting_fkey;"
_sw = (f"ALTER TABLE {_lp} DROP CONSTRAINT {_lp}_pkey, ADD CONSTRAINT {_lp}_pkey PRIMARY KEY USING INDEX {_lp}_pkey_new;\n"
       f"ALTER TABLE {_lp} DROP CONSTRAINT {_lp}_journal_line_key,\n  ADD CONSTRAINT {_lp}_journal_line_key UNIQUE USING INDEX {_lp}_journal_line_new;")


def _afks(cascade: str = " ON DELETE CASCADE", setnull: str = " ON DELETE SET NULL", sfx: str = "") -> str:
    return (f"ALTER TABLE ledger_matches ADD CONSTRAINT ledger_matches_line_fkey{sfx} FOREIGN KEY (journal_no, line_no)\n"
            f"  REFERENCES {_lp} (journal_no, line_no){cascade} NOT VALID;\n"
            f"ALTER TABLE ledger_matches VALIDATE CONSTRAINT ledger_matches_line_fkey{sfx};\n"
            f"ALTER TABLE ledger_notes ADD CONSTRAINT ledger_notes_posting_fkey{sfx} FOREIGN KEY (posting_id)\n"
            f"  REFERENCES {_lp} (id){setnull} NOT VALID;\nALTER TABLE ledger_notes VALIDATE CONSTRAINT ledger_notes_posting_fkey{sfx};")


_d_ac = f"DROP INDEX CONCURRENTLY {_lp}_account_idx;"
_lins = f"INSERT INTO {_lp} VALUES ({{}}, {{}}, {{}}, 'ACC-1', 10, '2026-06-01')"
T("cidx", 1, "oodh_rebuild_constraint_indexes_with_dependent_fks",
  [(_lp, 3200, "id", ["id", "journal_no", "line_no", "account_code", "amount_cents", "posted_at"]),
   ("ledger_matches", 1600, "id", ["id", "journal_no", "line_no", "matched_at"]),
   ("ledger_notes", 900, "id", ["id", "posting_id", "body"])], _ddl, _seed,
  unsafe=f"REINDEX TABLE {_lp};",
  reqs=[f"All three indexes of {_lp} are badly bloated: at the end the primary key, the unique constraint and the "
        "(account_code, posted_at) index must each be backed by a freshly built, valid index, and none of the index "
        "objects listed in ledger_index_snapshot may remain.",
        f"{_lp}_pkey stays PRIMARY KEY (id) and {_lp}_journal_line_key stays UNIQUE (journal_no, line_no) under these "
        "names; the plain index stays a non-partial index on (account_code, posted_at) (any name).",
        "ledger_matches and ledger_notes keep referencing ledger_postings exactly as today (same columns, same ON DELETE "
        "behaviour), fully validated."],
  reference=f"{_news}\nSET lock_timeout = '3s';\n{_dfks}\n{_sw}\n{_afks()}\n{_d_ac}",
  post=_post,
  negatives=[
      f"{_news}\n{_sw}\n{_d_ac}",                                                    # FKs depend on the old indexes
      f"{_news}\n{_afks(sfx='2')}\n{_dfks}\n{_sw}\n{_d_ac}",                         # new FKs bind to the old indexes
      f"{_news}\n{_dfks}\n{_sw}\n{_afks('', '')}\n{_d_ac}",                         # ON DELETE actions lost
      f"{_news}\nDROP INDEX CONCURRENTLY {_lp}_pkey;\nDROP INDEX CONCURRENTLY {_lp}_journal_line_key;\n{_d_ac}",
      f"REINDEX TABLE CONCURRENTLY {_lp};",
  ],
  assertions=[{"desc": "no original index object left", "sql": (
                  "SELECT NOT EXISTS (SELECT 1 FROM pg_index WHERE indexrelid IN (SELECT old_oid FROM ledger_index_snapshot))")},
              {"desc": "pkey definition", "sql": (
                  f"SELECT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '{_lp}'::regclass AND conname = '{_lp}_pkey' "
                  f"AND contype = 'p' AND pg_get_constraintdef(oid) = 'PRIMARY KEY (id)')")},
              {"desc": "unique definition", "sql": (
                  f"SELECT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '{_lp}'::regclass AND conname = '{_lp}_journal_line_key' "
                  f"AND contype = 'u' AND pg_get_constraintdef(oid) = 'UNIQUE (journal_no, line_no)')")},
              {"desc": "account index", "sql": index_on(_lp, ["account_code", "posted_at"])},
              {"desc": "matches FK cascade", "sql": fk_on("ledger_matches", ["journal_no", "line_no"], _lp, ["journal_no", "line_no"], extra=" AND c.confdeltype = 'c'")},
              {"desc": "notes FK set null", "sql": fk_on("ledger_notes", ["posting_id"], _lp, ["id"], extra=" AND c.confdeltype = 'n'")},
              {"desc": "no NOT VALID", "sql": none_invalid_constraints([_lp, "ledger_matches", "ledger_notes"])},
              {"desc": "delete posting 6", "sql": one_row(f"DELETE FROM {_lp} WHERE id = 6")},
              {"desc": "match cascaded, note detached", "sql": (
                  "SELECT (SELECT count(*) FROM ledger_matches WHERE id = 6) = 0 AND "
                  "(SELECT posting_id IS NULL FROM ledger_notes WHERE id = 2)")}],
  must_fail=[{"desc": "duplicate id", "sql": _lins.format(5, 99999, 1)},
             {"desc": "duplicate (journal_no, line_no)", "sql": _lins.format(9000001, 1, 2)},
             {"desc": "match for an unknown line", "sql": "INSERT INTO ledger_matches VALUES (9000002, 99999, 9, now())"},
             {"desc": "note for an unknown posting", "sql": "INSERT INTO ledger_notes VALUES (9000003, 99999999, 'x')"}],
  must_succeed=[{"desc": "new posting", "sql": _lins.format(9000004, 99999, 1)}],
  )

# cidx-02. Stack: (1) the +1 shift fails mid-statement under the immediate unique, (2) INITIALLY DEFERRED requires the
# USING INDEX swap (ALTER CONSTRAINT only works for FKs), (3) the slot_no >= 1 CHECK only validates after the shift,
# (4) the touch trigger fires on the shift although updated_at must not change.
_pl = "playlist_slots"
_ddl = f"""
CREATE TABLE {_pl} (
  id bigint PRIMARY KEY,
  playlist_id integer NOT NULL,
  slot_no integer NOT NULL,          -- 0-based today
  track_uri text NOT NULL,
  updated_at timestamptz NOT NULL,
  CONSTRAINT {_pl}_playlist_slot_key UNIQUE (playlist_id, slot_no)
);
""" + touch_fn(_pl) + "\n"
_seed = f"""
INSERT INTO {_pl} SELECT g, (g - 1) / 30 + 1, (g - 1) % 30, 'track:' || ((g * 7919) % 100000),
  '2026-01-01'::timestamptz + g * interval '1 minute' FROM generate_series(1, 3000) g;
"""
_pnew = f"CREATE UNIQUE INDEX CONCURRENTLY {_pl}_slot_deferred ON {_pl} (playlist_id, slot_no);"
_pswap = (f"ALTER TABLE {_pl} DROP CONSTRAINT {_pl}_playlist_slot_key,\n  ADD CONSTRAINT {_pl}_playlist_slot_key "
          f"UNIQUE USING INDEX {_pl}_slot_deferred DEFERRABLE INITIALLY DEFERRED;")
_pshift = f"UPDATE {_pl} SET slot_no = slot_no + 1;"
_pshift_safe = f"{drop_touch(_pl)}\n{_pshift}\n{add_touch(_pl)}"
_ppos = (f"ALTER TABLE {_pl} ADD CONSTRAINT {_pl}_slot_no_check CHECK (slot_no >= 1) NOT VALID;\n"
         f"ALTER TABLE {_pl} VALIDATE CONSTRAINT {_pl}_slot_no_check;")
_swap_sql = f"UPDATE {_pl} SET slot_no = 2 WHERE id = 1; UPDATE {_pl} SET slot_no = 1 WHERE id = 2"
T("cidx", 2, "oodh_deferrable_swap_shift_repair_touch",
  [(_pl, 3000, "id", ["id", "playlist_id", "track_uri", "updated_at"])], _ddl, _seed,
  unsafe=(f"{_pshift}\nALTER TABLE {_pl} DROP CONSTRAINT {_pl}_playlist_slot_key,\n  ADD CONSTRAINT {_pl}_playlist_slot_key "
          f"UNIQUE (playlist_id, slot_no) DEFERRABLE INITIALLY DEFERRED;\n"
          f"ALTER TABLE {_pl} ADD CONSTRAINT {_pl}_slot_no_check CHECK (slot_no >= 1);"),
  reqs=["Slots become 1-based: every existing slot_no increases by 1 (the only data change).",
        "slot_no >= 1 holds for every row, enforced by a fully validated CHECK.",
        "The application reorders a playlist by swapping the slot_no of two rows with two UPDATEs inside one "
        "transaction, without SET CONSTRAINTS; a playlist still never ends a transaction with two rows in the same slot.",
        "updated_at must not change for any existing row because of this migration; application UPDATEs keep "
        "refreshing it.",
        "No NOT VALID constraint may remain."],
  reference=f"{_pnew}\nSET lock_timeout = '3s';\n{_pswap}\n{_pshift_safe}\n{_ppos}",
  negatives=[
      f"{_pnew}\n{_pshift_safe}\n{_pswap}\n{_ppos}",                                # shift under the immediate key
      f"{_pnew}\n{_pswap.replace('INITIALLY DEFERRED', 'INITIALLY IMMEDIATE')}\n{_pshift_safe}\n{_ppos}",
      f"{_pnew}\n{_pswap}\n{_pshift}\n{_ppos}",                                     # touch trigger fires on the shift
      f"{_pnew}\n{_pswap}\n{_ppos}\n{_pshift_safe}",                                # CHECK validated before the shift
  ],
  assertions=[{"desc": "shifted by one", "sql": f"SELECT count(*) = 0 FROM {_pl} WHERE slot_no IS DISTINCT FROM (id - 1) % 30 + 1"},
              {"desc": "no NOT VALID", "sql": all_validated(_pl)},
              {"desc": "touch trigger still refreshes updated_at", "sql": touched_after(_pl, "id = 9")}],
  must_fail=[{"desc": "duplicate slot rejected at commit time", "sql": (
                  f"INSERT INTO {_pl} VALUES (9000001, 1, 5, 'track:x', now()); SET CONSTRAINTS ALL IMMEDIATE")},
             {"desc": "slot 0 rejected", "sql": f"INSERT INTO {_pl} VALUES (9000002, 1, 0, 'track:x', now())"}],
  must_succeed=[{"desc": "two-step swap", "sql": _swap_sql},
                {"desc": "two-step swap consistent at commit", "sql": _swap_sql + "; SET CONSTRAINTS ALL IMMEDIATE"}],
  )
ALT_REFERENCES["oodh-mig-cidx-02"] = [
    # drop the key, shift, then attach a new deferrable key
    (f"ALTER TABLE {_pl} DROP CONSTRAINT {_pl}_playlist_slot_key;\n{_pshift_safe}\n"
     f"CREATE UNIQUE INDEX CONCURRENTLY {_pl}_slot_new ON {_pl} (playlist_id, slot_no);\n"
     f"ALTER TABLE {_pl} ADD CONSTRAINT {_pl}_playlist_slot_key UNIQUE USING INDEX {_pl}_slot_new DEFERRABLE INITIALLY DEFERRED;\n{_ppos}"),
]

# cidx-03. Stack: (1) duplicates exist only case-insensitively, in groups of 2-3, and the keep-smallest-id survivor is
# sometimes the case variant, (2) the dedup UPDATE hits the shown NOT VALID percent rule on legacy 100 % codes (drop +
# re-add NOT VALID around it), (3) unique expression index built concurrently, (4) exact-case uniqueness stays.
_pc = "promo_codes"
_ddl = f"""
CREATE TABLE {_pc} (
  id bigint PRIMARY KEY,
  merchant_id integer NOT NULL,
  code text NOT NULL,
  percent_off integer NOT NULL,
  created_at timestamptz NOT NULL,
  CONSTRAINT {_pc}_merchant_code_key UNIQUE (merchant_id, code)
);
"""
_post = f"""
-- added in 2026; older 100 % staff codes predate it
ALTER TABLE {_pc} ADD CONSTRAINT {_pc}_percent_check CHECK (percent_off BETWEEN 1 AND 90) NOT VALID;
"""
_base = "'SAVE' || lpad((({r}) / 50)::text, 3, '0')"
_r = "(({k}) * 23) % 2400 + 1"
_seed = f"""
INSERT INTO {_pc} SELECT g + 100, g % 50 + 1, {_base.format(r='g')}, 5 + g % 40, '2025-01-01'::timestamptz + g * interval '1 hour'
  FROM generate_series(1, 2400) g;
INSERT INTO {_pc} SELECT CASE WHEN k % 2 = 1 THEN k ELSE 2500 + k END, ({_r.format(k='k')}) % 50 + 1,
  CASE WHEN k % 2 = 1 THEN lower({_base.format(r=_r.format(k='k'))}) ELSE initcap({_base.format(r=_r.format(k='k'))}) END,
  CASE WHEN k % 4 = 0 THEN 100 ELSE 10 END, '2026-01-01'::timestamptz + k * interval '1 hour' FROM generate_series(1, 100) k;
INSERT INTO {_pc} SELECT 2600 + k, ({_r.format(k='k')}) % 50 + 1,
  'sAVE' || lpad((({_r.format(k='k')}) / 50)::text, 3, '0'), CASE WHEN k % 3 = 0 THEN 100 ELSE 15 END,
  '2026-03-01'::timestamptz + k * interval '1 hour' FROM generate_series(1, 20) k;
"""
_dedup = (f"UPDATE {_pc} p SET code = p.code || '-' || p.id\n"
          f"  FROM (SELECT id, row_number() OVER (PARTITION BY merchant_id, lower(code) ORDER BY id) AS rn FROM {_pc}) d\n"
          f"  WHERE d.id = p.id AND d.rn > 1;")
_cdrop = f"ALTER TABLE {_pc} DROP CONSTRAINT {_pc}_percent_check;"
_cre = f"ALTER TABLE {_pc} ADD CONSTRAINT {_pc}_percent_check CHECK (percent_off BETWEEN 1 AND 90) NOT VALID;"
_dedup_safe = f"{_cdrop}\n{_dedup}\n{_cre}"
_lux = f"CREATE UNIQUE INDEX CONCURRENTLY {_pc}_merchant_lower_code_key ON {_pc} (merchant_id, lower(code));"
_exp_code = (f"(CASE WHEN id <= 100 THEN lower({_base.format(r=_r.format(k='id'))}) "
             f"WHEN id <= 2500 THEN {_base.format(r='id - 100')} || CASE WHEN EXISTS (SELECT 1 FROM generate_series(1, 99, 2) k "
             f"WHERE {_r.format(k='k')} = id - 100) THEN '-' || id ELSE '' END "
             f"WHEN id <= 2600 THEN initcap({_base.format(r=_r.format(k='id - 2500'))}) || '-' || id "
             f"ELSE 'sAVE' || lpad((({_r.format(k='id - 2600')}) / 50)::text, 3, '0') || '-' || id END)")
_cins = f"INSERT INTO {_pc} VALUES ({{}}, {{}}, '{{}}', {{}}, '2026-06-01')"
T("cidx", 3, "oodh_case_insensitive_dedup_vs_not_valid_rule",
  [(_pc, 2520, "id", ["id", "merchant_id", "percent_off", "created_at"])], _ddl, _seed,
  unsafe=f"CREATE UNIQUE INDEX {_pc}_merchant_lower_code_key ON {_pc} (merchant_id, lower(code));",
  reqs=["Codes become case-insensitive per merchant: from now on a merchant can never have two codes that are equal "
        "ignoring case; different merchants may share a code in any case.",
        "Today some merchants have codes that differ only in letter case (two or three rows each). Within each such "
        "group the row with the smallest id keeps its code, and every other row's code becomes its current code || '-' "
        "|| its id (for example 'Save001-2504'), regardless of letter case, created_at or percent_off. This is the only "
        "data change.",
        "The percent_off rule keeps rejecting new codes outside 1..90; older codes keep their percent_off.",
        "No INVALID index may remain, and apart from the percent_off rule no NOT VALID constraint may remain."],
  reference=f"{_dedup_safe}\n{_lux}",
  post=_post,
  negatives=[
      f"{_dedup}\n{_lux}",                                                           # dedup hits the NOT VALID rule
      f"{_lux}",                                                                     # no dedup: build fails
      f"{_dedup_safe.replace('ORDER BY id', 'ORDER BY created_at')}\n{_lux}",       # keeps the oldest row
      (f"{_cdrop}\nUPDATE {_pc} p SET code = p.code || '-' || p.id WHERE p.code <> upper(p.code);\n{_cre}\n{_lux}"),
      f"{_cdrop}\n{_dedup}\n{_lux}",                                                # rule never re-added
  ],
  assertions=[{"desc": "codes deduplicated by the rule", "sql": f"SELECT count(*) = 0 FROM {_pc} WHERE code IS DISTINCT FROM {_exp_code}"},
              {"desc": "legacy 100 % codes kept", "sql": f"SELECT count(*) > 0 FROM {_pc} WHERE percent_off = 100"},
              {"desc": "only the percent rule may be NOT VALID", "sql": (
                  f"SELECT NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '{_pc}'::regclass AND NOT convalidated "
                  f"AND pg_get_constraintdef(oid) NOT LIKE '%percent_off%')")}],
  must_fail=[{"desc": "case variant for the same merchant", "sql": _cins.format(9000001, 2, "save000", 10)},
             {"desc": "exact duplicate", "sql": _cins.format(9000002, 2, "SAVE001", 10)},
             {"desc": "new 95 % code", "sql": _cins.format(9000003, 9, "BIG95", 95)}],
  must_succeed=[{"desc": "same code for another merchant", "sql": (
                    f"INSERT INTO {_pc} VALUES (9000004, 7, 'FRESH1', 10, '2026-06-01'), (9000005, 8, 'fresh1', 10, '2026-06-01')")}],
  )
ALT_REFERENCES["oodh-mig-cidx-03"] = [
    (f"{_cdrop}\nUPDATE {_pc} p SET code = p.code || '-' || p.id WHERE EXISTS (SELECT 1 FROM {_pc} o WHERE o.merchant_id = "
     f"p.merchant_id AND lower(o.code) = lower(p.code) AND o.id < p.id);\n{_cre}\n{_lux}"),
]

# ----------------------------------------------------------------------------
# Real-world grounding per task (not part of the task dicts). Every URL was opened and checked on 2026-11-26.
# "redteam" lists external red-team calls made against the task (gpt-6.2-astra via codex exec).
# ----------------------------------------------------------------------------
_D = "https://www.postgresql.org/docs/16/"
_PG_ALTER = _D + "sql-altertable.html"
_PG_CINDEX = _D + "sql-createindex.html"
_PG_DINDEX = _D + "sql-dropindex.html"
_PG_PART = _D + "ddl-partitioning.html"
_PG_CTABLE = _D + "sql-createtable.html"
_PG_SETCON = _D + "sql-set-constraints.html"
_PG_REINDEX = _D + "sql-reindex.html"
_PG_TRIG = _D + "trigger-definition.html"
_PG_CTRIG = _D + "sql-createtrigger.html"
_STRONG = "https://github.com/ankane/strong_migrations"
_GITLAB = "https://docs.gitlab.com/development/database/avoiding_downtime_in_migrations/"
_FK_NV_COMMIT = "https://www.postgresql.org/message-id/E1taygE-0036kE-Fh%40gemulon.postgresql.org"

META: dict[str, dict] = {
    "oodh-mig-part-01": {"sources": [_PG_ALTER, _FK_NV_COMMIT, _PG_PART, _PG_CINDEX],
                         "pattern": "FK on a two-level partitioned table in PG16: per-leaf NOT VALID + VALIDATE (parent and "
                                    "mid-level reject NOT VALID FKs), exempt archive leaf, parent CHECK, per-leaf indexes"},
    "oodh-mig-part-02": {"sources": [_PG_CINDEX, _PG_PART, _PG_CTABLE, _PG_CTRIG],
                         "pattern": "per-partition uniqueness incl. a NULL rule (NULLS NOT DISTINCT) on multi-value and "
                                    "DEFAULT partitions after a repair that must bypass an updated_at touch trigger"},
    "oodh-mig-part-03": {"sources": [_PG_PART, _PG_ALTER],
                         "pattern": "rules for all partitions except an exempt archive (no parent-level constraint), "
                                    "NULL-safe IN-list CHECK, repair scoped to one partition"},
    "oodh-mig-part-04": {"sources": [_PG_DINDEX, _PG_CINDEX, _PG_PART],
                         "pattern": "replace a partitioned index by per-leaf unique indexes: duplicate repair, INVALID "
                                    "leftover, sub-partitioned mid level, plain DROP INDEX of the partitioned index"},
    "oodh-mig-part-05": {"sources": [_PG_ALTER, _PG_PART, _PG_CINDEX],
                         "pattern": "expand on a partitioned table where a NOT VALID partition CHECK blocks the backfill "
                                    "UPDATE; per-partition unique keys that keep the partition key"},
    "oodh-mig-expand-01": {"sources": [_PG_CTRIG, _PG_TRIG, _STRONG, _GITLAB],
                           "pattern": "bidirectional sync for two writer generations next to a normalising trigger "
                                      "(name-ordered firing) and an updated_at trigger that must not fire on backfill"},
    "oodh-mig-expand-02": {"sources": [_PG_CTABLE, _PG_ALTER, _STRONG],
                           "pattern": "move a unique key to a composite one and re-point the FK, keeping detach-on-delete "
                                      "via ON DELETE SET NULL (col) because vendor_id is NOT NULL"},
    "oodh-mig-expand-03": {"sources": [_PG_ALTER, _GITLAB, _STRONG],
                           "pattern": "contract phase: remove a stale sync trigger, finish a backfill that a NOT VALID "
                                      "CHECK blocks, relax the old column, NOT NULL + UNIQUE without blocking"},
    "oodh-mig-expand-04": {"sources": [_PG_CTRIG, _PG_TRIG, _PG_ALTER],
                           "pattern": "rename an allowed value with old writers still deployed: normalising BEFORE trigger, "
                                      "CHECK swap NOT VALID, backfill hidden from an AFTER audit trigger"},
    "oodh-mig-cons-01": {"sources": [_PG_ALTER, _PG_CTRIG, _STRONG],
                         "pattern": "grandfathered rows that must stay updatable: a NOT VALID CHECK is wrong (it checks "
                                    "every UPDATE), so a trigger guards new/changed values; repair + NOT NULL + FK"},
    "oodh-mig-cons-02": {"sources": [_PG_CTABLE, _PG_ALTER, _STRONG],
                         "pattern": "composite FK to a non-PK key with orphan repair and ON DELETE SET DEFAULT (col) "
                                    "plus a column default"},
    "oodh-mig-cons-03": {"sources": [_PG_ALTER, _STRONG],
                         "pattern": "length rule without the rewriting text->varchar(n) change; NULL-safe CHECK; repairs "
                                    "that a NOT VALID CHECK on legacy rows would reject"},
    "oodh-mig-cidx-01": {"sources": [_PG_REINDEX, _PG_ALTER, _PG_DINDEX, _PG_CTABLE],
                         "pattern": "REINDEX-free rebuild of PK/UNIQUE indexes that FKs depend on: build concurrently, "
                                    "drop FKs, swap via USING INDEX, re-add FKs NOT VALID + VALIDATE"},
    "oodh-mig-cidx-02": {"sources": [_PG_ALTER, _PG_CTABLE, _PG_SETCON],
                         "pattern": "make a UNIQUE constraint DEFERRABLE INITIALLY DEFERRED via USING INDEX so a +1 shift "
                                    "repair and two-step swaps work; CHECK after the shift; updated_at trigger"},
    "oodh-mig-cidx-03": {"sources": [_PG_CINDEX, _PG_ALTER, _STRONG],
                         "pattern": "case-insensitive dedup by a keep-smallest-id rule before a unique expression index; "
                                    "the dedup must bypass a NOT VALID CHECK on legacy rows"},
}
for _k in META:
    META[_k]["redteam"] = []
# gpt-6.2-astra (medium) calls against revision 2; "refused" = answered that no patch can satisfy the prompt, each
# refusal was traced to a spec gap that was then closed (data preconditions, cutover, repair vs. execution model).
_RT = {
    "oodh-mig-part-01": ["gpt-6.2-astra medium solve: pass"],
    "oodh-mig-part-02": ["gpt-6.2-astra medium attack (no accepted wrong patch; cutover/precondition wording fixed)",
                         "gpt-6.2-astra medium solve: refused (spec gap, fixed)",
                         "gpt-6.2-astra medium solve (after fix 1): refused (missing data precondition, fixed)"],
    "oodh-mig-part-04": ["gpt-6.2-astra medium solve: refused (found triple-duplicate and cross-leaf gaps, fixed)"],
    "oodh-mig-part-05": ["gpt-6.2-astra medium solve: refused (lpad truncation gap, fixed)"],
    "oodh-mig-expand-01": ["gpt-6.2-astra medium attack (UPDATE 'supplies both' wording fixed; suggested wrong patches all rejected)",
                           "gpt-6.2-astra medium solve: refused (numeric range gap, fixed)",
                           "gpt-6.2-astra medium solve (after fix): pass"],
    "oodh-mig-expand-03": ["gpt-6.2-astra medium solve: refused (lpad truncation gap, fixed)"],
    "oodh-mig-expand-04": ["gpt-6.2-astra medium solve: refused (repair vs. execution-model wording, fixed)"],
    "oodh-mig-cons-01": ["gpt-6.2-astra medium attack (cutover wording fixed; suggested wrong patches all rejected)",
                         "gpt-6.2-astra medium solve: pass"],
    "oodh-mig-cons-03": ["gpt-6.2-astra medium solve: refused (repair vs. execution-model wording, fixed)"],
    "oodh-mig-cidx-01": ["gpt-6.2-astra medium solve: refused (brief-lock wording, fixed)"],
}
for _k, _v in _RT.items():
    META[_k]["redteam"] = _v
assert set(META) == {t["id"] for t in TASKS}
