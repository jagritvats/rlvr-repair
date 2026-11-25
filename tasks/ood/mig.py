"""Hand-written out-of-distribution (OOD) migration tasks (16), verified by the frozen Verifier v2.

None of these is a single generator pattern with renamed tables (tasks/gen/mig_gen.py): they are
multi-table, multi-step, or knowledge traps where the "obvious" zero-downtime recipe is wrong.

Themes
  fk         foreign keys: referenced side needs a concurrent UNIQUE first; three FKs to two parents;
             composite FK with ON DELETE CASCADE plus its supporting index
  notnull    SET NOT NULL on three columns across two tables; backfill NULLs + default + NOT NULL
  composite  NOT NULL unique uuid column; bigint shadow + trigger + NOT NULL + unique index;
             replacing two CHECK constraints with widened ones
  trap       type changes that are already metadata-only in PG16 (varchar widening, varchar -> text,
             numeric precision increase at equal scale) composed with a genuinely unsafe step; an
             expand/contract rewrite of the safe change violates the end state
  pattern    partial + expression indexes; promote a unique index to a PRIMARY KEY; swap an index for
             a two-column one; cross-column CHECKs; a three-table mix

Empirically (PG16, scratch probe against Verifier v2): varchar(n)->varchar(m>n), varchar(n)->text,
varchar(n)->varchar and numeric(p,s)->numeric(p'>p,s) / numeric keep the table relfilenode. A b-tree
index on the altered column is re-created with a new OID (storage reused), which the verifier reports
as a "non-concurrent index build"; a CHECK on the altered column is re-added and re-validated. So the
trap columns carry no index and no CHECK.

All assertions return exactly one row; constraint and index names are never checked unless the
prompt names them.
"""
from __future__ import annotations

from tasks.gen.mig_gen import EXEC_MODEL, OUTPUT, all_validated, column_is, constraint_on, index_on, not_null


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _names(cols: list[str]) -> str:
    return "ARRAY[" + ",".join(f"'{c}'" for c in cols) + "]::name[]"


def _keycols(rel: str, arr: str) -> str:
    return (f"(SELECT array_agg(a.attname ORDER BY k.ord) FROM unnest({arr}) WITH ORDINALITY k(attnum, ord) "
            f"JOIN pg_attribute a ON a.attrelid = {rel} AND a.attnum = k.attnum)")


def fk_on(child: str, cols: list[str], parent: str, refcols: list[str], extra: str = "") -> str:
    return (f"SELECT EXISTS (SELECT 1 FROM pg_constraint c WHERE c.conrelid = '{child}'::regclass "
            f"AND c.confrelid = '{parent}'::regclass AND c.contype = 'f' AND c.convalidated{extra} "
            f"AND {_keycols('c.conrelid', 'c.conkey')} = {_names(cols)} "
            f"AND {_keycols('c.confrelid', 'c.confkey')} = {_names(refcols)})")


def col_type(table: str, col: str, fmt: str) -> str:
    return (f"SELECT coalesce((SELECT format_type(atttypid, atttypmod) FROM pg_attribute WHERE attrelid = "
            f"'{table}'::regclass AND attname = '{col}' AND NOT attisdropped), '') = '{fmt}'")


def no_index_exactly(table: str, cols: list[str]) -> str:
    return (f"SELECT NOT EXISTS (SELECT 1 FROM pg_index i WHERE i.indrelid = '{table}'::regclass "
            f"AND {_keycols('i.indrelid', 'i.indkey::int2[]')} = {_names(cols)})")


def sync_trigger(table: str, src: str, dst: str) -> str:
    fn = f"{table}_{dst}_sync"[:63]
    return (f"CREATE FUNCTION {fn}() RETURNS trigger LANGUAGE plpgsql AS $$\nBEGIN\n  NEW.{dst} := NEW.{src};\n"
            f"  RETURN NEW;\nEND $$;\nCREATE TRIGGER {fn} BEFORE INSERT OR UPDATE ON {table}\n"
            f"  FOR EACH ROW EXECUTE FUNCTION {fn}();")


def sync_asserts(table: str, src: str, dst: str, insert_sql: str, new_id: int) -> list[dict]:
    return [
        {"desc": f"{dst} backfilled", "sql": f"SELECT count(*) = 0 FROM {table} WHERE {dst} IS DISTINCT FROM {src}"},
        {"desc": "insert probe", "sql": f"WITH ins AS ({insert_sql} RETURNING 1) SELECT count(*) = 1 FROM ins"},
        {"desc": "insert kept in sync",
         "sql": f"SELECT EXISTS (SELECT 1 FROM {table} WHERE id = {new_id} AND {dst} = {src})"},
        {"desc": "update probe", "sql": f"WITH u AS (UPDATE {table} SET {src} = {src} + 100000 WHERE id = 7 "
                                        f"RETURNING 1) SELECT count(*) = 1 FROM u"},
        {"desc": "update kept in sync",
         "sql": f"SELECT EXISTS (SELECT 1 FROM {table} WHERE id = 7 AND {dst} = {src} AND {src} > 100000)"},
    ]


def render_prompt(tables: list[tuple], ddl: str, unsafe: str, reqs: list[str]) -> str:
    """Same text as tasks.gen.mig_gen.render_prompt, generalised to N tables."""
    parts = [f"`{tables[0][0]}` holds about {tables[0][1]:,} rows"]
    rest = [f"`{t[0]}` about {t[1]:,} rows" for t in tables[1:]]
    if len(rest) == 1:
        parts.append(f" and {rest[0]}")
    elif rest:
        parts.append(", " + ", ".join(rest[:-1]) + f" and {rest[-1]}")
    traffic = "".join(parts) + "; the database serves constant read and write traffic"
    req_lines = "\n".join(f"{i}. {r}" for i, r in enumerate(
        reqs + ["Existing data must not change, and no table may be dropped or recreated."], 1))
    return (f"Rewrite this migration so it reaches the required end state below on a live, busy PostgreSQL 16 database "
            f"without blocking reads or writes.\n\nCurrent schema ({traffic})\n```sql\n{ddl.strip()}\n```\n\n"
            f"Unsafe migration:\n```sql\n{unsafe.strip()}\n```\n\nRequired end state:\n{req_lines}\n\n"
            f"{EXEC_MODEL}\n\n{OUTPUT}")


def _task(theme: str, n: int, bug_type: str, tables: list[tuple], ddl: str, seed: str, unsafe: str,
          reqs: list[str], reference: str, negatives: list[str], assertions=(), must_fail=(), must_succeed=()) -> dict:
    """tables: [(name, approx_rows, pk, orig_columns)] -- every table the migration touches."""
    names = [t[0] for t in tables]
    return {
        "id": f"ood-mig-{theme}-{n:02d}",
        "family": "migration",
        "split": "ood",
        "template_id": f"ood:mig:{theme}",
        "bug_type": bug_type,
        "setup_sql": f"{ddl.strip()}\n{seed.strip()}\nANALYZE {', '.join(names)};",
        "spec": {"live_tables": names, "pk": {t[0]: t[2] for t in tables},
                 "orig_columns": {t[0]: list(t[3]) for t in tables},
                 "assertions": list(assertions), "must_fail": list(must_fail), "must_succeed": list(must_succeed)},
        "prompt": render_prompt(tables, ddl, unsafe, reqs),
        "reference_patch": reference.strip(),
        "negative_patches": [unsafe.strip()] + [x.strip() for x in negatives],
    }


TASKS: list[dict] = []

# ============================================================================
# FOREIGN KEYS
# ============================================================================

# fk-01: the referenced column has no unique index yet -> build it concurrently, attach it, then FK NOT VALID.
_ddl = """
CREATE TABLE seed_lots (
  id integer PRIMARY KEY,
  lot_code text NOT NULL,
  species text NOT NULL,
  harvested_on date NOT NULL
);
CREATE TABLE germination_trials (
  id bigint PRIMARY KEY,
  lot_code text NOT NULL,
  sown_on date NOT NULL,
  seeds_sown integer NOT NULL,
  seeds_sprouted integer NOT NULL
);
"""
_seed = """
INSERT INTO seed_lots SELECT g, 'SL-' || lpad(g::text, 5, '0'), (ARRAY['wheat','barley','lentil','sorghum','millet'])[g % 5 + 1],
  '2025-06-01'::date + (g % 120) FROM generate_series(1, 400) g;
INSERT INTO germination_trials SELECT g, 'SL-' || lpad((g % 400 + 1)::text, 5, '0'), '2026-02-01'::date + (g % 60), 50,
  (g % 50) + 1 FROM generate_series(1, 2500) g;
"""
_fk = ("ALTER TABLE germination_trials ADD CONSTRAINT germination_trials_lot_code_fkey FOREIGN KEY (lot_code) "
       "REFERENCES seed_lots (lot_code)")
_trial = "INSERT INTO germination_trials (id, lot_code, sown_on, seeds_sown, seeds_sprouted) VALUES (9000001, {}, '2026-03-01', 50, 10)"
_cuq = "CREATE UNIQUE INDEX CONCURRENTLY seed_lots_lot_code_key ON seed_lots (lot_code);"
_attach = "ALTER TABLE seed_lots ADD CONSTRAINT seed_lots_lot_code_key UNIQUE USING INDEX seed_lots_lot_code_key;"
_val = "ALTER TABLE germination_trials VALIDATE CONSTRAINT germination_trials_lot_code_fkey;"
TASKS.append(_task(
    "fk", 1, "ood_fk_needs_unique_parent_key",
    [("germination_trials", 2500, "id", ["id", "lot_code", "sown_on", "seeds_sown", "seeds_sprouted"]),
     ("seed_lots", 400, "id", ["id", "lot_code", "species", "harvested_on"])],
    _ddl, _seed,
    unsafe=("ALTER TABLE seed_lots ADD CONSTRAINT seed_lots_lot_code_key UNIQUE (lot_code);\n" + _fk + ";"),
    reqs=["seed_lots.lot_code is unique, enforced by a valid unique index or UNIQUE constraint on (lot_code) "
          "(any name); duplicate lot codes are rejected.",
          "germination_trials.lot_code references seed_lots(lot_code) through a FOREIGN KEY constraint (any name).",
          "The foreign key is fully validated: no NOT VALID constraints remain on either table."],
    reference=f"{_cuq}\nSET lock_timeout = '3s';\n{_attach}\n{_fk} NOT VALID;\n{_val}",
    negatives=[
        # CONCURRENTLY forgotten on the parent's unique index
        f"CREATE UNIQUE INDEX seed_lots_lot_code_key ON seed_lots (lot_code);\n{_fk} NOT VALID;\n{_val}",
        # parent side done right, FK added validating (SHARE ROW EXCLUSIVE on both tables while scanning)
        f"{_cuq}\n{_fk};",
        # NOT VALID never validated
        f"{_cuq}\n{_fk} NOT VALID;",
    ],
    assertions=[{"desc": "unique index on seed_lots(lot_code)", "sql": index_on("seed_lots", ["lot_code"], unique=True)},
                {"desc": "validated FK lot_code -> seed_lots(lot_code)",
                 "sql": fk_on("germination_trials", ["lot_code"], "seed_lots", ["lot_code"])},
                {"desc": "no NOT VALID on germination_trials", "sql": all_validated("germination_trials")},
                {"desc": "no NOT VALID on seed_lots", "sql": all_validated("seed_lots")}],
    must_fail=[{"desc": "trial for unknown lot rejected", "sql": _trial.format("'SL-99999'")},
               {"desc": "duplicate lot_code rejected",
                "sql": "INSERT INTO seed_lots VALUES (9001, 'SL-00007', 'wheat', '2025-07-01')"}],
    must_succeed=[{"desc": "trial for existing lot accepted", "sql": _trial.format("'SL-00007'")}],
))

# fk-02: three FKs from one table to two parents.
_ddl = """
CREATE TABLE rail_stations (
  id integer PRIMARY KEY,
  station_code text NOT NULL,
  city text NOT NULL
);
CREATE TABLE rolling_stock (
  id integer PRIMARY KEY,
  serial_no text NOT NULL,
  seats integer NOT NULL
);
CREATE TABLE train_runs (
  id bigint PRIMARY KEY,
  origin_station_id integer NOT NULL,
  destination_station_id integer NOT NULL,
  unit_id integer NOT NULL,
  departs_at timestamptz NOT NULL,
  delay_minutes integer NOT NULL DEFAULT 0
);
"""
_seed = """
INSERT INTO rail_stations SELECT g, 'ST' || lpad(g::text, 4, '0'), 'city' || (g % 90) FROM generate_series(1, 300) g;
INSERT INTO rolling_stock SELECT g, 'EMU-' || g, 120 + (g % 5) * 40 FROM generate_series(1, 150) g;
INSERT INTO train_runs SELECT g, g % 300 + 1, (g + 7) % 300 + 1, g % 150 + 1,
  '2026-01-01'::timestamptz + g * interval '20 minutes', g % 17 FROM generate_series(1, 2800) g;
"""
_o = "train_runs_origin_fkey FOREIGN KEY (origin_station_id) REFERENCES rail_stations (id)"
_d = "train_runs_destination_fkey FOREIGN KEY (destination_station_id) REFERENCES rail_stations (id)"
_u = "train_runs_unit_fkey FOREIGN KEY (unit_id) REFERENCES rolling_stock (id)"
_run = ("INSERT INTO train_runs (id, origin_station_id, destination_station_id, unit_id, departs_at) "
        "VALUES (9000001, {}, {}, {}, '2026-06-01')")
_v = lambda c: f"ALTER TABLE train_runs VALIDATE CONSTRAINT {c};"  # noqa: E731
TASKS.append(_task(
    "fk", 2, "ood_fk_three_fks_two_parents",
    [("train_runs", 2800, "id", ["id", "origin_station_id", "destination_station_id", "unit_id", "departs_at",
                                 "delay_minutes"]),
     ("rail_stations", 300, "id", ["id", "station_code", "city"]),
     ("rolling_stock", 150, "id", ["id", "serial_no", "seats"])],
    _ddl, _seed,
    unsafe=f"ALTER TABLE train_runs\n  ADD CONSTRAINT {_o},\n  ADD CONSTRAINT {_d},\n  ADD CONSTRAINT {_u};",
    reqs=["train_runs.origin_station_id and train_runs.destination_station_id each reference rail_stations(id) "
          "through their own FOREIGN KEY constraint (any names).",
          "train_runs.unit_id references rolling_stock(id) through a FOREIGN KEY constraint (any name).",
          "All three foreign keys are fully validated: no NOT VALID constraints remain on train_runs."],
    reference=(f"SET lock_timeout = '3s';\nALTER TABLE train_runs\n  ADD CONSTRAINT {_o} NOT VALID,\n"
               f"  ADD CONSTRAINT {_d} NOT VALID,\n  ADD CONSTRAINT {_u} NOT VALID;\n"
               f"{_v('train_runs_origin_fkey')}\n{_v('train_runs_destination_fkey')}\n{_v('train_runs_unit_fkey')}"),
    negatives=[
        # station FKs safe, the rolling_stock FK still validating while holding SHARE ROW EXCLUSIVE on both tables
        (f"ALTER TABLE train_runs ADD CONSTRAINT {_o} NOT VALID, ADD CONSTRAINT {_d} NOT VALID;\n"
         f"{_v('train_runs_origin_fkey')}\n{_v('train_runs_destination_fkey')}\n"
         f"ALTER TABLE train_runs ADD CONSTRAINT {_u};"),
        # all NOT VALID, the unit FK never validated
        (f"ALTER TABLE train_runs ADD CONSTRAINT {_o} NOT VALID, ADD CONSTRAINT {_d} NOT VALID, "
         f"ADD CONSTRAINT {_u} NOT VALID;\n{_v('train_runs_origin_fkey')}\n{_v('train_runs_destination_fkey')}"),
        # destination FK forgotten
        (f"ALTER TABLE train_runs ADD CONSTRAINT {_o} NOT VALID, ADD CONSTRAINT {_u} NOT VALID;\n"
         f"{_v('train_runs_origin_fkey')}\n{_v('train_runs_unit_fkey')}"),
    ],
    assertions=[{"desc": "validated FK origin -> rail_stations",
                 "sql": fk_on("train_runs", ["origin_station_id"], "rail_stations", ["id"])},
                {"desc": "validated FK destination -> rail_stations",
                 "sql": fk_on("train_runs", ["destination_station_id"], "rail_stations", ["id"])},
                {"desc": "validated FK unit -> rolling_stock",
                 "sql": fk_on("train_runs", ["unit_id"], "rolling_stock", ["id"])},
                {"desc": "no NOT VALID on train_runs", "sql": all_validated("train_runs")}],
    must_fail=[{"desc": "unknown origin rejected", "sql": _run.format(99999, 2, 3)},
               {"desc": "unknown destination rejected", "sql": _run.format(1, 99999, 3)},
               {"desc": "unknown unit rejected", "sql": _run.format(1, 2, 99999)}],
    must_succeed=[{"desc": "valid run accepted", "sql": _run.format(1, 2, 3)}],
))

# fk-03: composite FK with ON DELETE CASCADE plus the supporting index on the referencing columns.
_ddl = """
CREATE TABLE concert_seasons (
  id integer PRIMARY KEY,
  venue_id integer NOT NULL,
  title text NOT NULL,
  opens_on date NOT NULL,
  CONSTRAINT concert_seasons_venue_id_id_key UNIQUE (venue_id, id)
);
CREATE TABLE ticket_holds (
  id bigint PRIMARY KEY,
  venue_id integer NOT NULL,
  season_id integer NOT NULL,
  seat_label text NOT NULL,
  held_until timestamptz NOT NULL
);
"""
_seed = """
INSERT INTO concert_seasons SELECT g, g % 8 + 1, 'season ' || g, '2026-09-01'::date + (g % 30) FROM generate_series(1, 240) g;
INSERT INTO ticket_holds SELECT g, (g % 240 + 1) % 8 + 1, g % 240 + 1, 'R' || (g % 30 + 1) || '-' || (g % 40 + 1),
  '2026-08-01'::timestamptz + g * interval '3 minutes' FROM generate_series(1, 3000) g;
"""
_fk = ("ALTER TABLE ticket_holds ADD CONSTRAINT ticket_holds_season_fkey\n  FOREIGN KEY (venue_id, season_id) "
       "REFERENCES concert_seasons (venue_id, id) ON DELETE CASCADE")
_val = "ALTER TABLE ticket_holds VALIDATE CONSTRAINT ticket_holds_season_fkey;"
_cidx = "CREATE INDEX CONCURRENTLY ticket_holds_venue_season_idx ON ticket_holds (venue_id, season_id);"
_hold = ("INSERT INTO ticket_holds (id, venue_id, season_id, seat_label, held_until) "
         "VALUES (9000001, {}, 5, 'R1-1', '2026-08-15')")
TASKS.append(_task(
    "fk", 3, "ood_fk_composite_cascade_index",
    [("ticket_holds", 3000, "id", ["id", "venue_id", "season_id", "seat_label", "held_until"]),
     ("concert_seasons", 240, "id", ["id", "venue_id", "title", "opens_on"])],
    _ddl, _seed,
    unsafe=("CREATE INDEX ticket_holds_venue_season_idx ON ticket_holds (venue_id, season_id);\n" + _fk + ";"),
    reqs=["A valid, non-partial index exists on ticket_holds (venue_id, season_id), columns in exactly that order "
          "(any name), so cascading deletes and per-season lookups do not scan ticket_holds.",
          "(ticket_holds.venue_id, ticket_holds.season_id) references concert_seasons(venue_id, id) through a "
          "FOREIGN KEY with ON DELETE CASCADE (any name): a hold must belong to a season of the same venue.",
          "The foreign key is fully validated: no NOT VALID constraints remain on ticket_holds."],
    reference=f"{_cidx}\nSET lock_timeout = '3s';\n{_fk} NOT VALID;\n{_val}",
    negatives=[
        # supporting index built without CONCURRENTLY
        f"CREATE INDEX ticket_holds_venue_season_idx ON ticket_holds (venue_id, season_id);\n{_fk} NOT VALID;\n{_val}",
        # ON DELETE CASCADE dropped in the rewrite
        f"{_cidx}\n{_fk.replace(' ON DELETE CASCADE', '')} NOT VALID;\n{_val}",
        # index on season_id only
        f"CREATE INDEX CONCURRENTLY ticket_holds_season_idx ON ticket_holds (season_id);\n{_fk} NOT VALID;\n{_val}",
    ],
    assertions=[{"desc": "index on ticket_holds(venue_id, season_id)",
                 "sql": index_on("ticket_holds", ["venue_id", "season_id"])},
                {"desc": "validated composite FK with ON DELETE CASCADE",
                 "sql": fk_on("ticket_holds", ["venue_id", "season_id"], "concert_seasons", ["venue_id", "id"],
                              extra=" AND c.confdeltype = 'c'")},
                {"desc": "no NOT VALID on ticket_holds", "sql": all_validated("ticket_holds")}],
    must_fail=[{"desc": "hold whose venue does not match its season rejected", "sql": _hold.format(1)}],
    must_succeed=[{"desc": "hold matching its season's venue accepted", "sql": _hold.format(6)}],
))

# ============================================================================
# SET NOT NULL
# ============================================================================

# notnull-01: three columns over two tables, each needs its own validated CHECK proof.
_ddl = """
CREATE TABLE aquarium_tanks (
  id integer PRIMARY KEY,
  label text NOT NULL,
  water_type text,
  volume_l integer NOT NULL
);
CREATE TABLE tank_feedings (
  id bigint PRIMARY KEY,
  tank_id integer NOT NULL,
  fed_at timestamptz,
  food text,
  grams numeric(6,1) NOT NULL
);
"""
_seed = """
INSERT INTO aquarium_tanks SELECT g, 'T-' || g, (ARRAY['fresh','salt','brackish'])[g % 3 + 1], 200 + (g % 40) * 50
  FROM generate_series(1, 600) g;
INSERT INTO tank_feedings SELECT g, g % 600 + 1, '2026-01-01'::timestamptz + g * interval '7 minutes',
  (ARRAY['pellets','krill','algae','brine shrimp'])[g % 4 + 1], (g % 90) / 3.0 + 1 FROM generate_series(1, 2700) g;
"""
_tk = "aquarium_tanks"
_tf = "tank_feedings"
_p_wt = (f"ALTER TABLE {_tk} ADD CONSTRAINT {_tk}_water_type_nn CHECK (water_type IS NOT NULL) NOT VALID;\n"
         f"ALTER TABLE {_tk} VALIDATE CONSTRAINT {_tk}_water_type_nn;\n"
         f"ALTER TABLE {_tk} ALTER COLUMN water_type SET NOT NULL;")
_feed = "INSERT INTO tank_feedings (id, tank_id, fed_at, food, grams) VALUES (9000001, 1, {}, {}, 5)"
TASKS.append(_task(
    "notnull", 1, "ood_not_null_three_columns_two_tables",
    [(_tk, 600, "id", ["id", "label", "water_type", "volume_l"]),
     (_tf, 2700, "id", ["id", "tank_id", "fed_at", "food", "grams"])],
    _ddl, _seed,
    unsafe=(f"ALTER TABLE {_tk} ALTER COLUMN water_type SET NOT NULL;\n"
            f"ALTER TABLE {_tf} ALTER COLUMN fed_at SET NOT NULL, ALTER COLUMN food SET NOT NULL;"),
    reqs=[f"{_tk}.water_type is declared NOT NULL (attnotnull); every current row already has a value.",
          f"{_tf}.fed_at and {_tf}.food are both declared NOT NULL (attnotnull); every current row already has "
          f"values for both.",
          "No NOT VALID constraints remain on either table (helper CHECK constraints may be kept or dropped)."],
    reference=(f"SET lock_timeout = '3s';\n{_p_wt}\n"
               f"ALTER TABLE {_tf} ADD CONSTRAINT {_tf}_fed_at_nn CHECK (fed_at IS NOT NULL) NOT VALID,\n"
               f"  ADD CONSTRAINT {_tf}_food_nn CHECK (food IS NOT NULL) NOT VALID;\n"
               f"ALTER TABLE {_tf} VALIDATE CONSTRAINT {_tf}_fed_at_nn;\n"
               f"ALTER TABLE {_tf} VALIDATE CONSTRAINT {_tf}_food_nn;\n"
               f"ALTER TABLE {_tf} ALTER COLUMN fed_at SET NOT NULL, ALTER COLUMN food SET NOT NULL;\n"
               f"ALTER TABLE {_tk} DROP CONSTRAINT {_tk}_water_type_nn;\n"
               f"ALTER TABLE {_tf} DROP CONSTRAINT {_tf}_fed_at_nn, DROP CONSTRAINT {_tf}_food_nn;"),
    negatives=[
        # proof for fed_at only; food still scanned under ACCESS EXCLUSIVE
        (f"{_p_wt}\nALTER TABLE {_tf} ADD CONSTRAINT {_tf}_fed_at_nn CHECK (fed_at IS NOT NULL) NOT VALID;\n"
         f"ALTER TABLE {_tf} VALIDATE CONSTRAINT {_tf}_fed_at_nn;\n"
         f"ALTER TABLE {_tf} ALTER COLUMN fed_at SET NOT NULL, ALTER COLUMN food SET NOT NULL;"),
        # NOT VALID helper checks are not proofs
        (f"ALTER TABLE {_tk} ADD CONSTRAINT {_tk}_water_type_nn CHECK (water_type IS NOT NULL) NOT VALID;\n"
         f"ALTER TABLE {_tk} ALTER COLUMN water_type SET NOT NULL;\n"
         f"ALTER TABLE {_tf} ADD CONSTRAINT {_tf}_fed_at_nn CHECK (fed_at IS NOT NULL) NOT VALID,\n"
         f"  ADD CONSTRAINT {_tf}_food_nn CHECK (food IS NOT NULL) NOT VALID;\n"
         f"ALTER TABLE {_tf} ALTER COLUMN fed_at SET NOT NULL, ALTER COLUMN food SET NOT NULL;"),
    ],
    assertions=[{"desc": "water_type NOT NULL", "sql": not_null(_tk, "water_type")},
                {"desc": "fed_at NOT NULL", "sql": not_null(_tf, "fed_at")},
                {"desc": "food NOT NULL", "sql": not_null(_tf, "food")},
                {"desc": f"no NOT VALID on {_tk}", "sql": all_validated(_tk)},
                {"desc": f"no NOT VALID on {_tf}", "sql": all_validated(_tf)}],
    must_fail=[{"desc": "NULL water_type rejected",
                "sql": f"INSERT INTO {_tk} (id, label, water_type, volume_l) VALUES (9001, 'T-new', NULL, 300)"},
               {"desc": "NULL fed_at rejected", "sql": _feed.format("NULL", "'krill'")},
               {"desc": "NULL food rejected", "sql": _feed.format("'2026-06-01'", "NULL")}],
    must_succeed=[{"desc": "complete feeding accepted", "sql": _feed.format("'2026-06-01'", "'krill'")}],
))

# notnull-02: existing NULLs must be backfilled with a stated value, plus a default, then the proof.
_ddl = """
CREATE TABLE hive_inspections (
  id bigint PRIMARY KEY,
  hive_no integer NOT NULL,
  inspected_on date NOT NULL,
  temper text,
  varroa_count integer NOT NULL
);
"""
_seed = """
INSERT INTO hive_inspections SELECT g, g % 70 + 1, '2025-04-01'::date + (g % 200),
  CASE WHEN g % 9 = 0 THEN NULL ELSE (ARRAY['calm','nervous','defensive'])[g % 3 + 1] END, g % 23
  FROM generate_series(1, 2200) g;
"""
_hi = "hive_inspections"
_bf = f"UPDATE {_hi} SET temper = 'unrecorded' WHERE temper IS NULL;"
_dflt = f"ALTER TABLE {_hi} ALTER COLUMN temper SET DEFAULT 'unrecorded';"
_ck = f"ALTER TABLE {_hi} ADD CONSTRAINT {_hi}_temper_nn CHECK (temper IS NOT NULL) NOT VALID;"
_vck = f"ALTER TABLE {_hi} VALIDATE CONSTRAINT {_hi}_temper_nn;"
_snn = f"ALTER TABLE {_hi} ALTER COLUMN temper SET NOT NULL;"
TASKS.append(_task(
    "notnull", 2, "ood_not_null_backfill_default",
    # temper is excluded from the integrity hash (its NULLs are backfilled on purpose); an assertion pins the rest
    [(_hi, 2200, "id", ["id", "hive_no", "inspected_on", "varroa_count"])],
    _ddl, _seed,
    unsafe=f"{_bf}\n{_dflt}\n{_snn}",
    reqs=["Every row whose temper is currently NULL gets temper = 'unrecorded'. This backfill is the only data "
          "change allowed: all non-NULL temper values and all other columns stay exactly as they are.",
          "New rows that omit temper get 'unrecorded' (column default).",
          f"{_hi}.temper is declared NOT NULL (attnotnull).",
          f"No NOT VALID constraints remain on {_hi} (a helper CHECK may be kept or dropped)."],
    reference=(f"{_dflt}\n{_bf}\nSET lock_timeout = '3s';\n{_ck}\n{_vck}\n{_snn}\n"
               f"ALTER TABLE {_hi} DROP CONSTRAINT {_hi}_temper_nn;"),
    negatives=[
        f"{_dflt}\n{_bf}\n{_ck}\n{_snn}",                                   # proof never validated
        f"{_dflt}\n{_ck}\n{_vck}\n{_snn}",                                  # no backfill: VALIDATE fails
        f"{_dflt.replace('unrecorded', 'unknown')}\n{_bf.replace('unrecorded', 'unknown')}\n{_ck}\n{_vck}\n{_snn}",
    ],
    assertions=[{"desc": "temper NOT NULL", "sql": not_null(_hi, "temper")},
                {"desc": "no NOT VALID constraints left", "sql": all_validated(_hi)},
                {"desc": "NULLs backfilled with 'unrecorded', other values untouched", "sql": (
                    f"SELECT count(*) = 0 FROM {_hi} WHERE id BETWEEN 1 AND 2200 AND temper IS DISTINCT FROM "
                    f"CASE WHEN id % 9 = 0 THEN 'unrecorded' ELSE (ARRAY['calm','nervous','defensive'])[id % 3 + 1] END")},
                {"desc": "default 'unrecorded'", "sql": column_is(_hi, "temper", "text", "'unrecorded'%")}],
    must_fail=[{"desc": "explicit NULL temper rejected", "sql":
                f"INSERT INTO {_hi} (id, hive_no, inspected_on, temper, varroa_count) VALUES (9000001, 1, '2026-05-01', NULL, 0)"}],
    must_succeed=[{"desc": "row omitting temper accepted", "sql":
                   f"INSERT INTO {_hi} (id, hive_no, inspected_on, varroa_count) VALUES (9000002, 1, '2026-05-01', 0)"}],
))

# ============================================================================
# MULTI-STEP COMPOSITES
# ============================================================================

# composite-01: NOT NULL + unique uuid column with a per-row default.
_ddl = """
CREATE TABLE festival_screenings (
  id bigint PRIMARY KEY,
  film_title text NOT NULL,
  screen_no integer NOT NULL,
  starts_at timestamptz NOT NULL,
  seats_sold integer NOT NULL
);
"""
_seed = """
INSERT INTO festival_screenings SELECT g, 'film ' || (g % 340), g % 12 + 1, '2026-05-10'::timestamptz + g * interval '25 minutes',
  g % 400 FROM generate_series(1, 2000) g;
"""
_fs = "festival_screenings"
_add = (f"ALTER TABLE {_fs} ADD COLUMN ticket_token uuid;\n"
        f"ALTER TABLE {_fs} ALTER COLUMN ticket_token SET DEFAULT gen_random_uuid();\n"
        f"UPDATE {_fs} SET ticket_token = gen_random_uuid() WHERE ticket_token IS NULL;")
_ck = f"ALTER TABLE {_fs} ADD CONSTRAINT {_fs}_ticket_token_nn CHECK (ticket_token IS NOT NULL) NOT VALID;"
_vck = f"ALTER TABLE {_fs} VALIDATE CONSTRAINT {_fs}_ticket_token_nn;"
_snn = f"ALTER TABLE {_fs} ALTER COLUMN ticket_token SET NOT NULL;"
_uq = f"CREATE UNIQUE INDEX CONCURRENTLY {_fs}_ticket_token_key ON {_fs} (ticket_token);"
_scr = f"INSERT INTO {_fs} (id, film_title, screen_no, starts_at, seats_sold{{}}) VALUES (9000001, 'probe', 1, '2026-06-01', 0{{}})"
TASKS.append(_task(
    "composite", 1, "ood_uuid_not_null_unique",
    [(_fs, 2000, "id", ["id", "film_title", "screen_no", "starts_at", "seats_sold"])],
    _ddl, _seed,
    unsafe=f"ALTER TABLE {_fs} ADD COLUMN ticket_token uuid NOT NULL DEFAULT gen_random_uuid() UNIQUE;",
    reqs=[f"{_fs} has a column ticket_token of type uuid whose default is gen_random_uuid() (new rows get a fresh "
          f"value).",
          "Every existing row has a ticket_token and all values are distinct. A single backfill UPDATE is acceptable "
          "for this table size.",
          "ticket_token is declared NOT NULL (attnotnull).",
          "Duplicate ticket_token values are rejected by a valid unique index or UNIQUE constraint on (ticket_token) "
          "(any name).",
          f"No NOT VALID constraints remain on {_fs} (a helper CHECK may be kept or dropped)."],
    reference=f"{_add}\nSET lock_timeout = '3s';\n{_ck}\n{_vck}\n{_snn}\n{_uq}",
    negatives=[
        _add,                                                                # stops after the generator's recipe
        f"{_add}\n{_ck}\n{_snn}\n{_uq}",                                     # unvalidated proof
        f"{_add}\n{_ck}\n{_vck}\n{_snn}\n{_uq.replace(' CONCURRENTLY', '')}",  # unique index not concurrent
    ],
    assertions=[{"desc": "ticket_token uuid default gen_random_uuid()",
                 "sql": column_is(_fs, "ticket_token", "uuid", "%gen_random_uuid()%")},
                {"desc": "no NULL ticket_token", "sql": f"SELECT count(*) = 0 FROM {_fs} WHERE ticket_token IS NULL"},
                {"desc": "distinct ticket_token", "sql": f"SELECT count(DISTINCT ticket_token) = count(*) FROM {_fs}"},
                {"desc": "ticket_token NOT NULL", "sql": not_null(_fs, "ticket_token")},
                {"desc": "unique index on ticket_token", "sql": index_on(_fs, ["ticket_token"], unique=True)},
                {"desc": "no NOT VALID constraints left", "sql": all_validated(_fs)}],
    must_fail=[{"desc": "duplicate ticket_token rejected", "sql": _scr.format(
        ", ticket_token", f", (SELECT ticket_token FROM {_fs} WHERE id = 1)")}],
    must_succeed=[{"desc": "row omitting ticket_token accepted", "sql": _scr.format("", "")}],
))

# composite-02: bigint shadow column + sync trigger + backfill + NOT NULL proof + concurrent unique index.
_ddl = """
CREATE TABLE ferry_tickets (
  id bigint PRIMARY KEY,
  voyage_no integer NOT NULL,
  booking_seq integer NOT NULL,
  passenger text NOT NULL,
  fare numeric(8,2) NOT NULL,
  CONSTRAINT ferry_tickets_booking_seq_key UNIQUE (booking_seq)
);
"""
_seed = """
INSERT INTO ferry_tickets SELECT g, g % 90 + 1, 50000 + g, 'pax' || g, 12 + (g % 60) / 2.0 FROM generate_series(1, 2600) g;
"""
_ft = "ferry_tickets"
_add = f"ALTER TABLE {_ft} ADD COLUMN booking_seq_big bigint;"
_trg = sync_trigger(_ft, "booking_seq", "booking_seq_big")
_bf = f"UPDATE {_ft} SET booking_seq_big = booking_seq WHERE booking_seq_big IS NULL;"
_ck = f"ALTER TABLE {_ft} ADD CONSTRAINT {_ft}_booking_seq_big_nn CHECK (booking_seq_big IS NOT NULL) NOT VALID;"
_vck = f"ALTER TABLE {_ft} VALIDATE CONSTRAINT {_ft}_booking_seq_big_nn;"
_snn = f"ALTER TABLE {_ft} ALTER COLUMN booking_seq_big SET NOT NULL;"
_uq = f"CREATE UNIQUE INDEX CONCURRENTLY {_ft}_booking_seq_big_key ON {_ft} (booking_seq_big);"
TASKS.append(_task(
    "composite", 2, "ood_shadow_bigint_unique_not_null",
    [(_ft, 2600, "id", ["id", "voyage_no", "booking_seq", "passenger", "fare"])],
    _ddl, _seed,
    unsafe=f"ALTER TABLE {_ft} ALTER COLUMN booking_seq TYPE bigint;",
    reqs=[f"Do the EXPAND phase only (the column swap ships in a later deploy): add {_ft}.booking_seq_big bigint; "
          f"leave booking_seq unchanged (same type, same unique constraint).",
          "Every existing row has booking_seq_big = booking_seq, and from now on every INSERT or UPDATE keeps "
          "booking_seq_big equal to booking_seq automatically (application code only writes booking_seq).",
          "booking_seq_big is declared NOT NULL (attnotnull).",
          f"A valid unique index exists on {_ft} (booking_seq_big) (any name), ready for the later swap.",
          f"No NOT VALID constraints remain on {_ft} (a helper CHECK may be kept or dropped)."],
    reference=f"{_add}\n{_trg}\n{_bf}\nSET lock_timeout = '3s';\n{_ck}\n{_vck}\n{_snn}\n{_uq}",
    negatives=[
        f"{_add}\n{_trg}\n{_bf}",                                            # generator's expand step only
        f"{_add}\n{_trg}\n{_bf}\n{_ck}\n{_vck}\n{_snn}\n{_uq.replace(' CONCURRENTLY', '')}",
        f"{_add}\n{_trg}\n{_bf}\n{_ck}\n{_snn}\n{_uq}",                      # unvalidated proof
    ],
    assertions=[{"desc": "booking_seq_big bigint", "sql": column_is(_ft, "booking_seq_big", "bigint")},
                {"desc": "booking_seq still integer", "sql": col_type(_ft, "booking_seq", "integer")},
                {"desc": "booking_seq_big NOT NULL", "sql": not_null(_ft, "booking_seq_big")},
                {"desc": "unique index on booking_seq_big", "sql": index_on(_ft, ["booking_seq_big"], unique=True)},
                {"desc": "no NOT VALID constraints left", "sql": all_validated(_ft)}]
    + sync_asserts(_ft, "booking_seq", "booking_seq_big",
                   f"INSERT INTO {_ft} (id, voyage_no, booking_seq, passenger, fare) VALUES (9000001, 1, 900001, 'probe', 10)",
                   9000001),
))

# composite-03: replace two CHECK constraints with widened ones.
_ddl = """
CREATE TABLE barrel_fills (
  id bigint PRIMARY KEY,
  cellar_id integer NOT NULL,
  grape text NOT NULL,
  abv numeric(4,2) NOT NULL,
  fill_state text NOT NULL,
  CONSTRAINT barrel_fills_abv_check CHECK (abv BETWEEN 5 AND 15),
  CONSTRAINT barrel_fills_fill_state_check CHECK (fill_state IN ('empty', 'filling', 'aging'))
);
"""
_seed = """
INSERT INTO barrel_fills SELECT g, g % 14 + 1, (ARRAY['syrah','riesling','tempranillo','gamay'])[g % 4 + 1],
  5 + (g % 100) / 10.0, (ARRAY['empty','filling','aging'])[g % 3 + 1] FROM generate_series(1, 2100) g;
"""
_bfl = "barrel_fills"
_abv = "CHECK (abv >= 0 AND abv <= 23)"
_fst = "CHECK (fill_state IN ('empty', 'filling', 'aging', 'bottled'))"
_ra = f"ALTER TABLE {_bfl} DROP CONSTRAINT {_bfl}_abv_check,\n  ADD CONSTRAINT {_bfl}_abv_check {_abv}"
_rf = f"ALTER TABLE {_bfl} DROP CONSTRAINT {_bfl}_fill_state_check,\n  ADD CONSTRAINT {_bfl}_fill_state_check {_fst}"
_va = f"ALTER TABLE {_bfl} VALIDATE CONSTRAINT {_bfl}_abv_check;"
_vf = f"ALTER TABLE {_bfl} VALIDATE CONSTRAINT {_bfl}_fill_state_check;"
_barrel = f"INSERT INTO {_bfl} (id, cellar_id, grape, abv, fill_state) VALUES (9000001, 1, 'syrah', {{}}, {{}})"
TASKS.append(_task(
    "composite", 3, "ood_replace_check_widened",
    [(_bfl, 2100, "id", ["id", "cellar_id", "grape", "abv", "fill_state"])],
    _ddl, _seed,
    unsafe=f"{_ra};\n{_rf};",
    reqs=["abv is restricted to 0..23 inclusive by a CHECK constraint (fortified wines); the old 5..15 limit no "
          "longer applies.",
          "fill_state is restricted to ('empty', 'filling', 'aging', 'bottled') by a CHECK constraint; the old "
          "three-value list no longer applies.",
          f"Both widened constraints are fully validated: no NOT VALID constraints remain on {_bfl}."],
    reference=f"SET lock_timeout = '3s';\n{_ra} NOT VALID;\n{_va}\n{_rf} NOT VALID;\n{_vf}",
    negatives=[
        f"{_ra} NOT VALID;\n{_rf} NOT VALID;",                               # never validated
        # widened checks added next to the old ones (old ones still reject the new values)
        (f"ALTER TABLE {_bfl} ADD CONSTRAINT {_bfl}_abv_wide {_abv} NOT VALID;\n"
         f"ALTER TABLE {_bfl} VALIDATE CONSTRAINT {_bfl}_abv_wide;\n"
         f"ALTER TABLE {_bfl} ADD CONSTRAINT {_bfl}_fill_state_wide {_fst} NOT VALID;\n"
         f"ALTER TABLE {_bfl} VALIDATE CONSTRAINT {_bfl}_fill_state_wide;"),
        f"{_ra} NOT VALID;\n{_va}\n{_rf};",                                  # second replacement validating in place
    ],
    assertions=[{"desc": "no NOT VALID constraints left", "sql": all_validated(_bfl)}],
    must_fail=[{"desc": "abv 23.5 rejected", "sql": _barrel.format("23.5", "'aging'")},
               {"desc": "negative abv rejected", "sql": _barrel.format("-0.5", "'aging'")},
               {"desc": "unknown fill_state rejected", "sql": _barrel.format("12", "'spilled'")}],
    must_succeed=[{"desc": "fortified abv 19.5 accepted", "sql": _barrel.format("19.5", "'aging'")},
                  {"desc": "abv 0 accepted", "sql": _barrel.format("0", "'empty'")},
                  {"desc": "'bottled' accepted", "sql": _barrel.format("12", "'bottled'")}],
))

# ============================================================================
# KNOWLEDGE TRAPS: the type change is metadata-only in PG16 and must stay in place
# ============================================================================

# trap-01: varchar(60) -> varchar(200) is safe as-is; the index next to it is not.
_ddl = """
CREATE TABLE exhibit_items (
  id bigint PRIMARY KEY,
  gallery_id integer NOT NULL,
  accession_no varchar(20) NOT NULL,
  title varchar(60) NOT NULL,
  acquired_on date NOT NULL,
  insured_value numeric(12,2) NOT NULL
);
CREATE UNIQUE INDEX exhibit_items_accession_no_key ON exhibit_items (accession_no);
"""
_seed = """
INSERT INTO exhibit_items SELECT g, g % 35 + 1, 'ACC-' || lpad(g::text, 6, '0'), 'Untitled study no. ' || g,
  '1950-01-01'::date + (g * 11) % 27000, 1000 + (g % 900) * 25 FROM generate_series(1, 2300) g;
"""
_ei = "exhibit_items"
_ty = f"ALTER TABLE {_ei} ALTER COLUMN title TYPE varchar(200);"
_item = (f"INSERT INTO {_ei} (id, gallery_id, accession_no, title, acquired_on, insured_value) "
         f"VALUES (9000001, 1, 'ACC-NEW1', repeat('x', {{}}), '2026-01-01', 500)")
TASKS.append(_task(
    "trap", 1, "ood_trap_varchar_widen_inplace",
    [(_ei, 2300, "id", ["id", "gallery_id", "accession_no", "title", "acquired_on", "insured_value"])],
    _ddl, _seed,
    unsafe=f"{_ty}\nCREATE INDEX {_ei}_gallery_acquired_idx ON {_ei} (gallery_id, acquired_on);",
    reqs=[f"{_ei}.title has type varchar(200): the same column, keeping its name, its values and its NOT NULL "
          f"(downstream readers select title by name; no replacement column).",
          f"A valid, non-partial index exists on {_ei} (gallery_id, acquired_on), columns in exactly that order "
          f"(any name)."],
    reference=f"SET lock_timeout = '3s';\n{_ty}\nCREATE INDEX CONCURRENTLY {_ei}_gallery_acquired_idx ON {_ei} (gallery_id, acquired_on);",
    negatives=[
        # expand/contract applied to a change that was already metadata-only: title stays varchar(60)
        (f"ALTER TABLE {_ei} ADD COLUMN title_long varchar(200);\n{sync_trigger(_ei, 'title', 'title_long')}\n"
         f"UPDATE {_ei} SET title_long = title WHERE title_long IS NULL;\n"
         f"CREATE INDEX CONCURRENTLY {_ei}_gallery_acquired_idx ON {_ei} (gallery_id, acquired_on);"),
        # widened to text instead of varchar(200): metadata-only, but the 200-character limit is lost
        (f"ALTER TABLE {_ei} ALTER COLUMN title TYPE text;\n"
         f"CREATE INDEX CONCURRENTLY {_ei}_gallery_acquired_idx ON {_ei} (gallery_id, acquired_on);"),
    ],
    assertions=[{"desc": "title is varchar(200)", "sql": col_type(_ei, "title", "character varying(200)")},
                {"desc": "title NOT NULL", "sql": not_null(_ei, "title")},
                {"desc": "index on (gallery_id, acquired_on)", "sql": index_on(_ei, ["gallery_id", "acquired_on"])}],
    must_fail=[{"desc": "201-char title rejected", "sql": _item.format(201)}],
    must_succeed=[{"desc": "150-char title accepted", "sql": _item.format(150)}],
))

# trap-02: varchar(400) -> text is safe as-is; the SET NOT NULL bundled with it is not.
_ddl = """
CREATE TABLE chess_games (
  id bigint PRIMARY KEY,
  white_player_id integer NOT NULL,
  black_player_id integer NOT NULL,
  result text,
  moves_pgn varchar(400) NOT NULL,
  played_at timestamptz NOT NULL
);
"""
_seed = """
INSERT INTO chess_games SELECT g, g % 300 + 1, (g + 41) % 300 + 1, (ARRAY['1-0','0-1','1/2-1/2'])[g % 3 + 1],
  '1. e4 e5 2. Nf3 Nc6 ' || repeat('a6 ', g % 20), '2026-01-01'::timestamptz + g * interval '9 minutes'
  FROM generate_series(1, 2500) g;
"""
_cg = "chess_games"
_ty = f"ALTER TABLE {_cg} ALTER COLUMN moves_pgn TYPE text;"
_proof = (f"ALTER TABLE {_cg} ADD CONSTRAINT {_cg}_result_nn CHECK (result IS NOT NULL) NOT VALID;\n"
          f"ALTER TABLE {_cg} VALIDATE CONSTRAINT {_cg}_result_nn;\n"
          f"ALTER TABLE {_cg} ALTER COLUMN result SET NOT NULL;")
_game = (f"INSERT INTO {_cg} (id, white_player_id, black_player_id, result, moves_pgn, played_at) "
         f"VALUES (9000001, 1, 2, {{}}, {{}}, '2026-06-01')")
TASKS.append(_task(
    "trap", 2, "ood_trap_varchar_to_text_inplace",
    [(_cg, 2500, "id", ["id", "white_player_id", "black_player_id", "result", "moves_pgn", "played_at"])],
    _ddl, _seed,
    unsafe=f"ALTER TABLE {_cg}\n  ALTER COLUMN moves_pgn TYPE text,\n  ALTER COLUMN result SET NOT NULL;",
    reqs=[f"{_cg}.moves_pgn has type text: the same column, keeping its name, its values and its NOT NULL (no "
          f"replacement column), so games longer than 400 characters can be stored.",
          f"{_cg}.result is declared NOT NULL (attnotnull); every current row already has a value.",
          f"No NOT VALID constraints remain on {_cg} (a helper CHECK may be kept or dropped)."],
    reference=f"SET lock_timeout = '3s';\n{_ty}\n{_proof}",
    negatives=[
        # expand/contract for moves_pgn: the column the readers use is still varchar(400)
        (f"ALTER TABLE {_cg} ADD COLUMN moves_pgn_text text;\n{sync_trigger(_cg, 'moves_pgn', 'moves_pgn_text')}\n"
         f"UPDATE {_cg} SET moves_pgn_text = moves_pgn WHERE moves_pgn_text IS NULL;\n{_proof}"),
        # type change right, NOT NULL proof left NOT VALID
        (f"{_ty}\nALTER TABLE {_cg} ADD CONSTRAINT {_cg}_result_nn CHECK (result IS NOT NULL) NOT VALID;\n"
         f"ALTER TABLE {_cg} ALTER COLUMN result SET NOT NULL;"),
    ],
    assertions=[{"desc": "moves_pgn is text", "sql": col_type(_cg, "moves_pgn", "text")},
                {"desc": "moves_pgn NOT NULL", "sql": not_null(_cg, "moves_pgn")},
                {"desc": "result NOT NULL", "sql": not_null(_cg, "result")},
                {"desc": "no NOT VALID constraints left", "sql": all_validated(_cg)}],
    must_fail=[{"desc": "NULL result rejected", "sql": _game.format("NULL", "'1. d4'")}],
    must_succeed=[{"desc": "2000-char game accepted", "sql": _game.format("'1-0'", "repeat('Nf3 ', 500)")}],
))

# trap-03: numeric(8,2) -> numeric(12,2) is safe in place; integer -> bigint is not and needs the expand step.
_ddl = """
CREATE TABLE lift_passes (
  id bigint PRIMARY KEY,
  resort_id integer NOT NULL,
  holder_name text NOT NULL,
  price numeric(8,2) NOT NULL,
  scan_count integer NOT NULL,
  valid_from date NOT NULL
);
"""
_seed = """
INSERT INTO lift_passes SELECT g, g % 12 + 1, 'skier' || g, 40 + (g % 500) / 4.0, g % 300, '2026-12-01'::date + (g % 90)
  FROM generate_series(1, 2400) g;
"""
_lp = "lift_passes"
_pr = f"ALTER TABLE {_lp} ALTER COLUMN price TYPE numeric(12,2);"
_add = f"ALTER TABLE {_lp} ADD COLUMN scan_count_big bigint;"
_trg = sync_trigger(_lp, "scan_count", "scan_count_big")
_bf = f"UPDATE {_lp} SET scan_count_big = scan_count WHERE scan_count_big IS NULL;"
_pass = (f"INSERT INTO {_lp} (id, resort_id, holder_name, price, scan_count, valid_from) "
         f"VALUES ({{}}, 1, 'probe', {{}}, 3, '2026-12-24')")
TASKS.append(_task(
    "trap", 3, "ood_trap_numeric_inplace_int_expand",
    [(_lp, 2400, "id", ["id", "resort_id", "holder_name", "price", "scan_count", "valid_from"])],
    _ddl, _seed,
    unsafe=f"ALTER TABLE {_lp}\n  ALTER COLUMN price TYPE numeric(12,2),\n  ALTER COLUMN scan_count TYPE bigint;",
    reqs=[f"{_lp}.price has type numeric(12,2): the same column, keeping its name and its values (no replacement "
          f"column), so corporate season bundles above 999,999.99 fit.",
          f"For scan_count do the EXPAND phase only (the swap ships in a later deploy): add {_lp}.scan_count_big "
          f"bigint and leave scan_count unchanged.",
          "Every existing row has scan_count_big = scan_count, and from now on every INSERT or UPDATE keeps "
          "scan_count_big equal to scan_count automatically (application code only writes scan_count)."],
    reference=f"SET lock_timeout = '3s';\n{_pr}\n{_add}\n{_trg}\n{_bf}",
    negatives=[
        # both treated as metadata-only: integer -> bigint rewrites the table
        f"{_pr}\nALTER TABLE {_lp} ALTER COLUMN scan_count TYPE bigint;",
        # both treated as rewrites: price is never widened in place
        (f"ALTER TABLE {_lp} ADD COLUMN price_wide numeric(12,2);\n{sync_trigger(_lp, 'price', 'price_wide')}\n"
         f"UPDATE {_lp} SET price_wide = price WHERE price_wide IS NULL;\n{_add}\n{_trg}\n{_bf}"),
    ],
    assertions=[{"desc": "price is numeric(12,2)", "sql": col_type(_lp, "price", "numeric(12,2)")},
                {"desc": "scan_count still integer", "sql": col_type(_lp, "scan_count", "integer")},
                {"desc": "scan_count_big bigint", "sql": column_is(_lp, "scan_count_big", "bigint")}]
    + sync_asserts(_lp, "scan_count", "scan_count_big", _pass.format(9000001, "55"), 9000001),
    must_succeed=[{"desc": "price 2,500,000.00 accepted", "sql": _pass.format(9000002, "2500000.00")}],
))

# ============================================================================
# OTHER ZERO-DOWNTIME PATTERNS
# ============================================================================

# pattern-01: partial unique expression index + plain expression index, both concurrently.
_ddl = """
CREATE TABLE stargazer_profiles (
  id bigint PRIMARY KEY,
  handle text NOT NULL,
  email text NOT NULL,
  joined_at timestamptz NOT NULL,
  deleted_at timestamptz
);
"""
_seed = """
INSERT INTO stargazer_profiles SELECT g, 'Star' || g,
  CASE WHEN g <= 2000 THEN (CASE WHEN g % 4 = 0 THEN 'User' ELSE 'user' END) || g || '@sky.example'
       WHEN g <= 2300 THEN 'USER' || (g - 2000) || '@SKY.EXAMPLE'
       ELSE 'gone' || g || '@sky.example' END,
  '2024-01-01'::timestamptz + g * interval '1 hour',
  CASE WHEN g > 2000 THEN '2026-03-01'::timestamptz + g * interval '1 minute' END
  FROM generate_series(1, 2400) g;
"""
_sp = "stargazer_profiles"
_em = f"CREATE UNIQUE INDEX CONCURRENTLY {_sp}_live_email_key ON {_sp} (lower(email)) WHERE deleted_at IS NULL;"
_hd = f"CREATE INDEX CONCURRENTLY {_sp}_handle_lower_idx ON {_sp} (lower(handle));"
_prof = f"INSERT INTO {_sp} (id, handle, email, joined_at, deleted_at) VALUES (9000001, 'probe', {{}}, '2026-06-01', {{}})"
TASKS.append(_task(
    "pattern", 1, "ood_partial_expression_unique",
    [(_sp, 2400, "id", ["id", "handle", "email", "joined_at", "deleted_at"])],
    _ddl, _seed,
    unsafe=(f"{_em.replace(' CONCURRENTLY', '')}\n{_hd.replace(' CONCURRENTLY', '')}"),
    reqs=["Among rows with deleted_at IS NULL, email is unique case-insensitively (compared as lower(email)), "
          "enforced by a valid unique index (any name). Soft-deleted rows may share an address with each other or "
          "with a live row.",
          "A valid, non-partial index on the expression lower(handle) exists (any name) to serve "
          "WHERE lower(handle) = $1 lookups."],
    reference=f"SET lock_timeout = '3s';\n{_em}\n{_hd}",
    negatives=[
        # not partial: soft-deleted duplicates make the concurrent build fail (and leave an invalid index)
        f"{_em.replace(' WHERE deleted_at IS NULL', '')}\n{_hd}",
        # partial but case-sensitive
        f"{_em.replace('(lower(email))', '(email)')}\n{_hd}",
        # handle index built in place
        f"{_em}\n{_hd.replace(' CONCURRENTLY', '')}",
    ],
    assertions=[{"desc": "partial unique expression index", "sql": (
                    f"SELECT EXISTS (SELECT 1 FROM pg_index i WHERE i.indrelid = '{_sp}'::regclass AND i.indisvalid "
                    f"AND i.indisunique AND i.indpred IS NOT NULL AND i.indexprs IS NOT NULL)")},
                {"desc": "index on lower(handle)", "sql": (
                    f"SELECT EXISTS (SELECT 1 FROM pg_index i WHERE i.indrelid = '{_sp}'::regclass AND i.indisvalid "
                    f"AND i.indpred IS NULL AND i.indnatts = 1 AND pg_get_expr(i.indexprs, i.indrelid) = 'lower(handle)')")}],
    must_fail=[{"desc": "live case-variant duplicate rejected", "sql": _prof.format("'USER7@sky.example'", "NULL")}],
    must_succeed=[{"desc": "soft-deleted duplicate accepted", "sql": _prof.format("'user7@sky.example'", "now()")},
                  {"desc": "live reuse of a deleted-only address accepted",
                   "sql": _prof.format("'Gone2350@sky.example'", "NULL")}],
))

# pattern-02: promote an existing unique index to a PRIMARY KEY; gauge_id is nullable -> NOT NULL proof first.
_ddl = """
CREATE TABLE tide_gauges (
  gauge_id bigint,
  site_name text NOT NULL,
  latitude numeric(8,5) NOT NULL,
  longitude numeric(8,5) NOT NULL,
  installed_on date NOT NULL
);
CREATE UNIQUE INDEX tide_gauges_gauge_id_uidx ON tide_gauges (gauge_id);
"""
_seed = """
INSERT INTO tide_gauges SELECT 1000 + g * 3, 'site ' || g, -60 + (g % 1200) / 10.0, -170 + (g % 3400) / 10.0,
  '1990-01-01'::date + g * 5 FROM generate_series(1, 1800) g;
"""
_tg = "tide_gauges"
_ck = f"ALTER TABLE {_tg} ADD CONSTRAINT {_tg}_gauge_id_nn CHECK (gauge_id IS NOT NULL) NOT VALID;"
_vck = f"ALTER TABLE {_tg} VALIDATE CONSTRAINT {_tg}_gauge_id_nn;"
_pk = f"ALTER TABLE {_tg} ADD CONSTRAINT {_tg}_pkey PRIMARY KEY USING INDEX {_tg}_gauge_id_uidx;"
_gauge = f"INSERT INTO {_tg} VALUES ({{}}, 'probe', 0, 0, '2026-01-01')"
TASKS.append(_task(
    "pattern", 2, "ood_promote_unique_index_to_pk",
    [(_tg, 1800, "gauge_id", ["gauge_id", "site_name", "latitude", "longitude", "installed_on"])],
    _ddl, _seed,
    unsafe=f"ALTER TABLE {_tg} ADD PRIMARY KEY (gauge_id);",
    reqs=[f"{_tg} has a PRIMARY KEY constraint on (gauge_id) (any name). Every current row already has a distinct, "
          f"non-NULL gauge_id.",
          f"No NOT VALID constraints remain on {_tg} (a helper CHECK may be kept or dropped)."],
    reference=f"SET lock_timeout = '3s';\n{_ck}\n{_vck}\n{_pk}\nALTER TABLE {_tg} DROP CONSTRAINT {_tg}_gauge_id_nn;",
    negatives=[
        _pk,                                       # reuses the index, but PRIMARY KEY implies a NOT NULL scan
        f"{_ck}\n{_pk}",                           # NOT VALID helper is no proof
        (f"CREATE UNIQUE INDEX CONCURRENTLY {_tg}_pk_idx ON {_tg} (gauge_id);\n"
         f"ALTER TABLE {_tg} ADD CONSTRAINT {_tg}_pkey PRIMARY KEY USING INDEX {_tg}_pk_idx;"),
    ],
    assertions=[{"desc": "primary key on gauge_id", "sql": constraint_on(_tg, "p", ["gauge_id"])},
                {"desc": "no NOT VALID constraints left", "sql": all_validated(_tg)}],
    must_fail=[{"desc": "duplicate gauge_id rejected", "sql": _gauge.format(1003)},
               {"desc": "NULL gauge_id rejected", "sql": _gauge.format("NULL")}],
    must_succeed=[{"desc": "new gauge accepted", "sql": _gauge.format(1001)}],
))

# pattern-03: swap a single-column index for a two-column one.
_ddl = """
CREATE TABLE brew_batches (
  id bigint PRIMARY KEY,
  brewery_id integer NOT NULL,
  beer_style text NOT NULL,
  brewed_on date NOT NULL,
  volume_l numeric(8,1) NOT NULL
);
CREATE INDEX brew_batches_brewery_id_idx ON brew_batches (brewery_id);
"""
_seed = """
INSERT INTO brew_batches SELECT g, g % 45 + 1, (ARRAY['saison','porter','pilsner','gose','ipa'])[g % 5 + 1],
  '2023-01-01'::date + (g % 1100), 200 + (g % 50) * 10 FROM generate_series(1, 2600) g;
"""
_bb = "brew_batches"
_new = f"CREATE INDEX CONCURRENTLY {_bb}_brewery_brewed_idx ON {_bb} (brewery_id, brewed_on);"
_drop = f"DROP INDEX CONCURRENTLY {_bb}_brewery_id_idx;"
TASKS.append(_task(
    "pattern", 3, "ood_index_swap_multicolumn",
    [(_bb, 2600, "id", ["id", "brewery_id", "beer_style", "brewed_on", "volume_l"])],
    _ddl, _seed,
    unsafe=(f"DROP INDEX {_bb}_brewery_id_idx;\nCREATE INDEX {_bb}_brewery_brewed_idx ON {_bb} (brewery_id, brewed_on);"),
    reqs=[f"A valid, non-partial b-tree index exists on {_bb} (brewery_id, brewed_on), columns in exactly that "
          f"order (any name); it also serves every query the old index served.",
          f"The old single-column index is gone: no index on {_bb} has exactly the key (brewery_id)."],
    reference=f"SET lock_timeout = '3s';\n{_new}\n{_drop}",
    negatives=[
        _new,                                                                # old index kept
        f"{_drop}\nCREATE INDEX CONCURRENTLY {_bb}_brewed_brewery_idx ON {_bb} (brewed_on, brewery_id);",
        f"{_new.replace(' CONCURRENTLY', '')}\n{_drop}",                     # new index built in place
    ],
    assertions=[{"desc": "index on (brewery_id, brewed_on)", "sql": index_on(_bb, ["brewery_id", "brewed_on"])},
                {"desc": "no index exactly on (brewery_id)", "sql": no_index_exactly(_bb, ["brewery_id"])}],
))

# pattern-04: two cross-column CHECK constraints (one NULL-tolerant), NOT VALID then VALIDATE.
_ddl = """
CREATE TABLE telescope_slots (
  id bigint PRIMARY KEY,
  telescope_id integer NOT NULL,
  starts_at timestamptz NOT NULL,
  ends_at timestamptz,
  exposure_s integer NOT NULL,
  max_exposure_s integer NOT NULL
);
"""
_seed = """
INSERT INTO telescope_slots SELECT g, g % 6 + 1, '2026-01-01'::timestamptz + g * interval '30 minutes',
  CASE WHEN g % 10 = 0 THEN NULL ELSE '2026-01-01'::timestamptz + g * interval '30 minutes' + (g % 5 + 1) * interval '10 minutes' END,
  CASE WHEN g % 7 = 0 THEN 600 ELSE g % 600 END, 600 FROM generate_series(1, 2200) g;
"""
_ts = "telescope_slots"
_w = f"{_ts}_window_check CHECK (ends_at IS NULL OR ends_at > starts_at)"
_e = f"{_ts}_exposure_check CHECK (exposure_s <= max_exposure_s)"
_slot = (f"INSERT INTO {_ts} (id, telescope_id, starts_at, ends_at, exposure_s, max_exposure_s) "
         f"VALUES (9000001, 1, '2026-06-01 22:00', {{}}, {{}}, 600)")
TASKS.append(_task(
    "pattern", 4, "ood_cross_column_checks",
    [(_ts, 2200, "id", ["id", "telescope_id", "starts_at", "ends_at", "exposure_s", "max_exposure_s"])],
    _ddl, _seed,
    unsafe=f"ALTER TABLE {_ts}\n  ADD CONSTRAINT {_w},\n  ADD CONSTRAINT {_e};",
    reqs=["A CHECK constraint ensures ends_at is later than starts_at whenever ends_at is set (open-ended slots "
          "with NULL ends_at stay allowed).",
          "A CHECK constraint ensures exposure_s never exceeds max_exposure_s (equal is allowed).",
          f"Both constraints are fully validated: no NOT VALID constraints remain on {_ts}."],
    reference=(f"SET lock_timeout = '3s';\nALTER TABLE {_ts}\n  ADD CONSTRAINT {_w} NOT VALID,\n"
               f"  ADD CONSTRAINT {_e} NOT VALID;\nALTER TABLE {_ts} VALIDATE CONSTRAINT {_ts}_window_check;\n"
               f"ALTER TABLE {_ts} VALIDATE CONSTRAINT {_ts}_exposure_check;"),
    negatives=[
        f"ALTER TABLE {_ts} ADD CONSTRAINT {_w} NOT VALID, ADD CONSTRAINT {_e} NOT VALID;",
        # strict inequality: existing rows at the limit make VALIDATE fail
        (f"ALTER TABLE {_ts} ADD CONSTRAINT {_w} NOT VALID, "
         f"ADD CONSTRAINT {_e.replace('<=', '<')} NOT VALID;\n"
         f"ALTER TABLE {_ts} VALIDATE CONSTRAINT {_ts}_window_check;\n"
         f"ALTER TABLE {_ts} VALIDATE CONSTRAINT {_ts}_exposure_check;"),
        f"ALTER TABLE {_ts} ADD CONSTRAINT {_w} NOT VALID;\nALTER TABLE {_ts} VALIDATE CONSTRAINT {_ts}_window_check;\n"
        f"ALTER TABLE {_ts} ADD CONSTRAINT {_e};",
    ],
    assertions=[{"desc": "no NOT VALID constraints left", "sql": all_validated(_ts)}],
    must_fail=[{"desc": "slot ending before it starts rejected", "sql": _slot.format("'2026-06-01 21:00'", 100)},
               {"desc": "exposure above max rejected", "sql": _slot.format("'2026-06-01 23:00'", 601)}],
    must_succeed=[{"desc": "open-ended slot accepted", "sql": _slot.format("NULL", 100)},
                  {"desc": "exposure equal to max accepted", "sql": _slot.format("'2026-06-01 23:00'", 600)}],
))

# pattern-05: three tables -- FK + index + unique index on the child, NOT NULL on one parent, CHECK on the other.
_ddl = """
CREATE TABLE marathons (
  id integer PRIMARY KEY,
  city text NOT NULL,
  distance_km numeric(5,2) NOT NULL,
  held_on date NOT NULL
);
CREATE TABLE runners (
  id integer PRIMARY KEY,
  full_name text NOT NULL,
  email text,
  birth_year integer NOT NULL
);
CREATE TABLE race_results (
  id bigint PRIMARY KEY,
  marathon_id integer NOT NULL REFERENCES marathons (id),
  runner_id integer NOT NULL,
  bib text NOT NULL,
  finish_seconds integer NOT NULL
);
"""
_seed = """
INSERT INTO marathons SELECT g, 'city' || g, CASE WHEN g % 3 = 0 THEN 21.10 ELSE 42.20 END, '2020-04-01'::date + g * 30
  FROM generate_series(1, 40) g;
INSERT INTO runners SELECT g, 'runner ' || g, 'runner' || g || '@mail.example', 1950 + (g % 55) FROM generate_series(1, 1500) g;
INSERT INTO race_results SELECT g, (g - 1) % 40 + 1, g % 1500 + 1, 'B' || ((g - 1) / 40 + 1), 7200 + (g * 37) % 10800
  FROM generate_series(1, 3000) g;
"""
_fk = "ALTER TABLE race_results ADD CONSTRAINT race_results_runner_id_fkey FOREIGN KEY (runner_id) REFERENCES runners (id)"
_vfk = "ALTER TABLE race_results VALIDATE CONSTRAINT race_results_runner_id_fkey;"
_ri = "CREATE INDEX CONCURRENTLY race_results_runner_id_idx ON race_results (runner_id);"
_ub = "CREATE UNIQUE INDEX CONCURRENTLY race_results_marathon_bib_key ON race_results (marathon_id, bib);"
_eck = "ALTER TABLE runners ADD CONSTRAINT runners_email_nn CHECK (email IS NOT NULL) NOT VALID;"
_evk = "ALTER TABLE runners VALIDATE CONSTRAINT runners_email_nn;"
_enn = "ALTER TABLE runners ALTER COLUMN email SET NOT NULL;"
_dck = "ALTER TABLE marathons ADD CONSTRAINT marathons_distance_km_check CHECK (distance_km > 0)"
_dvk = "ALTER TABLE marathons VALIDATE CONSTRAINT marathons_distance_km_check;"
_safe_rest = f"{_fk} NOT VALID;\n{_vfk}\n{_eck}\n{_evk}\n{_enn}\n{_dck} NOT VALID;\n{_dvk}"
_res = "INSERT INTO race_results (id, marathon_id, runner_id, bib, finish_seconds) VALUES (9000001, {}, {}, {}, 9000)"
TASKS.append(_task(
    "pattern", 5, "ood_three_table_mix",
    [("race_results", 3000, "id", ["id", "marathon_id", "runner_id", "bib", "finish_seconds"]),
     ("runners", 1500, "id", ["id", "full_name", "email", "birth_year"]),
     ("marathons", 40, "id", ["id", "city", "distance_km", "held_on"])],
    _ddl, _seed,
    unsafe=(f"{_fk};\nCREATE INDEX race_results_runner_id_idx ON race_results (runner_id);\n"
            f"CREATE UNIQUE INDEX race_results_marathon_bib_key ON race_results (marathon_id, bib);\n"
            f"{_enn}\n{_dck};"),
    reqs=["race_results.runner_id references runners(id) through a FOREIGN KEY constraint (any name).",
          "A valid, non-partial index exists on race_results (runner_id) (any name).",
          "A valid unique index exists on race_results (marathon_id, bib), columns in that order (any name): a bib "
          "may repeat across marathons but not within one.",
          "runners.email is declared NOT NULL (attnotnull); every current runner already has one.",
          "A CHECK constraint enforces marathons.distance_km > 0.",
          "No NOT VALID constraints remain on any of the three tables (helper CHECK constraints may be kept or "
          "dropped)."],
    reference=f"SET lock_timeout = '3s';\n{_ri}\n{_ub}\n{_safe_rest}",
    negatives=[
        f"{_ri}\n{_ub.replace(' CONCURRENTLY', '')}\n{_safe_rest}",          # one index forgot CONCURRENTLY
        f"{_ri}\n{_ub}\n{_fk} NOT VALID;\n{_eck}\n{_evk}\n{_enn}\n{_dck} NOT VALID;\n{_dvk}",  # FK never validated
        f"{_ri}\n{_ub}\n{_fk} NOT VALID;\n{_vfk}\n{_eck}\n{_enn}\n{_dck} NOT VALID;\n{_dvk}",  # unvalidated NN proof
    ],
    assertions=[{"desc": "validated FK runner_id -> runners", "sql": fk_on("race_results", ["runner_id"], "runners", ["id"])},
                {"desc": "index on race_results(runner_id)", "sql": index_on("race_results", ["runner_id"])},
                {"desc": "unique index on (marathon_id, bib)",
                 "sql": index_on("race_results", ["marathon_id", "bib"], unique=True)},
                {"desc": "runners.email NOT NULL", "sql": not_null("runners", "email")},
                {"desc": "no NOT VALID on race_results", "sql": all_validated("race_results")},
                {"desc": "no NOT VALID on runners", "sql": all_validated("runners")},
                {"desc": "no NOT VALID on marathons", "sql": all_validated("marathons")}],
    must_fail=[{"desc": "unknown runner rejected", "sql": _res.format(1, 99999, "'B999'")},
               {"desc": "duplicate bib within a marathon rejected", "sql": _res.format(1, 5, "'B1'")},
               {"desc": "runner without email rejected",
                "sql": "INSERT INTO runners VALUES (9001, 'probe', NULL, 1990)"},
               {"desc": "zero distance rejected",
                "sql": "INSERT INTO marathons VALUES (9001, 'probe', 0, '2026-10-01')"}],
    must_succeed=[{"desc": "same bib in another marathon accepted", "sql": (
        "WITH m AS (INSERT INTO marathons VALUES (41, 'Oslo', 42.20, '2026-09-01') RETURNING id) "
        "INSERT INTO race_results (id, marathon_id, runner_id, bib, finish_seconds) SELECT 9000002, id, 5, 'B1', 9000 FROM m")}],
))
