"""Data v2, migration family: multi-step, multi-table zero-downtime rewrites with minimal-diff references.

Per task: 1-3 live tables from one theme (random column names / types per role), optional parent tables for FK
steps, optional pre-existing objects (an index, a CHECK) that must survive. The unsafe migration mixes 1-3
blocking steps (12 v1 patterns + check-on-new-column) with 0-3 steps that are already lock-safe (nullable /
constant-default ADD COLUMN, SET DEFAULT, CONCURRENTLY index, DROP NOT NULL, COMMENT, SET lock_timeout), in a
random order. The reference keeps every safe step verbatim and rewrites only the blocking ones.
Negatives: the unsafe migration, each step's plausible-but-wrong rewrite (others correct), the reference with a
safe step omitted, and the reference plus a DROP of a pre-existing object.
The verifier semantics are unchanged (tasks/pg_rls_migrations.py, Verifier v2).
"""
from __future__ import annotations

import random

from tasks.gen.mig_gen import all_validated, column_is, constraint_on, index_on, not_null
from tasks.gen_v2 import phrasing as P
from tasks.gen_v2 import vocab as V

_PG_TYPE = {"uuid": "uuid", "timestamp with time zone": "timestamptz", "double precision": "double precision"}


class MTable:
    def __init__(self, name: str, rng: random.Random, k: int):
        self.name, self.rng = name, rng
        self.status, self.status_vals = rng.choice(V.MIG_STATUS)
        self.status_type = rng.choice(["text", "text", "varchar(24)"])
        self.amount, self.amount_type = rng.choice(V.MIG_AMOUNT)
        self.uniq, self.uniq_prefix = rng.choice(V.MIG_UNIQ)
        self.ts = rng.choice(V.MIG_TS)
        self.qty = rng.choice(V.MIG_QTY)
        self.extra = rng.choice(V.MIG_EXTRA)
        self.parent: str | None = None
        self.ref = ""
        self.n = rng.choice([800, 1000, 1200, 1500, 2000, 2400])
        self.k = rng.choice([20, 25, 40, 50])
        self.with_pk = True
        self.next_id = 9_000_001 + 1000 * k
        self.claims: set[str] = set()
        self.new_cols: list[str] = []
        # 0-3 nullable decoration columns (never touched by a step), for schema-shape diversity
        pool = [("region_code", "text", "'r' || (g % 9)"), ("batch_no", "integer", "g % 17"),
                ("valid_from", "date", "'2026-01-01'::date + (g % 300)"), ("is_flagged", "boolean", "g % 5 = 0"),
                ("score", "numeric(8,2)", "(g % 100) / 4.0"), ("label", "varchar(32)", "'l' || (g % 23)"),
                ("meta", "jsonb", "jsonb_build_object('g', g % 11)"), ("tags", "text[]", "ARRAY['t' || (g % 4)]"),
                ("seq_no", "bigint", "g * 3"), ("closed_on", "date", "NULL")]
        used = {self.status, self.amount, self.uniq, self.ts, self.qty, self.extra}
        self.deco = [c for c in rng.sample(pool, rng.choice([0, 1, 1, 2, 3])) if c[0] not in used]

    def set_parent(self, parent: str) -> None:
        self.parent = parent      # the FK column keeps its name (steps drawn earlier may already reference it)

    def cols(self) -> list[str]:
        return (["id", self.ref, self.status, self.amount, self.uniq, self.ts, self.qty]
                + ([self.extra] if self.extra else []) + [c for c, _, _ in self.deco])

    def ddl(self) -> str:
        lines = [f"  id bigint {'PRIMARY KEY' if self.with_pk else 'NOT NULL'}", f"  {self.ref} integer NOT NULL",
                 f"  {self.status} {self.status_type}", f"  {self.amount} {self.amount_type} NOT NULL",
                 f"  {self.uniq} text NOT NULL", f"  {self.ts} timestamptz NOT NULL DEFAULT now()",
                 f"  {self.qty} integer NOT NULL"]
        if self.extra:
            lines.append(f"  {self.extra} text")
        lines += [f"  {c} {ty}" for c, ty, _ in self.deco]
        return f"CREATE TABLE {self.name} (\n" + ",\n".join(lines) + "\n);"

    def seed(self) -> str:
        used = self.status_vals[:-1]
        case = "CASE g % {n} {w} END".format(n=len(used), w=" ".join(f"WHEN {i} THEN '{v}'" for i, v in enumerate(used)))
        amt = "((g % 997) + 1) / 10.0" if self.amount_type.startswith("numeric") else "(g % 5000) + 1"
        vals = ["g", f"(g % {self.k}) + 1", case, amt, f"'{self.uniq_prefix}' || lpad(g::text, 7, '0')",
                "'2026-01-01'::timestamptz + g * interval '1 minute'", "(g % 50) + 1"]
        if self.extra:
            vals.append("CASE WHEN g % 3 = 0 THEN NULL ELSE 'n' || g END")
        vals += [e for _, _, e in self.deco]
        return (f"INSERT INTO {self.name} ({', '.join(self.cols())}) SELECT {', '.join(vals)} "
                f"FROM generate_series(1, {self.n}) g;")

    def insert(self, **over) -> str:
        nid = over.pop("id", None) or self.next_id
        self.next_id += 1
        row = {"id": str(nid), self.ref: "1", self.status: f"'{self.status_vals[0]}'", self.amount: "10",
               self.uniq: f"'{self.uniq_prefix}new{nid}'", self.qty: "3"}
        row.update(over)
        return f"INSERT INTO {self.name} ({', '.join(row)}) VALUES ({', '.join(row.values())})"

    def status_dtype(self) -> str:
        return "text" if self.status_type == "text" else "character varying"


# ---------------------------------------------------------------------------------------------------- naming
def idx_name(style: int, t: str, cols: list[str], kind: str = "idx") -> str:
    c = "_".join(cols)
    return [f"{t}_{c}_{kind}", f"{kind}_{t}_{c}", f"{'ix' if kind == 'idx' else kind}_{t}__{c}"][style % 3][:63]


def con_name(style: int, t: str, col: str, kind: str) -> str:
    short = {"check": "chk", "fkey": "fk", "key": "uq", "nn": "nn", "pkey": "pk"}[kind]
    return [f"{t}_{col}_{kind}", f"{short}_{t}_{col}", f"{short}_{col}_{t}"][style % 3][:63]


def _lt(rng: random.Random) -> str:
    return rng.choice(["", "", "SET lock_timeout = '3s';\n", "SET lock_timeout = '5s';\n", "SET lock_timeout = '2s';\n"])


# ---------------------------------------------------------------------------------------------------- unsafe steps
def s_index_plain(g, mt: MTable) -> dict | None:
    rng = g.rng
    choices = [[mt.ref], [mt.ts], [mt.ref, mt.ts], [mt.status], [mt.ref, mt.status], [mt.ts, mt.status]]
    kept = g.preserve_idx.get(mt.name, ("",))[0]
    choices = [c for c in choices if f"idx:{c[0]}" not in mt.claims and c != [kept]]
    if len(choices) < 2:
        return None
    cols = rng.choice(choices)
    wrong = rng.choice([x for x in choices if x != cols])
    name = idx_name(g.style, mt.name, cols)
    cl = ", ".join(cols)
    return dict(claims={f"idx:{cols[0]}"},
                unsafe=[f"CREATE INDEX {name} ON {mt.name} ({cl});"],
                ref=[f"{_lt(rng)}CREATE INDEX CONCURRENTLY {name} ON {mt.name} ({cl});"],
                alt=[f"CREATE INDEX CONCURRENTLY {name} ON {mt.name} ({', '.join(wrong)});"],
                reqs=[f"A valid, non-partial b-tree index exists on {mt.name} ({cl}) with columns in exactly that order "
                      f"(any index name)."],
                assertions=[{"desc": f"index on {mt.name}({cl})", "sql": index_on(mt.name, cols)}],
                finding=f"CREATE INDEX on {mt.name} holds a SHARE lock for the whole build",
                action=f"build {name} CONCURRENTLY")


def s_unique_index(g, mt: MTable) -> dict | None:
    if "uniq" in mt.claims:
        return None
    name = idx_name(g.style, mt.name, [mt.uniq], "key" if g.style % 2 else "uidx")
    dup = f"(SELECT {mt.uniq} FROM {mt.name} WHERE id = 1)"
    return dict(claims={"uniq"},
                unsafe=[f"CREATE UNIQUE INDEX {name} ON {mt.name} ({mt.uniq});"],
                ref=[f"{_lt(g.rng)}CREATE UNIQUE INDEX CONCURRENTLY {name} ON {mt.name} ({mt.uniq});"],
                alt=[f"CREATE INDEX CONCURRENTLY {name} ON {mt.name} ({mt.uniq});"],
                reqs=[f"A valid unique index exists on {mt.name} ({mt.uniq}) (any name); duplicate {mt.uniq} values are "
                      f"rejected."],
                assertions=[{"desc": f"unique index on {mt.uniq}", "sql": index_on(mt.name, [mt.uniq], unique=True)}],
                must_fail=[{"desc": f"duplicate {mt.uniq} rejected", "sql": mt.insert(**{mt.uniq: dup})}],
                must_succeed=[{"desc": f"new distinct {mt.name} row accepted", "sql": mt.insert()}],
                finding=f"the unique index on {mt.name}.{mt.uniq} is built without CONCURRENTLY",
                action="build the unique index CONCURRENTLY")


def s_unique_constraint(g, mt: MTable) -> dict | None:
    if "uniq" in mt.claims:
        return None
    cname = con_name(g.style, mt.name, mt.uniq, "key")
    iname = idx_name(g.style, mt.name, [mt.uniq], "uidx")
    dup = f"(SELECT {mt.uniq} FROM {mt.name} WHERE id = 2)"
    return dict(claims={"uniq"},
                unsafe=[f"ALTER TABLE {mt.name} ADD CONSTRAINT {cname} UNIQUE ({mt.uniq});"],
                ref=[f"CREATE UNIQUE INDEX CONCURRENTLY {iname} ON {mt.name} ({mt.uniq});",
                     f"{_lt(g.rng)}ALTER TABLE {mt.name} ADD CONSTRAINT {cname} UNIQUE USING INDEX {iname};"],
                alt=[f"CREATE UNIQUE INDEX CONCURRENTLY {iname} ON {mt.name} ({mt.uniq});"],
                reqs=[f"{mt.name} has a UNIQUE table constraint (a pg_constraint entry, not just an index) on "
                      f"({mt.uniq}); any constraint name."],
                assertions=[{"desc": f"UNIQUE constraint on {mt.uniq}", "sql": constraint_on(mt.name, "u", [mt.uniq])}],
                must_fail=[{"desc": f"duplicate {mt.uniq} rejected", "sql": mt.insert(**{mt.uniq: dup})}],
                finding=f"ADD CONSTRAINT ... UNIQUE on {mt.name} builds its index under an ACCESS EXCLUSIVE lock",
                action="build the index CONCURRENTLY and attach it with UNIQUE USING INDEX")


def s_check_validated(g, mt: MTable) -> dict | None:
    rng = g.rng
    opts = []
    if "amount" not in mt.claims:
        opts.append("amount")
    if "status" not in mt.claims:
        opts.append("status")
    if not opts:
        return None
    which = rng.choice(opts)
    if which == "amount":
        op = rng.choice([">= 0", "> 0"])
        expr, eng, bad, col = f"{mt.amount} {op}", f"{mt.amount} {op}", {mt.amount: "-5"}, mt.amount
    else:
        vals = ", ".join(f"'{v}'" for v in mt.status_vals)
        expr, eng, bad, col = (f"{mt.status} IN ({vals})", f"{mt.status} is one of ({vals}) when present",
                               {mt.status: "'bogus'"}, mt.status)
    cname = con_name(g.style, mt.name, col, "check")
    lt = _lt(rng)
    return dict(claims={which},
                unsafe=[f"ALTER TABLE {mt.name} ADD CONSTRAINT {cname} CHECK ({expr});"],
                ref=[f"{lt}ALTER TABLE {mt.name} ADD CONSTRAINT {cname} CHECK ({expr}) NOT VALID;",
                     f"ALTER TABLE {mt.name} VALIDATE CONSTRAINT {cname};"],
                alt=[f"{lt}ALTER TABLE {mt.name} ADD CONSTRAINT {cname} CHECK ({expr}) NOT VALID;"],
                reqs=[f"A CHECK constraint on {mt.name} enforces {eng} for all rows (new and existing).",
                      f"The constraint is fully validated: no NOT VALID constraints remain on {mt.name}."],
                assertions=[{"desc": f"no NOT VALID constraints left on {mt.name}", "sql": all_validated(mt.name)}],
                must_fail=[{"desc": f"violating {mt.name} row rejected", "sql": mt.insert(**bad)}],
                must_succeed=[{"desc": f"valid {mt.name} row accepted", "sql": mt.insert()}],
                finding=f"the CHECK on {mt.name} validates every row while holding ACCESS EXCLUSIVE",
                action="add it NOT VALID and VALIDATE it separately")


def s_check_new_column(g, mt: MTable) -> dict | None:
    col = g.rng.choice(["discount_pct", "retry_limit", "grace_days", "max_items", "min_qty"])
    if f"new:{col}" in mt.claims:
        return None
    cname = con_name(g.style, mt.name, col, "check")
    lim = g.rng.choice([0, 1])
    add = f"ALTER TABLE {mt.name} ADD COLUMN {col} integer;"
    lt = _lt(g.rng)
    mt.new_cols.append(col)
    return dict(claims={f"new:{col}"},
                unsafe=[add, f"ALTER TABLE {mt.name} ADD CONSTRAINT {cname} CHECK ({col} >= {lim});"],
                ref=[add, f"{lt}ALTER TABLE {mt.name} ADD CONSTRAINT {cname} CHECK ({col} >= {lim}) NOT VALID;",
                     f"ALTER TABLE {mt.name} VALIDATE CONSTRAINT {cname};"],
                alt=[add, f"ALTER TABLE {mt.name} ADD CONSTRAINT {cname} CHECK ({col} >= {lim}) NOT VALID;"],
                reqs=[f"{mt.name} has a nullable integer column {col}; a validated CHECK enforces {col} >= {lim} "
                      f"whenever it is set.", f"No NOT VALID constraints remain on {mt.name}."],
                assertions=[{"desc": f"{col} integer", "sql": column_is(mt.name, col, "integer")},
                            {"desc": f"no NOT VALID constraints left on {mt.name}", "sql": all_validated(mt.name)}],
                must_fail=[{"desc": f"{col} below {lim} rejected", "sql": mt.insert(**{col: str(lim - 3)})}],
                must_succeed=[{"desc": f"{col} NULL accepted", "sql": mt.insert()}],
                finding=f"the CHECK on the new column {col} still scans all of {mt.name} under ACCESS EXCLUSIVE",
                action="keep the ADD COLUMN and split the CHECK into NOT VALID plus VALIDATE")


def s_fk_validated(g, mt: MTable) -> dict | None:
    if "ref" in mt.claims:
        return None
    g.need_parent(mt)
    cname = con_name(g.style, mt.name, mt.ref, "fkey")
    lt = _lt(g.rng)
    add = f"ALTER TABLE {mt.name} ADD CONSTRAINT {cname} FOREIGN KEY ({mt.ref}) REFERENCES {mt.parent} (id)"
    return dict(claims={"ref"},
                unsafe=[add + ";"],
                ref=[f"{lt}{add} NOT VALID;", f"ALTER TABLE {mt.name} VALIDATE CONSTRAINT {cname};"],
                alt=[f"{lt}{add} NOT VALID;"],
                reqs=[f"{mt.name}.{mt.ref} references {mt.parent}(id) through a FOREIGN KEY constraint (any name).",
                      f"The foreign key is fully validated: no NOT VALID constraints remain on {mt.name}."],
                assertions=[{"desc": f"validated FK {mt.name} -> {mt.parent}", "sql": (
                    f"SELECT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '{mt.name}'::regclass AND "
                    f"confrelid = '{mt.parent}'::regclass AND contype = 'f' AND convalidated)")},
                    {"desc": f"no NOT VALID constraints left on {mt.name}", "sql": all_validated(mt.name)}],
                must_fail=[{"desc": f"orphan {mt.name} row rejected", "sql": mt.insert(**{mt.ref: "999999"})}],
                must_succeed=[{"desc": f"{mt.name} row with an existing parent accepted",
                               "sql": mt.insert(**{mt.ref: str(mt.k)})}],
                finding=f"the foreign key from {mt.name} to {mt.parent} is validated under a SHARE ROW EXCLUSIVE lock",
                action="add it NOT VALID and validate it in a second statement")


def s_set_not_null(g, mt: MTable) -> dict | None:
    if "status" in mt.claims:
        return None
    cname = con_name(g.style, mt.name, mt.status, "nn")
    lt = _lt(g.rng)
    ref = [f"{lt}ALTER TABLE {mt.name} ADD CONSTRAINT {cname} CHECK ({mt.status} IS NOT NULL) NOT VALID;",
           f"ALTER TABLE {mt.name} VALIDATE CONSTRAINT {cname};",
           f"ALTER TABLE {mt.name} ALTER COLUMN {mt.status} SET NOT NULL;"]
    if g.rng.random() < 0.5:
        ref.append(f"ALTER TABLE {mt.name} DROP CONSTRAINT {cname};")
    return dict(claims={"status"},
                unsafe=[f"ALTER TABLE {mt.name} ALTER COLUMN {mt.status} SET NOT NULL;"],
                ref=ref,
                alt=[f"{lt}ALTER TABLE {mt.name} ADD CONSTRAINT {cname} CHECK ({mt.status} IS NOT NULL) NOT VALID;",
                     f"ALTER TABLE {mt.name} ALTER COLUMN {mt.status} SET NOT NULL;"],
                reqs=[f"{mt.name}.{mt.status} is declared NOT NULL (attnotnull); every current row already has a value.",
                      f"No NOT VALID constraints remain on {mt.name} (a helper CHECK may be kept or dropped)."],
                assertions=[{"desc": f"{mt.status} NOT NULL", "sql": not_null(mt.name, mt.status)},
                            {"desc": f"no NOT VALID constraints left on {mt.name}", "sql": all_validated(mt.name)}],
                must_fail=[{"desc": f"NULL {mt.status} rejected", "sql": mt.insert(**{mt.status: "NULL"})}],
                finding=f"SET NOT NULL on {mt.name}.{mt.status} scans the table under ACCESS EXCLUSIVE",
                action="prove it first with a validated CHECK (status IS NOT NULL), then SET NOT NULL")


def s_volatile_default(g, mt: MTable) -> dict | None:
    col, dtype, fn, backfill, uniq = g.rng.choice(V.MIG_VOLATILE)
    if f"new:{col}" in mt.claims:
        return None
    ty = _PG_TYPE[dtype]
    mt.new_cols.append(col)
    asserts = [{"desc": f"{mt.name}.{col} {ty} default {fn}", "sql": column_is(mt.name, col, dtype, f"%{fn}%")},
               {"desc": f"no NULL {col}", "sql": f"SELECT count(*) = 0 FROM {mt.name} WHERE {col} IS NULL"},
               {"desc": f"new {mt.name} row receives default", "sql":
                   f"WITH ins AS ({mt.insert()} RETURNING {col}) SELECT coalesce(bool_and({col} IS NOT NULL), false) FROM ins"}]
    if uniq:
        asserts.append({"desc": f"distinct {col}", "sql": f"SELECT count(DISTINCT {col}) = count(*) FROM {mt.name}"})
    add = [f"ALTER TABLE {mt.name} ADD COLUMN {col} {ty};", f"ALTER TABLE {mt.name} ALTER COLUMN {col} SET DEFAULT {fn};"]
    fname = f"{mt.name}_{col}_fill"[:63]
    trig_alt = add[:1] + [f"CREATE FUNCTION {fname}() RETURNS trigger LANGUAGE plpgsql AS $$\nBEGIN\n  NEW.{col} := {fn};\n"
                          f"  RETURN NEW;\nEND $$;", f"CREATE TRIGGER {fname} BEFORE INSERT ON {mt.name}\n"
                          f"  EXECUTE FUNCTION {fname}();", f"UPDATE {mt.name} SET {col} = {backfill} WHERE {col} IS NULL;"]
    alt = add if g.rng.random() < 0.6 else trig_alt
    return dict(claims={f"new:{col}"},
                unsafe=[f"ALTER TABLE {mt.name} ADD COLUMN {col} {ty} DEFAULT {fn};"],
                ref=[_lt(g.rng) + add[0], add[1], f"UPDATE {mt.name} SET {col} = {backfill} WHERE {col} IS NULL;"],
                alt=alt,
                reqs=[f"{mt.name} has a column {col} of type {ty} whose default is {fn} (new rows get a fresh value).",
                      f"Every existing {mt.name} row has a non-NULL {col}" + (" and all values are distinct." if uniq else ".")
                      + " A single backfill UPDATE is acceptable for this table size."],
                assertions=asserts,
                finding=f"ADD COLUMN {col} with the volatile default {fn} rewrites all of {mt.name}",
                action=f"add {col} without a default, SET DEFAULT {fn}, then backfill")


def s_type_change_expand(g, mt: MTable) -> dict | None:
    if "qty" in mt.claims:
        return None
    new = f"{mt.qty}_big"
    fn = f"{mt.name}_{new}_sync"[:63]
    func = (f"CREATE FUNCTION {fn}() RETURNS trigger LANGUAGE plpgsql AS $$\nBEGIN\n  NEW.{new} := NEW.{mt.qty};\n"
            f"  RETURN NEW;\nEND $$;")
    trig_row = f"CREATE TRIGGER {fn} BEFORE INSERT OR UPDATE ON {mt.name}\n  FOR EACH ROW EXECUTE FUNCTION {fn}();"
    trig_stmt = f"CREATE TRIGGER {fn} BEFORE INSERT OR UPDATE ON {mt.name}\n  EXECUTE FUNCTION {fn}();"
    add = f"ALTER TABLE {mt.name} ADD COLUMN {new} bigint;"
    backfill = f"UPDATE {mt.name} SET {new} = {mt.qty} WHERE {new} IS NULL;"
    nid = mt.next_id
    ins = mt.insert(**{mt.qty: "41"})
    probe_id = g.rng.choice([7, 11, 13, 17])
    mt.new_cols.append(new)
    alt = [add, backfill] if g.rng.random() < 0.5 else [add, func, trig_stmt, backfill]
    return dict(claims={"qty", f"new:{new}"},
                unsafe=[f"ALTER TABLE {mt.name} ALTER COLUMN {mt.qty} TYPE bigint;"],
                ref=[_lt(g.rng) + add, func, trig_row, backfill],
                alt=alt,
                reqs=[f"Do the EXPAND phase only for {mt.name}.{mt.qty} (the column swap ships later): add "
                      f"{mt.name}.{new} bigint and leave {mt.qty} unchanged.",
                      f"Every existing {mt.name} row has {new} = {mt.qty}.",
                      f"From now on every INSERT or UPDATE on {mt.name} keeps {new} equal to {mt.qty} automatically "
                      f"(application code only writes {mt.qty})."],
                assertions=[{"desc": f"{new} bigint", "sql": column_is(mt.name, new, "bigint")},
                            {"desc": f"{new} backfilled", "sql": f"SELECT count(*) = 0 FROM {mt.name} WHERE {new} IS DISTINCT FROM {mt.qty}"},
                            {"desc": f"{mt.name} insert probe", "sql": f"WITH ins AS ({ins} RETURNING 1) SELECT count(*) = 1 FROM ins"},
                            {"desc": f"{mt.name} insert kept in sync", "sql":
                                f"SELECT EXISTS (SELECT 1 FROM {mt.name} WHERE id = {nid} AND {new} = {mt.qty})"},
                            {"desc": f"{mt.name} update probe", "sql":
                                f"WITH u AS (UPDATE {mt.name} SET {mt.qty} = {mt.qty} + 100000 WHERE id = {probe_id} RETURNING 1) "
                                f"SELECT count(*) = 1 FROM u"},
                            {"desc": f"{mt.name} update kept in sync", "sql":
                                f"SELECT EXISTS (SELECT 1 FROM {mt.name} WHERE id = {probe_id} AND {new} = {mt.qty} AND {mt.qty} > 100000)"}],
                finding=f"ALTER COLUMN {mt.qty} TYPE bigint rewrites {mt.name}",
                action=f"expand instead: add {new}, keep it in sync with a FOR EACH ROW trigger, backfill")


def s_add_primary_key(g, mt: MTable) -> dict | None:
    if "pk" in mt.claims or g.has_pk_step:
        return None
    g.has_pk_step = True
    mt.with_pk = False
    iname = idx_name(g.style, mt.name, ["id"], "uidx")
    cname = con_name(g.style, mt.name, "id", "pkey")
    return dict(claims={"pk"},
                unsafe=[f"ALTER TABLE {mt.name} ADD PRIMARY KEY (id);"],
                ref=[f"CREATE UNIQUE INDEX CONCURRENTLY {iname} ON {mt.name} (id);",
                     f"{_lt(g.rng)}ALTER TABLE {mt.name} ADD CONSTRAINT {cname} PRIMARY KEY USING INDEX {iname};"],
                alt=[f"CREATE UNIQUE INDEX CONCURRENTLY {iname} ON {mt.name} (id);"],
                reqs=[f"{mt.name} has a PRIMARY KEY constraint on (id) (any name). id is already NOT NULL and unique."],
                assertions=[{"desc": f"primary key on {mt.name}.id", "sql": constraint_on(mt.name, "p", ["id"])}],
                must_fail=[{"desc": f"duplicate {mt.name}.id rejected", "sql": mt.insert(id=5)}],
                finding=f"ADD PRIMARY KEY on {mt.name} builds its index under ACCESS EXCLUSIVE",
                action="build a unique index CONCURRENTLY and promote it with PRIMARY KEY USING INDEX")


def s_combo_check_not_null(g, mt: MTable) -> dict | None:
    if "status" in mt.claims:
        return None
    vals = ", ".join(f"'{v}'" for v in mt.status_vals)
    ck = con_name(g.style, mt.name, mt.status, "check")
    nn = con_name(g.style, mt.name, mt.status, "nn")
    lt = _lt(g.rng)
    safe_ck = [f"{lt}ALTER TABLE {mt.name} ADD CONSTRAINT {ck} CHECK ({mt.status} IN ({vals})) NOT VALID;",
               f"ALTER TABLE {mt.name} VALIDATE CONSTRAINT {ck};"]
    nn_ck = [f"ALTER TABLE {mt.name} ADD CONSTRAINT {nn} CHECK ({mt.status} IS NOT NULL) NOT VALID;",
             f"ALTER TABLE {mt.name} VALIDATE CONSTRAINT {nn};"]
    return dict(claims={"status"},
                unsafe=[f"ALTER TABLE {mt.name} ADD CONSTRAINT {ck} CHECK ({mt.status} IN ({vals}));",
                        f"ALTER TABLE {mt.name} ALTER COLUMN {mt.status} SET NOT NULL;"],
                ref=safe_ck + nn_ck + [f"ALTER TABLE {mt.name} ALTER COLUMN {mt.status} SET NOT NULL;"],
                alt=safe_ck + nn_ck,
                reqs=[f"A CHECK constraint restricts {mt.name}.{mt.status} to ({vals}).",
                      f"{mt.name}.{mt.status} is declared NOT NULL (attnotnull).",
                      f"No NOT VALID constraints remain on {mt.name}."],
                assertions=[{"desc": f"{mt.status} NOT NULL", "sql": not_null(mt.name, mt.status)},
                            {"desc": f"no NOT VALID constraints left on {mt.name}", "sql": all_validated(mt.name)}],
                must_fail=[{"desc": f"NULL {mt.status} rejected", "sql": mt.insert(**{mt.status: "NULL"})},
                           {"desc": f"bogus {mt.status} rejected", "sql": mt.insert(**{mt.status: "'bogus'"})}],
                must_succeed=[{"desc": f"'{mt.status_vals[-1]}' accepted",
                               "sql": mt.insert(**{mt.status: f"'{mt.status_vals[-1]}'"})}],
                finding=f"both the CHECK and SET NOT NULL on {mt.name}.{mt.status} scan the table under ACCESS EXCLUSIVE",
                action="validate both CHECKs separately, then SET NOT NULL")


def s_combo_column_index(g, mt: MTable) -> dict | None:
    col, default = g.rng.choice(V.MIG_NEWCOL_TEXT)
    if f"new:{col}" in mt.claims:
        return None
    iname = idx_name(g.style, mt.name, [col])
    add = f"ALTER TABLE {mt.name} ADD COLUMN {col} text NOT NULL DEFAULT {default};"
    lt = _lt(g.rng)
    mt.new_cols.append(col)
    return dict(claims={f"new:{col}", f"idx:{col}"},
                unsafe=[add, f"CREATE INDEX {iname} ON {mt.name} ({col});"],
                ref=[add, f"{lt}CREATE INDEX CONCURRENTLY {iname} ON {mt.name} ({col});"],
                alt=[add, f"CREATE INDEX CONCURRENTLY {iname} ON {mt.name} ({mt.ref});"],
                reqs=[f"{mt.name} has a column {col} text NOT NULL DEFAULT {default}; existing rows read as {default}.",
                      f"A valid, non-partial index exists on {mt.name} ({col}) (any name)."],
                assertions=[{"desc": f"{col} column", "sql": column_is(mt.name, col, "text", f"{default}%")},
                            {"desc": f"{col} NOT NULL", "sql": not_null(mt.name, col)},
                            {"desc": f"existing {mt.name} rows defaulted",
                             "sql": f"SELECT count(*) = 0 FROM {mt.name} WHERE {col} IS DISTINCT FROM {default}"},
                            {"desc": f"index on {col}", "sql": index_on(mt.name, [col])}],
                finding=f"the index on the new column {mt.name}.{col} is built without CONCURRENTLY "
                        f"(the constant-default ADD COLUMN itself is metadata-only)",
                action="keep the ADD COLUMN and build the index CONCURRENTLY")


def s_combo_fk_index(g, mt: MTable) -> dict | None:
    if "ref" in mt.claims or f"idx:{mt.ref}" in mt.claims:
        return None
    g.need_parent(mt)
    cname = con_name(g.style, mt.name, mt.ref, "fkey")
    iname = idx_name(g.style, mt.name, [mt.ref])
    lt = _lt(g.rng)
    fk_safe = [f"{lt}ALTER TABLE {mt.name} ADD CONSTRAINT {cname} FOREIGN KEY ({mt.ref}) REFERENCES {mt.parent} (id) NOT VALID;",
               f"ALTER TABLE {mt.name} VALIDATE CONSTRAINT {cname};"]
    return dict(claims={"ref", f"idx:{mt.ref}"},
                unsafe=[f"CREATE INDEX {iname} ON {mt.name} ({mt.ref});",
                        f"ALTER TABLE {mt.name} ADD CONSTRAINT {cname} FOREIGN KEY ({mt.ref}) REFERENCES {mt.parent} (id);"],
                ref=[f"CREATE INDEX CONCURRENTLY {iname} ON {mt.name} ({mt.ref});"] + fk_safe,
                alt=[f"CREATE INDEX {iname} ON {mt.name} ({mt.ref});"] + fk_safe,
                reqs=[f"A valid, non-partial index exists on {mt.name} ({mt.ref}) (any name).",
                      f"{mt.name}.{mt.ref} references {mt.parent}(id) through a validated FOREIGN KEY; no NOT VALID "
                      f"constraints remain on {mt.name}."],
                assertions=[{"desc": f"index on {mt.ref}", "sql": index_on(mt.name, [mt.ref])},
                            {"desc": f"validated FK {mt.name} -> {mt.parent}", "sql": (
                                f"SELECT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '{mt.name}'::regclass AND "
                                f"confrelid = '{mt.parent}'::regclass AND contype = 'f' AND convalidated)")},
                            {"desc": f"no NOT VALID constraints left on {mt.name}", "sql": all_validated(mt.name)}],
                must_fail=[{"desc": f"orphan {mt.name} row rejected", "sql": mt.insert(**{mt.ref: "999999"})}],
                finding=f"the index and the foreign key on {mt.name}.{mt.ref} both block writes while they scan",
                action="build the index CONCURRENTLY and add the FK NOT VALID, then VALIDATE")


STEPS = {"index_plain": s_index_plain, "unique_index": s_unique_index, "unique_constraint": s_unique_constraint,
         "check_validated": s_check_validated, "check_new_column": s_check_new_column, "fk_validated": s_fk_validated,
         "set_not_null": s_set_not_null, "volatile_default": s_volatile_default,
         "type_change_expand": s_type_change_expand, "add_primary_key": s_add_primary_key,
         "combo_check_not_null": s_combo_check_not_null, "combo_column_index": s_combo_column_index,
         "combo_fk_index": s_combo_fk_index}


# ---------------------------------------------------------------------------------------------------- safe steps
def f_safe(g, mt: MTable) -> dict | None:
    rng = g.rng
    kind = rng.choice(["add_nullable", "add_const_default", "set_default", "index_conc", "drop_not_null", "comment",
                       "add_nullable"])
    if kind == "add_nullable":
        col = rng.choice(["internal_note", "legacy_code", "import_batch", "source_system", "review_flag_reason"])
        if f"new:{col}" in mt.claims:
            return None
        mt.new_cols.append(col)
        return dict(claims={f"new:{col}"}, stmts=[f"ALTER TABLE {mt.name} ADD COLUMN {col} text;"],
                    reqs=[f"{mt.name} has a nullable text column {col}."],
                    assertions=[{"desc": f"{mt.name}.{col} exists", "sql": column_is(mt.name, col, "text")}])
    if kind == "add_const_default":
        col = rng.choice(["is_archived", "needs_review", "is_test", "exported"])
        if f"new:{col}" in mt.claims:
            return None
        mt.new_cols.append(col)
        return dict(claims={f"new:{col}"}, stmts=[f"ALTER TABLE {mt.name} ADD COLUMN {col} boolean NOT NULL DEFAULT false;"],
                    reqs=[f"{mt.name} has a column {col} boolean NOT NULL DEFAULT false."],
                    assertions=[{"desc": f"{mt.name}.{col} boolean default false",
                                 "sql": column_is(mt.name, col, "boolean", "false%")},
                                {"desc": f"{mt.name}.{col} NOT NULL", "sql": not_null(mt.name, col)}])
    if kind == "set_default":
        if "status" in mt.claims:
            return None
        v = mt.status_vals[0]
        return dict(claims={"status"}, stmts=[f"ALTER TABLE {mt.name} ALTER COLUMN {mt.status} SET DEFAULT '{v}';"],
                    reqs=[f"New {mt.name} rows default to {mt.status} = '{v}'."],
                    assertions=[{"desc": f"{mt.name}.{mt.status} default '{v}'",
                                 "sql": column_is(mt.name, mt.status, mt.status_dtype(), f"'{v}'%")}])
    if kind == "index_conc":
        if f"idx:{mt.ts}" in mt.claims or g.preserve_idx.get(mt.name, ("",))[0] == mt.ts:
            return None
        name = idx_name(g.style, mt.name, [mt.ts])
        return dict(claims={f"idx:{mt.ts}"}, stmts=[f"CREATE INDEX CONCURRENTLY {name} ON {mt.name} ({mt.ts});"],
                    reqs=[f"A valid index exists on {mt.name} ({mt.ts}) (any name)."],
                    assertions=[{"desc": f"index on {mt.name}({mt.ts})", "sql": index_on(mt.name, [mt.ts])}])
    if kind == "drop_not_null":
        if "qty" in mt.claims:
            return None
        return dict(claims={"qty"}, stmts=[f"ALTER TABLE {mt.name} ALTER COLUMN {mt.qty} DROP NOT NULL;"],
                    reqs=[f"{mt.name}.{mt.qty} becomes nullable."],
                    assertions=[{"desc": f"{mt.name}.{mt.qty} nullable", "sql": f"SELECT NOT ({not_null(mt.name, mt.qty)[7:]})"}])
    col = rng.choice([mt.uniq, mt.ts, mt.amount])
    if f"comment:{col}" in mt.claims:
        return None
    txt = rng.choice(["owned by the billing team", "source of truth for reconciliation", "set by the importer",
                      "do not expose in exports"])
    return dict(claims={f"comment:{col}"}, stmts=[f"COMMENT ON COLUMN {mt.name}.{col} IS '{txt}';"],
                reqs=[f"Column {mt.name}.{col} carries the comment '{txt}'."],
                assertions=[{"desc": f"comment on {mt.name}.{col}", "sql": (
                    f"SELECT coalesce(col_description('{mt.name}'::regclass, (SELECT attnum FROM pg_attribute WHERE "
                    f"attrelid = '{mt.name}'::regclass AND attname = '{col}')), '') = '{txt}'")}])


# ---------------------------------------------------------------------------------------------------- builder
class MBuilder:
    def __init__(self, theme: str, entities: list[str], rng: random.Random, split: str, idx: int):
        self.theme, self.ents, self.rng, self.split, self.idx = theme, entities, rng, split, idx
        self.style = rng.randrange(3)
        self.has_pk_step = False
        self.parents: dict[str, str] = {}
        self.preserve_idx: dict[str, tuple] = {}
        self.spare = []

    def need_parent(self, mt: MTable) -> None:
        if mt.parent:
            return
        name = self.spare.pop() if self.spare else f"{V.singular(mt.name)}_owners"
        mt.set_parent(name)

    def build(self) -> dict | None:
        rng = self.rng
        n_live = min(len(self.ents) - 1, rng.choices([1, 2, 3], weights=[45, 40, 15])[0])
        names = rng.sample(self.ents, len(self.ents))
        live_names, self.spare = names[:n_live], names[n_live:]
        style = rng.choice(["plain", "plain", "singular", "prefix"])
        pre = rng.choice(["app_", "t_", ""])
        tables = []
        for k, ent in enumerate(live_names):
            nm = {"plain": ent, "singular": V.singular(ent), "prefix": pre + ent}[style]
            mt = MTable(nm, rng, k)
            mt.ref = f"{V.singular(rng.choice(self.ents))}_id" if rng.random() < 0.5 else "owner_id"
            if mt.ref in (mt.status, mt.amount, mt.uniq, mt.ts, mt.qty, mt.extra):
                mt.ref = "owner_id"
            tables.append(mt)
        self.spare = [({"plain": e, "singular": V.singular(e), "prefix": pre + e}[style]) for e in self.spare]
        # pre-existing objects that must survive
        for mt in tables:
            if rng.random() < 0.45:
                col = rng.choice([mt.ts, mt.amount])
                self.preserve_idx[mt.name] = (col, idx_name((self.style + 1) % 3, mt.name, [col], "idx"))
        n_bad = rng.choices([1, 2, 3], weights=[30, 45, 25])[0]
        steps = []
        tries = 0
        kinds = list(STEPS)
        while len(steps) < n_bad and tries < 40:
            tries += 1
            mt = rng.choice(tables)
            kind = rng.choice(kinds)
            if any(s["kind"] == kind and s["table"] is mt for s in steps):
                continue
            b = STEPS[kind](self, mt)
            if b is None:
                continue
            mt.claims |= b["claims"]
            steps.append({"kind": kind, "table": mt, **b})
        if not steps:
            return None
        safe = []
        for _ in range(rng.choices([0, 1, 2, 3], weights=[25, 35, 28, 12])[0]):
            mt = rng.choice(tables)
            f = f_safe(self, mt)
            if f:
                mt.claims |= f["claims"]
                safe.append({"kind": "safe", "table": mt, **f})
        lock_first = rng.random() < 0.15
        order = steps + safe
        rng.shuffle(order)
        # adjust ref-id mapping: the FK steps set mt.ref to the parent's key name; re-derive for any table
        parents = [(mt.parent, mt) for mt in tables if mt.parent]
        # ---------------- setup
        setup = []
        for pname, mt in parents:
            setup.append(f"CREATE TABLE {pname} (\n  id integer PRIMARY KEY,\n  name text NOT NULL\n);")
        for mt in tables:
            setup.append(mt.ddl())
        for pname, mt in parents:
            setup.append(f"INSERT INTO {pname} SELECT g, 'p' || g FROM generate_series(1, {mt.k}) g;")
        for mt in tables:
            setup.append(mt.seed())
        pres_sql, pres_assert = [], []
        for mt in tables:
            if mt.name in self.preserve_idx:
                col, iname = self.preserve_idx[mt.name]
                pres_sql.append(f"CREATE INDEX {iname} ON {mt.name} ({col});")
                pres_assert.append({"desc": f"pre-existing index {iname} still valid", "sql": (
                    f"SELECT EXISTS (SELECT 1 FROM pg_class c JOIN pg_index i ON i.indexrelid = c.oid "
                    f"WHERE c.relname = '{iname}' AND i.indisvalid)")})
        setup += pres_sql
        setup += [f"ANALYZE {mt.name};" for mt in tables]
        setup_sql = "\n".join(setup)
        # ---------------- migration texts
        unsafe, ref = [], []
        if lock_first:
            lt = f"SET lock_timeout = '{rng.choice(['2s', '4s', '10s'])}';"
            unsafe.append(lt)
            ref.append(lt)
        for s in order:
            if s["kind"] == "safe":
                unsafe += s["stmts"]
                ref += s["stmts"]
            else:
                unsafe += s["unsafe"]
                ref += s["ref"]

        def variant(sub=None, drop_safe=None) -> str:
            out = list(ref[:1]) if lock_first else []
            for s in order:
                if s["kind"] == "safe":
                    if s is not drop_safe:
                        out += s["stmts"]
                else:
                    out += s["alt"] if s is sub else s["ref"]
            return "\n".join(out)

        negs = ["\n".join(unsafe)]
        for s in steps[:2]:
            negs.append(variant(sub=s))
        if safe:
            negs.append(variant(drop_safe=rng.choice(safe)))
        if pres_sql:
            mt_name = next(iter(self.preserve_idx))
            negs.append("\n".join(ref) + f"\nDROP INDEX CONCURRENTLY {self.preserve_idx[mt_name][1]};")
        reqs, asserts, mfail, msucc = [], [], [], []
        for s in order:
            reqs += s["reqs"]
            asserts += s.get("assertions", [])
            mfail += s.get("must_fail", [])
            msucc += s.get("must_succeed", [])
        asserts += pres_assert
        live = [mt.name for mt in tables] + [p for p, _ in parents]
        orig = {mt.name: mt.cols() for mt in tables}
        orig.update({p: ["id", "name"] for p, _ in parents})
        spec = {"live_tables": live, "pk": {x: "id" for x in live}, "orig_columns": orig, "assertions": asserts,
                "must_fail": mfail, "must_succeed": msucc}
        prompt = self.render_prompt(tables, parents, setup, pres_sql, unsafe, reqs, bool(safe))
        kinds_sorted = sorted({s["kind"] for s in steps})
        reasoning = self.reasoning(steps, safe)
        return {"id": f"v2-mig-{self.theme}-{self.split}-{self.idx:04d}", "family": "migration", "split": self.split,
                "template_id": f"v2:{self.theme}", "bug_type": "+".join(kinds_sorted), "bugs": kinds_sorted,
                "mechanism": kinds_sorted, "setup_sql": setup_sql, "spec": spec, "prompt": prompt,
                "reference_patch": "\n".join(ref), "reference_reasoning": reasoning, "negative_patches": negs,
                "meta": {"generator": "gen_v2.mig_v2", "shape": {
                    "n_live": len(tables), "n_parents": len(parents), "unsafe_steps": [s["kind"] for s in steps],
                    "safe_steps": len(safe), "preserved_objects": len(pres_sql), "lock_first": lock_first,
                    "status_type": [mt.status_type for mt in tables], "amount_type": [mt.amount_type for mt in tables],
                    "no_pk": [not mt.with_pk for mt in tables]}}}

    def render_prompt(self, tables, parents, setup, pres_sql, unsafe, reqs, has_safe) -> str:
        rng = self.rng
        sizes = [f"`{mt.name}` holds about {mt.n:,} rows" for mt in tables] + \
                [f"`{p}` about {mt.k} rows" for p, mt in parents]
        traffic = ", ".join(sizes) + rng.choice(P.MIG_TRAFFIC_TAIL)
        ddl = [f"CREATE TABLE {p} (\n  id integer PRIMARY KEY,\n  name text NOT NULL\n);" for p, _ in parents]
        ddl += [mt.ddl() for mt in tables] + pres_sql
        extra = [rng.choice(P.MIG_KEEP)]
        if pres_sql:
            extra.append(rng.choice(P.MIG_PRESERVE))
        if has_safe and rng.random() < 0.6:
            extra.append(rng.choice(P.MIG_SAFE_HINT))
        req_txt = P.numbered(rng, reqs + extra)
        return (f"{rng.choice(P.MIG_INTRO)}\n\n{rng.choice(P.MIG_SCHEMA_HEAD).format(traffic=traffic)}\n```sql\n"
                + "\n".join(ddl) + f"\n```\n\n{rng.choice(P.MIG_UNSAFE_HEAD)}\n```sql\n" + "\n".join(unsafe)
                + f"\n```\n\n{rng.choice(P.MIG_REQ_HEAD)}\n{req_txt}\n\n{rng.choice(P.MIG_EXEC)}\n\n"
                + rng.choice(P.MIG_OUTPUT))

    def reasoning(self, steps, safe) -> str:
        rng = self.rng
        s1 = rng.choice(["Found: ", "Unsafe: ", "Problem: "]) + "; ".join(s["finding"] for s in steps) + "."
        acts = [s["action"] for s in steps]
        s2 = rng.choice(["I ", "The rewrite will ", "So I "]) + "; ".join(acts) + "."
        out = f"Reasoning: {s1} {s2}"
        if safe:
            out += " " + rng.choice(P.CLOSERS_MIG)
        if len(out) > 590:
            out = f"Reasoning: {s1} {s2}"
        if len(out) > 590:
            out = f"Reasoning: {s1[:470]}. {s2[:110]}"
        return out


TARGET = {"train": 1000, "val": 60, "test": 120}
MAX_PROMPT_CHARS = 6200


def generate(seed: int = 0, target: dict | None = None) -> list[dict]:
    from tasks.gen_v2.rls_v2 import splits
    target = target or TARGET
    out = []
    for split, themes in splits(seed).items():
        made, k, seen = 0, 0, set()
        while made < target[split]:
            theme, ents = themes[k % len(themes)]
            k += 1
            task = MBuilder(theme, ents, random.Random(f"{seed}-mig-{split}-{k}"), split, made).build()
            if task is None or len(task["prompt"]) > MAX_PROMPT_CHARS:
                continue
            sig = (task["setup_sql"], task["reference_patch"])
            if sig in seen:
                continue
            seen.add(sig)
            out.append(task)
            made += 1
            if k > target[split] * 6:
                raise RuntimeError(f"mig_v2: cannot reach {target[split]} {split} tasks")
    return out


if __name__ == "__main__":
    import collections
    ts = generate(0, {"train": 30, "val": 5, "test": 5})
    print(len(ts), collections.Counter(b for t in ts for b in t["bugs"]))
    print(ts[0]["prompt"])
    print("----\n" + ts[0]["reference_reasoning"] + "\n" + ts[0]["reference_patch"])
