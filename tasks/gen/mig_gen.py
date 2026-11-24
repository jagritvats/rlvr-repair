"""Zero-downtime migration task generator (Sub-Task 1, family "migration").

Each task gives the model a live, populated schema plus an UNSAFE migration and
asks for a replacement that reaches the stated end state without holding a
write-blocking lock during O(table) work (see tasks/pg_rls_migrations.py).

Diversity comes from 22 domain templates (table/column names, types, value
sets, row counts) x 12 unsafe-pattern families with per-task parameter draws.
Splits are by template: val/test templates never appear in train.

All assertions are written to return exactly one row (EXISTS / aggregates), so
a missing object reads as False instead of an empty result.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

# ----------------------------------------------------------------------------
# templates
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Tpl:
    tid: str
    table: str
    parent: str            # parent table name (FK patterns)
    ref: str               # int FK-like column -> parent.id
    status: str            # nullable text status column (no NULLs in data)
    status_vals: tuple     # allowed values; data uses all but the last
    amount: str            # numeric/integer column, always > 0 in data
    amount_type: str
    uniq: str              # unique text column
    uniq_prefix: str
    ts: str                # timestamptz NOT NULL
    qty: str               # int NOT NULL (type-change target)
    extra: str             # optional nullable text column ('' = none)
    split: str


def _t(tid, table, parent, ref, status, vals, amount, atype, uniq, prefix, ts, qty, extra, split):
    return Tpl(tid, table, parent, ref, status, tuple(vals), amount, atype, uniq, prefix, ts, qty, extra, split)


TEMPLATES: list[Tpl] = [
    # ---- train (13)
    _t("orders", "orders", "customers", "customer_id", "status", ["pending", "paid", "shipped", "cancelled"],
       "total", "numeric(10,2)", "order_ref", "ORD-", "placed_at", "item_count", "notes", "train"),
    _t("payments", "payments", "accounts", "account_id", "state", ["authorized", "captured", "refunded"],
       "amount_cents", "integer", "payment_ref", "PAY-", "paid_at", "attempts", "", "train"),
    _t("invoices", "invoices", "clients", "client_id", "status", ["draft", "sent", "paid", "void"],
       "amount_due", "numeric(12,2)", "invoice_no", "INV-", "issued_at", "line_count", "memo", "train"),
    _t("shipments", "shipments", "carriers", "carrier_id", "stage", ["label_created", "in_transit", "delivered", "lost"],
       "weight_grams", "integer", "tracking_code", "TRK", "shipped_at", "parcel_count", "", "train"),
    _t("subscriptions", "recurring_charges", "plans", "plan_id", "status", ["trialing", "active", "past_due", "canceled"],
       "monthly_fee", "numeric(8,2)", "external_id", "sub_", "started_at", "seats", "coupon", "train"),
    _t("tickets", "support_tickets", "agents", "agent_id", "state", ["open", "pending", "solved", "spam"],
       "priority_score", "integer", "ticket_key", "SUP-", "opened_at", "reopen_count", "", "train"),
    _t("bookings", "bookings", "hotels", "hotel_id", "status", ["held", "confirmed", "checked_in", "no_show"],
       "nightly_rate", "numeric(9,2)", "confirmation_code", "BK", "check_in_at", "nights", "guest_note", "train"),
    _t("reviews", "product_reviews", "products", "product_id", "moderation", ["queued", "approved", "rejected"],
       "helpful_votes", "integer", "review_key", "rv-", "posted_at", "rating", "", "train"),
    _t("enrollments", "enrollments", "courses", "course_id", "phase", ["applied", "enrolled", "completed", "withdrawn"],
       "tuition", "numeric(10,2)", "enrollment_code", "ENR", "enrolled_at", "credits", "advisor", "train"),
    _t("deliveries", "deliveries", "drivers", "driver_id", "status", ["assigned", "picked_up", "dropped_off", "failed"],
       "distance_m", "integer", "delivery_ref", "DLV-", "dispatched_at", "stops", "", "train"),
    _t("transactions", "wallet_transactions", "wallets", "wallet_id", "kind", ["deposit", "withdrawal", "transfer", "fee"],
       "amount", "numeric(14,2)", "tx_hash", "0x", "booked_at", "confirmations", "description", "train"),
    _t("listings", "listings", "sellers", "seller_id", "visibility", ["draft", "live", "paused", "removed"],
       "price", "numeric(10,2)", "listing_slug", "lst-", "listed_at", "stock", "", "train"),
    _t("claims", "warranty_claims", "warranties", "warranty_id", "status", ["filed", "reviewing", "approved", "denied"],
       "claimed_amount", "numeric(12,2)", "claim_number", "CLM", "filed_at", "document_count", "adjuster", "train"),
    # ---- val (3)
    _t("rentals", "rentals", "vehicles", "vehicle_id", "status", ["reserved", "on_rent", "returned", "damaged"],
       "daily_rate", "numeric(8,2)", "rental_code", "RNT", "pickup_at", "days", "", "val"),
    _t("donations", "donations", "fundraisers", "fundraiser_id", "state", ["pledged", "received", "refunded"],
       "gift_cents", "integer", "receipt_no", "DON-", "donated_at", "installments", "dedication", "val"),
    _t("prescriptions", "prescriptions", "doctors", "doctor_id", "status", ["issued", "filled", "expired", "revoked"],
       "dosage_mg", "integer", "rx_number", "RX", "issued_at", "refills", "", "val"),
    # ---- test (6)
    _t("work_orders", "work_orders", "technicians", "technician_id", "stage", ["scheduled", "en_route", "done", "aborted"],
       "labor_minutes", "integer", "wo_number", "WO-", "scheduled_at", "parts_used", "site_note", "test"),
    _t("bids", "auction_bids", "auctions", "auction_id", "outcome", ["leading", "outbid", "won", "retracted"],
       "bid_amount", "numeric(12,2)", "bid_token", "bid_", "placed_at", "bid_round", "", "test"),
    _t("loans", "loans", "borrowers", "borrower_id", "status", ["applied", "approved", "disbursed", "defaulted"],
       "principal", "numeric(14,2)", "loan_number", "LN", "applied_at", "term_months", "officer", "test"),
    _t("parcels", "parcels", "depots", "depot_id", "scan_state", ["received", "sorted", "loaded", "returned"],
       "volume_cm3", "integer", "barcode", "PCL", "scanned_at", "piece_count", "", "test"),
    _t("memberships", "gym_memberships", "gyms", "gym_id", "status", ["active", "frozen", "expired", "banned"],
       "monthly_dues", "numeric(7,2)", "member_card", "GM", "joined_at", "visits", "referrer", "test"),
    _t("telemetry", "telemetry_readings", "devices", "device_id", "quality", ["good", "suspect", "bad"],
       "reading_value", "numeric(12,4)", "reading_uid", "tl-", "recorded_at", "sample_count", "", "test"),
]

PATTERNS = [
    "index_plain", "unique_index", "unique_constraint", "check_validated", "fk_validated",
    "set_not_null", "volatile_default", "type_change_expand", "add_primary_key",
    "combo_check_not_null", "combo_column_index", "combo_fk_index",
]

# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------


def _cols_sql(cols: list[str], arr_name: str = "k") -> str:
    return "ARRAY[" + ",".join(f"'{c}'" for c in cols) + "]::name[]"


def index_on(table: str, cols: list[str], unique: bool = False) -> str:
    uq = " AND i.indisunique" if unique else ""
    return (f"SELECT EXISTS (SELECT 1 FROM pg_index i WHERE i.indrelid = '{table}'::regclass AND i.indisvalid{uq} "
            f"AND i.indpred IS NULL AND (SELECT array_agg(a.attname ORDER BY k.ord) FROM unnest(i.indkey::int2[]) "
            f"WITH ORDINALITY k(attnum, ord) JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.attnum) "
            f"= {_cols_sql(cols)})")


def constraint_on(table: str, contype: str, cols: list[str]) -> str:
    return (f"SELECT EXISTS (SELECT 1 FROM pg_constraint c WHERE c.conrelid = '{table}'::regclass "
            f"AND c.contype = '{contype}' AND c.convalidated AND (SELECT array_agg(a.attname ORDER BY k.ord) "
            f"FROM unnest(c.conkey) WITH ORDINALITY k(attnum, ord) JOIN pg_attribute a "
            f"ON a.attrelid = c.conrelid AND a.attnum = k.attnum) = {_cols_sql(cols)})")


def all_validated(table: str) -> str:
    return f"SELECT NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '{table}'::regclass AND NOT convalidated)"


def not_null(table: str, col: str) -> str:
    return (f"SELECT coalesce((SELECT attnotnull FROM pg_attribute WHERE attrelid = '{table}'::regclass "
            f"AND attname = '{col}' AND NOT attisdropped), false)")


def column_is(table: str, col: str, data_type: str, default_like: str | None = None) -> str:
    d = (" AND column_default LIKE '" + default_like.replace("'", "''") + "'") if default_like else ""
    return (f"SELECT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_schema = 'public' "
            f"AND table_name = '{table}' AND column_name = '{col}' AND data_type = '{data_type}'{d})")


class Ctx:
    """Per-task instantiation of a template (row counts, parent size, insert builder)."""

    def __init__(self, t: Tpl, rng: random.Random, with_parent: bool, with_pk: bool = True):
        self.t, self.rng = t, rng
        self.n = rng.choice([1000, 1200, 1500, 1800, 2000, 2400, 3000])
        self.k = rng.choice([20, 25, 40, 50, 64])
        self.with_parent, self.with_pk = with_parent, with_pk
        self.next_id = 9_000_001

    # ---- DDL / seed
    def ddl(self) -> str:
        t = self.t
        lines = [f"  id bigint {'PRIMARY KEY' if self.with_pk else 'NOT NULL'}",
                 f"  {t.ref} integer NOT NULL",
                 f"  {t.status} text",
                 f"  {t.amount} {t.amount_type} NOT NULL",
                 f"  {t.uniq} text NOT NULL",
                 f"  {t.ts} timestamptz NOT NULL DEFAULT now()",
                 f"  {t.qty} integer NOT NULL"]
        if t.extra:
            lines.append(f"  {t.extra} text")
        out = ""
        if self.with_parent:
            out += f"CREATE TABLE {t.parent} (\n  id integer PRIMARY KEY,\n  name text NOT NULL\n);\n"
        out += f"CREATE TABLE {t.table} (\n" + ",\n".join(lines) + "\n);"
        return out

    def seed(self) -> str:
        t = self.t
        used = t.status_vals[:-1]
        case = "CASE g % {n} {w} END".format(
            n=len(used), w=" ".join(f"WHEN {i} THEN '{v}'" for i, v in enumerate(used)))
        amt = "((g % 997) + 1) / 10.0" if t.amount_type.startswith("numeric") else "(g % 5000) + 1"
        cols = ["id", t.ref, t.status, t.amount, t.uniq, t.ts, t.qty] + ([t.extra] if t.extra else [])
        vals = ["g", f"(g % {self.k}) + 1", case, amt, f"'{t.uniq_prefix}' || lpad(g::text, 7, '0')",
                "'2026-01-01'::timestamptz + g * interval '1 minute'", "(g % 50) + 1"]
        if t.extra:
            vals.append("CASE WHEN g % 3 = 0 THEN NULL ELSE 'n' || g END")
        s = ""
        if self.with_parent:
            s += (f"INSERT INTO {t.parent} SELECT g, 'p' || g FROM generate_series(1, {self.k}) g;\n")
        s += (f"INSERT INTO {t.table} ({', '.join(cols)}) SELECT {', '.join(vals)} "
              f"FROM generate_series(1, {self.n}) g;")
        return s

    def setup(self) -> str:
        return self.ddl() + "\n" + self.seed() + f"\nANALYZE {self.t.table};"

    # ---- spec scaffolding
    def orig_columns(self) -> dict:
        t = self.t
        cols = ["id", t.ref, t.status, t.amount, t.uniq, t.ts, t.qty] + ([t.extra] if t.extra else [])
        d = {t.table: cols}
        if self.with_parent:
            d[t.parent] = ["id", "name"]
        return d

    def spec(self, **kw) -> dict:
        t = self.t
        live = [t.table] + ([t.parent] if self.with_parent else [])
        return {"live_tables": live, "pk": {x: "id" for x in live}, "orig_columns": self.orig_columns(),
                "assertions": kw.get("assertions", []), "must_fail": kw.get("must_fail", []),
                "must_succeed": kw.get("must_succeed", [])}

    def insert(self, **over) -> str:
        """INSERT of one new valid row, with column overrides as SQL literals."""
        t = self.t
        nid = over.pop("id", None) or self.next_id
        self.next_id += 1
        row = {"id": str(nid), t.ref: "1", t.status: f"'{t.status_vals[0]}'", t.amount: "10",
               t.uniq: f"'{t.uniq_prefix}new{nid}'", t.qty: "3"}
        row.update(over)
        return f"INSERT INTO {t.table} ({', '.join(row)}) VALUES ({', '.join(row.values())})"


def _idx_name(table: str, cols: list[str], suffix: str = "idx") -> str:
    return f"{table}_{'_'.join(cols)}_{suffix}"[:63]


def _lt(rng: random.Random) -> str:
    return rng.choice(["", "SET lock_timeout = '3s';\n", "SET lock_timeout = '5s';\n"])


# ----------------------------------------------------------------------------
# pattern builders: return dict(setup, spec, unsafe, reference, negatives, reqs)
# ----------------------------------------------------------------------------


def p_index_plain(c: Ctx) -> dict:
    t, rng = c.t, c.rng
    choices = [[t.ref], [t.ts], [t.ref, t.ts], [t.status], [t.ref, t.status]]
    cols = rng.choice(choices)
    wrong = rng.choice([x for x in choices if x != cols and x[0] != cols[0]])
    name = _idx_name(t.table, cols)
    clist = ", ".join(cols)
    return dict(
        with_parent=False,
        unsafe=f"CREATE INDEX {name} ON {t.table} ({clist});",
        reference=f"{_lt(rng)}CREATE INDEX CONCURRENTLY {name} ON {t.table} ({clist});",
        negatives=[f"CREATE INDEX CONCURRENTLY {name} ON {t.table} ({', '.join(wrong)});"],
        reqs=[f"A valid, non-partial b-tree index exists on {t.table} ({clist}) with columns in exactly that order "
              f"(any index name)."],
        assertions=[{"desc": f"index on {t.table}({clist})", "sql": index_on(t.table, cols)}],
    )


def p_unique_index(c: Ctx) -> dict:
    t, rng = c.t, c.rng
    name = _idx_name(t.table, [t.uniq], "key")
    dup = f"(SELECT {t.uniq} FROM {t.table} WHERE id = 1)"
    return dict(
        with_parent=False,
        unsafe=f"CREATE UNIQUE INDEX {name} ON {t.table} ({t.uniq});",
        reference=f"{_lt(rng)}CREATE UNIQUE INDEX CONCURRENTLY {name} ON {t.table} ({t.uniq});",
        negatives=[f"CREATE INDEX CONCURRENTLY {name} ON {t.table} ({t.uniq});"],
        reqs=[f"A valid unique index exists on {t.table} ({t.uniq}) (any name); duplicate {t.uniq} values are rejected."],
        assertions=[{"desc": f"unique index on {t.uniq}", "sql": index_on(t.table, [t.uniq], unique=True)}],
        must_fail=[{"desc": f"duplicate {t.uniq} rejected", "sql": c.insert(**{t.uniq: dup})}],
        must_succeed=[{"desc": "new distinct row accepted", "sql": c.insert()}],
    )


def p_unique_constraint(c: Ctx) -> dict:
    t, rng = c.t, c.rng
    cname = f"{t.table}_{t.uniq}_key"[:63]
    iname = f"{t.table}_{t.uniq}_uidx"[:63]
    dup = f"(SELECT {t.uniq} FROM {t.table} WHERE id = 2)"
    return dict(
        with_parent=False,
        unsafe=f"ALTER TABLE {t.table} ADD CONSTRAINT {cname} UNIQUE ({t.uniq});",
        reference=(f"CREATE UNIQUE INDEX CONCURRENTLY {iname} ON {t.table} ({t.uniq});\n{_lt(rng)}"
                   f"ALTER TABLE {t.table} ADD CONSTRAINT {cname} UNIQUE USING INDEX {iname};"),
        negatives=[f"CREATE UNIQUE INDEX CONCURRENTLY {iname} ON {t.table} ({t.uniq});"],
        reqs=[f"{t.table} has a UNIQUE table constraint (a pg_constraint entry, not just an index) on ({t.uniq}); "
              f"any constraint name."],
        assertions=[{"desc": f"UNIQUE constraint on {t.uniq}", "sql": constraint_on(t.table, "u", [t.uniq])}],
        must_fail=[{"desc": f"duplicate {t.uniq} rejected", "sql": c.insert(**{t.uniq: dup})}],
    )


def _check_expr(c: Ctx) -> tuple[str, str, dict]:
    """(expression, english, violating-override)."""
    t, rng = c.t, c.rng
    if rng.random() < 0.5:
        op = rng.choice([">= 0", "> 0"])
        return f"{t.amount} {op}", f"{t.amount} {op}", {t.amount: "-5"}
    vals = ", ".join(f"'{v}'" for v in t.status_vals)
    return f"{t.status} IN ({vals})", f"{t.status} is one of ({vals}) when present", {t.status: "'bogus'"}


def p_check_validated(c: Ctx) -> dict:
    t, rng = c.t, c.rng
    expr, eng, bad = _check_expr(c)
    cname = f"{t.table}_{expr.split()[0]}_check"[:63]
    lt = _lt(rng)
    return dict(
        with_parent=False,
        unsafe=f"ALTER TABLE {t.table} ADD CONSTRAINT {cname} CHECK ({expr});",
        reference=(f"{lt}ALTER TABLE {t.table} ADD CONSTRAINT {cname} CHECK ({expr}) NOT VALID;\n"
                   f"ALTER TABLE {t.table} VALIDATE CONSTRAINT {cname};"),
        negatives=[f"{lt}ALTER TABLE {t.table} ADD CONSTRAINT {cname} CHECK ({expr}) NOT VALID;"],
        reqs=[f"A CHECK constraint enforces {eng} for all rows (new and existing).",
              f"The constraint is fully validated: no NOT VALID constraints remain on {t.table}."],
        assertions=[{"desc": "no NOT VALID constraints left", "sql": all_validated(t.table)}],
        must_fail=[{"desc": "violating row rejected", "sql": c.insert(**bad)}],
        must_succeed=[{"desc": "valid row accepted", "sql": c.insert()}],
    )


def p_fk_validated(c: Ctx) -> dict:
    t, rng = c.t, c.rng
    cname = f"{t.table}_{t.ref}_fkey"[:63]
    lt = _lt(rng)
    return dict(
        with_parent=True,
        unsafe=f"ALTER TABLE {t.table} ADD CONSTRAINT {cname} FOREIGN KEY ({t.ref}) REFERENCES {t.parent} (id);",
        reference=(f"{lt}ALTER TABLE {t.table} ADD CONSTRAINT {cname} FOREIGN KEY ({t.ref}) "
                   f"REFERENCES {t.parent} (id) NOT VALID;\nALTER TABLE {t.table} VALIDATE CONSTRAINT {cname};"),
        negatives=[f"{lt}ALTER TABLE {t.table} ADD CONSTRAINT {cname} FOREIGN KEY ({t.ref}) "
                   f"REFERENCES {t.parent} (id) NOT VALID;"],
        reqs=[f"{t.table}.{t.ref} references {t.parent}(id) through a FOREIGN KEY constraint (any name).",
              f"The foreign key is fully validated: no NOT VALID constraints remain on {t.table}."],
        assertions=[{"desc": "validated FK", "sql": (
            f"SELECT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '{t.table}'::regclass AND "
            f"confrelid = '{t.parent}'::regclass AND contype = 'f' AND convalidated)")},
            {"desc": "no NOT VALID constraints left", "sql": all_validated(t.table)}],
        must_fail=[{"desc": "orphan row rejected", "sql": c.insert(**{t.ref: "999999"})}],
        must_succeed=[{"desc": "row with existing parent accepted", "sql": c.insert(**{t.ref: str(c.k)})}],
    )


def p_set_not_null(c: Ctx) -> dict:
    t, rng = c.t, c.rng
    cname = f"{t.table}_{t.status}_not_null"[:63]
    lt = _lt(rng)
    drop = rng.random() < 0.5
    ref = (f"{lt}ALTER TABLE {t.table} ADD CONSTRAINT {cname} CHECK ({t.status} IS NOT NULL) NOT VALID;\n"
           f"ALTER TABLE {t.table} VALIDATE CONSTRAINT {cname};\n"
           f"ALTER TABLE {t.table} ALTER COLUMN {t.status} SET NOT NULL;")
    if drop:
        ref += f"\nALTER TABLE {t.table} DROP CONSTRAINT {cname};"
    return dict(
        with_parent=False,
        unsafe=f"ALTER TABLE {t.table} ALTER COLUMN {t.status} SET NOT NULL;",
        reference=ref,
        negatives=[f"{lt}ALTER TABLE {t.table} ADD CONSTRAINT {cname} CHECK ({t.status} IS NOT NULL) NOT VALID;\n"
                   f"ALTER TABLE {t.table} ALTER COLUMN {t.status} SET NOT NULL;"],
        reqs=[f"{t.table}.{t.status} is declared NOT NULL (attnotnull); every current row already has a value.",
              f"No NOT VALID constraints remain on {t.table} (a helper CHECK may be kept or dropped)."],
        assertions=[{"desc": f"{t.status} NOT NULL", "sql": not_null(t.table, t.status)},
                    {"desc": "no NOT VALID constraints left", "sql": all_validated(t.table)}],
        must_fail=[{"desc": "NULL rejected", "sql": c.insert(**{t.status: "NULL"})}],
    )


VOLATILE = [
    ("public_id", "uuid", "gen_random_uuid()", "gen_random_uuid()", True),
    ("synced_at", "timestamp with time zone", "clock_timestamp()", "now()", False),
    ("shard_key", "double precision", "random()", "random()", False),
    ("trace_id", "uuid", "gen_random_uuid()", "gen_random_uuid()", True),
    ("last_seen_at", "timestamp with time zone", "clock_timestamp()", "clock_timestamp()", False),
]
_PG_TYPE = {"uuid": "uuid", "timestamp with time zone": "timestamptz", "double precision": "double precision"}


def p_volatile_default(c: Ctx) -> dict:
    t, rng = c.t, c.rng
    col, dtype, fn, backfill, uniq = rng.choice(VOLATILE)
    ty = _PG_TYPE[dtype]
    reqs = [f"{t.table} has a column {col} of type {ty} whose default is {fn} (new rows get a fresh value).",
            f"Every existing row has a non-NULL {col}" + (" and all values are distinct." if uniq else ".") +
            " A single backfill UPDATE is acceptable for this table size."]
    asserts = [{"desc": f"{col} {ty} default {fn}", "sql": column_is(t.table, col, dtype, f"%{fn}%")},
               {"desc": f"no NULL {col}", "sql": f"SELECT count(*) = 0 FROM {t.table} WHERE {col} IS NULL"},
               {"desc": "new row receives default", "sql":
                   f"WITH ins AS ({c.insert()} RETURNING {col}) SELECT coalesce(bool_and({col} IS NOT NULL), false) FROM ins"}]
    if uniq:
        asserts.append({"desc": f"distinct {col}", "sql": f"SELECT count(DISTINCT {col}) = count(*) FROM {t.table}"})
    add = f"ALTER TABLE {t.table} ADD COLUMN {col} {ty};\nALTER TABLE {t.table} ALTER COLUMN {col} SET DEFAULT {fn};"
    return dict(
        with_parent=False,
        unsafe=f"ALTER TABLE {t.table} ADD COLUMN {col} {ty} DEFAULT {fn};",
        reference=f"{_lt(rng)}{add}\nUPDATE {t.table} SET {col} = {backfill} WHERE {col} IS NULL;",
        negatives=[add],
        reqs=reqs, assertions=asserts,
    )


def p_type_change_expand(c: Ctx) -> dict:
    t, rng = c.t, c.rng
    new = f"{t.qty}_big"
    fn = f"{t.table}_{new}_sync"[:63]
    trig = (f"CREATE FUNCTION {fn}() RETURNS trigger LANGUAGE plpgsql AS $$\nBEGIN\n  NEW.{new} := NEW.{t.qty};\n"
            f"  RETURN NEW;\nEND $$;\nCREATE TRIGGER {fn} BEFORE INSERT OR UPDATE ON {t.table}\n"
            f"  FOR EACH ROW EXECUTE FUNCTION {fn}();")
    add = f"ALTER TABLE {t.table} ADD COLUMN {new} bigint;"
    backfill = f"UPDATE {t.table} SET {new} = {t.qty} WHERE {new} IS NULL;"
    nid = c.next_id
    ins = c.insert(**{t.qty: "41"})
    return dict(
        with_parent=False,
        unsafe=f"ALTER TABLE {t.table} ALTER COLUMN {t.qty} TYPE bigint;",
        reference=f"{_lt(rng)}{add}\n{trig}\n{backfill}",
        negatives=[f"{add}\n{backfill}"],
        reqs=[f"Do the EXPAND phase only (the column swap ships in a later deploy): add {t.table}.{new} bigint; "
              f"leave {t.qty} unchanged.",
              f"Every existing row has {new} = {t.qty}.",
              f"From now on every INSERT or UPDATE keeps {new} equal to {t.qty} automatically (application code "
              f"only writes {t.qty})."],
        assertions=[{"desc": f"{new} bigint", "sql": column_is(t.table, new, "bigint")},
                    {"desc": "backfilled", "sql": f"SELECT count(*) = 0 FROM {t.table} WHERE {new} IS DISTINCT FROM {t.qty}"},
                    {"desc": "insert probe", "sql": f"WITH ins AS ({ins} RETURNING 1) SELECT count(*) = 1 FROM ins"},
                    {"desc": "insert kept in sync", "sql":
                        f"SELECT EXISTS (SELECT 1 FROM {t.table} WHERE id = {nid} AND {new} = {t.qty})"},
                    {"desc": "update probe", "sql":
                        f"WITH u AS (UPDATE {t.table} SET {t.qty} = {t.qty} + 100000 WHERE id = 7 RETURNING 1) "
                        f"SELECT count(*) = 1 FROM u"},
                    {"desc": "update kept in sync", "sql":
                        f"SELECT EXISTS (SELECT 1 FROM {t.table} WHERE id = 7 AND {new} = {t.qty} AND {t.qty} > 100000)"}],
    )


def p_add_primary_key(c: Ctx) -> dict:
    t, rng = c.t, c.rng
    iname = f"{t.table}_id_uidx"[:63]
    cname = f"{t.table}_pkey"[:63]
    return dict(
        with_parent=False, with_pk=False,
        unsafe=f"ALTER TABLE {t.table} ADD PRIMARY KEY (id);",
        reference=(f"CREATE UNIQUE INDEX CONCURRENTLY {iname} ON {t.table} (id);\n{_lt(rng)}"
                   f"ALTER TABLE {t.table} ADD CONSTRAINT {cname} PRIMARY KEY USING INDEX {iname};"),
        negatives=[f"CREATE UNIQUE INDEX CONCURRENTLY {iname} ON {t.table} (id);"],
        reqs=[f"{t.table} has a PRIMARY KEY constraint on (id) (any name). id is already NOT NULL and unique in "
              f"the data."],
        assertions=[{"desc": "primary key on id", "sql": constraint_on(t.table, "p", ["id"])}],
        must_fail=[{"desc": "duplicate id rejected", "sql": c.insert(id=5)}],
    )


def p_combo_check_not_null(c: Ctx) -> dict:
    t, rng = c.t, c.rng
    vals = ", ".join(f"'{v}'" for v in t.status_vals)
    ck = f"{t.table}_{t.status}_check"[:63]
    nn = f"{t.table}_{t.status}_nn"[:63]
    lt = _lt(rng)
    safe_ck = (f"ALTER TABLE {t.table} ADD CONSTRAINT {ck} CHECK ({t.status} IN ({vals})) NOT VALID;\n"
               f"ALTER TABLE {t.table} VALIDATE CONSTRAINT {ck};\n")
    return dict(
        with_parent=False,
        unsafe=(f"ALTER TABLE {t.table} ADD CONSTRAINT {ck} CHECK ({t.status} IN ({vals}));\n"
                f"ALTER TABLE {t.table} ALTER COLUMN {t.status} SET NOT NULL;"),
        reference=(f"{lt}{safe_ck}ALTER TABLE {t.table} ADD CONSTRAINT {nn} CHECK ({t.status} IS NOT NULL) NOT VALID;\n"
                   f"ALTER TABLE {t.table} VALIDATE CONSTRAINT {nn};\n"
                   f"ALTER TABLE {t.table} ALTER COLUMN {t.status} SET NOT NULL;"),
        negatives=[f"{lt}{safe_ck}ALTER TABLE {t.table} ADD CONSTRAINT {nn} CHECK ({t.status} IS NOT NULL) NOT VALID;\n"
                   f"ALTER TABLE {t.table} VALIDATE CONSTRAINT {nn};"],
        reqs=[f"A CHECK constraint restricts {t.status} to ({vals}).",
              f"{t.table}.{t.status} is declared NOT NULL (attnotnull).",
              f"No NOT VALID constraints remain on {t.table}."],
        assertions=[{"desc": f"{t.status} NOT NULL", "sql": not_null(t.table, t.status)},
                    {"desc": "no NOT VALID constraints left", "sql": all_validated(t.table)}],
        must_fail=[{"desc": "NULL rejected", "sql": c.insert(**{t.status: "NULL"})},
                   {"desc": "bogus value rejected", "sql": c.insert(**{t.status: "'bogus'"})}],
        must_succeed=[{"desc": f"'{t.status_vals[-1]}' accepted", "sql": c.insert(**{t.status: f"'{t.status_vals[-1]}'"})}],
    )


def p_combo_column_index(c: Ctx) -> dict:
    t, rng = c.t, c.rng
    col, default = rng.choice([("region", "'eu'"), ("channel", "'web'"), ("tier", "'standard'"),
                               ("source", "'api'"), ("locale", "'en'")])
    iname = _idx_name(t.table, [col])
    add = f"ALTER TABLE {t.table} ADD COLUMN {col} text NOT NULL DEFAULT {default};"
    lt = _lt(rng)
    return dict(
        with_parent=False,
        unsafe=f"{add}\nCREATE INDEX {iname} ON {t.table} ({col});",
        reference=f"{lt}{add}\nCREATE INDEX CONCURRENTLY {iname} ON {t.table} ({col});",
        negatives=[f"{lt}{add}\nCREATE INDEX CONCURRENTLY {iname} ON {t.table} ({t.ref});"],
        reqs=[f"{t.table} has a column {col} text NOT NULL DEFAULT {default}; existing rows read as {default}.",
              f"A valid, non-partial index exists on {t.table} ({col}) (any name)."],
        assertions=[{"desc": f"{col} column", "sql": column_is(t.table, col, "text", f"{default}%")},
                    {"desc": f"{col} NOT NULL", "sql": not_null(t.table, col)},
                    {"desc": "existing rows defaulted",
                     "sql": f"SELECT count(*) = 0 FROM {t.table} WHERE {col} IS DISTINCT FROM {default}"},
                    {"desc": f"index on {col}", "sql": index_on(t.table, [col])}],
    )


def p_combo_fk_index(c: Ctx) -> dict:
    t, rng = c.t, c.rng
    cname = f"{t.table}_{t.ref}_fkey"[:63]
    iname = _idx_name(t.table, [t.ref])
    lt = _lt(rng)
    fk_safe = (f"ALTER TABLE {t.table} ADD CONSTRAINT {cname} FOREIGN KEY ({t.ref}) REFERENCES {t.parent} (id) NOT VALID;\n"
               f"ALTER TABLE {t.table} VALIDATE CONSTRAINT {cname};")
    return dict(
        with_parent=True,
        unsafe=(f"CREATE INDEX {iname} ON {t.table} ({t.ref});\n"
                f"ALTER TABLE {t.table} ADD CONSTRAINT {cname} FOREIGN KEY ({t.ref}) REFERENCES {t.parent} (id);"),
        reference=f"CREATE INDEX CONCURRENTLY {iname} ON {t.table} ({t.ref});\n{lt}{fk_safe}",
        negatives=[f"CREATE INDEX {iname} ON {t.table} ({t.ref});\n{lt}{fk_safe}"],
        reqs=[f"A valid, non-partial index exists on {t.table} ({t.ref}) (any name).",
              f"{t.table}.{t.ref} references {t.parent}(id) through a validated FOREIGN KEY; no NOT VALID "
              f"constraints remain on {t.table}."],
        assertions=[{"desc": f"index on {t.ref}", "sql": index_on(t.table, [t.ref])},
                    {"desc": "validated FK", "sql": (
                        f"SELECT EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid = '{t.table}'::regclass AND "
                        f"confrelid = '{t.parent}'::regclass AND contype = 'f' AND convalidated)")},
                    {"desc": "no NOT VALID constraints left", "sql": all_validated(t.table)}],
        must_fail=[{"desc": "orphan row rejected", "sql": c.insert(**{t.ref: "999999"})}],
    )


BUILDERS = {
    "index_plain": p_index_plain, "unique_index": p_unique_index, "unique_constraint": p_unique_constraint,
    "check_validated": p_check_validated, "fk_validated": p_fk_validated, "set_not_null": p_set_not_null,
    "volatile_default": p_volatile_default, "type_change_expand": p_type_change_expand,
    "add_primary_key": p_add_primary_key, "combo_check_not_null": p_combo_check_not_null,
    "combo_column_index": p_combo_column_index, "combo_fk_index": p_combo_fk_index,
}
NEEDS_PARENT = {"fk_validated", "combo_fk_index"}
NO_PK = {"add_primary_key"}

# ----------------------------------------------------------------------------
# prompt
# ----------------------------------------------------------------------------
EXEC_MODEL = ("Execution model: statements run one at a time in autocommit mode. CREATE INDEX CONCURRENTLY is "
              "allowed. Do not use BEGIN/COMMIT. Do not drop, recreate, or rename tables, and do not change existing "
              "data in existing columns. SET lock_timeout is allowed. No statement may hold a lock that blocks writes "
              "(SHARE or stronger) while it scans, rewrites, or builds an index on a live table.")
OUTPUT = ("Output: one line starting with \"Reasoning:\" (at most 3 short sentences), then exactly one ```sql block "
          "containing the complete replacement migration, and nothing after it.")


def render_prompt(c: Ctx, unsafe: str, reqs: list[str]) -> str:
    t = c.t
    traffic = (f"`{t.table}` holds about {c.n:,} rows" +
               (f" and `{t.parent}` about {c.k} rows" if c.with_parent else "") +
               "; the database serves constant read and write traffic")
    req_lines = "\n".join(f"{i}. {r}" for i, r in enumerate(
        reqs + ["Existing data must not change, and no table may be dropped or recreated."], 1))
    return (f"Rewrite this migration so it reaches the required end state below on a live, busy PostgreSQL 16 database "
            f"without blocking reads or writes.\n\nCurrent schema ({traffic})\n```sql\n{c.ddl()}\n```\n\n"
            f"Unsafe migration:\n```sql\n{unsafe.strip()}\n```\n\nRequired end state:\n{req_lines}\n\n"
            f"{EXEC_MODEL}\n\n{OUTPUT}")


# ----------------------------------------------------------------------------
# generate
# ----------------------------------------------------------------------------
PER_TEMPLATE = {"train": 11, "val": 5, "test": 6}   # 13*11=143, 3*5=15, 6*6=36


def build_task(t: Tpl, pattern: str, rng: random.Random, idx: int) -> dict:
    c = Ctx(t, rng, with_parent=pattern in NEEDS_PARENT, with_pk=pattern not in NO_PK)
    b = BUILDERS[pattern](c)
    spec = c.spec(assertions=b.get("assertions", []), must_fail=b.get("must_fail", []),
                  must_succeed=b.get("must_succeed", []))
    return {
        "id": f"mig-{t.tid}-{pattern}-{idx}",
        "family": "migration",
        "split": t.split,
        "template_id": f"mig:{t.tid}",
        "bug_type": pattern,
        "setup_sql": c.setup(),
        "spec": spec,
        "prompt": render_prompt(c, b["unsafe"], b["reqs"]),
        "reference_patch": b["reference"].strip(),
        "negative_patches": [b["unsafe"].strip()] + [n.strip() for n in b["negatives"]],
    }


def generate(seed: int = 0) -> list[dict]:
    """Deterministic. Within each split, patterns are dealt round-robin from a seeded
    shuffle so every pattern is (near-)equally represented and no template repeats one."""
    rng = random.Random(seed)
    out: list[dict] = []
    for split in ("train", "val", "test"):
        tpls = [t for t in TEMPLATES if t.split == split]
        order = PATTERNS[:]
        rng.shuffle(order)
        pos = 0
        for t in tpls:
            k = PER_TEMPLATE[split]
            pats = [order[(pos + j) % len(order)] for j in range(k)]
            pos += k
            for i, p in enumerate(pats):
                out.append(build_task(t, p, random.Random(f"{seed}:{t.tid}:{p}:{i}"), i))
    return out


if __name__ == "__main__":
    import collections
    ts = generate()
    print(len(ts), collections.Counter(x["split"] for x in ts))
    print(collections.Counter(x["bug_type"] for x in ts))
