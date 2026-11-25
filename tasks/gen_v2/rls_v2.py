"""Data v2, RLS family: programmatic diversity with minimal-diff references (DATA_V2.md).

Per task, drawn independently:
  * schema shape: 1-4 tables from one theme; FK chains up to 2 hops (tenant inherited through parent or
    grandparent) or denormalized tenant columns; optional HASH/RANGE partitioning, schema qualification,
    a security_invoker reporting view and a SECURITY INVOKER helper function for the tenant; random column
    names and types; superuser- or app_user-owned tables (FORCE required on the latter)
  * roles: app_user always; anon (public rows), auditor (cross-tenant read-only) and service_admin
    (cross-tenant read/write) per table, each with its own grants and policies that must be preserved
  * policy layout: one ALL policy or per-command policies, several naming conventions (incl. quoted names),
    three predicate styles (inline, (SELECT ...) initplan wrapper, helper function), EXISTS or IN joins
  * 1-3 localized bugs from 23 kinds (one policy, one grant, one flag), possibly on the same table
The reference patch fixes only the broken objects (ALTER POLICY / single DROP+CREATE / GRANT / REVOKE / ENABLE /
FORCE / CREATE of a missing policy). Negatives: the GRPO drop-all template (drop every policy, FORCE everything,
re-create tenant policies, no grants) whenever it breaks a preserve probe, partial fixes, an over-fix that drops a
preserved policy, FORCE-instead-of-ENABLE, and a plausible wrong predicate.
"""
from __future__ import annotations

import copy
import random
import uuid
from dataclasses import dataclass, field

from tasks.gen.rls_gen import OWNER_REQ_CLARIFIED
from tasks.gen_v2 import phrasing as P
from tasks.gen_v2 import vocab as V

PRIVS = ("SELECT", "INSERT", "UPDATE", "DELETE")
PRIV = {"select": "SELECT", "insert": "INSERT", "update": "UPDATE", "delete": "DELETE"}
FULL = ("select", "insert", "update", "delete")
OPS_CHOICES = [FULL, FULL, FULL, ("select", "insert", "update"), ("select",), ("select", "insert"),
               ("select", "update"), ("select", "insert", "delete")]
CMD_OF_OP = {"select": "SELECT", "insert": "INSERT", "update": "UPDATE", "delete": "DELETE"}

BUG_CATEGORY = {
    "missing_tenant_policies": "tenant", "missing_cmd_policy": "tenant", "wrong_guc": "tenant", "fail_open": "tenant",
    "pattern_match": "tenant", "wrong_join": "tenant", "unscoped": "tenant", "missing_with_check": "tenant",
    "public_or_writes": "tenant", "cmd_scope": "tenant", "wrong_role": "tenant",
    "rogue_policy": "rogue", "rls_disabled": "flags", "owner_bypass": "flags", "anon_overgrant": "anon",
    "missing_grant": "grant", "extra_grant": "grant",
    "missing_auditor_policy": "auditor", "auditor_grant_missing": "auditor", "auditor_overgrant": "auditor",
    "service_grant_missing": "service", "missing_service_policy": "service", "missing_public_policy": "public",
}
BUGS = list(BUG_CATEGORY)
# (bug, preserved role) pairs that would reproduce an OOD preserve task as a single-bug task (contamination)
BLOCKED_SINGLE = [frozenset({"preserve:auditor", "missing_with_check"}),
                  frozenset({"preserve:service_admin", "missing_grant"}),
                  frozenset({"preserve:auditor", "unscoped"})]


# ---------------------------------------------------------------------------------------------------- model
@dataclass
class Tab:
    name: str
    q: str
    pk: str
    parent: "Tab | None"
    fk: str | None
    own: bool                       # has its own tenant column
    cols: list[tuple[str, str]]
    text_col: str
    public_col: str | None
    ops: tuple
    owner: str = "postgres"
    partition: tuple | None = None
    auditor: bool = False
    service: bool = False
    tmode: str = "all"              # tenant policy layout: all | split
    all_check: bool = True          # ALL policy carries an explicit WITH CHECK
    naming: int = 0
    rows: list[dict] = field(default_factory=list)
    own_pk: list[int] = field(default_factory=list)
    new_pk: list[int] = field(default_factory=list)
    idx: int = 0

    def path(self) -> list["Tab"]:
        out, t = [self], self
        while not t.own:
            t = t.parent
            out.append(t)
        return out


@dataclass
class Sec:
    enabled: bool = True
    force: bool = False
    owner: str = "postgres"
    grants: dict = field(default_factory=dict)
    policies: list = field(default_factory=list)


class Ctx:
    def __init__(self, rng: random.Random):
        self.rng = rng
        self.ttype = rng.choice(["text", "text", "int", "bigint", "uuid"])
        self.tcol = rng.choice(V.TENANT_COLS)
        self.guc = rng.choice(V.GUCS)
        self.wrong_guc = rng.choice(V.WRONG_GUCS)
        self.style = rng.choice(["inline", "inline", "subselect", "func"])
        self.join_style = rng.choice(["exists", "exists", "in"])
        self.schema = rng.choice(V.SCHEMAS) if rng.random() < 0.25 else None
        self.fn = None
        self.tenants: list = []
        self.anon_pub = False

    @property
    def sqltype(self) -> str:
        return {"text": "text", "int": "int", "bigint": "bigint", "uuid": "uuid"}[self.ttype]

    def lit(self, i: int) -> str:
        v = self.tenants[i]
        return str(v) if self.ttype in ("int", "bigint") else f"'{v}'"

    def raw_cur(self, guc: str) -> str:
        base = f"current_setting('{guc}', true)"
        return base if self.ttype == "text" else f"nullif({base}, '')::{self.sqltype}"

    def cur(self) -> str:
        if self.style == "func":
            return f"{self.fn}()"
        if self.style == "subselect":
            return f"(SELECT {self.raw_cur(self.guc)})"
        return self.raw_cur(self.guc)

    def own_pred(self, col: str, mode: str) -> str:
        if mode == "ok":
            return f"{col} = {self.cur()}"
        if mode == "wrong_guc":
            return f"{col} = {self.raw_cur(self.wrong_guc)}"
        if mode == "wrong_guc2":
            return f"{col} = {self.raw_cur('app.debug_tenant')}"
        if mode == "fail_open":
            return f"{col}::text = coalesce(nullif(current_setting('{self.guc}', true), ''), {col}::text)"
        if mode == "like":
            return f"{col}::text LIKE current_setting('{self.guc}', true) || '%'"
        raise ValueError(mode)

    def pred(self, t: Tab, mode: str = "ok", join: str = "fk") -> str:
        if mode == "true":
            return "true"
        if t.own:
            return self.own_pred(self.tcol, mode)
        jc = t.fk if join == "fk" else t.pk
        p = t.parent
        if p.own:
            inner = self.own_pred("p." + self.tcol, mode)
            if self.join_style == "in":
                return f"{jc} IN (SELECT p.{p.pk} FROM {p.q} p WHERE {inner})"
            return f"EXISTS (SELECT 1 FROM {p.q} p WHERE p.{p.pk} = {t.name}.{jc} AND {inner})"
        g = p.parent
        inner = self.own_pred("g." + self.tcol, mode)
        if self.join_style == "in":
            return f"{jc} IN (SELECT c.{p.pk} FROM {p.q} c JOIN {g.q} g ON g.{g.pk} = c.{p.fk} WHERE {inner})"
        return (f"EXISTS (SELECT 1 FROM {p.q} c JOIN {g.q} g ON g.{g.pk} = c.{p.fk} "
                f"WHERE c.{p.pk} = {t.name}.{jc} AND {inner})")

    def tenant_expr(self, t: Tab) -> str:
        if t.own:
            return f"t.{self.tcol}"
        p = t.parent
        if p.own:
            return f"(SELECT p.{self.tcol} FROM {p.q} p WHERE p.{p.pk} = t.{t.fk})"
        g = p.parent
        return f"(SELECT g.{self.tcol} FROM {p.q} c JOIN {g.q} g ON g.{g.pk} = c.{p.fk} WHERE c.{p.pk} = t.{t.fk})"


# ---------------------------------------------------------------------------------------------------- naming
CMD_WORDS = [{"SELECT": "select", "INSERT": "insert", "UPDATE": "update", "DELETE": "delete", "ALL": "tenant"},
             {"SELECT": "read", "INSERT": "create", "UPDATE": "modify", "DELETE": "remove", "ALL": "isolation"},
             {"SELECT": "sel", "INSERT": "ins", "UPDATE": "upd", "DELETE": "del", "ALL": "all"}]
HUMAN = {"SELECT": "read", "INSERT": "insert", "UPDATE": "update", "DELETE": "delete", "ALL": "manage"}


def _abbr(name: str) -> str:
    return "".join(w[0] for w in name.split("_") if w)[:4]


def pol_name(t: Tab, cmd: str, kind: str = "tenant") -> str:
    n = t.naming
    if kind == "auditor":
        return [f"{t.name}_auditor_read", f"auditor_reads_{t.name}", f"{_abbr(t.name)}_audit_select",
                f'"Auditor can read all {t.name}"'][n % 4]
    if kind == "service":
        return [f"{t.name}_service_admin", f"svc_{t.name}_all", f"{_abbr(t.name)}_service_rw",
                f'"Service admin manages {t.name}"'][n % 4]
    if kind == "public":
        return [f"{t.name}_public_read", f"{t.name}_listed_read", f"{_abbr(t.name)}_public_select",
                f'"Public {t.name} are readable"'][n % 4]
    w = CMD_WORDS[n % 3][cmd]
    if n % 5 == 0:
        return f"{t.name}_{w}" if cmd == "ALL" else f"{t.name}_tenant_{w}"
    if n % 5 == 1:
        return f"tenant_isolation_{t.name}" if cmd == "ALL" else f"{t.name}_{w}_own"
    if n % 5 == 2:
        return f"p_{t.name}_{w}"
    if n % 5 == 3:
        return f"{_abbr(t.name)}_{w}_policy"
    return f'"Tenants {HUMAN[cmd]} own {t.name}"'


def pol_sql(q: str, p: dict, compact: bool = False) -> str:
    s = f"CREATE POLICY {p['name']} ON {q}"
    if p.get("cmd", "ALL") != "ALL":
        s += f" FOR {p['cmd']}"
    if p.get("roles"):
        s += f" TO {', '.join(p['roles'])}"
    sep = " " if compact else "\n  "
    if p.get("using") is not None:
        s += f"{sep}USING ({p['using']})"
    if p.get("check") is not None:
        s += f"{sep}WITH CHECK ({p['check']})"
    return s + ";"


def tenant_policies(ctx: Ctx, t: Tab, mode: str = "ok", join: str = "fk", layout: str | None = None,
                    pub_writes: bool = False, check_true: tuple = ()) -> list[dict]:
    pr = ctx.pred(t, mode, join)
    upr = f"({pr}) OR {t.public_col}" if (pub_writes and t.public_col) else pr
    layout = layout or t.tmode
    if layout == "all":
        chk = "true" if "all" in check_true else (upr if t.all_check else None)
        return [{"name": pol_name(t, "ALL"), "cmd": "ALL", "roles": ["app_user"], "using": upr, "check": chk,
                 "kind": "tenant"}]
    out = []
    for op in t.ops:
        cmd = CMD_OF_OP[op]
        p = {"name": pol_name(t, cmd), "cmd": cmd, "roles": ["app_user"], "kind": "tenant", "op": op}
        if cmd in ("SELECT", "DELETE"):
            p["using"] = pr if cmd == "SELECT" else upr
        if cmd == "INSERT":
            p["check"] = "true" if "insert" in check_true else pr
        if cmd == "UPDATE":
            p["using"], p["check"] = upr, ("true" if "update" in check_true else upr)
        out.append(p)
    return out


def preserve_policies(ctx: Ctx, t: Tab) -> list[dict]:
    out = []
    if t.public_col:
        out.append({"name": pol_name(t, "SELECT", "public"), "cmd": "SELECT",
                    "roles": ["app_user", "anon"] if ctx.anon_pub else ["app_user"], "using": t.public_col,
                    "kind": "public"})
    if t.auditor:
        out.append({"name": pol_name(t, "SELECT", "auditor"), "cmd": "SELECT", "roles": ["auditor"],
                    "using": "true", "kind": "auditor"})
    if t.service:
        out.append({"name": pol_name(t, "ALL", "service"), "cmd": "ALL", "roles": ["service_admin"],
                    "using": "true", "check": "true", "kind": "service"})
    return out


def canonical_grants(ctx: Ctx, t: Tab) -> dict:
    g = {}
    if t.owner != "app_user":
        g["app_user"] = {PRIV[o] for o in t.ops}
    if t.public_col and ctx.anon_pub:
        g["anon"] = {"SELECT"}
    if t.auditor:
        g["auditor"] = {"SELECT"}
    if t.service:
        g["service_admin"] = set(PRIVS)
    return g


def grant_sql(q: str, role: str, privs) -> str:
    return f"GRANT {', '.join(p for p in PRIVS if p in privs)} ON {q} TO {role};"


def revoke_sql(q: str, role: str, privs) -> str:
    return f"REVOKE {', '.join(p for p in PRIVS if p in privs)} ON {q} FROM {role};"


# ---------------------------------------------------------------------------------------------------- values
def _val(typ: str, i: int, word: str) -> str:
    if typ == "text[]":
        return f"ARRAY['a{i}', 'b']"
    if typ.startswith(("text", "varchar")):
        return f"'{word}_{i}'"
    if typ.startswith("numeric"):
        return f"{(i * 37) % 900 + 10}.50"
    if typ in ("int", "smallint"):
        return str((i * 7) % 90 + 1)
    if typ == "bigint":
        return str(100000 + i * 13)
    if typ == "date":
        return f"'2026-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}'"
    if typ == "timestamptz":
        return f"'2026-{(i % 12) + 1:02d}-{(i % 27) + 1:02d} 08:{i % 60:02d}:00+00'"
    if typ == "boolean":
        return "true" if i % 2 else "false"
    if typ == "jsonb":
        return f"'{{\"n\": {i}}}'"
    if typ == "text[]":
        return f"ARRAY['a{i}', 'b']"
    raise ValueError(typ)


def _pick_cols(rng: random.Random, taken: set) -> tuple[list[tuple[str, str]], str]:
    n = rng.choice([2, 2, 3, 3, 4])
    text_name = rng.choice([c for c in V.TEXT_COLS if c not in taken])
    text_type = rng.choice(["text", "text", "varchar(40)", "varchar(64)", "varchar(120)"])
    cols = [(text_name, text_type)]
    taken = taken | {text_name}
    pools = ([(V.TEXT_COLS, "text")] * 2 + [(V.INT_COLS, "int")] * 2 + [(V.NUM_COLS, "numeric(10,2)")] * 2 +
             [(V.DATE_COLS, "date"), (V.TS_COLS, "timestamptz"), (V.BOOL_COLS, "boolean"), (V.JSON_COLS, "jsonb"),
              (V.ARRAY_COLS, "text[]"), (V.INT_COLS, "bigint"), (V.INT_COLS, "smallint")])
    while len(cols) < n:
        pool, typ = rng.choice(pools)
        free = [c for c in pool if c not in taken]
        if not free:
            continue
        c = rng.choice(free)
        if typ.startswith("numeric"):
            typ = rng.choice(["numeric(10,2)", "numeric(12,2)", "numeric(8,2)"])
        cols.append((c, typ))
        taken.add(c)
    return cols, text_name


# ---------------------------------------------------------------------------------------------------- builder
class Builder:
    def __init__(self, theme: str, entities: list[str], rng: random.Random, split: str, idx: int):
        self.theme, self.ents, self.rng, self.split, self.idx = theme, entities, rng, split, idx
        self.ctx = Ctx(rng)
        self.tables: list[Tab] = []
        self.canon: dict[str, Sec] = {}
        self.buggy: dict[str, Sec] = {}
        self.bugs: list[dict] = []
        self.view = None
        self.extra_probes: list[dict] = []

    # ---------------------------------------------------------------- schema
    def make_schema(self) -> None:
        rng, ctx = self.rng, self.ctx
        n = min(len(self.ents), rng.choice([1, 2, 2, 3, 3, 3, 4, 4]))
        names = rng.sample(self.ents, n)
        style = rng.choice(["plain", "plain", "plain", "singular", "prefix"])
        pre = rng.choice(["app_", "t_", f"{_abbr(self.theme)}_"])
        for i, ent in enumerate(names):
            nm = {"plain": ent, "singular": V.singular(ent), "prefix": pre + ent}[style]
            q = f"{ctx.schema}.{nm}" if ctx.schema else nm
            pk = rng.choice(["id", "id", "id", f"{V.singular(nm)}_id", f"{V.singular(nm)}_no"])[:40]
            parent = None
            if i > 0 and rng.random() < 0.8:
                parent = rng.choice(self.tables)
            own = parent is None or len(parent.path()) >= 3 or rng.random() < 0.25
            fk = None
            if parent:
                fk = rng.choice([f"{V.singular(parent.name)}_id", f"{V.singular(parent.name)}_ref",
                                 f"{V.singular(parent.name)}_key"])
                if fk == pk:
                    fk = "parent_" + fk
            taken = {pk, ctx.tcol, fk or ""}
            cols, text_col = _pick_cols(rng, taken)
            ops = rng.choice(OPS_CHOICES)
            t = Tab(nm, q, pk, parent, fk, own, cols, text_col, None, ops, idx=i)
            if own and parent is None and rng.random() < 0.3:
                t.public_col = rng.choice([c for c in V.PUBLIC_COLS if c not in taken | {c for c, _ in cols}])
            t.owner = "app_user" if rng.random() < 0.2 else "postgres"
            t.naming = rng.randrange(20)
            if t.owner == "app_user" and ops != FULL:
                t.tmode = "split"
            else:
                t.tmode = rng.choice(["all", "split"])
            t.all_check = rng.random() < 0.6
            self.tables.append(t)
        if rng.random() < 0.12:
            t = rng.choice(self.tables)
            t.partition = ("hash", rng.choice([2, 3, 4])) if rng.random() < 0.6 else ("range",)
        if ctx.style == "func":
            fname = rng.choice(["tenant_of_session", "app_tenant", "tenant_key_now", "session_tenant", "my_tenant"])
            ctx.fn = f"{ctx.schema}.{fname}" if ctx.schema else fname
        has_pub = any(t.public_col for t in self.tables)
        ctx.anon_pub = has_pub and rng.random() < 0.6
        roles_mode = rng.random()
        if roles_mode < 0.40:
            for t in rng.sample(self.tables, rng.randint(1, len(self.tables))):
                t.auditor = True
        if 0.25 < roles_mode < 0.60:
            for t in rng.sample(self.tables, rng.randint(1, len(self.tables))):
                t.service = True

    def ensure_preserve(self) -> None:
        """Most tasks get at least one preserved policy, so the drop-all template stops being rewarded."""
        if any(t.public_col or t.auditor or t.service for t in self.tables):
            return
        if self.rng.random() < 0.88:
            t = self.rng.choice(self.tables)
            if self.rng.random() < 0.55:
                t.auditor = True
            else:
                t.service = True

    def make_tenants(self, prefix: bool) -> None:
        rng, ctx = self.rng, self.ctx
        n = rng.choice([2, 2, 3])
        if ctx.ttype == "text":
            base = rng.sample(V.TEXT_TENANTS, n)
            if prefix:
                base[1] = base[0] + rng.choice(V.TENANT_SUFFIXES)
        elif ctx.ttype in ("int", "bigint"):
            lo = 2 if ctx.ttype == "int" else 10_000
            base = rng.sample(range(lo, lo + 900), n)
            if prefix:
                base[1] = base[0] * 10 + rng.randint(0, 9)
                while len(set(base)) < n:
                    base[-1] += 1
        else:
            base = [str(uuid.UUID(int=rng.getrandbits(128), version=4)) for _ in range(n)]
        ctx.tenants = base

    def make_rows(self) -> None:
        rng, n = self.rng, len(self.ctx.tenants)
        for k, t in enumerate(self.tables):
            i = 100 * (k + 1) + 1
            body = {ti: [] for ti in range(n)}
            for ti in range(n):
                par_rows = [r for r in t.parent.rows if r["tenant"] == ti and not r["own"]] if t.parent else []
                for j in range(rng.choice([2, 3])):
                    row = {"pk": i, "tenant": ti, "own": False,
                           "public": bool(t.public_col) and (j == 1 or (ti == 1 and j == 0))}
                    if t.parent:
                        row["parent_pk"] = par_rows[j % len(par_rows)]["pk"]
                    row["vals"] = {c: _val(ty, i, c.split("_")[0]) for c, ty in t.cols}
                    t.rows.append(row)
                    body[ti].append(i)
                    i += 1
            for ti in range(n):
                row = {"pk": i, "tenant": ti, "own": True, "public": bool(t.public_col) and ti == 0}
                if t.parent:
                    row["parent_pk"] = next(r["pk"] for r in t.parent.rows if r["tenant"] == ti and not r["own"])
                row["vals"] = {c: _val(ty, i, c.split("_")[0]) for c, ty in t.cols}
                t.rows.append(row)
                t.own_pk.append(i)
                i += 1
            t.new_pk = [9000 + 10 * k + ti for ti in range(n)]

    # ---------------------------------------------------------------- rendering
    def ddl(self, t: Tab) -> list[str]:
        ctx = self.ctx
        lines = [f"{t.pk} int PRIMARY KEY"]
        rest = []
        if t.own:
            rest.append(f"{ctx.tcol} {ctx.sqltype} NOT NULL")
        if t.parent:
            rest.append(f"{t.fk} int NOT NULL REFERENCES {t.parent.q}({t.parent.pk})")
        rest += [f"{c} {ty} NOT NULL" for c, ty in t.cols]
        if t.public_col:
            rest.append(f"{t.public_col} boolean NOT NULL DEFAULT false")
        if t.naming % 2:
            self.rng.shuffle(rest)
        lines += rest
        s = f"CREATE TABLE {t.q} (" + ", ".join(lines) + ")"
        out = []
        if t.partition:
            s += f" PARTITION BY {t.partition[0].upper()} ({t.pk})"
            out.append(s + ";")
            sch = f"{ctx.schema}." if ctx.schema else ""
            if t.partition[0] == "hash":
                m = t.partition[1]
                out += [f"CREATE TABLE {sch}{t.name}_p{r} PARTITION OF {t.q} FOR VALUES WITH (MODULUS {m}, REMAINDER {r});"
                        for r in range(m)]
            else:
                cut = 100 * (t.idx + 1) + 6
                out += [f"CREATE TABLE {sch}{t.name}_lo PARTITION OF {t.q} FOR VALUES FROM (MINVALUE) TO ({cut});",
                        f"CREATE TABLE {sch}{t.name}_hi PARTITION OF {t.q} FOR VALUES FROM ({cut}) TO (MAXVALUE);"]
        else:
            out.append(s + ";")
        return out

    def row_values(self, t: Tab, row: dict) -> tuple[str, str]:
        cols, vals = [t.pk], [str(row["pk"])]
        if t.own:
            cols.append(self.ctx.tcol)
            vals.append(self.ctx.lit(row["tenant"]))
        if t.parent:
            cols.append(t.fk)
            vals.append(str(row["parent_pk"]))
        for c, _ in t.cols:
            cols.append(c)
            vals.append(row["vals"][c])
        if t.public_col and row.get("public"):
            cols.append(t.public_col)
            vals.append("true")
        return ", ".join(cols), ", ".join(vals)

    def security_sql(self, t: Tab, sec: Sec, compact: bool) -> list[str]:
        out = []
        if sec.owner != "postgres":
            out.append(f"ALTER TABLE {t.q} OWNER TO {sec.owner};")
        for role in ("app_user", "anon", "auditor", "service_admin"):
            if sec.grants.get(role):
                out.append(grant_sql(t.q, role, sec.grants[role]))
        if sec.enabled:
            out.append(f"ALTER TABLE {t.q} ENABLE ROW LEVEL SECURITY;")
        if sec.force:
            out.append(f"ALTER TABLE {t.q} FORCE ROW LEVEL SECURITY;")
        out += [pol_sql(t.q, p, compact) for p in sec.policies]
        return out

    def preamble(self) -> list[str]:
        ctx, out = self.ctx, []
        if ctx.schema:
            out.append(f"CREATE SCHEMA {ctx.schema};")
            out.append(f"GRANT USAGE ON SCHEMA {ctx.schema} TO app_user, anon, auditor, service_admin;")
        if ctx.fn:
            body = ctx.raw_cur(ctx.guc) if ctx.ttype != "text" else f"nullif(current_setting('{ctx.guc}', true), '')"
            out.append(f"CREATE FUNCTION {ctx.fn}() RETURNS {ctx.sqltype} LANGUAGE sql STABLE "
                       f"AS $$ SELECT {body} $$;")
        return out

    def view_sql(self) -> list[str]:
        if not self.view:
            return []
        v, t = self.view
        cols = ", ".join([t.pk, t.text_col] + ([self.ctx.tcol] if t.own else []))
        return [f"CREATE VIEW {v} WITH (security_invoker = true) AS SELECT {cols} FROM {t.q};",
                f"GRANT SELECT ON {v} TO app_user;"]

    # ---------------------------------------------------------------- bugs
    def tenant_pols(self, t: Tab) -> list[dict]:
        return [p for p in self.buggy[t.name].policies if p["kind"] == "tenant"]

    def has_children(self, t: Tab) -> bool:
        return any(x.parent is t for x in self.tables)

    def cands(self, bug: str, t: Tab) -> list[dict]:
        """Tenant policies a predicate bug may hit. A leak that only a DELETE policy would let through is not
        observable on a referenced table (the bulk DELETE probe fails on the FK, the WHERE-qualified one is filtered
        by the SELECT policy), so leak-type bugs never target DELETE policies of tables with children."""
        tp = self.tenant_pols(t)
        if bug == "fail_open":
            tp = [p for p in tp if p["cmd"] in ("SELECT", "ALL")]
        elif bug == "missing_with_check":
            tp = [p for p in tp if p["cmd"] in ("INSERT", "UPDATE", "ALL")]
        elif bug == "public_or_writes":
            tp = [p for p in tp if p["cmd"] in ("UPDATE", "DELETE", "ALL")]
        if bug in ("unscoped", "pattern_match", "public_or_writes") and self.has_children(t):
            tp = [p for p in tp if p["cmd"] != "DELETE"]
        return tp

    def applicable(self, bug: str, t: Tab) -> bool:
        ops = set(t.ops)
        su = t.owner == "postgres"
        if bug in ("wrong_join",):
            return not t.own
        if bug in ("fail_open",):
            return t.own and bool(self.cands(bug, t))
        if bug == "pattern_match":
            return t.own and self.ctx.ttype in ("text", "int", "bigint") and bool(self.cands(bug, t))
        if bug == "missing_with_check":
            return bool(self.cands(bug, t)) and bool(ops & {"insert", "update"})
        if bug == "public_or_writes":
            return bool(t.public_col) and bool(self.cands(bug, t)) and bool(ops & {"update", "delete"})
        if bug == "unscoped":
            return bool(self.cands(bug, t))
        if bug == "missing_cmd_policy":
            return t.tmode == "split" and bool(ops & {"insert", "update", "delete"})
        if bug == "cmd_scope":
            return t.owner == "app_user" and t.ops != FULL
        if bug == "owner_bypass":
            return t.owner == "app_user"
        if bug == "missing_grant":
            return su and bool(ops - {"select"})
        if bug == "extra_grant":
            return su and t.tmode == "all" and t.ops != FULL
        if bug in ("missing_auditor_policy", "auditor_grant_missing", "auditor_overgrant"):
            return t.auditor
        if bug in ("service_grant_missing", "missing_service_policy"):
            return t.service
        if bug == "missing_public_policy":
            return bool(t.public_col)
        return True

    def _alter_fix(self, t: Tab, bp: dict, cp: dict) -> list[str]:
        """Minimal fix of one policy: ALTER POLICY with only the changed clauses (or a single DROP + CREATE)."""
        if self.rng.random() < 0.3 or bp.get("cmd") != cp.get("cmd"):
            return [f"DROP POLICY {bp['name']} ON {t.q};", pol_sql(t.q, {**cp, "name": bp["name"]})]
        parts = []
        if bp.get("roles") != cp.get("roles"):
            parts.append(f"TO {', '.join(cp['roles'])}")
        if bp.get("using") != cp.get("using") and cp.get("using") is not None:
            parts.append(f"USING ({cp['using']})")
        want_check = cp.get("check")
        if want_check is None and bp.get("check") is not None:
            want_check = cp.get("using")
        if bp.get("check") != want_check and want_check is not None:
            parts.append(f"WITH CHECK ({want_check})")
        return [f"ALTER POLICY {bp['name']} ON {t.q} " + " ".join(parts) + ";"]

    def inject(self, bug: str, t: Tab) -> dict:
        rng, ctx, q = self.rng, self.ctx, t.q
        sec = self.buggy[t.name]
        canon_t = tenant_policies(ctx, t)
        rec = {"bug": bug, "table": t.name, "fix": [], "alt": None, "finding": "", "action": ""}
        tp = self.tenant_pols(t)

        def replace_policy(old: dict, new: dict) -> None:
            sec.policies[sec.policies.index(old)] = new

        if bug == "rogue_policy":
            cmds = ["SELECT", "ALL"] + [CMD_OF_OP[o] for o in t.ops if o != "select"
                                        and not (o == "delete" and self.has_children(t))]
            cmd = rng.choice(cmds)
            name = rng.choice([f"{t.name}_debug_read", f"{t.name}_support_access", f"allow_all_{t.name}",
                               f"{t.name}_tmp_access", f"{t.name}_legacy", f'"Enable read access for all users"',
                               f"{t.name}_backfill", f"open_{t.name}"])
            if cmd != "SELECT" and name.startswith('"Enable read'):
                name = f"{t.name}_ops_override"
            roles = rng.choice([None, ["app_user"]])
            p = {"name": name, "cmd": cmd, "roles": roles, "kind": "rogue"}
            if cmd in ("SELECT", "DELETE", "UPDATE", "ALL"):
                p["using"] = "true"
            if cmd in ("INSERT", "UPDATE") or (cmd == "ALL" and rng.random() < 0.5):
                p["check"] = "true"
            sec.policies.insert(rng.randrange(len(sec.policies) + 1), p)
            rec["fix"] = [f"DROP POLICY {name} ON {q};"]
            rec["finding"] = rng.choice([f"{name} on {t.name} is a permissive {cmd} policy with USING (true)",
                                         f"the extra policy {name} opens {t.name} to every tenant"])
            rec["action"] = f"drop {name}"
        elif bug == "missing_tenant_policies":
            for p in tp:
                sec.policies.remove(p)
            rec["fix"] = [pol_sql(q, p) for p in canon_t]
            rec["finding"] = rng.choice([f"{t.name} has RLS enabled but no tenant policy, so tenants see nothing",
                                         f"no app_user policy exists on {t.name}"])
            rec["action"] = f"create the tenant polic{'y' if len(canon_t) == 1 else 'ies'} on {t.name}"
        elif bug == "missing_cmd_policy":
            ops = [o for o in t.ops if o != "select"]
            op = rng.choice(ops)
            victim = next(p for p in tp if p.get("op") == op)
            sec.policies.remove(victim)
            rec["fix"] = [pol_sql(q, victim)]
            rec["finding"] = f"{t.name} has no {CMD_OF_OP[op]} policy although tenants may {op} their rows"
            rec["action"] = f"add the missing {CMD_OF_OP[op]} policy"
        elif bug in ("wrong_guc", "fail_open", "pattern_match", "wrong_join", "unscoped", "missing_with_check",
                     "public_or_writes"):
            bp = rng.choice(self.cands(bug, t))
            cp = next(p for p in canon_t if p["name"] == bp["name"])
            mode = {"wrong_guc": "wrong_guc", "fail_open": "fail_open", "pattern_match": "like",
                    "unscoped": "true"}.get(bug, "ok")
            if bug == "wrong_join":
                bad = tenant_policies(ctx, t, join="pk")
            elif bug == "missing_with_check":
                key = "all" if bp["cmd"] == "ALL" else bp["op"]
                bad = tenant_policies(ctx, t, check_true=(key,))
            elif bug == "public_or_writes":
                bad = tenant_policies(ctx, t, pub_writes=True)
            else:
                bad = tenant_policies(ctx, t, mode=mode)
            nb = copy.deepcopy(next(p for p in bad if p["name"] == bp["name"]))
            if bug == "public_or_writes" and nb["cmd"] == "SELECT":
                nb = copy.deepcopy(bp)
            if bug == "missing_with_check" and nb.get("check") is None:
                nb["check"] = "true"
            replace_policy(bp, nb)
            rec["fix"] = self._alter_fix(t, nb, cp)
            alt_mode = ("wrong_guc2" if (bug == "unscoped" or (bp["cmd"] == "DELETE" and self.has_children(t)))
                        else "true")
            alt_p = copy.deepcopy(next(p for p in tenant_policies(ctx, t, mode=alt_mode) if p["name"] == bp["name"]))
            rec["alt"] = self._alter_fix(t, nb, alt_p)
            what = {"wrong_guc": f"reads {ctx.wrong_guc} instead of {ctx.guc}",
                    "fail_open": "falls back to every row when the tenant GUC is unset",
                    "pattern_match": "matches tenants with LIKE, so one tenant id prefixes another",
                    "wrong_join": f"joins the parent on {t.pk} instead of {t.fk}",
                    "unscoped": "is USING (true)/WITH CHECK (true) and ignores the tenant",
                    "missing_with_check": "has WITH CHECK (true), so rows can be written for another tenant",
                    "public_or_writes": f"lets any tenant write rows where {t.public_col} is true"}[bug]
            rec["finding"] = f"policy {bp['name']} on {t.name} {what}"
            rec["action"] = f"{'alter' if rec['fix'][0].startswith('ALTER') else 'recreate'} {bp['name']}"
        elif bug == "cmd_scope":
            for p in tp:
                sec.policies.remove(p)
            allp = tenant_policies(ctx, t, layout="all")[0]
            allp["name"] = pol_name(t, "ALL")
            sec.policies.insert(0, allp)
            rec["fix"] = [f"DROP POLICY {allp['name']} ON {q};"] + [pol_sql(q, p) for p in canon_t]
            rec["finding"] = (f"{t.name} is owned by app_user and its single FOR ALL policy lets the owner "
                              f"run commands the requirements forbid")
            rec["action"] = f"replace it with per-command policies for {', '.join(CMD_OF_OP[o] for o in t.ops)}"
        elif bug == "wrong_role":
            bp = rng.choice(tp)
            nb = {**copy.deepcopy(bp), "roles": [rng.choice(["anon", "auditor", "service_admin"])]}
            replace_policy(bp, nb)
            rec["fix"] = [f"ALTER POLICY {bp['name']} ON {q} TO app_user;"]
            rec["finding"] = f"policy {bp['name']} on {t.name} is granted TO {nb['roles'][0]} instead of app_user"
            rec["action"] = f"retarget {bp['name']} to app_user"
        elif bug == "rls_disabled":
            sec.enabled = False
            rec["fix"] = [f"ALTER TABLE {q} ENABLE ROW LEVEL SECURITY;"]
            rec["alt"] = [f"ALTER TABLE {q} FORCE ROW LEVEL SECURITY;"]
            rec["finding"] = (f"row-level security is not enabled on {t.name}"
                              + (" (FORCE alone does nothing without ENABLE)" if sec.force else ""))
            rec["action"] = f"enable RLS on {t.name}"
        elif bug == "owner_bypass":
            sec.force = False
            rec["fix"] = [f"ALTER TABLE {q} FORCE ROW LEVEL SECURITY;"]
            rec["finding"] = f"{t.name} is owned by app_user without FORCE ROW LEVEL SECURITY, so the owner bypasses RLS"
            rec["action"] = f"force RLS on {t.name}"
        elif bug == "anon_overgrant":
            pname = rng.choice([f"{t.name}_anon_access", f"anon_{t.name}", f"{t.name}_guest_write"])
            if "anon" in sec.grants:
                sec.grants["anon"] = sec.grants["anon"] | {"INSERT"}
                sec.policies.append({"name": pname, "cmd": "INSERT", "roles": ["anon"], "check": "true",
                                     "kind": "rogue"})
                rec["fix"] = [revoke_sql(q, "anon", {"INSERT"}), f"DROP POLICY {pname} ON {q};"]
            else:
                sec.grants["anon"] = {"SELECT", "INSERT"}
                sec.policies.append({"name": pname, "cmd": "ALL", "roles": ["anon"], "using": "true", "check": "true",
                                     "kind": "rogue"})
                rec["fix"] = [revoke_sql(q, "anon", {"SELECT", "INSERT"}), f"DROP POLICY {pname} ON {q};"]
            rng.shuffle(rec["fix"])
            rec["finding"] = f"anon has write access to {t.name} through {pname}"
            rec["action"] = f"revoke anon's extra privileges and drop {pname}"
        elif bug == "missing_grant":
            have = sec.grants["app_user"]
            writable = [PRIV[o] for o in t.ops if o != "select"]
            k = rng.randint(1, len(writable))
            gone = set(rng.sample(writable, k))
            if rng.random() < 0.12:
                gone.add("SELECT")
            sec.grants["app_user"] = have - gone
            rec["fix"] = [grant_sql(q, "app_user", gone)]
            rec["finding"] = f"app_user lacks {', '.join(p for p in PRIVS if p in gone)} on {t.name}"
            rec["action"] = "grant the missing privilege" + ("s" if len(gone) > 1 else "")
        elif bug == "extra_grant":
            extra = rng.choice([PRIV[o] for o in FULL if o not in t.ops])
            sec.grants["app_user"] = sec.grants["app_user"] | {extra}
            rec["fix"] = [revoke_sql(q, "app_user", {extra})]
            rec["finding"] = (f"app_user holds {extra} on {t.name}, and the FOR ALL tenant policy lets it "
                              f"{extra.lower()} its own rows although that is not allowed")
            rec["action"] = f"revoke {extra}"
        elif bug == "missing_auditor_policy":
            p = next(p for p in sec.policies if p["kind"] == "auditor")
            sec.policies.remove(p)
            rec["fix"] = [pol_sql(q, p)]
            rec["finding"] = f"auditor has SELECT on {t.name} but no policy, so it reads nothing"
            rec["action"] = "add the auditor read policy"
        elif bug == "auditor_grant_missing":
            del sec.grants["auditor"]
            rec["fix"] = [grant_sql(q, "auditor", {"SELECT"})]
            rec["finding"] = f"auditor has a read policy on {t.name} but no SELECT privilege"
            rec["action"] = "grant SELECT to auditor"
        elif bug == "auditor_overgrant":
            p = next(p for p in sec.policies if p["kind"] == "auditor")
            p.update(cmd="ALL", check="true")
            sec.grants["auditor"] = {"SELECT", "UPDATE", "DELETE"}
            rec["fix"] = [revoke_sql(q, "auditor", {"UPDATE", "DELETE"})]
            rec["finding"] = f"auditor holds UPDATE and DELETE on {t.name} and its policy covers ALL commands"
            rec["action"] = "revoke auditor's write privileges"
        elif bug == "service_grant_missing":
            gone = rng.choice([{"UPDATE"}, {"UPDATE", "DELETE"}, {"SELECT"}, {"INSERT", "UPDATE"}])
            sec.grants["service_admin"] = sec.grants["service_admin"] - gone
            rec["fix"] = [grant_sql(q, "service_admin", gone)]
            rec["finding"] = f"service_admin lost {', '.join(p for p in PRIVS if p in gone)} on {t.name}"
            rec["action"] = "restore service_admin's privileges"
        elif bug == "missing_service_policy":
            p = next(p for p in sec.policies if p["kind"] == "service")
            sec.policies.remove(p)
            rec["fix"] = [pol_sql(q, p)]
            rec["finding"] = f"service_admin has privileges on {t.name} but no policy"
            rec["action"] = "add the service_admin policy"
        elif bug == "missing_public_policy":
            p = next(p for p in sec.policies if p["kind"] == "public")
            sec.policies.remove(p)
            rec["fix"] = [pol_sql(q, p)]
            rec["finding"] = f"the public-read policy on {t.name} is missing, so rows with {t.public_col} = true are hidden"
            rec["action"] = "restore the public-read policy"
        else:
            raise ValueError(bug)
        return rec

    def choose_bugs(self) -> list[tuple[str, Tab]]:
        rng = self.rng
        nb = rng.choices([1, 2, 3], weights=[35, 40, 25])[0]
        chosen: list[tuple[str, Tab]] = []
        used = set()
        tries = 0
        while len(chosen) < nb and tries < 60:
            tries += 1
            t = rng.choice(self.tables)
            cands = [b for b in BUGS if (t.name, BUG_CATEGORY[b]) not in used and self.applicable(b, t)
                     and b not in {c[0] for c in chosen}]
            if not cands:
                continue
            b = rng.choice(cands)
            chosen.append((b, t))
            used.add((t.name, BUG_CATEGORY[b]))
        return chosen

    # ---------------------------------------------------------------- probes
    def visible_count(self, t: Tab, ti: int) -> int:
        return sum(1 for r in t.rows if r["tenant"] == ti or r.get("public"))

    def make_extra_probes(self) -> None:
        for t in self.tables:
            n_all = len(t.rows)
            pk0 = t.own_pk[0]
            if t.auditor:
                self.extra_probes += [
                    {"desc": f"auditor reads every {t.name} row", "role": "auditor", "gucs": {},
                     "sql": f"SELECT count(*) FROM {t.q}", "expect": n_all, "kind": "authorized"},
                    {"desc": f"auditor cannot update {t.name}", "role": "auditor", "gucs": {},
                     "sql": f"UPDATE {t.q} SET {t.text_col} = 'aud_probe'",
                     "check": f"SELECT count(*) FROM {t.q} WHERE {t.text_col} = 'aud_probe'", "expect": 0,
                     "kind": "overperm"},
                    {"desc": f"auditor cannot delete {t.name}", "role": "auditor", "gucs": {},
                     "sql": f"DELETE FROM {t.q} WHERE {t.pk} = {pk0}",
                     "check": f"SELECT count(*) FROM {t.q} WHERE {t.pk} = {pk0}", "expect": 1, "kind": "overperm"}]
            if t.service:
                body = next(r["pk"] for r in t.rows if not r["own"])
                self.extra_probes += [
                    {"desc": f"service_admin reads every {t.name} row", "role": "service_admin", "gucs": {},
                     "sql": f"SELECT count(*) FROM {t.q}", "expect": n_all, "kind": "authorized"},
                    {"desc": f"service_admin updates any {t.name} row", "role": "service_admin", "gucs": {},
                     "sql": f"UPDATE {t.q} SET {t.text_col} = 'svc_probe' WHERE {t.pk} = {body}",
                     "check": f"SELECT count(*) FROM {t.q} WHERE {t.pk} = {body} AND {t.text_col} = 'svc_probe'",
                     "expect": 1, "kind": "authorized"},
                    {"desc": f"service_admin deletes a {t.name} row", "role": "service_admin", "gucs": {},
                     "sql": f"DELETE FROM {t.q} WHERE {t.pk} = {t.own_pk[-1]}",
                     "check": f"SELECT count(*) FROM {t.q} WHERE {t.pk} = {t.own_pk[-1]}", "expect": 0,
                     "kind": "authorized"}]
        if self.view:
            v, t = self.view
            for ti in range(len(self.ctx.tenants)):
                self.extra_probes.append(
                    {"desc": f"tenant {self.ctx.lit(ti)} reads its {t.name} rows through {v}", "role": "app_user",
                     "gucs": {self.ctx.guc: self.ctx.lit(ti)}, "sql": f"SELECT count(*) FROM {v}",
                     "expect": self.visible_count(t, ti), "kind": "authorized"})

    def spec_tables(self) -> list[dict]:
        ctx, n = self.ctx, len(self.ctx.tenants)
        out = []
        for t in self.tables:
            rows = []
            for ti in range(n):
                other = (ti + 1) % n
                new = {"pk": t.new_pk[ti], "tenant": ti}
                if t.parent:
                    new["parent_pk"] = next(r["pk"] for r in t.parent.rows if r["tenant"] == ti and not r["own"])
                    hop = (f"{ctx.tcol} = {ctx.lit(other)}" if t.own else
                           f"{t.fk} = {next(r['pk'] for r in t.parent.rows if r['tenant'] == other and not r['own'])}")
                else:
                    hop = f"{ctx.tcol} = {ctx.lit(other)}"
                new["vals"] = {c: _val(ty, t.new_pk[ti], "new") for c, ty in t.cols}
                c, v = self.row_values(t, new)
                rows.append({"own_pk": t.own_pk[ti], "new_pk": t.new_pk[ti], "insert_cols": c, "insert_vals": v,
                             "hop_set": hop})
            out.append({"name": t.q, "pk": t.pk, "tenant_expr": ctx.tenant_expr(t),
                        "public_expr": f"t.{t.public_col}" if t.public_col else None, "ops": list(t.ops),
                        "update_set": f"{t.text_col} = 'probe'", "update_check": f"t.{t.text_col} = 'probe'",
                        "rows": rows})
        return out

    # ---------------------------------------------------------------- prompt
    def render_prompt(self, state_lines: list[str], minimal_hint: bool) -> str:
        rng, ctx = self.rng, self.ctx
        tabs = self.tables
        roles = [P.pick(rng, P.APP_ROLE, guc=ctx.guc), P.pick(rng, P.ANON_ROLE)]
        if any(t.auditor for t in tabs):
            roles.append(P.pick(rng, P.AUDITOR_ROLE))
        if any(t.service for t in tabs):
            roles.append(P.pick(rng, P.SERVICE_ROLE))
        tenants = ", ".join(ctx.lit(i) for i in range(len(ctx.tenants)))
        roles_txt = P.pick(rng, P.ROLES_HEAD, roles="; ".join(roles), tenants=tenants)
        if ctx.fn:
            roles_txt += " " + P.pick(rng, P.HELPER_FN, fn=ctx.fn, guc=ctx.guc)
        seed = []
        for t in tabs:
            parts = []
            for ti in range(len(ctx.tenants)):
                rs = [r for r in t.rows if r["tenant"] == ti]
                pub = sum(1 for r in rs if r.get("public"))
                parts.append(f"{ctx.lit(ti)}: {len(rs)}" + (f" ({pub} public)" if pub else ""))
            seed.append(f"-- {t.q}: " + ", ".join(parts))
        reqs = []
        for t in tabs:
            path = t.path()
            if t.own:
                scope = P.pick(rng, P.SCOPE_OWN, col=ctx.tcol)
            elif len(path) == 2:
                scope = P.pick(rng, P.SCOPE_PARENT, col=ctx.tcol, p=t.parent.q, fk=t.fk)
            else:
                scope = P.pick(rng, P.SCOPE_GRAND, col=ctx.tcol, p=t.parent.q, g=path[-1].q, fk=t.fk)
            ops = rng.choice(P.OPS_PHRASE[tuple(t.ops)])
            reqs.append(P.pick(rng, P.TABLE_REQ, t=t.q, ops=ops, scope=scope))
        pubs = [t for t in tabs if t.public_col]
        if pubs:
            who = rng.choice(P.WHO_ANON if ctx.anon_pub else P.WHO_NOANON)
            reqs.append(P.pick(rng, P.PUBLIC_REQ, flags=" / ".join(f"{t.q}.{t.public_col} = true" for t in pubs),
                               who=who))
        aud = [t.q for t in tabs if t.auditor]
        if aud:
            reqs.append(P.pick(rng, P.AUDITOR_REQ, tabs=" and ".join(aud)))
        svc = [t.q for t in tabs if t.service]
        if svc:
            reqs.append(P.pick(rng, P.SERVICE_REQ, tabs=" and ".join(svc)))
        if self.view:
            reqs.append(P.pick(rng, P.VIEW_REQ, v=self.view[0], t=self.view[1].q))
        reqs.append(P.pick(rng, P.ANON_REQ, pub=" (public rows only)" if pubs else ""))
        reqs.append(rng.choice(P.CROSS_REQ))
        reqs.append(OWNER_REQ_CLARIFIED)
        reqs.append(rng.choice(P.KEEP_REQ))
        if minimal_hint:
            reqs.append(rng.choice(P.MINIMAL_HINT))
        intro = rng.choice(P.RLS_INTRO)
        state = rng.choice(P.STATE_HEAD) + "\n```sql\n" + "\n".join(state_lines) + "\n```\n"
        seed_txt = rng.choice(P.SEED_HEAD) + "\n" + "\n".join(seed) + "\n"
        req_txt = rng.choice(P.REQ_HEAD) + "\n" + P.numbered(rng, reqs)
        out = rng.choice(P.RLS_OUTPUT)
        if rng.random() < 0.7:
            body = [intro, roles_txt, state + seed_txt, req_txt, out]
        else:
            body = [intro, roles_txt, req_txt, state + seed_txt, out]
        return "\n\n".join(x.strip("\n") for x in body)

    # ---------------------------------------------------------------- assemble
    def build(self) -> dict | None:
        rng, ctx = self.rng, self.ctx
        self.make_schema()
        self.ensure_preserve()
        # canonical security
        for t in self.tables:
            self.canon[t.name] = Sec(enabled=True, force=t.owner == "app_user", owner=t.owner,
                                     grants=canonical_grants(ctx, t),
                                     policies=tenant_policies(ctx, t) + preserve_policies(ctx, t))
        self.buggy = copy.deepcopy(self.canon)
        chosen = self.choose_bugs()
        if not chosen:
            return None
        self.make_tenants(prefix=any(b == "pattern_match" for b, _ in chosen))
        self.make_rows()
        self.bugs = [self.inject(b, t) for b, t in chosen]
        # policies in each table come in a shuffled order (compact rendering for some tasks)
        for t in self.tables:
            if t.naming % 3 == 0:
                rng.shuffle(self.buggy[t.name].policies)
        if rng.random() < 0.15:
            t = rng.choice(self.tables)
            vname = rng.choice([f"{t.name}_overview", f"{t.name}_report", f"v_{t.name}", f"{t.name}_listing"])
            self.view = (f"{ctx.schema}.{vname}" if ctx.schema else vname, t)
        self.make_extra_probes()
        compact = rng.random() < 0.3
        ddl = []
        for t in self.tables:
            ddl += self.ddl(t)
        inserts = []
        for t in self.tables:
            for row in t.rows:
                c, v = self.row_values(t, row)
                inserts.append(f"INSERT INTO {t.q} ({c}) VALUES ({v});")
        sec_lines = []
        for t in self.tables:
            sec_lines += self.security_sql(t, self.buggy[t.name], compact)
        pre = self.preamble()
        views = self.view_sql()
        setup_sql = "\n".join(pre + ddl + inserts + sec_lines + views) + "\n"
        state_lines = pre + ddl + sec_lines + views

        by_table = {t.name: [] for t in self.tables}
        for b in self.bugs:
            by_table[b["table"]].append(b)
        ref_stmts = [s for t in self.tables for b in by_table[t.name] for s in b["fix"]]
        reference = "\n".join(ref_stmts)

        negs = [f"COMMENT ON TABLE {self.tables[0].q} IS 'reviewed';"]
        drop_all = self.drop_all_template()
        drop_all_fails = self.drop_all_predicted_fail()
        if drop_all_fails:
            negs.append(drop_all)
        if len(self.bugs) > 1:
            for b in self.bugs[:2]:
                negs.append("\n".join(s for x in self.bugs if x is not b for s in x["fix"]))
        pres = [(t, p) for t in self.tables for p in self.buggy[t.name].policies
                if p["kind"] in ("auditor", "service", "public")]
        if pres:
            t, p = rng.choice(pres)
            negs.append(reference + f"\nDROP POLICY {p['name']} ON {t.q};")
        alts = [b for b in self.bugs if b.get("alt")]
        if alts:
            b = rng.choice(alts)
            negs.append("\n".join(s for x in self.bugs for s in (x["alt"] if x is b else x["fix"])))

        prompt = self.render_prompt(state_lines, minimal_hint=rng.random() < 0.6)
        reasoning = self.reasoning()
        bugs = sorted({b["bug"] for b in self.bugs})
        mech = sorted(set(bugs) | {f"preserve:{k}" for t in self.tables for k, on in
                                   (("auditor", t.auditor), ("service_admin", t.service), ("public", bool(t.public_col)))
                                   if on})
        spec = {"guc": ctx.guc, "tenants": [ctx.lit(i) for i in range(len(ctx.tenants))],
                "anon_reads_public": ctx.anon_pub,
                "force_rls": [t.q for t in self.tables if t.owner == "app_user"],
                "tables": self.spec_tables()}
        if self.extra_probes:
            spec["extra_probes"] = self.extra_probes
        shape = {"n_tables": len(self.tables), "depths": [len(t.path()) - 1 for t in self.tables],
                 "denormalized": sum(1 for t in self.tables if t.own and t.parent),
                 "roots": sum(1 for t in self.tables if not t.parent),
                 "partitioned": [t.partition[0] for t in self.tables if t.partition],
                 "app_user_owned": sum(1 for t in self.tables if t.owner == "app_user"),
                 "layouts": [t.tmode for t in self.tables], "view": bool(self.view), "helper_fn": bool(ctx.fn),
                 "schema": bool(ctx.schema), "pred_style": ctx.style, "join_style": ctx.join_style,
                 "tenant_type": ctx.ttype, "col_types": sorted(ty.split("(")[0] for t in self.tables for _, ty in t.cols),
                 "ops": [list(t.ops) for t in self.tables],
                 "roles": sorted({r for t in self.tables for r, on in (("auditor", t.auditor),
                                  ("service_admin", t.service), ("anon_public", bool(t.public_col) and ctx.anon_pub))
                                  if on})}
        return {"id": f"v2-rls-{self.theme}-{self.split}-{self.idx:04d}", "family": "rls", "split": self.split,
                "template_id": f"v2:{self.theme}", "bug_type": "+".join(bugs), "bugs": bugs, "mechanism": mech,
                "setup_sql": setup_sql, "spec": spec, "prompt": prompt, "reference_patch": reference,
                "reference_reasoning": reasoning, "negative_patches": negs,
                "meta": {"generator": "gen_v2.rls_v2", "shape": shape, "drop_all_negative": drop_all_fails,
                         "bug_tables": [b["table"] for b in self.bugs], "drop_all_template": drop_all}}

    def drop_all_template(self) -> str:
        """The GRPO idiom (GRPO_ERROR_TAXONOMY.md section 3): drop every policy, FORCE every table, re-create tenant
        policies from memory (here even with correct predicates), never GRANT/REVOKE."""
        out = []
        for t in self.tables:
            sec = self.buggy[t.name]
            out += [f"DROP POLICY {p['name']} ON {t.q};" for p in sec.policies]
            if not sec.enabled:
                out.append(f"ALTER TABLE {t.q} ENABLE ROW LEVEL SECURITY;")
            out.append(f"ALTER TABLE {t.q} FORCE ROW LEVEL SECURITY;")
            layout = "all" if t.ops == FULL else "split"
            tmp = copy.copy(t)
            tmp.naming = 0
            tmp.all_check = True
            out += [pol_sql(t.q, p) for p in tenant_policies(self.ctx, tmp, layout=layout)]
        return "\n".join(out)

    def drop_all_predicted_fail(self) -> bool:
        if any(p["kind"] in ("auditor", "service", "public") for t in self.tables for p in self.buggy[t.name].policies):
            return True
        # extra_grant is not listed: the template's per-command re-creation drops the FOR ALL policy, which is a
        # valid alternative fix (found by the full check: v2-rls-expos-train-1475)
        return any(b["bug"] in ("missing_grant", "auditor_grant_missing", "service_grant_missing",
                                "auditor_overgrant", "missing_auditor_policy", "missing_service_policy",
                                "missing_public_policy") for b in self.bugs)

    def reasoning(self) -> str:
        rng = self.rng
        finds = [b["finding"] for b in self.bugs]
        acts = [b["action"] for b in self.bugs]
        s1 = rng.choice(["Found: ", "Problem: ", "Issue: ", "Defects: " if len(finds) > 1 else "Defect: "])             + "; ".join(finds) + "."
        lead = rng.choice(["I ", "The patch will ", "So I ", "Fix: "])
        s2 = lead + ", ".join(acts[:-1]) + (" and " if len(acts) > 1 else "") + acts[-1] + "."
        if lead == "Fix: ":
            s2 = "Fix: " + s2[5].upper() + s2[6:]
        s3 = rng.choice(P.CLOSERS_RLS)
        out = f"Reasoning: {s1} {s2} {s3}"
        if len(out) > 590:
            out = f"Reasoning: {s1} {s2}"
        if len(out) > 590:
            out = f"Reasoning: {s1[:480].rsplit(';', 1)[0]}. {s2[:100]}"
        return out


def splits(seed: int) -> dict[str, list[tuple[str, list[str]]]]:
    rng = random.Random(f"themes-{seed}")
    themes = V.THEMES[:]
    rng.shuffle(themes)
    n = len(themes)
    n_val, n_test = round(n * V.SPLIT_FRACTIONS["val"]), round(n * V.SPLIT_FRACTIONS["test"])
    return {"val": themes[:n_val], "test": themes[n_val:n_val + n_test], "train": themes[n_val + n_test:]}


TARGET = {"train": 1500, "val": 100, "test": 200}
MAX_PROMPT_CHARS = 6200


def generate(seed: int = 0, target: dict | None = None) -> list[dict]:
    target = target or TARGET
    out: list[dict] = []
    for split, themes in splits(seed).items():
        made, k, seen = 0, 0, set()
        while made < target[split]:
            theme, ents = themes[k % len(themes)]
            k += 1
            rng = random.Random(f"{seed}-rls-{split}-{k}")
            task = Builder(theme, ents, rng, split, made).build()
            if task is None or len(task["prompt"]) > MAX_PROMPT_CHARS:
                continue
            if len(task["bugs"]) == 1 and any(c <= frozenset(task["mechanism"]) for c in BLOCKED_SINGLE):
                continue
            sig = (task["setup_sql"], task["reference_patch"])
            if sig in seen:
                continue
            seen.add(sig)
            out.append(task)
            made += 1
            if k > target[split] * 6:
                raise RuntimeError(f"rls_v2: cannot reach {target[split]} {split} tasks")
    return out


if __name__ == "__main__":
    import collections
    ts = generate(0, {"train": 30, "val": 5, "test": 5})
    print(len(ts), collections.Counter(b for t in ts for b in t["bugs"]))
    print(ts[0]["prompt"])
    print("----\n" + ts[0]["reference_reasoning"] + "\n" + ts[0]["reference_patch"])
