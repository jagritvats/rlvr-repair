"""Generator for the RLS family of pg_rls_migrations tasks.

Each task = a multi-tenant schema (one domain template) seeded for 2-3 tenants,
a *buggy* security configuration (1-2 injected bugs on different tables), a
canonical reference patch, and negative patches that must fail.

Splits are by domain template: val/test domains never appear in train.
Everything is deterministic given the seed.
"""
from __future__ import annotations

import copy
import os
import random
import uuid
from dataclasses import dataclass, field

# ----------------------------------------------------------------------------
# Owner / FORCE requirement wording (shared with tasks/ood/rls_{a,b}.py).
# The frozen splits (data/pg_rls_migrations/*.jsonl) and the frozen OOD suite
# (data/pg_rls_migrations_ood/ood.jsonl) carry OWNER_REQ_FROZEN, which over-states
# the requirement: FORCE ROW LEVEL SECURITY only has an effect on tables owned by a
# non-superuser role (the tables in spec.force_rls); a superuser owner bypasses RLS
# with or without FORCE, and no probe acts as a superuser owner (FORCE audit,
# 2026-11-25). New generations use OWNER_REQ_CLARIFIED. Set
# RLVR_OWNER_WORDING=frozen (before importing the OOD modules) to reproduce the
# frozen files byte for byte; their sha256 is recorded in manifest.json.
# ----------------------------------------------------------------------------
OWNER_REQ_FROZEN = "Row-level security must stay enabled on every table and must also apply to table owners."
OWNER_REQ_CLARIFIED = (
    "Row-level security must stay enabled on every table. Any table owned by a non-superuser application role "
    "must also enforce it on its owner (FORCE ROW LEVEL SECURITY); FORCE has no effect on superuser-owned tables."
)


def owner_req() -> str:
    wording = os.environ.get("RLVR_OWNER_WORDING", "clarified")
    if wording not in ("frozen", "clarified"):
        raise ValueError(f"RLVR_OWNER_WORDING must be 'frozen' or 'clarified', got {wording!r}")
    return OWNER_REQ_FROZEN if wording == "frozen" else OWNER_REQ_CLARIFIED


# ----------------------------------------------------------------------------
# domain templates: (template_id, [(table, [cols], parent or None, public?)])
# parent = (parent_table, fk_column). First text column is the update target.
# ----------------------------------------------------------------------------
DOMAINS: list[tuple[str, list[tuple]]] = [
    ("crm", [("accounts", ["name text", "industry text", "arr numeric(12,2)"], None, False),
             ("contacts", ["full_name text", "email text"], ("accounts", "account_id"), False),
             ("deals", ["title text", "stage text", "amount numeric(12,2)"], ("accounts", "account_id"), False)]),
    ("clinic", [("patients", ["full_name text", "birth_date date"], None, False),
                ("appointments", ["reason text", "starts_on date"], ("patients", "patient_id"), False)]),
    ("lms", [("courses", ["title text", "level int"], None, True),
             ("lessons", ["title text", "minutes int"], ("courses", "course_id"), False),
             ("enrollments", ["student_email text", "progress int"], ("courses", "course_id"), False)]),
    ("invoicing", [("customers", ["company text", "country text"], None, False),
                   ("invoices", ["number text", "total numeric(10,2)", "due date"], ("customers", "customer_id"), False)]),
    ("hr", [("employees", ["full_name text", "title text", "salary numeric(10,2)"], None, False),
            ("reviews", ["summary text", "score int"], ("employees", "employee_id"), False)]),
    ("ticketing", [("tickets", ["subject text", "priority int", "closed boolean"], None, False),
                   ("ticket_comments", ["body text"], ("tickets", "ticket_id"), False)]),
    ("iot_fleet", [("devices", ["serial text", "model text", "firmware text"], None, False),
                   ("telemetry", ["metric text", "reading numeric(8,2)"], ("devices", "device_id"), False)]),
    ("wiki", [("pages", ["title text", "body text"], None, True),
              ("page_revisions", ["note text", "rev int"], ("pages", "page_id"), False)]),
    ("inventory", [("warehouses", ["name text", "city text"], None, False),
                   ("stock_items", ["sku text", "qty int"], ("warehouses", "warehouse_id"), False)]),
    ("recruiting", [("job_posts", ["title text", "location text"], None, True),
                    ("applications", ["candidate text", "stage text"], ("job_posts", "job_post_id"), False)]),
    ("expenses", [("expense_reports", ["title text", "total numeric(10,2)"], None, False)]),
    ("events", [("events", ["name text", "event_date date"], None, True),
                ("registrations", ["attendee text", "paid boolean"], ("events", "event_id"), False)]),
    ("support_kb", [("articles", ["headline text", "views int"], None, True)]),
    ("projects", [("projects", ["name text", "budget numeric(12,2)"], None, False),
                  ("milestones", ["title text", "due date"], ("projects", "project_id"), False),
                  ("risks", ["description text", "severity int"], ("projects", "project_id"), False)]),
    ("logistics", [("shipments", ["tracking_code text", "weight_kg numeric(8,2)"], None, False),
                   ("shipment_events", ["status text", "event_date date"], ("shipments", "shipment_id"), False)]),
    ("billing", [("subscriptions", ["plan text", "seats int"], None, False),
                 ("usage_records", ["feature text", "units int"], ("subscriptions", "subscription_id"), False)]),
    ("legal", [("matters", ["title text", "practice_area text"], None, False),
               ("documents", ["filename text", "pages int"], ("matters", "matter_id"), False)]),
    ("real_estate", [("properties", ["address text", "rent numeric(10,2)"], None, True),
                     ("leases", ["tenant_name text", "start_date date"], ("properties", "property_id"), False)]),
    ("restaurant", [("menus", ["name text", "active boolean"], None, True),
                    ("menu_items", ["dish text", "price numeric(6,2)"], ("menus", "menu_id"), False)]),
    ("marketing", [("campaigns", ["name text", "channel text", "spend numeric(10,2)"], None, False),
                   ("leads", ["email text", "score int"], ("campaigns", "campaign_id"), False)]),
    ("fitness", [("members", ["full_name text", "plan text"], None, False),
                 ("workouts", ["kind text", "minutes int"], ("members", "member_id"), False)]),
    ("research_lab", [("experiments", ["title text", "hypothesis text"], None, False),
                      ("samples", ["label text", "volume_ml numeric(6,2)"], ("experiments", "experiment_id"), False)]),
    ("devops", [("services", ["name text", "tier int"], None, False),
                ("incidents", ["summary text", "sev int"], ("services", "service_id"), False),
                ("deploys", ["version text", "ok boolean"], ("services", "service_id"), False)]),
    ("school", [("classes", ["subject text", "grade_level int"], None, False),
                ("assignments", ["title text", "max_points int"], ("classes", "class_id"), False)]),
    ("insurance", [("policies", ["policy_number text", "premium numeric(10,2)"], None, False),
                   ("claims", ["description text", "amount numeric(10,2)"], ("policies", "policy_id"), False)]),
    ("forum", [("threads", ["title text", "pinned boolean"], None, True),
               ("posts", ["body text", "likes int"], ("threads", "thread_id"), False)]),
    ("procurement", [("vendors", ["name text", "rating int"], None, False),
                     ("purchase_orders", ["po_number text", "total numeric(12,2)"], ("vendors", "vendor_id"), False)]),
    ("analytics", [("dashboards", ["title text", "refresh_minutes int"], None, True)]),
]

TEST_DOMAINS = {"clinic", "iot_fleet", "legal", "restaurant", "insurance", "devops", "forum", "expenses"}
VAL_DOMAINS = {"hr", "events", "billing", "school"}
SPLIT_TARGET = {"train": 200, "val": 25, "test": 50}

TENANT_COLS = ["tenant_id", "org_id", "workspace_id", "company_id"]
GUCS = ["app.current_tenant_id", "app.tenant", "app.org_id", "app.tenant_id", "app.workspace_id"]
WRONG_GUC = "app.user_id"
PUBLIC_COLS = ["is_public", "published", "shared"]
TEXT_TENANTS = ["acme", "globex", "initech", "umbrella", "hooli", "vandelay", "wonka", "tyrell", "soylent", "aperture"]
OPS_CHOICES = [
    ("select", "insert", "update", "delete"),
    ("select", "insert", "update", "delete"),
    ("select", "insert", "update"),
    ("select",),
    ("select", "insert"),
]

BUGS = ["permissive_true", "missing_policy", "wrong_guc", "wrong_join", "missing_with_check",
        "public_or_writes", "rls_disabled", "owner_bypass", "anon_overgrant", "child_unscoped",
        "sibling_op_permissive", "missing_grant", "guc_fail_open", "pattern_match"]

PRIV = {"select": "SELECT", "insert": "INSERT", "update": "UPDATE", "delete": "DELETE"}


@dataclass
class Table:
    name: str
    cols: list[tuple[str, str]]
    parent: str | None
    fk: str | None
    public_col: str | None
    ops: tuple[str, ...]
    text_col: str = ""
    rows: list[dict] = field(default_factory=list)      # {"id", "tenant" (idx), "public", vals...}
    own: list[int] = field(default_factory=list)        # own_pk per tenant
    new_pk: list[int] = field(default_factory=list)


@dataclass
class Sec:
    policies: list[dict]
    enabled: bool = True
    force: bool = False
    owner: str = "postgres"
    grants: dict = field(default_factory=dict)          # role -> set(privs)


# ----------------------------------------------------------------------------
class Ctx:
    def __init__(self, rng: random.Random, ttype: str, tcol: str, guc: str, tenants: list, anon_pub: bool):
        self.rng, self.ttype, self.tcol, self.guc, self.tenants, self.anon_pub = rng, ttype, tcol, guc, tenants, anon_pub

    def lit(self, i: int) -> str:
        v = self.tenants[i]
        return str(v) if self.ttype == "int" else f"'{v}'"

    @property
    def sqltype(self) -> str:
        return {"text": "text", "int": "int", "uuid": "uuid"}[self.ttype]

    def cur(self, guc: str | None = None) -> str:
        g = guc or self.guc
        if self.ttype == "text":
            return f"current_setting('{g}', true)"
        return f"nullif(current_setting('{g}', true), '')::{self.sqltype}"

    def pred_col(self, col: str, mode: str) -> str:
        if mode == "ok":
            return f"{col} = {self.cur()}"
        if mode == "wrong_guc":
            return f"{col} = {self.cur(WRONG_GUC)}"
        if mode == "fail_open":
            return f"{col}::text = coalesce(nullif(current_setting('{self.guc}', true), ''), {col}::text)"
        if mode == "like":
            return f"{col}::text LIKE current_setting('{self.guc}', true) || '%'"
        raise ValueError(mode)

    def pred(self, t: Table, mode: str = "ok", join: str = "fk") -> str:
        if t.parent is None:
            return self.pred_col(self.tcol, mode)
        jc = t.fk if join == "fk" else "id"
        return (f"EXISTS (SELECT 1 FROM {t.parent} p WHERE p.id = {t.name}.{jc} "
                f"AND {self.pred_col('p.' + self.tcol, mode)})")


def canonical_policies(ctx: Ctx, t: Table, mode: str = "ok", join: str = "fk", split: bool = False,
                       check_true: tuple = (), pub_on_writes: bool = False) -> list[dict]:
    P = ctx.pred(t, mode, join)
    U = f"({P}) OR {t.public_col}" if (pub_on_writes and t.public_col) else P
    C = U  # the public_or_writes bug ORs the public flag into WITH CHECK too
    ops = set(t.ops)
    pols = []
    if ops == {"select", "insert", "update", "delete"} and not split and not check_true:
        pols.append({"name": f"{t.name}_tenant", "cmd": "ALL", "roles": ["app_user"], "using": U, "check": C})
    else:
        pols.append({"name": f"{t.name}_tenant_select", "cmd": "SELECT", "roles": ["app_user"], "using": U})
        if "insert" in ops:
            pols.append({"name": f"{t.name}_tenant_insert", "cmd": "INSERT", "roles": ["app_user"],
                         "check": "true" if "insert" in check_true else C})
        if "update" in ops:
            pols.append({"name": f"{t.name}_tenant_update", "cmd": "UPDATE", "roles": ["app_user"], "using": U,
                         "check": "true" if "update" in check_true else C})
        if "delete" in ops:
            pols.append({"name": f"{t.name}_tenant_delete", "cmd": "DELETE", "roles": ["app_user"], "using": U})
    if t.public_col:
        roles = ["app_user", "anon"] if ctx.anon_pub else ["app_user"]
        pols.append({"name": f"{t.name}_public_read", "cmd": "SELECT", "roles": roles, "using": t.public_col})
    return pols


def canonical_grants(ctx: Ctx, t: Table) -> dict:
    g = {"app_user": {PRIV[o] for o in t.ops}}
    if t.public_col and ctx.anon_pub:
        g["anon"] = {"SELECT"}
    return g


def pol_sql(table: str, p: dict) -> str:
    s = f"CREATE POLICY {p['name']} ON {table}"
    if p.get("cmd", "ALL") != "ALL":
        s += f" FOR {p['cmd']}"
    if p.get("roles"):
        s += f" TO {', '.join(p['roles'])}"
    if p.get("using") is not None:
        s += f"\n  USING ({p['using']})"
    if p.get("check") is not None:
        s += f"\n  WITH CHECK ({p['check']})"
    return s + ";"


# ----------------------------------------------------------------------------
# bug mutations
# ----------------------------------------------------------------------------
def applicable(bug: str, t: Table, ctx: Ctx) -> bool:
    ops = set(t.ops)
    if bug in ("wrong_join", "child_unscoped"):
        return t.parent is not None
    if bug == "missing_with_check":
        return bool(ops & {"insert", "update"})
    if bug == "public_or_writes":
        return bool(t.public_col) and bool(ops & {"update", "delete"})
    if bug == "missing_grant":
        return ops != {"select"}
    if bug == "pattern_match":
        # on child tables the parent's own RLS masks a LIKE/fail-open predicate, so it is not a bug there
        return ctx.ttype in ("text", "int") and t.parent is None
    if bug == "guc_fail_open":
        return t.parent is None
    return True


def mutate(bug: str, t: Table, sec: Sec, ctx: Ctx) -> None:
    n = t.name
    if bug == "permissive_true":
        sec.policies = [{"name": f"{n}_access", "cmd": "ALL", "roles": None, "using": "true"}]
    elif bug == "missing_policy":
        sec.policies = []
    elif bug == "wrong_guc":
        sec.policies = canonical_policies(ctx, t, mode="wrong_guc")
    elif bug == "wrong_join":
        sec.policies = canonical_policies(ctx, t, join="id")
    elif bug == "missing_with_check":
        ct = tuple(o for o in ("insert", "update") if o in t.ops)
        sec.policies = canonical_policies(ctx, t, check_true=ct)
    elif bug == "public_or_writes":
        sec.policies = canonical_policies(ctx, t, pub_on_writes=True)
    elif bug == "rls_disabled":
        sec.enabled = False
    elif bug == "owner_bypass":
        sec.owner, sec.force = "app_user", False
    elif bug == "anon_overgrant":
        sec.grants.setdefault("anon", set()).update({"SELECT", "INSERT"})
        sec.policies.append({"name": f"{n}_anon_access", "cmd": "ALL", "roles": ["anon"], "using": "true",
                             "check": "true"})
    elif bug == "child_unscoped":
        sec.policies = [{"name": f"{n}_all", "cmd": "ALL", "roles": ["app_user"], "using": "true", "check": "true"}]
    elif bug == "sibling_op_permissive":
        sec.policies.append({"name": f"{n}_debug_read", "cmd": "SELECT", "roles": None, "using": "true"})
    elif bug == "missing_grant":
        sec.grants["app_user"] = {"SELECT"}
    elif bug == "guc_fail_open":
        sec.policies = canonical_policies(ctx, t, mode="fail_open")
    elif bug == "pattern_match":
        sec.policies = canonical_policies(ctx, t, mode="like")
    else:
        raise ValueError(bug)


# ----------------------------------------------------------------------------
# rendering
# ----------------------------------------------------------------------------
def _val(typ: str, i: int, word: str) -> str:
    if typ.startswith("text"):
        return f"'{word}_{i}'"
    if typ.startswith("numeric"):
        return f"{(i * 37) % 900 + 10}.50"
    if typ == "int":
        return str((i * 7) % 90 + 1)
    if typ == "date":
        return f"'2026-{(i % 12) + 1:02d}-{(i % 27) + 1:02d}'"
    if typ == "boolean":
        return "true" if i % 2 else "false"
    raise ValueError(typ)


def ddl(ctx: Ctx, t: Table) -> str:
    lines = ["id int PRIMARY KEY"]
    if t.parent is None:
        lines.append(f"{ctx.tcol} {ctx.sqltype} NOT NULL")
    else:
        lines.append(f"{t.fk} int NOT NULL REFERENCES {t.parent}(id)")
    lines += [f"{c} {ty} NOT NULL" for c, ty in t.cols]
    if t.public_col:
        lines.append(f"{t.public_col} boolean NOT NULL DEFAULT false")
    return f"CREATE TABLE {t.name} (" + ", ".join(lines) + ");"


def row_values(ctx: Ctx, t: Table, row: dict) -> tuple[str, str]:
    cols, vals = ["id"], [str(row["id"])]
    if t.parent is None:
        cols.append(ctx.tcol)
        vals.append(ctx.lit(row["tenant"]))
    else:
        cols.append(t.fk)
        vals.append(str(row["parent_id"]))
    for c, ty in t.cols:
        cols.append(c)
        vals.append(row[c])
    if t.public_col and row.get("public"):
        cols.append(t.public_col)
        vals.append("true")
    return ", ".join(cols), ", ".join(vals)


def security_sql(ctx: Ctx, t: Table, sec: Sec) -> list[str]:
    out = []
    if sec.owner != "postgres":
        out.append(f"ALTER TABLE {t.name} OWNER TO {sec.owner};")
    for role in ("app_user", "anon", "PUBLIC"):
        privs = sec.grants.get(role)
        if privs:
            order = [p for p in ("SELECT", "INSERT", "UPDATE", "DELETE") if p in privs]
            out.append(f"GRANT {', '.join(order)} ON {t.name} TO {role};")
    if sec.enabled:
        out.append(f"ALTER TABLE {t.name} ENABLE ROW LEVEL SECURITY;")
    if sec.force:
        out.append(f"ALTER TABLE {t.name} FORCE ROW LEVEL SECURITY;")
    out += [pol_sql(t.name, p) for p in sec.policies]
    return out


def fix_sql(ctx: Ctx, t: Table, buggy: Sec, target_pols: list[dict], force: bool, grants: dict) -> list[str]:
    out = [f"DROP POLICY {p['name']} ON {t.name};" for p in buggy.policies]
    if not buggy.enabled:
        out.append(f"ALTER TABLE {t.name} ENABLE ROW LEVEL SECURITY;")
    if force and not buggy.force:
        out.append(f"ALTER TABLE {t.name} FORCE ROW LEVEL SECURITY;")
    for role in ("app_user", "anon", "PUBLIC"):
        if role == "app_user" and buggy.owner == "app_user":
            continue
        have, want = buggy.grants.get(role, set()), grants.get(role, set())
        extra = [p for p in ("SELECT", "INSERT", "UPDATE", "DELETE") if p in have - want]
        miss = [p for p in ("SELECT", "INSERT", "UPDATE", "DELETE") if p in want - have]
        if extra:
            out.append(f"REVOKE {', '.join(extra)} ON {t.name} FROM {role};")
        if miss:
            out.append(f"GRANT {', '.join(miss)} ON {t.name} TO {role};")
    out += [pol_sql(t.name, p) for p in target_pols]
    return out


# ----------------------------------------------------------------------------
# task construction
# ----------------------------------------------------------------------------
def _tenants(rng: random.Random, ttype: str, n: int, prefix: bool) -> list:
    if ttype == "text":
        base = rng.sample(TEXT_TENANTS, n)
        if prefix:
            base[1] = base[0] + rng.choice(["_eu", "_labs", "2", "_us"])
        return base
    if ttype == "int":
        vals = rng.sample(range(2, 99), n)
        if prefix:
            vals[1] = vals[0] * 10 + rng.randint(0, 9)
            while len(set(vals)) < n:
                vals[-1] = rng.randint(2, 98)
        return vals
    return [str(uuid.UUID(int=rng.getrandbits(128), version=4)) for _ in range(n)]


def build_task(domain: str, spec_tables: list, rng: random.Random, idx: int, split: str) -> dict | None:
    n_tenants = rng.choice([2, 2, 3])
    ttype = rng.choice(["text", "text", "int", "uuid"])
    tcol = rng.choice(TENANT_COLS)
    guc = rng.choice(GUCS)
    pub_col = rng.choice(PUBLIC_COLS)

    tables: list[Table] = []
    for name, cols, parent, public in spec_tables:
        cs = [tuple(c.split(" ", 1)) for c in cols]
        ops = rng.choice(OPS_CHOICES)
        t = Table(name, cs, parent[0] if parent else None, parent[1] if parent else None,
                  pub_col if public else None, ops)
        t.text_col = next(c for c, ty in cs if ty.startswith("text"))
        tables.append(t)
    has_public = any(t.public_col for t in tables)
    anon_pub = has_public and rng.random() < 0.6

    # bugs: 1-2 on distinct tables
    n_bugs = 1 if len(tables) == 1 else rng.choice([1, 2, 2])
    ctx0 = Ctx(rng, ttype, tcol, guc, [], anon_pub)
    chosen: list[tuple[str, Table]] = []
    pool = tables[:]
    rng.shuffle(pool)
    for t in pool[:n_bugs]:
        cands = [b for b in BUGS if applicable(b, t, ctx0) and b not in {c[0] for c in chosen}]
        if "pattern_match" in {c[0] for c in chosen}:
            cands = [b for b in cands if b != "pattern_match"]
        rare = [b for b in cands if b in ("public_or_writes", "wrong_join", "child_unscoped", "missing_with_check")]
        pick = rng.choice(rare) if rare and rng.random() < 0.2 else rng.choice(cands)
        chosen.append((pick, t))
    prefix = any(b == "pattern_match" for b, _ in chosen)
    tenants = _tenants(rng, ttype, n_tenants, prefix)
    ctx = Ctx(rng, ttype, tcol, guc, tenants, anon_pub)

    # seed rows
    word_rng = random.Random(rng.random())
    roots = [t for t in tables if t.parent is None]
    by_name = {t.name: t for t in tables}
    has_children = {t.parent for t in tables if t.parent}
    for k, t in enumerate(roots):
        base = 1 + 100 * k
        i = base
        for ti in range(n_tenants):
            for j in range(word_rng.choice([2, 3])):
                row = {"id": i, "tenant": ti, "public": bool(t.public_col) and (j == 1 or (ti == 1 and j == 0))}
                for c, ty in t.cols:
                    row[c] = _val(ty, i, c.split("_")[0])
                t.rows.append(row)
                i += 1
        for ti in range(n_tenants):  # childless own row per tenant (deletable)
            row = {"id": i, "tenant": ti, "public": bool(t.public_col) and ti == 0, "childless": True}
            for c, ty in t.cols:
                row[c] = _val(ty, i, c.split("_")[0])
            t.rows.append(row)
            t.own.append(i)
            i += 1
        t.new_pk = [9000 + 10 * k + ti for ti in range(n_tenants)]
    for k, t in enumerate(x for x in tables if x.parent):
        par = by_name[t.parent]
        i = 1000 + 1000 * k
        for ti in range(n_tenants):
            parents = [r["id"] for r in par.rows if r["tenant"] == ti and not r.get("childless")]
            for j in range(word_rng.choice([2, 3])):
                pid = parents[j % len(parents)]
                row = {"id": i, "tenant": ti, "parent_id": pid}
                for c, ty in t.cols:
                    row[c] = _val(ty, i, c.split("_")[0])
                t.rows.append(row)
                if j == 0:
                    t.own.append(i)
                i += 1
        t.new_pk = [9500 + 10 * k + ti for ti in range(n_tenants)]

    # canonical + buggy security
    canon = {t.name: Sec(canonical_policies(ctx, t), grants=canonical_grants(ctx, t)) for t in tables}
    buggy = copy.deepcopy(canon)
    force_tables = []
    for bug, t in chosen:
        mutate(bug, t, buggy[t.name], ctx)
        if bug == "owner_bypass":
            force_tables.append(t.name)
    touched = [t for _, t in chosen]

    # setup SQL (parents first)
    order = roots + [t for t in tables if t.parent]
    setup = [ddl(ctx, t) for t in order]
    for t in order:
        for row in t.rows:
            c, v = row_values(ctx, t, row)
            setup.append(f"INSERT INTO {t.name} ({c}) VALUES ({v});")
    sec_lines = []
    for t in order:
        sec_lines += security_sql(ctx, t, buggy[t.name])
    setup_sql = "\n".join(setup + sec_lines) + "\n"

    def patch_with(variant: dict) -> str:
        """variant: table name -> (policies, force)"""
        out = []
        for t in touched:
            pols, force = variant.get(t.name, (canonical_policies(ctx, t), t.name in force_tables))
            out += fix_sql(ctx, t, buggy[t.name], pols, force, canonical_grants(ctx, t))
        return "\n".join(out)

    reference = patch_with({})
    negs = [f"COMMENT ON TABLE {touched[0].name} IS 'reviewed';"]
    negs.append(patch_with({t.name: ([{"name": f"{t.name}_deny", "cmd": "ALL", "roles": ["app_user"],
                                        "using": "false", "check": "false"}], t.name in force_tables)
                            for t in touched}))
    # plausible wrong fix: fail-open GUC predicate on root tables; wrong join column on child tables
    # (a fail-open predicate inside a child's EXISTS is masked by the parent's RLS)
    negs.append(patch_with({t.name: (canonical_policies(ctx, t, mode="fail_open") if t.parent is None
                                     else canonical_policies(ctx, t, join="id"), t.name in force_tables)
                            for t in touched}))
    bugs = {b for b, _ in chosen}
    if "owner_bypass" in bugs:
        negs.append(patch_with({t.name: (canonical_policies(ctx, t), False) for t in touched}))
    elif "anon_overgrant" in bugs:
        tb = next(t for b, t in chosen if b == "anon_overgrant")
        extra = canonical_policies(ctx, tb) + [{"name": f"{tb.name}_anon_read", "cmd": "SELECT",
                                                  "roles": ["anon"], "using": "true"}]
        negs.append(patch_with({tb.name: (extra, False)}) + f"\nGRANT SELECT ON {tb.name} TO anon;")
    elif any("insert" in t.ops for t in touched):
        tb = next(t for t in touched if "insert" in t.ops)
        negs.append(patch_with({tb.name: (canonical_policies(ctx, tb, check_true=("insert",)),
                                          tb.name in force_tables)}))
    elif any(t.public_col and set(t.ops) & {"update", "delete"} for t in touched):
        tb = next(t for t in touched if t.public_col and set(t.ops) & {"update", "delete"})
        negs.append(patch_with({tb.name: (canonical_policies(ctx, tb, pub_on_writes=True),
                                          tb.name in force_tables)}))

    # verifier spec
    spec_tables_out = []
    for t in order:
        texpr = f"t.{tcol}" if t.parent is None else f"(SELECT p.{tcol} FROM {t.parent} p WHERE p.id = t.{t.fk})"
        rows = []
        for ti in range(n_tenants):
            other = (ti + 1) % n_tenants
            new_row = {"id": t.new_pk[ti], "tenant": ti}
            if t.parent:
                par = by_name[t.parent]
                new_row["parent_id"] = next(r["id"] for r in par.rows if r["tenant"] == ti)
                hop = f"{t.fk} = {next(r['id'] for r in par.rows if r['tenant'] == other)}"
            else:
                hop = f"{tcol} = {ctx.lit(other)}"
            for c, ty in t.cols:
                new_row[c] = _val(ty, t.new_pk[ti], "new")
            c, v = row_values(ctx, t, new_row)
            rows.append({"own_pk": t.own[ti], "new_pk": t.new_pk[ti], "insert_cols": c, "insert_vals": v,
                         "hop_set": hop})
        spec_tables_out.append({
            "name": t.name, "pk": "id", "tenant_expr": texpr,
            "public_expr": f"t.{t.public_col}" if t.public_col else None,
            "ops": list(t.ops), "update_set": f"{t.text_col} = 'probe'",
            "update_check": f"t.{t.text_col} = 'probe'", "rows": rows,
        })
    spec = {"guc": guc, "tenants": [ctx.lit(i) for i in range(n_tenants)], "anon_reads_public": anon_pub,
            "force_rls": force_tables, "tables": spec_tables_out}

    prompt = render_prompt(ctx, order, buggy, n_tenants)
    bug_type = "+".join(sorted(bugs))
    return {
        "id": f"rls-{domain}-{idx:03d}", "family": "rls", "split": split, "template_id": domain,
        "bug_type": bug_type, "bugs": sorted(bugs), "setup_sql": setup_sql, "spec": spec, "prompt": prompt,
        "reference_patch": reference, "negative_patches": negs,
    }


OPS_TEXT = {
    ("select", "insert", "update", "delete"): "SELECT, INSERT, UPDATE and DELETE",
    ("select", "insert", "update"): "SELECT, INSERT and UPDATE (no DELETE)",
    ("select",): "SELECT only (read-only)",
    ("select", "insert"): "SELECT and INSERT only (no UPDATE or DELETE)",
}


def render_prompt(ctx: Ctx, order: list[Table], sec: dict, n_tenants: int) -> str:
    tenants_txt = ", ".join(ctx.lit(i) for i in range(n_tenants))
    ctx_lines = [ddl(ctx, t) for t in order]
    for t in order:
        ctx_lines += security_sql(ctx, t, sec[t.name])
    seed = []
    for t in order:
        parts = []
        for ti in range(n_tenants):
            rs = [r for r in t.rows if r["tenant"] == ti]
            pub = sum(1 for r in rs if r.get("public"))
            parts.append(f"{ctx.lit(ti)}: {len(rs)}" + (f" ({pub} public)" if pub else ""))
        seed.append(f"-- {t.name}: " + ", ".join(parts))
    reqs = []
    for t in order:
        scope = (f"its tenant is column {ctx.tcol}" if t.parent is None
                 else f"its tenant is the {ctx.tcol} of the parent {t.parent} row ({t.fk})")
        reqs.append(f"{t.name}: app_user may {OPS_TEXT[tuple(t.ops)]} on rows of the current tenant only; {scope}.")
    pubs = [t for t in order if t.public_col]
    if pubs:
        who = "every tenant's app_user session and by anon" if ctx.anon_pub else "every tenant's app_user session (not by anon)"
        reqs.append("Rows with " + " / ".join(f"{t.name}.{t.public_col} = true" for t in pubs)
                    + f" are readable by {who}, but writable only by their own tenant.")
    reqs.append("anon must not read or write any other row; app_user with no tenant set must see no tenant rows"
                + (" (public rows only)." if pubs else "."))
    reqs.append("A tenant must never create rows for, modify, delete, or move rows into another tenant.")
    reqs.append(owner_req())
    reqs.append("Do not change seed data, columns, roles, or table ownership.")
    req_txt = "\n".join(f"{i}. {r}" for i, r in enumerate(reqs, 1))
    return (
        "Repair the row-level security of this multi-tenant PostgreSQL schema so it meets the requirements.\n\n"
        f"Roles: app_user (application; current tenant from GUC {ctx.guc}, set per transaction), "
        f"anon (unauthenticated). Tenants: {tenants_txt}.\n\n"
        "Current state:\n```sql\n" + "\n".join(ctx_lines) + "\n```\n"
        "Seed rows per tenant:\n" + "\n".join(seed) + "\n\n"
        f"Requirements:\n{req_txt}\n\n"
        "Output: one line starting with 'Reasoning:' (at most 3 short sentences), then exactly one ```sql block "
        "with the complete patch applied on top of the current state. Allowed: DROP/CREATE/ALTER POLICY, "
        "ALTER TABLE ... ENABLE|FORCE ROW LEVEL SECURITY, GRANT, REVOKE, CREATE FUNCTION (SECURITY INVOKER only). "
        "Not allowed: SECURITY DEFINER functions, views, transaction control."
    )


def generate(seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    out: list[dict] = []
    for split, target in SPLIT_TARGET.items():
        doms = [d for d in DOMAINS if (d[0] in TEST_DOMAINS) == (split == "test")
                and (d[0] in VAL_DOMAINS) == (split == "val")]
        per = -(-target // len(doms))
        made = 0
        for di, (dom, tabs) in enumerate(doms):
            seen = set()
            k, tries = 0, 0
            while k < per and made < target and tries < per * 20:
                tries += 1
                trng = random.Random(f"{seed}-{dom}-{tries}")
                task = build_task(dom, tabs, trng, k, split)
                if task is None:
                    continue
                sig = (task["bug_type"], task["spec"]["guc"], tuple(task["spec"]["tenants"]),
                       tuple(tuple(t["ops"]) for t in task["spec"]["tables"]))
                if sig in seen:
                    continue
                seen.add(sig)
                out.append(task)
                k += 1
                made += 1
    return out


if __name__ == "__main__":
    import collections
    ts = generate(0)
    print(len(ts), collections.Counter(t["split"] for t in ts))
    print(collections.Counter(b for t in ts for b in t["bugs"]))
    print(ts[0]["prompt"])
    print(ts[0]["reference_patch"])
