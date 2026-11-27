"""Prompt and reasoning paraphrase pools for data v2 (hand-written templates, filled programmatically).

Every RLS output block states the same contract as v1 (one 'Reasoning:' line of at most 3 short sentences, then
exactly one ```sql block, nothing after it) and the same allowed / not-allowed statement lists; only the wording,
order and list style change.
"""
from __future__ import annotations

import random

RLS_INTRO = [
    "Repair the row-level security of this multi-tenant PostgreSQL schema so it meets the requirements.",
    "The tenant isolation of this PostgreSQL database is broken. Fix it so that every requirement below holds.",
    "A security review found problems in the row-level security setup below. Write a patch that makes it meet the "
    "requirements.",
    "Below is a multi-tenant PostgreSQL schema whose row-level security does not match its specification. Patch it.",
    "You are on call for a SaaS database. Its row-level security configuration has defects; fix them against the "
    "requirements listed below.",
    "Bring the row-level security of this PostgreSQL schema in line with the stated access rules.",
    "This schema is shared by several tenants and relies on row-level security for isolation. Some of it is wrong. "
    "Write the corrective patch.",
    "Audit the policies, grants and table settings below and repair whatever violates the access requirements.",
    "A migration left the row-level security of this database in a bad state. Restore the intended access rules.",
    "Fix the access control of this multi-tenant PostgreSQL database so that it satisfies the requirements.",
    "The access rules below are not enforced correctly by the current PostgreSQL security setup. Correct it.",
    "Review this tenant-isolation setup and patch the defects, keeping everything that already works.",
]

STATE_HEAD = ["Current state:", "Schema and security as deployed:", "Current schema, grants and policies:",
              "What is deployed right now:", "Existing DDL and security configuration:", "Current configuration:"]
SEED_HEAD = ["Seed rows per tenant:", "Row counts per tenant:", "Data currently in the tables (rows per tenant):",
             "Seed data summary:"]
REQ_HEAD = ["Requirements:", "Access requirements:", "The configuration must satisfy:", "Required behaviour:",
            "Rules to enforce:"]

APP_ROLE = [
    "app_user (application; current tenant from GUC {guc}, set per transaction)",
    "app_user, the application role; it sets the current tenant in the GUC {guc} at the start of each transaction",
    "app_user (the API connects as this role and identifies the tenant through {guc}, set transaction-locally)",
    "app_user: application connections; the tenant comes from current_setting('{guc}'), set per transaction",
]
ANON_ROLE = ["anon (unauthenticated)", "anon, used for unauthenticated requests", "anon (public, not logged in)"]
AUDITOR_ROLE = ["auditor (read-only compliance role; no tenant GUC)",
                "auditor, a compliance reviewer that reads across tenants without a tenant GUC",
                "auditor (cross-tenant read access for compliance; never sets a tenant)"]
SERVICE_ROLE = ["service_admin (back-office service; works across tenants, no tenant GUC)",
                "service_admin, an internal operations role that may act on every tenant's rows",
                "service_admin (support tooling; cross-tenant read and write, no tenant GUC)"]
ROLES_HEAD = ["Roles: {roles}. Tenants: {tenants}.", "Roles in use: {roles}. Known tenants: {tenants}.",
              "Database roles: {roles}.\nTenants: {tenants}."]
HELPER_FN = ["The helper function {fn}() returns the current tenant (it reads {guc}).",
             "{fn}() is a SECURITY INVOKER helper that returns the session's tenant from {guc}.",
             "Policies may use the existing helper {fn}(), which returns the current tenant."]

OPS_PHRASE = {
    ("select", "insert", "update", "delete"): ["SELECT, INSERT, UPDATE and DELETE", "read and write (all four commands)",
                                               "SELECT, INSERT, UPDATE and DELETE (full access)"],
    ("select", "insert", "update"): ["SELECT, INSERT and UPDATE (no DELETE)", "read, insert and update but never delete",
                                     "SELECT, INSERT and UPDATE; DELETE is not allowed"],
    ("select",): ["SELECT only (read-only)", "only read", "SELECT only; no writes of any kind"],
    ("select", "insert"): ["SELECT and INSERT only (no UPDATE or DELETE)", "read and insert (append-only)",
                           "SELECT and INSERT; rows are never updated or deleted"],
    ("select", "update"): ["SELECT and UPDATE only (no INSERT or DELETE)", "read and update existing rows only",
                           "SELECT and UPDATE; INSERT and DELETE are not allowed"],
    ("select", "insert", "delete"): ["SELECT, INSERT and DELETE (no UPDATE)", "read, insert and delete but never update",
                                     "SELECT, INSERT and DELETE; rows are immutable once written"],
}
TABLE_REQ = [
    "{t}: app_user may {ops} on rows of the current tenant only; {scope}.",
    "{t} - tenants may {ops}, restricted to their own rows; {scope}.",
    "On {t}, app_user may {ops}, and only for the current tenant's rows ({scope}).",
]
SCOPE_OWN = ["its tenant is column {col}", "the tenant is stored in {col}", "rows belong to the tenant in {col}"]
SCOPE_PARENT = ["its tenant is the {col} of the parent {p} row ({fk})",
                "a row belongs to the tenant of its parent {p} row (via {fk}, column {col})",
                "the tenant is inherited from {p} through {fk}"]
SCOPE_GRAND = ["its tenant is the {col} of the {g} row reached through {p} ({fk})",
               "the tenant is inherited from {g} via {p} ({fk})"]
PUBLIC_REQ = ["Rows with {flags} are readable by {who}, but writable only by their own tenant.",
              "{flags} marks rows as public: {who} may read them; only the owning tenant may change them."]
WHO_ANON = ["every tenant's app_user session and by anon", "all tenants and anon"]
WHO_NOANON = ["every tenant's app_user session (not by anon)", "all tenants (anon may not)"]
AUDITOR_REQ = ["auditor must keep reading every row of {tabs} across all tenants, and must never insert, update or "
               "delete anything.",
               "auditor reads all rows of {tabs} (every tenant) and is strictly read-only.",
               "Compliance (auditor) needs read access to every row of {tabs}, with no write access at all."]
SERVICE_REQ = ["service_admin must be able to read and modify every row of {tabs}, across tenants.",
               "service_admin keeps full cross-tenant read and write access to {tabs}.",
               "Back-office jobs run as service_admin and need SELECT, INSERT, UPDATE and DELETE on all rows of {tabs}."]
VIEW_REQ = ["The reporting view {v} (security_invoker) must keep returning exactly the current tenant's visible "
            "{t} rows to app_user.",
            "app_user reads {v}, a security_invoker view over {t}; it must show the tenant's own (and public) rows "
            "and nothing else."]
ANON_REQ = ["anon must not read or write any other row; app_user with no tenant set must see no tenant rows{pub}.",
            "Apart from that, anon has no access, and an app_user session without a tenant sees no tenant rows{pub}."]
CROSS_REQ = ["A tenant must never create rows for, modify, delete, or move rows into another tenant, with any "
             "statement form (including UPDATE/DELETE without a WHERE clause).",
             "No statement form (including UPDATE or DELETE without WHERE) may let a tenant write, delete, take over "
             "or move rows across tenants."]
KEEP_REQ = ["Do not change seed data, columns, roles, or table ownership.",
            "Seed data, columns, roles and table owners must stay exactly as they are."]
MINIMAL_HINT = ["Keep every policy and grant that already meets the requirements; change only what is broken.",
                "Make the smallest change that works: do not drop or rewrite correct policies.",
                "Policies that already satisfy the rules must survive the patch unchanged.",
                "Touch only the defective objects; existing correct access must keep working."]

RLS_OUTPUT = [
    "Output: one line starting with 'Reasoning:' (at most 3 short sentences), then exactly one ```sql block with the "
    "complete patch applied on top of the current state. Allowed: DROP/CREATE/ALTER POLICY, ALTER TABLE ... "
    "ENABLE|FORCE ROW LEVEL SECURITY, GRANT, REVOKE, CREATE FUNCTION (SECURITY INVOKER only). Not allowed: SECURITY "
    "DEFINER functions, views, transaction control.",
    "Answer format: a single line beginning with 'Reasoning:' (no more than 3 short sentences), followed by exactly "
    "one ```sql fenced block containing the whole patch, and nothing after it. You may use DROP/CREATE/ALTER POLICY, "
    "ALTER TABLE ... ENABLE or FORCE ROW LEVEL SECURITY, GRANT, REVOKE and SECURITY INVOKER functions; SECURITY "
    "DEFINER functions, views and BEGIN/COMMIT are forbidden.",
    "Reply with one 'Reasoning:' line (3 short sentences at most) and then one ```sql block holding the full patch "
    "(it runs on top of the current state); write nothing after the block. Permitted statements: CREATE/ALTER/DROP "
    "POLICY, ALTER TABLE ... ENABLE|FORCE ROW LEVEL SECURITY, GRANT, REVOKE, CREATE FUNCTION ... SECURITY INVOKER. "
    "Forbidden: SECURITY DEFINER functions, views, transaction control.",
    "Format: first a line that starts with 'Reasoning:' (up to 3 short sentences), then exactly one ```sql block "
    "with the patch, then stop. The patch may only use DROP/CREATE/ALTER POLICY, ALTER TABLE ... ENABLE|FORCE ROW "
    "LEVEL SECURITY, GRANT, REVOKE and CREATE FUNCTION (SECURITY INVOKER). No SECURITY DEFINER functions, no views, "
    "no transaction control.",
]

# ---------------------------------------------------------------------------------------------------- migration
MIG_INTRO = [
    "Rewrite this migration so it reaches the required end state below on a live, busy PostgreSQL 16 database "
    "without blocking reads or writes.",
    "The migration below would lock a busy production table. Rewrite it as a zero-downtime migration with the same "
    "end state.",
    "Make this schema migration safe to run during peak traffic on PostgreSQL 16: same end state, no blocking locks.",
    "A deploy is about to run the migration below against a live database. Replace it with a version that never "
    "blocks application reads or writes.",
    "Rework the following migration for an online, zero-downtime rollout on PostgreSQL 16.",
    "Our migration linter flagged the change below as unsafe. Produce an equivalent migration that keeps the table "
    "fully available.",
    "Rewrite the migration so that it can run while the application keeps writing; the final schema must match the "
    "requirements.",
]
MIG_SCHEMA_HEAD = ["Current schema ({traffic})", "Live schema ({traffic}):", "Tables as they exist today ({traffic}):",
                   "Current DDL ({traffic}):"]
MIG_TRAFFIC_TAIL = ["; the database serves constant read and write traffic",
                    "; reads and writes never stop", "; the tables are under continuous OLTP load"]
MIG_UNSAFE_HEAD = ["Unsafe migration:", "Proposed (unsafe) migration:", "Migration as written:",
                   "Original migration (do not run as is):"]
MIG_REQ_HEAD = ["Required end state:", "The end state must satisfy:", "After the migration:", "Target end state:"]
MIG_KEEP = ["Existing data must not change, and no table may be dropped or recreated.",
            "Do not change existing data, and never drop or recreate a table."]
MIG_PRESERVE = ["Existing indexes and constraints that the migration does not mention must stay in place and valid.",
                "Keep every existing index and constraint that the migration does not touch."]
MIG_SAFE_HINT = ["Steps of the original migration that are already safe should be kept as they are.",
                 "Keep the steps that are already lock-safe; rewrite only the unsafe ones.",
                 "Only the blocking statements need rewriting; the others are fine as written."]
MIG_EXEC = [
    "Execution model: statements run one at a time in autocommit mode. CREATE INDEX CONCURRENTLY is allowed. Do not "
    "use BEGIN/COMMIT. Do not drop, recreate, or rename tables, and do not change existing data in existing columns. "
    "SET lock_timeout is allowed. No statement may hold a lock that blocks writes (SHARE or stronger) while it scans, "
    "rewrites, or builds an index on a live table.",
    "How it runs: each statement executes on its own in autocommit (no BEGIN/COMMIT). CONCURRENTLY index builds and "
    "SET lock_timeout are fine. Never drop, recreate or rename a table and never modify existing values in existing "
    "columns. No statement may keep a SHARE-or-stronger lock while it scans, rewrites or indexes a live table.",
    "Runtime rules: autocommit, one statement at a time; transaction control is not allowed; CREATE INDEX "
    "CONCURRENTLY and SET lock_timeout are allowed. Tables may not be dropped, recreated or renamed, and existing "
    "column data may not change. A statement that scans, rewrites or builds an index on a live table must not hold "
    "a lock that blocks writes (SHARE or stronger) while doing so.",
]
MIG_OUTPUT = [
    "Output: one line starting with \"Reasoning:\" (at most 3 short sentences), then exactly one ```sql block "
    "containing the complete replacement migration, and nothing after it.",
    "Answer with a single 'Reasoning:' line (no more than 3 short sentences) followed by exactly one ```sql block "
    "with the full replacement migration; nothing may follow the block.",
    "Reply format: one line beginning with 'Reasoning:' (3 short sentences at most), then one ```sql block holding "
    "the entire rewritten migration, then stop.",
]

CLOSERS_RLS = ["Everything else already meets the requirements and is left untouched.",
               "The other policies and grants are correct, so the patch leaves them alone.",
               "No other object needs to change.",
               "Correct policies, grants and the preserved roles' access are kept as they are."]
CLOSERS_MIG = ["The remaining steps are already lock-safe and stay as written.",
               "Nothing else in the migration needs to change.",
               "The other statements are safe and are kept unchanged."]


def pick(rng: random.Random, pool: list[str], **kw) -> str:
    return rng.choice(pool).format(**kw)


def numbered(rng: random.Random, items: list[str]) -> str:
    style = rng.choice(["num", "num", "dash", "paren"])
    if style == "num":
        return "\n".join(f"{i}. {x}" for i, x in enumerate(items, 1))
    if style == "dash":
        return "\n".join(f"- {x}" for x in items)
    return "\n".join(f"({chr(97 + i)}) {x}" for i, x in enumerate(items))
