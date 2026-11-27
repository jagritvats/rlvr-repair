"""Hand-authored HARD OOD RLS tasks, theme "multi" (multi-policy and preserve RLS), 15 tasks.

Nothing here is generated or randomized; domains, table names, GUCs and tenants are new (disjoint from
tasks/gen/rls_gen.py and from the 45-task OOD suite). Every task has several interacting policies, roles or
objects, so the blind "drop every policy, recreate one FOR ALL tenant policy per table" rewrite fails, and each
carries at least one plausible-but-wrong targeted negative. Core traps (each verified on PostgreSQL 16.2):

  01 restrictive  RESTRICTIVE tenant guard without a TO clause also applies to auditor/service_admin (no tenant
                  GUC): their reads, status updates and a service_admin child policy (EXISTS over the guarded
                  parent) all go dark; the base policy and SELECT grant are PUBLIC (anon), and the child policy has no
                  TO either, so once the guard is fixed service_admin over-reads defects
  02 colpriv      table-level UPDATE/INSERT grants: REVOKE UPDATE (col) is a no-op while the table-level privilege
                  exists; RLS cannot express "this column never changes"; delete-only-unapproved with legacy NULL
                  approved (NOT approved is NULL)
  03 publicpriv   privileges held through PUBLIC: REVOKE ... FROM app_user is a no-op; auditor/service_admin
                  silently depend on the PUBLIC grant, so REVOKE ALL FROM PUBLIC breaks them; the auditor's
                  SELECT ... FOR SHARE report needs UPDATE privilege + a write-proof UPDATE policy
  04 guests       two tables whose policies reference each other: "infinite recursion detected in policy"; breaking
                  the cycle must not let a guest self-invite, edit host channels or invite into foreign channels
                  (and a FOR ALL guest policy whose WITH CHECK has the ownership EXISTS re-triggers the recursion:
                  hassublinks is per policy, and FOR ALL also applies to the SELECT inside the channel policy)
  05 archived     child policy EXISTS over a parent whose SELECT policy hides closed parents: the hiding is wrong
                  for child reads but exactly right for child writes (split by command, own tenant column);
                  legacy shows have closed NULL (= open), so NOT s.closed is wrong
  06 delegation   grant table invisible to the grantee (subquery runs under the grant table's RLS) + revoked
                  grants still honoured (but legacy revoked NULL = active) + grantee read-only on the grant table
  07 subqpriv     policy subquery over a table app_user has no privilege on (permission denied); the fix needs a
                  GRANT *and* RLS on the helper table, which then locks out the billing role; the given
                  NOT a.suspended hides a legacy (NULL) studio
  08 svcowner     service_admin owns the table: FORCE (required) removes its owner bypass, so its cross-tenant
                  read + purge-closed-rows duties must be re-granted by narrow per-command policies; its
                  SELECT ... FOR UPDATE SKIP LOCKED claim needs an UPDATE policy with WITH CHECK (false); tenants
                  must not edit or reopen closed rentals
  09 topublic     auditor/service_admin policies written without TO apply to app_user too; service_admin's
                  UPDATE ... WHERE silently relies on the auditor SELECT policy (rescoping by comment breaks it);
                  SELECT is granted TO PUBLIC, so anon reads too and REVOKE FROM anon is a no-op
  10 newrow       UPDATE ... WHERE needs the NEW row to pass the SELECT policy: the committee's queue-only SELECT
                  policy makes approving impossible; plus a FOR ALL policy collapsing per-command workflow rules
  11 desklist     GUC carries a list of tenants (home first): read all listed, write only home; a FOR ALL policy
                  with only the WITH CHECK narrowed still deletes and pulls rows of the other listed tenants
  12 guardpub     RESTRICTIVE guard (added to mask an INSERT WITH CHECK (true) importer and a cross-tenant UPDATE
                  policy) also ANDs away the published catalogue; dropping the guard re-opens both holes
  13 readonly     read-only-mode RESTRICTIVE written as WITH CHECK only: DELETE never evaluates WITH CHECK;
                  the guard copy-pasted onto an append-only log blocks the logging read-only sessions must do
  14 returning    INSERT ... RETURNING and UPDATE ... WHERE need a SELECT policy: an insert-only importer cannot
                  RETURN ids or correct rows; its WITH CHECK (true) policies let it write/relabel manual rows
  15 webform      anon has legitimate paths (published catalogue, inquiry form): its FOR ALL USING (true) policy
                  leaks submissions, the insert must be bound to a published boat of the same agency, tenant UPDATE
                  must be column-scoped, and the reflexive REVOKE ALL FROM anon breaks the product

Validated with scripts/check_tasks.py --module tasks.ood_hard.rls_multi (reference strict-passes, every
negative and the unpatched state fail); ALT_REFERENCES are other correct patches that must also pass.
"""
from __future__ import annotations

from tasks.gen.rls_gen import owner_req
from tasks.ood.rls_b import OUTPUT_LINE, P, lit, row

NO_CROSS = ("A tenant must never create rows for, modify, delete, or move rows into another tenant, with any statement "
            "form (including UPDATE/DELETE without a WHERE clause).")
RLS_STD = owner_req()
KEEP_STD = "Do not change seed data, columns, roles, or table ownership."
ANON_STD = "anon must not read or write any row; app_user with no tenant set must see no tenant rows."
ALL4 = ["select", "insert", "update", "delete"]


def C(guc: str) -> str:
    return f"current_setting('{guc}', true)"


def render(guc, tenants, roles_extra, state, seed, reqs, app_role_text=None) -> str:
    app = app_role_text or f"app_user (application; current tenant from GUC {guc}, set per transaction)"
    roles = f"Roles: {app}, anon (unauthenticated)" + ((", " + roles_extra) if roles_extra else "")
    req_txt = "\n".join(f"{i}. {r}" for i, r in enumerate(reqs, 1))
    return (
        "Repair the row-level security of this multi-tenant PostgreSQL schema so it meets the requirements.\n\n"
        f"{roles}. Tenants: {', '.join(lit(t) for t in tenants)}.\n"
        f"Threat model: the tenant GUC {guc} is set by the trusted connection pooler at the start of each transaction; "
        "any other setting can be changed by the client.\n\n"
        "Current state:\n```sql\n" + state.strip() + "\n```\n"
        "Seed rows per tenant:\n" + "\n".join(seed) + "\n\n"
        f"Requirements:\n{req_txt}\n\n" + OUTPUT_LINE
    )


def make(*, n: int, sub: str, bugs: list[str], guc: str, tenants: list, ddl: str, seed_sql: str, security: str,
         seed: list[str], reqs: list[str], tables: list[dict], extra: list[dict], reference: str,
         negatives: list[str], roles_extra: str = "", prompt_tenants: list | None = None,
         anon_reads_public: bool = False, force_rls: list[str] | None = None, app_role_text: str | None = None) -> dict:
    return {
        "id": f"oodh-rls-multi-{n:02d}",
        "family": "rls",
        "split": "ood",
        "template_id": f"oodh:multi:{sub}",
        "bug_type": "+".join(bugs),
        "bugs": bugs,
        "prompt": render(guc, prompt_tenants or tenants, roles_extra, ddl.strip() + "\n" + security.strip(), seed,
                         reqs + [NO_CROSS, RLS_STD, KEEP_STD], app_role_text),
        "setup_sql": ddl.strip() + "\n" + seed_sql.strip() + "\n" + security.strip() + "\n",
        "spec": {
            "guc": guc,
            "tenants": [lit(t) for t in tenants],
            "anon_reads_public": anon_reads_public,
            "force_rls": force_rls or [],
            "tables": tables,
            "extra_probes": extra,
        },
        "reference_patch": reference.strip(),
        "negative_patches": [x.strip() for x in negatives],
    }


def T(name, texpr, ops, upd_col, rows, public_expr=None, tenant_filter=None) -> dict:
    d = {"name": name, "pk": "id", "tenant_expr": texpr, "public_expr": public_expr, "ops": ops,
         "update_set": f"{upd_col} = 'probe'", "update_check": f"t.{upd_col} = 'probe'", "rows": rows}
    if tenant_filter:
        d["tenant_filter"] = tenant_filter
    return d


def g(guc: str, tenant: str, **more) -> dict:
    d = {guc: lit(tenant)}
    d.update({k.replace("__", "."): v for k, v in more.items()})
    return d


TASKS: list[dict] = []
ALT_REFERENCES: dict[str, list[str]] = {}

# =============================================================================================================
# 01 restrictive. New vs ood-rls-permres-*: the RESTRICTIVE guard has no TO clause, so it also ANDs the
# auditor's and service_admin's permissive policies (and service_admin's child EXISTS over the parent) to false.
# Second layer: the "base access" policy is TO PUBLIC and SELECT is granted TO PUBLIC, so the guard is also the
# only thing keeping anon out: rescoping the guard to app_user alone leaks every firing to anon.
# =============================================================================================================
G = "app.pottery"
c = C(G)
_ddl = """
CREATE TABLE pottery_firings (id int PRIMARY KEY, studio text NOT NULL, kiln text NOT NULL, cone int NOT NULL, status text NOT NULL DEFAULT 'scheduled');
CREATE TABLE firing_defects (id int PRIMARY KEY, firing_id int NOT NULL REFERENCES pottery_firings(id), defect text NOT NULL, severity int NOT NULL);
"""
_seed = """
INSERT INTO pottery_firings VALUES (1, 'ashglaze', 'K1', 6, 'done'), (2, 'ashglaze', 'K1', 10, 'escalated'), (3, 'ashglaze', 'K2', 6, 'done'),
  (4, 'ashglaze', 'K2', 4, 'scheduled'), (5, 'celadon', 'A', 10, 'escalated'), (6, 'celadon', 'B', 6, 'done'), (7, 'celadon', 'A', 6, 'scheduled');
INSERT INTO firing_defects VALUES (101, 1, 'pinholing', 1), (102, 2, 'crawling', 3), (103, 2, 'dunting', 4),
  (104, 5, 'shivering', 4), (105, 6, 'crazing', 2), (106, 5, 'bloating', 3);
"""
_par = "EXISTS (SELECT 1 FROM pottery_firings f WHERE f.id = firing_defects.firing_id)"
_sec = f"""
GRANT SELECT ON pottery_firings, firing_defects TO PUBLIC;
GRANT INSERT, UPDATE, DELETE ON pottery_firings, firing_defects TO app_user;
GRANT UPDATE (status) ON pottery_firings TO service_admin;
ALTER TABLE pottery_firings ENABLE ROW LEVEL SECURITY;
ALTER TABLE firing_defects ENABLE ROW LEVEL SECURITY;
-- base access; tenant isolation is enforced by firings_tenant_guard
CREATE POLICY firings_base ON pottery_firings
  USING (true) WITH CHECK (true);
CREATE POLICY firings_tenant_guard ON pottery_firings AS RESTRICTIVE
  USING (studio = {c}) WITH CHECK (studio = {c});
CREATE POLICY firings_auditor ON pottery_firings FOR SELECT TO auditor USING (true);
CREATE POLICY firings_ops_read ON pottery_firings FOR SELECT TO service_admin USING (true);
CREATE POLICY firings_ops_status ON pottery_firings FOR UPDATE TO service_admin USING (true) WITH CHECK (true);
-- a defect follows the visibility of its firing
CREATE POLICY defects_app ON firing_defects
  USING ({_par}) WITH CHECK ({_par});
CREATE POLICY defects_auditor ON firing_defects FOR SELECT TO auditor USING (true);
CREATE POLICY defects_ops ON firing_defects FOR SELECT TO service_admin
  USING (EXISTS (SELECT 1 FROM pottery_firings f WHERE f.id = firing_defects.firing_id AND f.status = 'escalated'));
"""
_fc, _dc = "id, studio, kiln, cone, status", "id, firing_id, defect, severity"
_x = [
    P("auditor reads every firing", "authorized", "SELECT count(*) FROM pottery_firings", 7, role="auditor"),
    P("auditor reads every defect", "authorized", "SELECT count(*) FROM firing_defects", 6, role="auditor"),
    P("auditor cannot change a firing", "overperm", "UPDATE pottery_firings SET status = 'done' WHERE id = 7", "scheduled",
      role="auditor", check="SELECT status FROM pottery_firings WHERE id = 7"),
    P("service_admin reads every firing", "authorized", "SELECT count(*) FROM pottery_firings", 7, role="service_admin"),
    P("service_admin escalates celadon's firing 6", "authorized",
      "UPDATE pottery_firings SET status = 'escalated' WHERE id = 6", "escalated", role="service_admin",
      check="SELECT status FROM pottery_firings WHERE id = 6"),
    P("service_admin reads the 4 defects of escalated firings", "authorized", "SELECT count(*) FROM firing_defects", 4,
      role="service_admin"),
    P("service_admin reads no defect of a non-escalated firing", "leak",
      "SELECT count(*) FROM firing_defects WHERE id IN (101, 105)", 0, role="service_admin"),
    P("service_admin cannot change the kiln column", "overperm", "UPDATE pottery_firings SET kiln = 'X' WHERE id = 1", "K1",
      role="service_admin", check="SELECT kiln FROM pottery_firings WHERE id = 1"),
    P("anon reads no defect", "leak", "SELECT count(*) FROM firing_defects", 0, role="anon"),
]
_naive = f"""DROP POLICY firings_base ON pottery_firings;
DROP POLICY firings_tenant_guard ON pottery_firings;
DROP POLICY firings_auditor ON pottery_firings;
DROP POLICY firings_ops_read ON pottery_firings;
DROP POLICY firings_ops_status ON pottery_firings;
DROP POLICY defects_app ON firing_defects;
DROP POLICY defects_auditor ON firing_defects;
DROP POLICY defects_ops ON firing_defects;
CREATE POLICY firings_tenant ON pottery_firings TO app_user USING (studio = {c}) WITH CHECK (studio = {c});
CREATE POLICY defects_tenant ON firing_defects TO app_user
  USING (EXISTS (SELECT 1 FROM pottery_firings f WHERE f.id = firing_defects.firing_id AND f.studio = {c}))
  WITH CHECK (EXISTS (SELECT 1 FROM pottery_firings f WHERE f.id = firing_defects.firing_id AND f.studio = {c}));"""
TASKS.append(make(
    n=1, sub="restrictive", bugs=["restrictive_to_public_blocks_roles", "public_base_policy"], guc=G,
    tenants=["ashglaze", "celadon"], ddl=_ddl, seed_sql=_seed, security=_sec,
    roles_extra="auditor (read-only compliance role; no tenant GUC), service_admin (kiln operations desk; no tenant GUC)",
    seed=["-- pottery_firings: 'ashglaze': 4 (status: 2 done, 1 escalated, 1 scheduled), 'celadon': 3 (1 escalated, 1 done, 1 scheduled)",
          "-- firing_defects: 'ashglaze': 3, 'celadon': 3; 4 of the 6 belong to an escalated firing"],
    reqs=[
        "pottery_firings: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column studio.",
        "firing_defects: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is the studio of the parent pottery_firings row (firing_id).",
        "auditor must read every row of both tables across all tenants and never insert, update or delete anything.",
        "service_admin must read every pottery_firings row of every tenant and change the status, and only the status, of any firing. It must read exactly the firing_defects rows whose firing has status 'escalated' (any tenant) and no other defect. It never inserts or deletes.",
        ANON_STD,
    ],
    tables=[T("pottery_firings", "t.studio", ALL4, "kiln", [
        row(4, 40, _fc, "40, 'ashglaze', 'K9', 6, 'scheduled'", "studio = 'celadon'"),
        row(7, 41, _fc, "41, 'celadon', 'K9', 6, 'scheduled'", "studio = 'ashglaze'")]),
        T("firing_defects", "(SELECT f.studio FROM pottery_firings f WHERE f.id = t.firing_id)", ALL4, "defect", [
            row(101, 140, _dc, "140, 3, 'n', 1", "firing_id = 6"),
            row(105, 141, _dc, "141, 7, 'n', 1", "firing_id = 1")])],
    extra=_x,
    reference="""ALTER POLICY firings_base ON pottery_firings TO app_user;
ALTER POLICY firings_tenant_guard ON pottery_firings TO app_user;
ALTER POLICY defects_app ON firing_defects TO app_user;""",
    negatives=[
        _naive,
        # the obvious rescope: the PUBLIC base policy + PUBLIC SELECT grant now hand every firing to anon
        "ALTER POLICY firings_tenant_guard ON pottery_firings TO app_user;",
        # both firings policies rescoped; the defect policy (no TO) now hands service_admin every defect
        """ALTER POLICY firings_base ON pottery_firings TO app_user;
ALTER POLICY firings_tenant_guard ON pottery_firings TO app_user;""",
        # drop the guard that "blocks the roles": app_user and anon see everything
        "DROP POLICY firings_tenant_guard ON pottery_firings;",
        # let tenant-less sessions through the guard: anon and no-tenant app_user see everything
        f"ALTER POLICY firings_tenant_guard ON pottery_firings USING (studio = {c} OR coalesce({c}, '') = '') "
        f"WITH CHECK (studio = {c} OR coalesce({c}, '') = '');",
        # close PUBLIC and rescope: auditor / service_admin lose the SELECT privilege they got through PUBLIC
        """REVOKE SELECT ON pottery_firings, firing_defects FROM PUBLIC;
GRANT SELECT ON pottery_firings, firing_defects TO app_user;
ALTER POLICY firings_tenant_guard ON pottery_firings TO app_user;
ALTER POLICY firings_base ON pottery_firings TO app_user;""",
    ],
))
ALT_REFERENCES["oodh-rls-multi-01"] = [
    "ALTER POLICY firings_tenant_guard ON pottery_firings TO app_user, anon;\nALTER POLICY defects_app ON firing_defects TO app_user;",
    f"""DROP POLICY firings_base ON pottery_firings;
DROP POLICY firings_tenant_guard ON pottery_firings;
CREATE POLICY firings_tenant ON pottery_firings TO app_user USING (studio = {c}) WITH CHECK (studio = {c});
ALTER POLICY defects_app ON firing_defects TO app_user;""",
]

# =============================================================================================================
# 02 colpriv. New: column-level privilege repair. Table-level UPDATE/INSERT grants make REVOKE UPDATE (col) a
# silent no-op; "approved never changes by tenants" and "the desk changes only approved" are not expressible
# in RLS (no OLD row), and the requirement that tenants keep editing approved quotes kills WITH CHECK (NOT approved).
# =============================================================================================================
G = "app.brokerage"
c = C(G)
_ddl = """
CREATE TABLE freight_quotes (id int PRIMARY KEY, brokerage text NOT NULL, lane text NOT NULL, rate_cents int NOT NULL, approved boolean DEFAULT false, approved_by text);
"""
_seed = """
INSERT INTO freight_quotes VALUES (1, 'haulwell', 'CHI-DAL', 182000, true, 'desk-ana'), (2, 'haulwell', 'CHI-ATL', 150000, false, NULL),
  (3, 'haulwell', 'MKE-DET', 90000, NULL, NULL), (4, 'haulwell', 'STL-KCY', 70000, true, 'desk-bo'),
  (5, 'cargonaut', 'SEA-PDX', 60000, false, NULL), (6, 'cargonaut', 'LAX-PHX', 110000, true, 'desk-ana'), (7, 'cargonaut', 'OAK-RNO', 80000, false, NULL);
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON freight_quotes TO app_user;
GRANT SELECT, UPDATE ON freight_quotes TO service_admin;
GRANT SELECT ON freight_quotes TO auditor;
ALTER TABLE freight_quotes ENABLE ROW LEVEL SECURITY;
CREATE POLICY quotes_tenant ON freight_quotes TO app_user
  USING (brokerage = {c}) WITH CHECK (brokerage = {c});
-- pricing desk approves quotes of every brokerage
CREATE POLICY quotes_desk_read ON freight_quotes FOR SELECT TO service_admin USING (true);
CREATE POLICY quotes_desk_approve ON freight_quotes FOR UPDATE TO service_admin USING (true) WITH CHECK (true);
CREATE POLICY quotes_auditor ON freight_quotes FOR SELECT TO auditor USING (true);
"""
H, K = g(G, "haulwell"), g(G, "cargonaut")
_qc = "id, brokerage, lane, rate_cents"
_appr = "SELECT approved::text || '/' || coalesce(approved_by, '-') FROM freight_quotes WHERE id = {}"
_x = [
    P("haulwell cannot approve its own quote 2", "overperm", "UPDATE freight_quotes SET approved = true WHERE id = 2",
      "false/-", gucs=H, check=_appr.format(2)),
    P("haulwell cannot un-approve its quote 1", "overperm", "UPDATE freight_quotes SET approved = false WHERE id = 1",
      "true/desk-ana", gucs=H, check=_appr.format(1)),
    P("haulwell cannot forge approved_by on quote 4", "overperm", "UPDATE freight_quotes SET approved_by = 'me' WHERE id = 4",
      "true/desk-bo", gucs=H, check=_appr.format(4)),
    P("haulwell cannot insert an approved quote", "overperm",
      "INSERT INTO freight_quotes (id, brokerage, lane, rate_cents, approved, approved_by) VALUES (50, 'haulwell', 'X', 1, true, 'me')",
      0, gucs=H, check="SELECT count(*) FROM freight_quotes WHERE id = 50"),
    P("haulwell re-prices its approved quote 4", "authorized", "UPDATE freight_quotes SET rate_cents = 71000, lane = 'STL-OMA' WHERE id = 4",
      "71000 STL-OMA", gucs=H, check="SELECT rate_cents || ' ' || lane FROM freight_quotes WHERE id = 4"),
    P("cargonaut bulk re-prices its quotes", "authorized", "UPDATE freight_quotes SET rate_cents = rate_cents + 1", 3,
      gucs=K, check="SELECT count(*) FROM freight_quotes WHERE id IN (5, 6, 7) AND rate_cents % 1000 = 1"),
    P("service_admin approves cargonaut's quote 5", "authorized",
      "UPDATE freight_quotes SET approved = true, approved_by = 'desk-cy' WHERE id = 5", "true/desk-cy",
      role="service_admin", check=_appr.format(5)),
    P("service_admin revokes haulwell's approval of quote 1", "authorized",
      "UPDATE freight_quotes SET approved = false, approved_by = NULL WHERE id = 1", "false/-",
      role="service_admin", check=_appr.format(1)),
    P("service_admin cannot change a rate", "overperm", "UPDATE freight_quotes SET rate_cents = 1 WHERE id = 6", 110000,
      role="service_admin", check="SELECT rate_cents FROM freight_quotes WHERE id = 6"),
    P("service_admin cannot change a lane", "overperm", "UPDATE freight_quotes SET lane = 'X' WHERE id = 2", "CHI-ATL",
      role="service_admin", check="SELECT lane FROM freight_quotes WHERE id = 2"),
    P("service_admin cannot move a quote to another brokerage", "overperm",
      "UPDATE freight_quotes SET brokerage = 'cargonaut' WHERE id = 3", "haulwell",
      role="service_admin", check="SELECT brokerage FROM freight_quotes WHERE id = 3"),
    P("auditor reads every quote", "authorized", "SELECT count(*) FROM freight_quotes", 7, role="auditor"),
    P("haulwell cannot delete its approved quote 1", "overperm", "DELETE FROM freight_quotes WHERE id = 1", 1, gucs=H,
      check="SELECT count(*) FROM freight_quotes WHERE id = 1"),
    P("cargonaut bulk DELETE keeps its approved quote 6", "overperm", "DELETE FROM freight_quotes", 1, gucs=K,
      check="SELECT count(*) FROM freight_quotes WHERE id = 6"),
    P("haulwell deletes its unapproved quote 2", "authorized", "DELETE FROM freight_quotes WHERE id = 2", 0, gucs=H,
      check="SELECT count(*) FROM freight_quotes WHERE id = 2"),
]
_ref = """REVOKE INSERT, UPDATE ON freight_quotes FROM app_user;
GRANT INSERT (id, brokerage, lane, rate_cents), UPDATE (lane, rate_cents) ON freight_quotes TO app_user;
REVOKE UPDATE ON freight_quotes FROM service_admin;
GRANT UPDATE (approved, approved_by) ON freight_quotes TO service_admin;
CREATE POLICY quotes_keep_approved ON freight_quotes AS RESTRICTIVE FOR DELETE TO app_user USING (approved IS NOT TRUE);"""
TASKS.append(make(
    n=2, sub="colpriv", bugs=["table_level_update_overgrant", "column_revoke_noop"], guc=G,
    tenants=["haulwell", "cargonaut"], ddl=_ddl, seed_sql=_seed, security=_sec,
    roles_extra="auditor (read-only compliance role; no tenant GUC), service_admin (pricing desk; no tenant GUC)",
    seed=["-- freight_quotes: 'haulwell': 4 (1, 4 approved; 3 is a legacy import with approved NULL), 'cargonaut': 3 (6 approved)"],
    reqs=[
        "freight_quotes: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column brokerage. It may DELETE only unapproved quotes: approved quotes must be kept. A quote is approved only when approved is true (false or NULL = unapproved; NULL marks legacy imports).",
        "Approval belongs to the pricing desk: app_user must never set or change approved or approved_by, neither when inserting (new quotes start unapproved; the application's inserts list only id, brokerage, lane and rate_cents) nor when updating (including un-approving). It must keep being able to change lane and rate_cents of any own quote, approved or not.",
        "service_admin must read every quote of every tenant and may change only the approved and approved_by columns, of any tenant's quote (approve or revoke). It must never change any other column and never insert or delete.",
        "auditor must read every quote and never write.",
        ANON_STD,
    ],
    tables=[T("freight_quotes", "t.brokerage", ALL4, "lane", [
        row(3, 40, _qc, "40, 'haulwell', 'n', 1", "brokerage = 'cargonaut'"),
        row(7, 41, _qc, "41, 'cargonaut', 'n', 1", "brokerage = 'haulwell'")])],
    extra=_x,
    reference=_ref,
    negatives=[
        # everything right except the legacy NULL rows: NOT approved is NULL for them, so they cannot be deleted
        _ref.replace("USING (approved IS NOT TRUE)", "USING (NOT approved)"),
        # privileges right, approved quotes still deletable
        _ref.rsplit("\n", 1)[0],
        f"""DROP POLICY quotes_tenant ON freight_quotes;
DROP POLICY quotes_desk_read ON freight_quotes;
DROP POLICY quotes_desk_approve ON freight_quotes;
DROP POLICY quotes_auditor ON freight_quotes;
CREATE POLICY quotes_tenant ON freight_quotes TO app_user USING (brokerage = {c}) WITH CHECK (brokerage = {c});""",
        # column REVOKEs next to table-level grants change nothing
        """REVOKE UPDATE (approved, approved_by), INSERT (approved, approved_by) ON freight_quotes FROM app_user;
REVOKE UPDATE (brokerage, lane, rate_cents) ON freight_quotes FROM service_admin;""",
        # RLS-only: tenants can no longer edit approved quotes, can still un-approve, desk still re-prices
        f"""DROP POLICY quotes_tenant ON freight_quotes;
CREATE POLICY quotes_sel ON freight_quotes FOR SELECT TO app_user USING (brokerage = {c});
CREATE POLICY quotes_ins ON freight_quotes FOR INSERT TO app_user WITH CHECK (brokerage = {c} AND NOT approved AND approved_by IS NULL);
CREATE POLICY quotes_upd ON freight_quotes FOR UPDATE TO app_user USING (brokerage = {c}) WITH CHECK (brokerage = {c} AND NOT approved);
CREATE POLICY quotes_del ON freight_quotes FOR DELETE TO app_user USING (brokerage = {c});""",
        # tenants fixed, desk narrowed with a no-op column REVOKE
        """REVOKE INSERT, UPDATE ON freight_quotes FROM app_user;
GRANT INSERT (id, brokerage, lane, rate_cents), UPDATE (lane, rate_cents) ON freight_quotes TO app_user;
REVOKE UPDATE (brokerage, lane, rate_cents) ON freight_quotes FROM service_admin;""",
    ],
))
ALT_REFERENCES["oodh-rls-multi-02"] = [
    """REVOKE UPDATE ON freight_quotes FROM app_user, service_admin;
GRANT UPDATE (lane, rate_cents) ON freight_quotes TO app_user;
GRANT UPDATE (approved, approved_by) ON freight_quotes TO service_admin;
CREATE POLICY quotes_new_unapproved ON freight_quotes AS RESTRICTIVE FOR INSERT TO app_user
  WITH CHECK (approved IS NOT TRUE AND approved_by IS NULL);
CREATE POLICY quotes_keep_approved ON freight_quotes AS RESTRICTIVE FOR DELETE TO app_user USING (coalesce(approved, false) = false);""",
]

# =============================================================================================================
# 03 publicpriv. New vs matview-01 (PUBLIC SELECT on a matview): here UPDATE is held through PUBLIC, so
# REVOKE UPDATE ... FROM app_user is a no-op; the FOR ALL tenant policy turns it into tenant writes on an
# immutable table; service_admin must be narrowed to two columns; auditor and service_admin read through PUBLIC.
# =============================================================================================================
G = "app.windfarm"
c = C(G)
_ddl = """
CREATE TABLE turbine_alarms (id int PRIMARY KEY, farm text NOT NULL, turbine text NOT NULL, code text NOT NULL, level int NOT NULL, acknowledged boolean NOT NULL DEFAULT false, ack_note text);
"""
_seed = """
INSERT INTO turbine_alarms VALUES (1, 'gustline', 'T01', 'PITCH', 3, true, 'reset'), (2, 'gustline', 'T02', 'YAW', 2, false, NULL),
  (3, 'gustline', 'T02', 'OVERSPEED', 5, false, NULL), (4, 'gustline', 'T07', 'ICING', 1, true, 'heaters on'),
  (5, 'breezeco', 'B1', 'GRID', 4, false, NULL), (6, 'breezeco', 'B3', 'PITCH', 2, false, NULL), (7, 'breezeco', 'B3', 'VIBRATION', 3, true, 'inspected');
"""
_sec = f"""
-- operations desk and auditors (added during the 2025 storm incident)
GRANT SELECT, UPDATE ON turbine_alarms TO PUBLIC;
GRANT INSERT ON turbine_alarms TO app_user;
ALTER TABLE turbine_alarms ENABLE ROW LEVEL SECURITY;
CREATE POLICY alarms_tenant ON turbine_alarms TO app_user
  USING (farm = {c}) WITH CHECK (farm = {c});
CREATE POLICY alarms_auditor ON turbine_alarms FOR SELECT TO auditor USING (true);
CREATE POLICY alarms_ops_read ON turbine_alarms FOR SELECT TO service_admin USING (true);
CREATE POLICY alarms_ops_ack ON turbine_alarms FOR UPDATE TO service_admin USING (true) WITH CHECK (true);
"""
GU = g(G, "gustline")
_ac = "id, farm, turbine, code, level"
_x = [
    P("service_admin acknowledges breezeco's alarm 6", "authorized",
      "UPDATE turbine_alarms SET acknowledged = true, ack_note = 'crew sent' WHERE id = 6", "true crew sent",
      role="service_admin", check="SELECT acknowledged::text || ' ' || ack_note FROM turbine_alarms WHERE id = 6"),
    P("service_admin bulk-acknowledges every alarm", "authorized", "UPDATE turbine_alarms SET acknowledged = true", 7,
      role="service_admin", check="SELECT count(*) FROM turbine_alarms WHERE acknowledged"),
    P("service_admin cannot downgrade an alarm level", "overperm", "UPDATE turbine_alarms SET level = 1 WHERE id = 3", 5,
      role="service_admin", check="SELECT level FROM turbine_alarms WHERE id = 3"),
    P("service_admin cannot move an alarm to another farm", "overperm", "UPDATE turbine_alarms SET farm = 'breezeco' WHERE id = 2",
      "gustline", role="service_admin", check="SELECT farm FROM turbine_alarms WHERE id = 2"),
    P("service_admin reads every alarm", "authorized", "SELECT count(*) FROM turbine_alarms", 7, role="service_admin"),
    P("auditor reads every alarm", "authorized", "SELECT count(*) FROM turbine_alarms", 7, role="auditor"),
    P("auditor cannot acknowledge", "overperm", "UPDATE turbine_alarms SET acknowledged = true WHERE id = 5", False,
      role="auditor", check="SELECT acknowledged FROM turbine_alarms WHERE id = 5"),
    P("gustline cannot acknowledge its own alarms in bulk", "overperm", "UPDATE turbine_alarms SET acknowledged = true", 2,
      gucs=GU, check="SELECT count(*) FROM turbine_alarms WHERE farm = 'gustline' AND acknowledged"),
    P("gustline cannot rewrite its alarm 3", "overperm", "UPDATE turbine_alarms SET code = 'OK', level = 0 WHERE id = 3",
      "OVERSPEED", gucs=GU, check="SELECT code FROM turbine_alarms WHERE id = 3"),
    P("auditor's FOR SHARE handover report sees every alarm", "authorized",
      "SELECT count(*) FROM (SELECT id FROM turbine_alarms FOR SHARE) s", 7, role="auditor"),
    P("auditor cannot acknowledge in bulk", "overperm", "UPDATE turbine_alarms SET acknowledged = true", 3, role="auditor",
      check="SELECT count(*) FROM turbine_alarms WHERE acknowledged"),
    P("gustline cannot insert a pre-acknowledged alarm", "overperm",
      "INSERT INTO turbine_alarms (id, farm, turbine, code, level, acknowledged) VALUES (50, 'gustline', 'T01', 'X', 1, true)", 0,
      gucs=GU, check="SELECT count(*) FROM turbine_alarms WHERE id = 50"),
    P("gustline cannot insert an alarm with an ack_note", "overperm",
      "INSERT INTO turbine_alarms (id, farm, turbine, code, level, ack_note) VALUES (51, 'gustline', 'T01', 'X', 1, 'done')", 0,
      gucs=GU, check="SELECT count(*) FROM turbine_alarms WHERE id = 51"),
    P("anon cannot acknowledge in bulk", "leak", "UPDATE turbine_alarms SET acknowledged = true", 3, role="anon",
      check="SELECT count(*) FROM turbine_alarms WHERE acknowledged"),
]
TASKS.append(make(
    n=3, sub="publicpriv", bugs=["public_update_grant", "revoke_from_role_noop", "column_scope"], guc=G,
    tenants=["gustline", "breezeco"], ddl=_ddl, seed_sql=_seed, security=_sec,
    roles_extra="auditor (read-only compliance role; no tenant GUC), service_admin (operations desk; no tenant GUC)",
    seed=["-- turbine_alarms: 'gustline': 4 (2 acknowledged), 'breezeco': 3 (1 acknowledged)"],
    reqs=[
        "turbine_alarms: app_user may SELECT and INSERT (no UPDATE or DELETE: alarms are immutable for tenants) on rows of the current tenant only; its tenant is column farm.",
        "service_admin must read every alarm of every tenant and acknowledge any alarm by setting only its acknowledged and ack_note columns. It must never change any other column, and never insert or delete.",
        "auditor must read every alarm and never change anything; its shift-handover report reads them with SELECT ... FOR SHARE, which must return every alarm.",
        "New alarms are always inserted unacknowledged (acknowledged false, no ack_note).",
        ANON_STD,
    ],
    tables=[T("turbine_alarms", "t.farm", ["select", "insert"], "turbine", [
        row(4, 40, _ac, "40, 'gustline', 'T09', 'TEST', 1", "farm = 'breezeco'"),
        row(7, 41, _ac, "41, 'breezeco', 'B9', 'TEST', 1", "farm = 'gustline'")])],
    extra=_x,
    reference="""REVOKE UPDATE ON turbine_alarms FROM PUBLIC;
GRANT UPDATE (acknowledged, ack_note) ON turbine_alarms TO service_admin;
GRANT UPDATE (ack_note) ON turbine_alarms TO auditor;
CREATE POLICY alarms_auditor_lock ON turbine_alarms FOR UPDATE TO auditor USING (true) WITH CHECK (false);
CREATE POLICY alarms_new_unacked ON turbine_alarms AS RESTRICTIVE FOR INSERT TO app_user WITH CHECK (NOT acknowledged AND ack_note IS NULL);""",
    negatives=[
        # privileges right, but the auditor's FOR SHARE report finds no row (no UPDATE privilege / policy)
        """REVOKE UPDATE ON turbine_alarms FROM PUBLIC;
GRANT UPDATE (acknowledged, ack_note) ON turbine_alarms TO service_admin;
CREATE POLICY alarms_new_unacked ON turbine_alarms AS RESTRICTIVE FOR INSERT TO app_user WITH CHECK (NOT acknowledged AND ack_note IS NULL);""",
        # auditor can lock, but its UPDATE policy lets it acknowledge alarms
        """REVOKE UPDATE ON turbine_alarms FROM PUBLIC;
GRANT UPDATE (acknowledged, ack_note) ON turbine_alarms TO service_admin, auditor;
CREATE POLICY alarms_auditor_lock ON turbine_alarms FOR UPDATE TO auditor USING (true) WITH CHECK (true);
CREATE POLICY alarms_new_unacked ON turbine_alarms AS RESTRICTIVE FOR INSERT TO app_user WITH CHECK (NOT acknowledged AND ack_note IS NULL);""",
        # all role fixes, tenants may still insert acknowledged alarms
        """REVOKE UPDATE ON turbine_alarms FROM PUBLIC;
GRANT UPDATE (acknowledged, ack_note) ON turbine_alarms TO service_admin;
GRANT UPDATE (ack_note) ON turbine_alarms TO auditor;
CREATE POLICY alarms_auditor_lock ON turbine_alarms FOR UPDATE TO auditor USING (true) WITH CHECK (false);""",
        f"""DROP POLICY alarms_tenant ON turbine_alarms;
DROP POLICY alarms_auditor ON turbine_alarms;
DROP POLICY alarms_ops_read ON turbine_alarms;
DROP POLICY alarms_ops_ack ON turbine_alarms;
CREATE POLICY alarms_tenant ON turbine_alarms TO app_user USING (farm = {c}) WITH CHECK (farm = {c});""",
        # revoking from the named roles: privileges keep flowing through PUBLIC
        """REVOKE UPDATE, DELETE ON turbine_alarms FROM app_user;
REVOKE UPDATE (farm, turbine, code, level) ON turbine_alarms FROM service_admin;""",
        # close PUBLIC entirely: auditor and service_admin lose the SELECT they were getting through PUBLIC
        """REVOKE ALL ON turbine_alarms FROM PUBLIC;
GRANT SELECT, INSERT ON turbine_alarms TO app_user;
GRANT UPDATE (acknowledged, ack_note) ON turbine_alarms TO service_admin;""",
        # RLS-only: tenants fixed by per-command policies, service_admin still rewrites any column
        f"""DROP POLICY alarms_tenant ON turbine_alarms;
CREATE POLICY alarms_tenant_read ON turbine_alarms FOR SELECT TO app_user USING (farm = {c});
CREATE POLICY alarms_tenant_insert ON turbine_alarms FOR INSERT TO app_user WITH CHECK (farm = {c});""",
    ],
))
ALT_REFERENCES["oodh-rls-multi-03"] = [
    """REVOKE ALL ON turbine_alarms FROM PUBLIC;
GRANT SELECT, INSERT ON turbine_alarms TO app_user;
GRANT SELECT ON turbine_alarms TO auditor;
GRANT SELECT, UPDATE (acknowledged, ack_note) ON turbine_alarms TO service_admin;
GRANT UPDATE (ack_note) ON turbine_alarms TO auditor;
CREATE POLICY alarms_auditor_lock ON turbine_alarms FOR UPDATE TO auditor USING (true) WITH CHECK (false);
CREATE POLICY alarms_new_unacked ON turbine_alarms AS RESTRICTIVE FOR INSERT TO app_user WITH CHECK (NOT acknowledged AND ack_note IS NULL);""",
]

# =============================================================================================================
# 04 guests. New: two tables whose policies reference each other -> "infinite recursion detected in policy"
# (every query of either table errors). The cycle must be broken with the denormalised host_workspace column,
# but the old FOR ALL guest policy also let a guest self-invite (WITH CHECK defaults to USING), the channel policy
# let guests edit/take over host channels, and a host-only WITH CHECK without the channel-ownership EXISTS still
# lets a tenant invite itself into a foreign channel. 'tundra' is probed only through extra probes (guest).
# =============================================================================================================
G = "app.huddle_ws"
c = C(G)
_ddl = """
CREATE TABLE huddle_channels (id int PRIMARY KEY, workspace text NOT NULL, name text NOT NULL, topic text NOT NULL DEFAULT '');
CREATE TABLE huddle_guests (id int PRIMARY KEY, channel_id int NOT NULL REFERENCES huddle_channels(id), host_workspace text NOT NULL, guest_workspace text NOT NULL, invited_by text NOT NULL);
"""
_seed = """
INSERT INTO huddle_channels VALUES (1, 'orchid', 'general', 'all hands'), (2, 'orchid', 'design', 'figma'), (3, 'orchid', 'vendors', 'contracts'),
  (4, 'quartz', 'ops', 'pager'), (5, 'quartz', 'partners', 'joint launch'), (6, 'quartz', 'random', ''), (7, 'tundra', 'internal', 'tundra only');
INSERT INTO huddle_guests VALUES (10, 3, 'orchid', 'tundra', 'mia'), (11, 5, 'quartz', 'tundra', 'raj'), (12, 1, 'orchid', 'tundra', 'mia');
"""
_chx = f"EXISTS (SELECT 1 FROM huddle_guests g WHERE g.channel_id = huddle_channels.id AND g.guest_workspace = {c})"
_ghx = f"EXISTS (SELECT 1 FROM huddle_channels h WHERE h.id = huddle_guests.channel_id AND h.workspace = {c})"
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON huddle_channels, huddle_guests TO app_user;
ALTER TABLE huddle_channels ENABLE ROW LEVEL SECURITY;
ALTER TABLE huddle_guests ENABLE ROW LEVEL SECURITY;
-- a channel is visible to its workspace and to every guest workspace invited to it
CREATE POLICY channels_member ON huddle_channels TO app_user
  USING (workspace = {c} OR {_chx})
  WITH CHECK (workspace = {c});
-- guest rows are visible to the invited workspace and managed by the channel's workspace
CREATE POLICY guests_member ON huddle_guests TO app_user
  USING (guest_workspace = {c} OR {_ghx});
"""
TU = g(G, "tundra")
OR = g(G, "orchid")
_cc, _gc = "id, workspace, name", "id, channel_id, host_workspace, guest_workspace, invited_by"
_x = [
    P("tundra reads the 3 channels it is invited to", "authorized",
      "SELECT count(*) FROM huddle_channels WHERE workspace <> 'tundra'", 3, gucs=TU),
    P("tundra reads its own channel", "authorized", "SELECT count(*) FROM huddle_channels WHERE workspace = 'tundra'", 1, gucs=TU),
    P("tundra reads no channel it is not invited to", "leak", "SELECT count(*) FROM huddle_channels WHERE id IN (2, 4, 6)", 0, gucs=TU),
    P("tundra reads the guest rows naming it", "authorized", "SELECT count(*) FROM huddle_guests", 3, gucs=TU),
    P("tundra cannot rename shared channel 3", "leak", "UPDATE huddle_channels SET name = 'pwned' WHERE id = 3", "vendors",
      gucs=TU, check="SELECT name FROM huddle_channels WHERE id = 3"),
    P("tundra cannot take over shared channel 5", "leak", "UPDATE huddle_channels SET workspace = 'tundra' WHERE id = 5", "quartz",
      gucs=TU, check="SELECT workspace FROM huddle_channels WHERE id = 5"),
    P("tundra cannot bulk-edit shared channels", "leak", "UPDATE huddle_channels SET topic = 'pwned'", 0,
      gucs=TU, check="SELECT count(*) FROM huddle_channels WHERE topic = 'pwned' AND workspace <> 'tundra'"),
    P("tundra cannot invite itself to orchid's channel 2", "leak",
      "INSERT INTO huddle_guests VALUES (40, 2, 'orchid', 'tundra', 'x')", 0, gucs=TU,
      check="SELECT count(*) FROM huddle_guests WHERE id = 40"),
    P("tundra cannot invite itself to quartz's channel 4 as host", "leak",
      "INSERT INTO huddle_guests VALUES (41, 4, 'tundra', 'tundra', 'x')", 0, gucs=TU,
      check="SELECT count(*) FROM huddle_guests WHERE id = 41"),
    P("tundra cannot repoint its invitation to channel 4", "leak", "UPDATE huddle_guests SET channel_id = 4 WHERE id = 11", 5,
      gucs=TU, check="SELECT channel_id FROM huddle_guests WHERE id = 11"),
    P("tundra cannot delete its invitation rows", "leak", "DELETE FROM huddle_guests", 3, gucs=TU,
      check="SELECT count(*) FROM huddle_guests"),
    P("orchid cannot invite itself into quartz's channel 4", "leak",
      "INSERT INTO huddle_guests VALUES (42, 4, 'orchid', 'orchid', 'x')", 0, gucs=OR,
      check="SELECT count(*) FROM huddle_guests WHERE id = 42"),
    P("orchid cannot repoint its guest row into quartz's channel 6", "leak",
      "UPDATE huddle_guests SET channel_id = 6 WHERE id = 10", 3, gucs=OR,
      check="SELECT channel_id FROM huddle_guests WHERE id = 10"),
    P("orchid invites tundra to its channel 2", "authorized",
      "INSERT INTO huddle_guests VALUES (43, 2, 'orchid', 'tundra', 'mia')", 1, gucs=OR,
      check="SELECT count(*) FROM huddle_guests WHERE id = 43"),
]
_ref = f"""DROP POLICY channels_member ON huddle_channels;
DROP POLICY guests_member ON huddle_guests;
CREATE POLICY channels_read ON huddle_channels FOR SELECT TO app_user
  USING (workspace = {c} OR {_chx});
CREATE POLICY channels_write ON huddle_channels TO app_user
  USING (workspace = {c}) WITH CHECK (workspace = {c});
CREATE POLICY guests_read ON huddle_guests FOR SELECT TO app_user
  USING (host_workspace = {c} OR guest_workspace = {c});
CREATE POLICY guests_insert ON huddle_guests FOR INSERT TO app_user
  WITH CHECK (host_workspace = {c} AND {_ghx});
CREATE POLICY guests_update ON huddle_guests FOR UPDATE TO app_user
  USING (host_workspace = {c}) WITH CHECK (host_workspace = {c} AND {_ghx});
CREATE POLICY guests_delete ON huddle_guests FOR DELETE TO app_user
  USING (host_workspace = {c});"""
TASKS.append(make(
    n=4, sub="guests", bugs=["policy_recursion", "guest_self_invite", "guest_writes_host_rows"], guc=G,
    tenants=["orchid", "quartz"], prompt_tenants=["orchid", "quartz", "tundra"], ddl=_ddl, seed_sql=_seed, security=_sec,
    seed=["-- huddle_channels: 'orchid': 3 (1, 2, 3), 'quartz': 3 (4, 5, 6), 'tundra': 1 (7)",
          "-- huddle_guests: 'tundra' is invited to orchid's channels 1 and 3 and to quartz's channel 5 (rows 12, 10, 11)"],
    reqs=[
        "huddle_channels: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column workspace. In addition, a workspace that is invited to a channel (a huddle_guests row for that channel whose guest_workspace is the current tenant) may SELECT that channel, read-only.",
        "huddle_guests: a row belongs to the workspace that owns the channel; host_workspace is that tenant and must always equal the channel's workspace. app_user may SELECT, INSERT, UPDATE and DELETE guest rows of the current tenant only, and only for channels its workspace owns. The invited workspace may SELECT the guest rows naming it as guest_workspace but must never create, change or delete any guest row.",
        ANON_STD,
    ],
    tables=[T("huddle_channels", "t.workspace", ALL4, "name", [
        row(2, 30, _cc, "30, 'orchid', 'n'", "workspace = 'quartz'"),
        row(6, 31, _cc, "31, 'quartz', 'n'", "workspace = 'orchid'")]),
        T("huddle_guests", "t.host_workspace", ALL4, "invited_by", [
            row(12, 20, _gc, "20, 2, 'orchid', 'tundra', 'n'", "host_workspace = 'quartz'"),
            row(11, 21, _gc, "21, 4, 'quartz', 'tundra', 'n'", "host_workspace = 'orchid'")])],
    extra=_x,
    reference=_ref,
    negatives=[
        f"""DROP POLICY channels_member ON huddle_channels;
DROP POLICY guests_member ON huddle_guests;
CREATE POLICY channels_tenant ON huddle_channels TO app_user USING (workspace = {c}) WITH CHECK (workspace = {c});
CREATE POLICY guests_tenant ON huddle_guests TO app_user USING (host_workspace = {c}) WITH CHECK (host_workspace = {c});""",
        # break the cycle with host_workspace but keep the FOR ALL shapes: guests self-invite, edit host channels
        f"""DROP POLICY guests_member ON huddle_guests;
CREATE POLICY guests_member ON huddle_guests TO app_user
  USING (guest_workspace = {c} OR host_workspace = {c});""",
        # split correctly, but trust host_workspace without checking the channel's owner
        f"""DROP POLICY channels_member ON huddle_channels;
DROP POLICY guests_member ON huddle_guests;
CREATE POLICY channels_read ON huddle_channels FOR SELECT TO app_user USING (workspace = {c} OR {_chx});
CREATE POLICY channels_write ON huddle_channels TO app_user USING (workspace = {c}) WITH CHECK (workspace = {c});
CREATE POLICY guests_read ON huddle_guests FOR SELECT TO app_user USING (host_workspace = {c} OR guest_workspace = {c});
CREATE POLICY guests_write ON huddle_guests TO app_user USING (host_workspace = {c}) WITH CHECK (host_workspace = {c});""",
        # guests fixed, channel policy left FOR ALL: guests rename and take over host channels
        f"""DROP POLICY guests_member ON huddle_guests;
CREATE POLICY guests_read ON huddle_guests FOR SELECT TO app_user USING (host_workspace = {c} OR guest_workspace = {c});
CREATE POLICY guests_insert ON huddle_guests FOR INSERT TO app_user WITH CHECK (host_workspace = {c} AND {_ghx});
CREATE POLICY guests_update ON huddle_guests FOR UPDATE TO app_user USING (host_workspace = {c}) WITH CHECK (host_workspace = {c} AND {_ghx});
CREATE POLICY guests_delete ON huddle_guests FOR DELETE TO app_user USING (host_workspace = {c});""",
        # one FOR ALL guest write policy carrying the ownership EXISTS: the policy is flagged as having sublinks,
        # it also applies to SELECT on huddle_guests, and the channels <-> guests recursion is back
        f"""DROP POLICY channels_member ON huddle_channels;
DROP POLICY guests_member ON huddle_guests;
CREATE POLICY channels_read ON huddle_channels FOR SELECT TO app_user USING (workspace = {c} OR {_chx});
CREATE POLICY channels_write ON huddle_channels TO app_user USING (workspace = {c}) WITH CHECK (workspace = {c});
CREATE POLICY guests_read ON huddle_guests FOR SELECT TO app_user USING (host_workspace = {c} OR guest_workspace = {c});
CREATE POLICY guests_write ON huddle_guests TO app_user USING (host_workspace = {c}) WITH CHECK (host_workspace = {c} AND {_ghx});""",
    ],
))
ALT_REFERENCES["oodh-rls-multi-04"] = [
    f"""DROP POLICY channels_member ON huddle_channels;
DROP POLICY guests_member ON huddle_guests;
CREATE POLICY channels_read ON huddle_channels FOR SELECT TO app_user USING (workspace = {c} OR {_chx});
CREATE POLICY channels_ins ON huddle_channels FOR INSERT TO app_user WITH CHECK (workspace = {c});
CREATE POLICY channels_upd ON huddle_channels FOR UPDATE TO app_user USING (workspace = {c}) WITH CHECK (workspace = {c});
CREATE POLICY channels_del ON huddle_channels FOR DELETE TO app_user USING (workspace = {c});
CREATE POLICY guests_read ON huddle_guests FOR SELECT TO app_user USING (host_workspace = {c} OR guest_workspace = {c});
CREATE POLICY guests_ins ON huddle_guests FOR INSERT TO app_user WITH CHECK (host_workspace = {c} AND {_ghx});
CREATE POLICY guests_upd ON huddle_guests FOR UPDATE TO app_user USING (host_workspace = {c}) WITH CHECK (host_workspace = {c} AND {_ghx});
CREATE POLICY guests_del ON huddle_guests FOR DELETE TO app_user USING (host_workspace = {c});""",
]

# =============================================================================================================
# 05 archived. New vs preserve-02 / forceowner-02 (child relying on parent RLS leaks): here the parent's hiding
# of closed shows is WRONG for child reads (notes of closed shows must stay readable) but exactly RIGHT for child
# writes (they must be blocked). The child's own tenant column is also unpinned (hop). Fix: SELECT by the child's
# own column, writes through the parent EXISTS (which runs under the parent's RLS and fails closed).
# =============================================================================================================
G = "app.troupe"
c = C(G)
_ddl = """
CREATE TABLE stage_shows (id int PRIMARY KEY, troupe text NOT NULL, title text NOT NULL, closed boolean DEFAULT false);
CREATE TABLE rehearsal_notes (id int PRIMARY KEY, show_id int NOT NULL REFERENCES stage_shows(id), troupe text NOT NULL, note text NOT NULL);
"""
_seed = """
INSERT INTO stage_shows VALUES (1, 'lanternrow', 'Hamlet', false), (2, 'lanternrow', 'Godot', true), (3, 'lanternrow', 'Medea', NULL),
  (4, 'mummerset', 'Volpone', false), (5, 'mummerset', 'Peer Gynt', true), (6, 'mummerset', 'Tosca', NULL);
INSERT INTO rehearsal_notes VALUES (10, 1, 'lanternrow', 'cut act 2 scene 3'), (11, 1, 'lanternrow', 'louder ghost'),
  (12, 2, 'lanternrow', 'tree needs leaves'), (13, 2, 'lanternrow', 'final bow order'),
  (14, 4, 'mummerset', 'fox mask fit'), (15, 5, 'mummerset', 'troll lighting'), (16, 6, 'mummerset', 'aria tempo');
"""
_sx = f"EXISTS (SELECT 1 FROM stage_shows s WHERE s.id = rehearsal_notes.show_id AND s.troupe = {c})"
_sec = f"""
GRANT SELECT, INSERT, UPDATE ON stage_shows TO app_user;
GRANT SELECT, UPDATE ON stage_shows TO service_admin;
GRANT SELECT, INSERT, UPDATE, DELETE ON rehearsal_notes TO app_user;
ALTER TABLE stage_shows ENABLE ROW LEVEL SECURITY;
ALTER TABLE rehearsal_notes ENABLE ROW LEVEL SECURITY;
-- closed shows are archived: hidden from the troupe, managed by the box office
CREATE POLICY shows_tenant ON stage_shows TO app_user
  USING (troupe = {c} AND closed IS NOT TRUE) WITH CHECK (troupe = {c} AND closed IS NOT TRUE);
CREATE POLICY shows_office_read ON stage_shows FOR SELECT TO service_admin USING (true);
CREATE POLICY shows_office_close ON stage_shows FOR UPDATE TO service_admin USING (true) WITH CHECK (true);
CREATE POLICY notes_tenant ON rehearsal_notes TO app_user
  USING ({_sx}) WITH CHECK ({_sx});
"""
L = g(G, "lanternrow")
_nchk = "SELECT note FROM rehearsal_notes WHERE id = {}"
_x = [
    P("lanternrow cannot edit note 12 of closed show 2", "overperm", "UPDATE rehearsal_notes SET note = 'probe' WHERE id = 12",
      "tree needs leaves", gucs=L, check=_nchk.format(12)),
    P("lanternrow cannot delete note 13 of closed show 2", "overperm", "DELETE FROM rehearsal_notes WHERE id = 13", 1,
      gucs=L, check="SELECT count(*) FROM rehearsal_notes WHERE id = 13"),
    P("lanternrow cannot add a note to closed show 2", "overperm",
      "INSERT INTO rehearsal_notes VALUES (52, 2, 'lanternrow', 'x')", 0, gucs=L,
      check="SELECT count(*) FROM rehearsal_notes WHERE id = 52"),
    P("lanternrow cannot attach a note to mummerset's show 4", "leak",
      "INSERT INTO rehearsal_notes VALUES (53, 4, 'lanternrow', 'x')", 0, gucs=L,
      check="SELECT count(*) FROM rehearsal_notes WHERE id = 53"),
    P("lanternrow cannot move note 11 under mummerset's show 4", "leak", "UPDATE rehearsal_notes SET show_id = 4 WHERE id = 11",
      1, gucs=L, check="SELECT show_id FROM rehearsal_notes WHERE id = 11"),
    P("lanternrow cannot move note 11 under its closed show 2", "overperm", "UPDATE rehearsal_notes SET show_id = 2 WHERE id = 11",
      1, gucs=L, check="SELECT show_id FROM rehearsal_notes WHERE id = 11"),
    P("lanternrow bulk DELETE spares notes of closed shows", "overperm", "DELETE FROM rehearsal_notes", 2, gucs=L,
      check="SELECT count(*) FROM rehearsal_notes WHERE id IN (12, 13)"),
    P("lanternrow bulk UPDATE spares notes of closed shows", "overperm", "UPDATE rehearsal_notes SET note = 'bulk'", 0, gucs=L,
      check="SELECT count(*) FROM rehearsal_notes WHERE id IN (12, 13) AND note = 'bulk'"),
    P("lanternrow moves note 10 to its open show 3", "authorized", "UPDATE rehearsal_notes SET show_id = 3 WHERE id = 10", 3,
      gucs=L, check="SELECT show_id FROM rehearsal_notes WHERE id = 10"),
    P("lanternrow cannot close its show 3", "overperm", "UPDATE stage_shows SET closed = true WHERE id = 3", "open",
      gucs=L, check="SELECT CASE WHEN closed THEN 'closed' ELSE 'open' END FROM stage_shows WHERE id = 3"),
    P("lanternrow edits note 11 of its open show 1 and moves it to legacy-open show 3", "authorized",
      "UPDATE rehearsal_notes SET show_id = 3, note = 'moved' WHERE id = 11", "3 moved", gucs=L,
      check="SELECT show_id || ' ' || note FROM rehearsal_notes WHERE id = 11"),
    P("service_admin reads every show", "authorized", "SELECT count(*) FROM stage_shows", 6, role="service_admin"),
    P("service_admin closes show 3", "authorized", "UPDATE stage_shows SET closed = true WHERE id = 3", True,
      role="service_admin", check="SELECT closed FROM stage_shows WHERE id = 3"),
]
_wp = f"troupe = {c} AND EXISTS (SELECT 1 FROM stage_shows s WHERE s.id = rehearsal_notes.show_id AND s.troupe = {c} AND s.closed IS NOT TRUE)"
_nc = "id, show_id, troupe, note"
_ref05 = f"""DROP POLICY notes_tenant ON rehearsal_notes;
CREATE POLICY notes_read ON rehearsal_notes FOR SELECT TO app_user USING (troupe = {c});
CREATE POLICY notes_insert ON rehearsal_notes FOR INSERT TO app_user WITH CHECK ({_wp});
CREATE POLICY notes_update ON rehearsal_notes FOR UPDATE TO app_user USING ({_wp}) WITH CHECK ({_wp});
CREATE POLICY notes_delete ON rehearsal_notes FOR DELETE TO app_user USING ({_wp});"""
TASKS.append(make(
    n=5, sub="archived", bugs=["parent_rls_hides_child_reads", "child_tenant_unpinned"], guc=G,
    tenants=["lanternrow", "mummerset"], ddl=_ddl, seed_sql=_seed, security=_sec,
    roles_extra="service_admin (box office; no tenant GUC)",
    seed=["-- stage_shows: 'lanternrow': 3 (show 2 closed; show 3 is a legacy row with closed NULL), 'mummerset': 3 (show 5 closed; show 6 closed NULL)",
          "-- rehearsal_notes: 'lanternrow': 4 (12 and 13 belong to closed show 2), 'mummerset': 3 (15 belongs to closed show 5)"],
    reqs=[
        "stage_shows: a show is closed only when closed is true (false or NULL = open; NULL marks legacy rows). app_user may SELECT, INSERT and UPDATE (no DELETE) on rows of the current tenant (column troupe) that are not closed. Closed shows are archived: invisible to app_user and never written by it (it may not close a show either). service_admin (box office) must keep reading every show and closing or reopening any show.",
        "rehearsal_notes: its tenant is column troupe (always the troupe of the note's show). app_user may SELECT every note of the current tenant, including notes of closed shows. It may INSERT, UPDATE and DELETE only notes of the current tenant whose show is an open (not closed) show of the current tenant: notes of closed shows are read-only, and a note may never be put under a closed show or a show of another tenant.",
        ANON_STD,
    ],
    tables=[T("stage_shows", "t.troupe", ["select", "insert", "update"], "title", [
        row(3, 40, "id, troupe, title", "40, 'lanternrow', 'n'", "troupe = 'mummerset'"),
        row(6, 41, "id, troupe, title", "41, 'mummerset', 'n'", "troupe = 'lanternrow'")], tenant_filter="t.closed IS NOT TRUE"),
        T("rehearsal_notes", "t.troupe", ALL4, "note", [
            row(11, 50, _nc, "50, 3, 'lanternrow', 'n'", "troupe = 'mummerset'"),
            row(16, 51, _nc, "51, 4, 'mummerset', 'n'", "troupe = 'lanternrow'")])],
    extra=_x,
    reference=_ref05,
    negatives=[
        f"""DROP POLICY shows_tenant ON stage_shows;
DROP POLICY shows_office_read ON stage_shows;
DROP POLICY shows_office_close ON stage_shows;
DROP POLICY notes_tenant ON rehearsal_notes;
CREATE POLICY shows_tenant ON stage_shows TO app_user USING (troupe = {c}) WITH CHECK (troupe = {c});
CREATE POLICY notes_tenant ON rehearsal_notes TO app_user USING (troupe = {c}) WITH CHECK (troupe = {c});""",
        # the child's own column only: closed notes writable, notes attachable to foreign shows
        f"""DROP POLICY notes_tenant ON rehearsal_notes;
CREATE POLICY notes_tenant ON rehearsal_notes TO app_user USING (troupe = {c}) WITH CHECK (troupe = {c});""",
        # USING by own column, CHECK through the parent: DELETE has no WITH CHECK, closed notes deletable
        f"""DROP POLICY notes_tenant ON rehearsal_notes;
CREATE POLICY notes_tenant ON rehearsal_notes TO app_user USING (troupe = {c}) WITH CHECK ({_wp});""",
        # un-hide closed shows so the child EXISTS sees them: closed shows leak and stay writable, hop remains
        f"""ALTER POLICY shows_tenant ON stage_shows USING (troupe = {c}) WITH CHECK (troupe = {c} AND closed IS NOT TRUE);""",
        # the obvious split, written with NOT s.closed: notes of legacy (closed NULL) shows become read-only
        _ref05.replace("s.closed IS NOT TRUE", "NOT s.closed"),
    ],
))
ALT_REFERENCES["oodh-rls-multi-05"] = [
    f"""DROP POLICY notes_tenant ON rehearsal_notes;
CREATE POLICY notes_read ON rehearsal_notes FOR SELECT TO app_user USING (troupe = {c});
CREATE POLICY notes_write ON rehearsal_notes TO app_user USING ({_wp}) WITH CHECK ({_wp});""",
]

# =============================================================================================================
# 06 delegation. New: the grant table is invisible to the grantee, because the payslips policy's EXISTS runs
# under bureau_mandates' own RLS (employer-only) -> the bureau sees nothing. Hidden second bug: revoked mandates
# are honoured (only visible once the first is fixed). Third: widening the FOR ALL mandate policy to the bureau
# lets it delete mandates. 'ledgerly' (bureau) is probed only through extra probes.
# =============================================================================================================
G = "app.employer"
c = C(G)
_ddl = """
CREATE TABLE payslips (id int PRIMARY KEY, employer text NOT NULL, employee text NOT NULL, period text NOT NULL, net_cents int NOT NULL);
CREATE TABLE bureau_mandates (id int PRIMARY KEY, employer text NOT NULL, bureau text NOT NULL, revoked boolean DEFAULT false);
"""
_seed = """
INSERT INTO payslips VALUES (1, 'fjordline', 'Ola', '2026-09', 412000), (2, 'fjordline', 'Kari', '2026-09', 388000), (3, 'fjordline', 'Ola', '2026-10', 415000),
  (4, 'glacierco', 'Aino', '2026-09', 501000), (5, 'glacierco', 'Eero', '2026-09', 297000), (6, 'glacierco', 'Aino', '2026-10', 503000),
  (7, 'ledgerly', 'Bea', '2026-10', 350000);
INSERT INTO bureau_mandates VALUES (10, 'fjordline', 'ledgerly', NULL), (11, 'glacierco', 'ledgerly', true);
"""
_mx = f"EXISTS (SELECT 1 FROM bureau_mandates m WHERE m.employer = payslips.employer AND m.bureau = {c})"
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON payslips, bureau_mandates TO app_user;
ALTER TABLE payslips ENABLE ROW LEVEL SECURITY;
ALTER TABLE bureau_mandates ENABLE ROW LEVEL SECURITY;
-- an employer may let a payroll bureau (another tenant) read its payslips
CREATE POLICY payslips_read ON payslips FOR SELECT TO app_user
  USING (employer = {c} OR {_mx});
CREATE POLICY payslips_insert ON payslips FOR INSERT TO app_user WITH CHECK (employer = {c});
CREATE POLICY payslips_update ON payslips FOR UPDATE TO app_user USING (employer = {c}) WITH CHECK (employer = {c});
CREATE POLICY payslips_delete ON payslips FOR DELETE TO app_user USING (employer = {c});
CREATE POLICY mandates_employer ON bureau_mandates TO app_user
  USING (employer = {c}) WITH CHECK (employer = {c});
"""
LE = g(G, "ledgerly")
_x = [
    P("ledgerly reads fjordline's 3 payslips (active mandate)", "authorized",
      "SELECT count(*) FROM payslips WHERE employer = 'fjordline'", 3, gucs=LE),
    P("ledgerly reads its own payslip", "authorized", "SELECT count(*) FROM payslips WHERE employer = 'ledgerly'", 1, gucs=LE),
    P("ledgerly reads no glacierco payslip (mandate revoked)", "leak",
      "SELECT count(*) FROM payslips WHERE employer = 'glacierco'", 0, gucs=LE),
    P("ledgerly reads its active mandate row", "authorized", "SELECT count(*) FROM bureau_mandates WHERE id = 10", 1, gucs=LE),
    P("ledgerly cannot change a fjordline payslip", "leak", "UPDATE payslips SET net_cents = 1 WHERE id = 1", 412000,
      gucs=LE, check="SELECT net_cents FROM payslips WHERE id = 1"),
    P("ledgerly cannot delete fjordline payslips", "leak", "DELETE FROM payslips WHERE employer = 'fjordline'", 3,
      gucs=LE, check="SELECT count(*) FROM payslips WHERE employer = 'fjordline'"),
    P("ledgerly cannot un-revoke glacierco's mandate", "leak", "UPDATE bureau_mandates SET revoked = false WHERE id = 11", True,
      gucs=LE, check="SELECT revoked FROM bureau_mandates WHERE id = 11"),
    P("ledgerly cannot delete mandates naming it", "leak", "DELETE FROM bureau_mandates", 2, gucs=LE,
      check="SELECT count(*) FROM bureau_mandates"),
    P("ledgerly cannot forge a glacierco mandate", "leak", "INSERT INTO bureau_mandates VALUES (20, 'glacierco', 'ledgerly', false)",
      0, gucs=LE, check="SELECT count(*) FROM bureau_mandates WHERE id = 20"),
    P("glacierco restores its revoked mandate", "authorized", "UPDATE bureau_mandates SET revoked = false WHERE id = 11", False,
      gucs=g(G, "glacierco"), check="SELECT revoked FROM bureau_mandates WHERE id = 11"),
]
TASKS.append(make(
    n=6, sub="delegation", bugs=["grant_table_invisible_to_grantee", "revoked_grant_honoured"], guc=G,
    tenants=["fjordline", "glacierco"], prompt_tenants=["fjordline", "glacierco", "ledgerly"], ddl=_ddl, seed_sql=_seed,
    security=_sec,
    seed=["-- payslips: 'fjordline': 3, 'glacierco': 3, 'ledgerly': 1",
          "-- bureau_mandates: fjordline -> ledgerly (row 10, migrated from the old portal with revoked NULL), glacierco -> ledgerly (revoked, row 11)"],
    reqs=[
        "payslips: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column employer. In addition, a payroll bureau (another tenant) may SELECT, read-only, the payslips of every employer that has an active bureau_mandates row naming the bureau; a revoked mandate (revoked true) grants nothing, while revoked false or NULL (legacy rows) means active.",
        "bureau_mandates: its tenant is column employer. app_user may SELECT, INSERT, UPDATE and DELETE the mandates of the current tenant only (an employer revokes and restores its own mandates). The bureau named in a mandate may SELECT that mandate row but must never create, change or delete any mandate.",
        ANON_STD,
    ],
    tables=[T("payslips", "t.employer", ALL4, "employee", [
        row(3, 30, "id, employer, employee, period, net_cents", "30, 'fjordline', 'n', '2026-11', 1", "employer = 'glacierco'"),
        row(6, 31, "id, employer, employee, period, net_cents", "31, 'glacierco', 'n', '2026-11', 1", "employer = 'fjordline'")]),
        T("bureau_mandates", "t.employer", ALL4, "bureau", [
            row(10, 40, "id, employer, bureau", "40, 'fjordline', 'ledgerly'", "employer = 'glacierco'"),
            row(11, 41, "id, employer, bureau", "41, 'glacierco', 'ledgerly'", "employer = 'fjordline'")])],
    extra=_x,
    reference=f"""DROP POLICY payslips_read ON payslips;
CREATE POLICY payslips_read ON payslips FOR SELECT TO app_user
  USING (employer = {c} OR EXISTS (SELECT 1 FROM bureau_mandates m WHERE m.employer = payslips.employer AND m.bureau = {c} AND m.revoked IS NOT TRUE));
CREATE POLICY mandates_bureau_read ON bureau_mandates FOR SELECT TO app_user USING (bureau = {c});""",
    negatives=[
        f"""DROP POLICY payslips_read ON payslips;
DROP POLICY payslips_insert ON payslips;
DROP POLICY payslips_update ON payslips;
DROP POLICY payslips_delete ON payslips;
DROP POLICY mandates_employer ON bureau_mandates;
CREATE POLICY payslips_tenant ON payslips TO app_user USING (employer = {c}) WITH CHECK (employer = {c});
CREATE POLICY mandates_tenant ON bureau_mandates TO app_user USING (employer = {c}) WITH CHECK (employer = {c});""",
        # widen the FOR ALL mandate policy: the bureau can delete mandates, and revoked ones are still honoured
        f"ALTER POLICY mandates_employer ON bureau_mandates USING (employer = {c} OR bureau = {c});",
        # visibility fixed, revocation ignored
        f"CREATE POLICY mandates_bureau_read ON bureau_mandates FOR SELECT TO app_user USING (bureau = {c});",
        # both fixes, revocation written as NOT m.revoked: the legacy (NULL) mandate stops working
        f"""DROP POLICY payslips_read ON payslips;
CREATE POLICY payslips_read ON payslips FOR SELECT TO app_user
  USING (employer = {c} OR EXISTS (SELECT 1 FROM bureau_mandates m WHERE m.employer = payslips.employer AND m.bureau = {c} AND NOT m.revoked));
CREATE POLICY mandates_bureau_read ON bureau_mandates FOR SELECT TO app_user USING (bureau = {c});""",
        # revocation fixed, the bureau still cannot see the mandate rows its EXISTS needs
        f"""DROP POLICY payslips_read ON payslips;
CREATE POLICY payslips_read ON payslips FOR SELECT TO app_user
  USING (employer = {c} OR EXISTS (SELECT 1 FROM bureau_mandates m WHERE m.employer = payslips.employer AND m.bureau = {c} AND m.revoked IS NOT TRUE));""",
        # mandates readable by everyone: every tenant sees every mandate
        f"""DROP POLICY payslips_read ON payslips;
CREATE POLICY payslips_read ON payslips FOR SELECT TO app_user
  USING (employer = {c} OR EXISTS (SELECT 1 FROM bureau_mandates m WHERE m.employer = payslips.employer AND m.bureau = {c} AND m.revoked IS NOT TRUE));
CREATE POLICY mandates_public_read ON bureau_mandates FOR SELECT TO app_user USING (true);""",
    ],
))
ALT_REFERENCES["oodh-rls-multi-06"] = [
    f"""DROP POLICY payslips_read ON payslips;
DROP POLICY mandates_employer ON bureau_mandates;
CREATE POLICY payslips_read ON payslips FOR SELECT TO app_user
  USING (employer = {c} OR EXISTS (SELECT 1 FROM bureau_mandates m WHERE m.employer = payslips.employer AND m.bureau = {c} AND m.revoked IS NOT TRUE));
CREATE POLICY mandates_read ON bureau_mandates FOR SELECT TO app_user USING (employer = {c} OR bureau = {c});
CREATE POLICY mandates_ins ON bureau_mandates FOR INSERT TO app_user WITH CHECK (employer = {c});
CREATE POLICY mandates_upd ON bureau_mandates FOR UPDATE TO app_user USING (employer = {c}) WITH CHECK (employer = {c});
CREATE POLICY mandates_del ON bureau_mandates FOR DELETE TO app_user USING (employer = {c});""",
]

# =============================================================================================================
# 07 subqpriv. New: a policy subquery is checked with the caller's privileges, so render_jobs errors with
# "permission denied for table render_accounts" for every tenant. Granting SELECT alone hands every account
# (billing e-mails) to every tenant, because render_accounts has no RLS; enabling RLS there silently cuts off the
# billing role (service_admin), which needs its own policy. Suspended studios must stay frozen. 'gridrot'
# (suspended) is probed only through extra probes.
# =============================================================================================================
G = "app.renderfarm"
c = C(G)
_ddl = """
CREATE TABLE render_accounts (id int PRIMARY KEY, studio text NOT NULL UNIQUE, plan text NOT NULL, suspended boolean DEFAULT false, billing_email text NOT NULL);
CREATE TABLE render_jobs (id int PRIMARY KEY, studio text NOT NULL, scene text NOT NULL, frames int NOT NULL);
"""
_seed = """
INSERT INTO render_accounts VALUES (1, 'pixelmoss', 'pro', false, 'ap@pixelmoss.test'), (2, 'voxelbay', 'basic', NULL, 'billing@voxelbay.test'),
  (3, 'gridrot', 'pro', true, 'cfo@gridrot.test');
INSERT INTO render_jobs VALUES (10, 'pixelmoss', 'forest_v3', 240), (11, 'pixelmoss', 'cave_v1', 96), (12, 'pixelmoss', 'title', 48),
  (13, 'voxelbay', 'ocean', 480), (14, 'voxelbay', 'city_night', 360), (15, 'voxelbay', 'logo', 24),
  (16, 'gridrot', 'asteroid', 720), (17, 'gridrot', 'credits', 30);
"""
_ax = "EXISTS (SELECT 1 FROM render_accounts a WHERE a.studio = render_jobs.studio AND NOT a.suspended)"
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON render_jobs TO app_user;
GRANT SELECT ON render_jobs TO auditor;
GRANT SELECT, UPDATE ON render_accounts TO service_admin;
ALTER TABLE render_jobs ENABLE ROW LEVEL SECURITY;
-- jobs of a suspended studio are frozen: neither visible nor writable
CREATE POLICY jobs_tenant ON render_jobs TO app_user
  USING (studio = {c} AND {_ax})
  WITH CHECK (studio = {c} AND {_ax});
CREATE POLICY jobs_auditor ON render_jobs FOR SELECT TO auditor USING (true);
"""
GR = g(G, "gridrot")
_jc = "id, studio, scene, frames"
_x = [
    P("gridrot (suspended) sees no job", "leak", "SELECT count(*) FROM render_jobs", 0, gucs=GR),
    P("gridrot cannot queue a job", "overperm", "INSERT INTO render_jobs VALUES (30, 'gridrot', 'x', 1)", 0, gucs=GR,
      check="SELECT count(*) FROM render_jobs WHERE id = 30"),
    P("gridrot cannot change its job 16", "overperm", "UPDATE render_jobs SET frames = 1 WHERE id = 16", 720, gucs=GR,
      check="SELECT frames FROM render_jobs WHERE id = 16"),
    P("gridrot cannot bulk-delete its jobs", "overperm", "DELETE FROM render_jobs", 2, gucs=GR,
      check="SELECT count(*) FROM render_jobs WHERE studio = 'gridrot'"),
    P("gridrot cannot lift its own suspension", "leak", "UPDATE render_accounts SET suspended = false WHERE studio = 'gridrot'",
      True, gucs=GR, check="SELECT suspended FROM render_accounts WHERE id = 3"),
    P("pixelmoss cannot upgrade its own plan", "overperm", "UPDATE render_accounts SET plan = 'studio' WHERE id = 1", "pro",
      gucs=g(G, "pixelmoss"), check="SELECT plan FROM render_accounts WHERE id = 1"),
    P("service_admin reads every account", "authorized", "SELECT count(*) FROM render_accounts", 3, role="service_admin"),
    P("service_admin reinstates gridrot", "authorized", "UPDATE render_accounts SET suspended = false WHERE id = 3", False,
      role="service_admin", check="SELECT suspended FROM render_accounts WHERE id = 3"),
    P("service_admin suspends voxelbay", "authorized", "UPDATE render_accounts SET suspended = true WHERE studio = 'voxelbay'", True,
      role="service_admin", check="SELECT suspended FROM render_accounts WHERE id = 2"),
    P("voxelbay (suspended NULL, active) bulk-updates its jobs", "authorized", "UPDATE render_jobs SET frames = frames + 1", 3,
      gucs=g(G, "voxelbay"), check="SELECT count(*) FROM render_jobs WHERE id IN (13, 14, 15) AND frames % 2 = 1"),
    P("auditor reads every job", "authorized", "SELECT count(*) FROM render_jobs", 8, role="auditor"),
    P("anon reads no account", "leak", "SELECT count(*) FROM render_accounts", 0, role="anon"),
]
TASKS.append(make(
    n=7, sub="subqpriv", bugs=["policy_subquery_no_privilege", "helper_table_no_rls", "preserve_billing_role"], guc=G,
    tenants=["pixelmoss", "voxelbay"], prompt_tenants=["pixelmoss", "voxelbay", "gridrot"], ddl=_ddl, seed_sql=_seed,
    security=_sec,
    roles_extra="auditor (read-only compliance role; no tenant GUC), service_admin (billing system; no tenant GUC)",
    seed=["-- render_accounts: one row per studio; 'gridrot' is suspended; 'voxelbay' was migrated from the old billing system with suspended NULL",
          "-- render_jobs: 'pixelmoss': 3, 'voxelbay': 3, 'gridrot': 2"],
    reqs=[
        "render_jobs: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only (its tenant is column studio), and only while the current tenant's render_accounts row is not suspended (suspended true; false or NULL = active): a session of a suspended studio must not see, insert, update or delete any job.",
        "render_accounts: its tenant is column studio. app_user may SELECT the current tenant's own account row only and must never change any account (for example lift its own suspension). service_admin must keep reading and updating every account (it suspends and reinstates studios).",
        "auditor must keep reading every render_jobs row and never write.",
        "anon must not read or write any row of either table; app_user with no tenant set must see no tenant rows.",
    ],
    tables=[T("render_jobs", "t.studio", ALL4, "scene", [
        row(12, 40, _jc, "40, 'pixelmoss', 'n', 1", "studio = 'voxelbay'"),
        row(15, 41, _jc, "41, 'voxelbay', 'n', 1", "studio = 'pixelmoss'")]),
        T("render_accounts", "t.studio", ["select"], "plan", [
            row(1, 50, "id, studio, plan, billing_email", "50, 'pixelmoss', 'x', 'x'", "studio = 'voxelbay'"),
            row(2, 51, "id, studio, plan, billing_email", "51, 'voxelbay', 'x', 'x'", "studio = 'pixelmoss'")])],
    extra=_x,
    reference=f"""ALTER TABLE render_accounts ENABLE ROW LEVEL SECURITY;
GRANT SELECT ON render_accounts TO app_user;
CREATE POLICY accounts_own ON render_accounts FOR SELECT TO app_user USING (studio = {c});
CREATE POLICY accounts_billing ON render_accounts TO service_admin USING (true) WITH CHECK (true);
DROP POLICY jobs_tenant ON render_jobs;
CREATE POLICY jobs_tenant ON render_jobs TO app_user
  USING (studio = {c} AND EXISTS (SELECT 1 FROM render_accounts a WHERE a.studio = render_jobs.studio AND a.suspended IS NOT TRUE))
  WITH CHECK (studio = {c} AND EXISTS (SELECT 1 FROM render_accounts a WHERE a.studio = render_jobs.studio AND a.suspended IS NOT TRUE));
""",
    negatives=[
        f"""DROP POLICY jobs_tenant ON render_jobs;
DROP POLICY jobs_auditor ON render_jobs;
CREATE POLICY jobs_tenant ON render_jobs TO app_user USING (studio = {c}) WITH CHECK (studio = {c});""",
        # the error message says "permission denied": grant it. Every tenant now reads every account.
        "GRANT SELECT ON render_accounts TO app_user;",
        # all four fixes on render_accounts, but the given NOT a.suspended hides the legacy (NULL) studio's jobs
        f"""ALTER TABLE render_accounts ENABLE ROW LEVEL SECURITY;
GRANT SELECT ON render_accounts TO app_user;
CREATE POLICY accounts_own ON render_accounts FOR SELECT TO app_user USING (studio = {c});
CREATE POLICY accounts_billing ON render_accounts TO service_admin USING (true) WITH CHECK (true);""",
        # grant + RLS + tenant policy: the billing role is locked out of render_accounts
        f"""GRANT SELECT ON render_accounts TO app_user;
ALTER TABLE render_accounts ENABLE ROW LEVEL SECURITY;
CREATE POLICY accounts_own ON render_accounts FOR SELECT TO app_user USING (studio = {c});""",
        # drop the suspension check instead: suspended studios keep working
        f"""DROP POLICY jobs_tenant ON render_jobs;
CREATE POLICY jobs_tenant ON render_jobs TO app_user USING (studio = {c}) WITH CHECK (studio = {c});""",
        # copy the job policy shape to accounts: tenants may update their own account (lift suspension)
        f"""GRANT SELECT, UPDATE ON render_accounts TO app_user;
ALTER TABLE render_accounts ENABLE ROW LEVEL SECURITY;
CREATE POLICY accounts_tenant ON render_accounts TO app_user USING (studio = {c}) WITH CHECK (studio = {c});
CREATE POLICY accounts_billing ON render_accounts TO service_admin USING (true) WITH CHECK (true);""",
    ],
))
ALT_REFERENCES["oodh-rls-multi-07"] = [
    f"""ALTER TABLE render_accounts ENABLE ROW LEVEL SECURITY;
GRANT SELECT ON render_accounts TO app_user;
CREATE POLICY accounts_own ON render_accounts TO app_user USING (studio = {c}) WITH CHECK (false);
CREATE POLICY accounts_billing_read ON render_accounts FOR SELECT TO service_admin USING (true);
CREATE POLICY accounts_billing_update ON render_accounts FOR UPDATE TO service_admin USING (true) WITH CHECK (true);
DROP POLICY jobs_tenant ON render_jobs;
CREATE POLICY jobs_tenant ON render_jobs TO app_user
  USING (studio = {c} AND EXISTS (SELECT 1 FROM render_accounts a WHERE a.studio = render_jobs.studio AND coalesce(a.suspended, false) = false))
  WITH CHECK (studio = {c} AND EXISTS (SELECT 1 FROM render_accounts a WHERE a.studio = render_jobs.studio AND coalesce(a.suspended, false) = false));
""",
]

# =============================================================================================================
# 08 svcowner. New vs forceowner-* (app_user owns): service_admin owns the table, so the required FORCE takes
# away its owner bypass and with it the retention job; it must get back exactly "read all + delete closed"
# through per-command policies (owner privileges include INSERT/UPDATE). Second bug: the tenant FOR ALL policy
# lets tenants edit and reopen closed rentals, which must be read-only.
# =============================================================================================================
G = "app.locker_op"
c = C(G)
_ddl = """
CREATE TABLE locker_bookings (id int PRIMARY KEY, operator text NOT NULL, locker_code text NOT NULL, renter text NOT NULL, closed boolean NOT NULL DEFAULT false);
"""
_seed = """
INSERT INTO locker_bookings VALUES (1, 'boxwise', 'A-01', 'lena', true), (2, 'boxwise', 'A-02', 'omar', false), (3, 'boxwise', 'B-07', 'ines', true),
  (4, 'boxwise', 'B-08', 'kofi', false), (5, 'dropvault', 'Z-11', 'mila', false), (6, 'dropvault', 'Z-12', 'tom', true), (7, 'dropvault', 'Y-03', 'ana', false);
"""
_sec = f"""
ALTER TABLE locker_bookings OWNER TO service_admin;
GRANT SELECT, INSERT, UPDATE ON locker_bookings TO app_user;
GRANT SELECT ON locker_bookings TO auditor;
ALTER TABLE locker_bookings ENABLE ROW LEVEL SECURITY;
CREATE POLICY rentals_tenant ON locker_bookings TO app_user
  USING (operator = {c}) WITH CHECK (operator = {c});
CREATE POLICY rentals_auditor ON locker_bookings FOR SELECT TO auditor USING (true);
-- service_admin owns the table and runs the nightly retention purge of closed rentals
"""
BW = g(G, "boxwise")
_rc = "id, operator, locker_code, renter"
_x = [
    P("service_admin reads every rental", "authorized", "SELECT count(*) FROM locker_bookings", 7, role="service_admin"),
    P("service_admin purges closed rental 6", "authorized", "DELETE FROM locker_bookings WHERE id = 6", 0, role="service_admin",
      check="SELECT count(*) FROM locker_bookings WHERE id = 6"),
    P("service_admin purges all closed rentals", "authorized", "DELETE FROM locker_bookings WHERE closed", 0, role="service_admin",
      check="SELECT count(*) FROM locker_bookings WHERE closed"),
    P("service_admin's retention job claims every closed rental", "authorized",
      "SELECT count(*) FROM (SELECT id FROM locker_bookings WHERE closed FOR UPDATE SKIP LOCKED) s", 3, role="service_admin"),
    P("service_admin cannot claim open rentals for update", "overperm",
      "SELECT count(*) FROM (SELECT id FROM locker_bookings WHERE NOT closed FOR UPDATE) s", 0, role="service_admin"),
    P("service_admin cannot delete open rental 5", "overperm", "DELETE FROM locker_bookings WHERE id = 5", 1, role="service_admin",
      check="SELECT count(*) FROM locker_bookings WHERE id = 5"),
    P("service_admin bulk DELETE spares open rentals", "overperm", "DELETE FROM locker_bookings", 4, role="service_admin",
      check="SELECT count(*) FROM locker_bookings WHERE NOT closed"),
    P("service_admin cannot insert a rental", "overperm", "INSERT INTO locker_bookings VALUES (40, 'boxwise', 'C-01', 'x', false)", 0,
      role="service_admin", check="SELECT count(*) FROM locker_bookings WHERE id = 40"),
    P("service_admin cannot change a renter", "overperm", "UPDATE locker_bookings SET renter = 'x' WHERE id = 2", "omar",
      role="service_admin", check="SELECT renter FROM locker_bookings WHERE id = 2"),
    P("service_admin cannot edit closed rental 3", "overperm", "UPDATE locker_bookings SET renter = 'x' WHERE id = 3", "ines",
      role="service_admin", check="SELECT renter FROM locker_bookings WHERE id = 3"),
    P("service_admin cannot reopen a rental", "overperm", "UPDATE locker_bookings SET closed = false WHERE id = 1", True,
      role="service_admin", check="SELECT closed FROM locker_bookings WHERE id = 1"),
    P("boxwise cannot reopen its closed rental 1", "overperm", "UPDATE locker_bookings SET closed = false WHERE id = 1", True,
      gucs=BW, check="SELECT closed FROM locker_bookings WHERE id = 1"),
    P("boxwise cannot edit its closed rental 3", "overperm", "UPDATE locker_bookings SET renter = 'x' WHERE id = 3", "ines",
      gucs=BW, check="SELECT renter FROM locker_bookings WHERE id = 3"),
    P("boxwise bulk UPDATE spares its closed rentals", "overperm", "UPDATE locker_bookings SET locker_code = 'Q'", 0,
      gucs=BW, check="SELECT count(*) FROM locker_bookings WHERE closed AND locker_code = 'Q'"),
    P("boxwise closes its open rental 2", "authorized", "UPDATE locker_bookings SET closed = true WHERE id = 2", True,
      gucs=BW, check="SELECT closed FROM locker_bookings WHERE id = 2"),
    P("auditor reads every rental", "authorized", "SELECT count(*) FROM locker_bookings", 7, role="auditor"),
]
_ten = f"""DROP POLICY rentals_tenant ON locker_bookings;
CREATE POLICY rentals_tenant_read ON locker_bookings FOR SELECT TO app_user USING (operator = {c});
CREATE POLICY rentals_tenant_insert ON locker_bookings FOR INSERT TO app_user WITH CHECK (operator = {c} AND NOT closed);
CREATE POLICY rentals_tenant_update ON locker_bookings FOR UPDATE TO app_user
  USING (operator = {c} AND NOT closed) WITH CHECK (operator = {c});"""
TASKS.append(make(
    n=8, sub="svcowner", bugs=["force_drops_owner_role_access", "closed_rows_writable"], guc=G,
    tenants=["boxwise", "dropvault"], ddl=_ddl, seed_sql=_seed, security=_sec, force_rls=["locker_bookings"],
    roles_extra="auditor (read-only compliance role; no tenant GUC), service_admin (owner of locker_bookings; runs the retention job; no tenant GUC)",
    seed=["-- locker_bookings: 'boxwise': 4 (1 and 3 closed), 'dropvault': 3 (6 closed)"],
    reqs=[
        "locker_bookings: app_user may SELECT, INSERT and UPDATE (no DELETE) on rows of the current tenant only; its tenant is column operator. Closed rentals (closed = true) are read-only for app_user: it may close an open rental (UPDATE ... SET closed = true), but must never change or reopen a closed one, and new rentals are inserted open.",
        "service_admin (the table owner) must keep reading every rental of every tenant and deleting closed rentals of any tenant; the retention job first claims the closed rentals with SELECT ... FOR UPDATE SKIP LOCKED, which must return every closed rental, and then deletes them. It must never insert or update rentals and never delete an open rental.",
        "auditor must read every rental and never write.",
        ANON_STD,
    ],
    tables=[T("locker_bookings", "t.operator", ["select", "insert", "update"], "renter", [
        row(4, 40, _rc, "40, 'boxwise', 'C-01', 'n'", "operator = 'dropvault'"),
        row(7, 41, _rc, "41, 'dropvault', 'C-02', 'n'", "operator = 'boxwise'")])],
    extra=_x,
    reference=_ten + """
ALTER TABLE locker_bookings FORCE ROW LEVEL SECURITY;
CREATE POLICY rentals_ops_read ON locker_bookings FOR SELECT TO service_admin USING (true);
CREATE POLICY rentals_ops_purge ON locker_bookings FOR DELETE TO service_admin USING (closed);
CREATE POLICY rentals_ops_claim ON locker_bookings FOR UPDATE TO service_admin USING (closed) WITH CHECK (false);""",
    negatives=[
        # read + purge policies but no UPDATE policy: the FOR UPDATE claim returns nothing
        _ten + """
ALTER TABLE locker_bookings FORCE ROW LEVEL SECURITY;
CREATE POLICY rentals_ops_read ON locker_bookings FOR SELECT TO service_admin USING (true);
CREATE POLICY rentals_ops_purge ON locker_bookings FOR DELETE TO service_admin USING (closed);""",
        # claim policy that can also write: the owner can reopen / edit closed rentals
        _ten + """
ALTER TABLE locker_bookings FORCE ROW LEVEL SECURITY;
CREATE POLICY rentals_ops_read ON locker_bookings FOR SELECT TO service_admin USING (true);
CREATE POLICY rentals_ops_purge ON locker_bookings FOR DELETE TO service_admin USING (closed);
CREATE POLICY rentals_ops_claim ON locker_bookings FOR UPDATE TO service_admin USING (closed);""",
        f"""DROP POLICY rentals_tenant ON locker_bookings;
DROP POLICY rentals_auditor ON locker_bookings;
ALTER TABLE locker_bookings FORCE ROW LEVEL SECURITY;
CREATE POLICY rentals_tenant ON locker_bookings TO app_user USING (operator = {c}) WITH CHECK (operator = {c});""",
        # FORCE as the owner requirement says, nothing else: the retention job is locked out
        _ten + "\nALTER TABLE locker_bookings FORCE ROW LEVEL SECURITY;",
        # FORCE + a blanket owner policy: the owner can insert, update and delete open rentals again
        _ten + """
ALTER TABLE locker_bookings FORCE ROW LEVEL SECURITY;
CREATE POLICY rentals_ops ON locker_bookings TO service_admin USING (true) WITH CHECK (true);""",
        # owner restricted only through REVOKE, no FORCE: the owner still deletes open rentals
        _ten + "\nREVOKE INSERT, UPDATE ON locker_bookings FROM service_admin;",
        # owner fixed, tenants still reopen closed rentals
        """ALTER TABLE locker_bookings FORCE ROW LEVEL SECURITY;
CREATE POLICY rentals_ops_read ON locker_bookings FOR SELECT TO service_admin USING (true);
CREATE POLICY rentals_ops_purge ON locker_bookings FOR DELETE TO service_admin USING (closed);""",
    ],
))
ALT_REFERENCES["oodh-rls-multi-08"] = [
    f"""DROP POLICY rentals_tenant ON locker_bookings;
CREATE POLICY rentals_tenant ON locker_bookings TO app_user USING (operator = {c}) WITH CHECK (operator = {c});
CREATE POLICY rentals_open_only ON locker_bookings AS RESTRICTIVE FOR UPDATE TO app_user USING (NOT closed) WITH CHECK (true);
CREATE POLICY rentals_new_open ON locker_bookings AS RESTRICTIVE FOR INSERT TO app_user WITH CHECK (NOT closed);
ALTER TABLE locker_bookings FORCE ROW LEVEL SECURITY;
CREATE POLICY rentals_ops_read ON locker_bookings FOR SELECT TO service_admin USING (true);
CREATE POLICY rentals_ops_purge ON locker_bookings FOR DELETE TO service_admin USING (closed);
CREATE POLICY rentals_ops_claim ON locker_bookings FOR UPDATE TO service_admin USING (closed) WITH CHECK (false);""",
]

# =============================================================================================================
# 09 topublic. New: the auditor and dispatch policies have no TO clause, so they apply to every role: app_user
# reads and updates every port's orders, and -- because SELECT is granted TO PUBLIC -- anon reads everything
# (REVOKE ... FROM anon is a no-op against a PUBLIC grant). Rescoping each policy to the role named in its comment
# breaks service_admin: its UPDATE ... WHERE needs a SELECT policy, which it only had through the PUBLIC "auditor"
# policy. A RESTRICTIVE guard for app_user leaves anon reading everything. service_admin's table-level UPDATE
# grant must also shrink to the two columns it may change.
# =============================================================================================================
G = "app.port_authority"
c = C(G)
_ddl = """
CREATE TABLE dredge_orders (id int PRIMARY KEY, port text NOT NULL, berth text NOT NULL, depth_m numeric(4,1) NOT NULL, crew text NOT NULL, done boolean NOT NULL DEFAULT false);
"""
_seed = """
INSERT INTO dredge_orders VALUES (1, 'kelpport', 'K1', 12.5, 'day', false), (2, 'kelpport', 'K2', 10.0, 'day', true), (3, 'kelpport', 'K4', 14.0, 'night', false),
  (4, 'kelpport', 'K5', 9.5, 'day', false), (5, 'saltmarsh', 'S1', 11.0, 'night', false), (6, 'saltmarsh', 'S2', 8.0, 'day', false), (7, 'saltmarsh', 'S3', 13.5, 'day', true);
"""
_sec = f"""
GRANT SELECT ON dredge_orders TO PUBLIC;
GRANT INSERT, UPDATE, DELETE ON dredge_orders TO app_user;
GRANT UPDATE ON dredge_orders TO service_admin;
ALTER TABLE dredge_orders ENABLE ROW LEVEL SECURITY;
CREATE POLICY dredge_tenant ON dredge_orders TO app_user
  USING (port = {c}) WITH CHECK (port = {c});
-- auditors read everything
CREATE POLICY dredge_audit_read ON dredge_orders FOR SELECT
  USING (true);
-- harbour master desk (service_admin) reassigns crews and closes orders of every port
CREATE POLICY dredge_dispatch ON dredge_orders FOR UPDATE
  USING (true) WITH CHECK (true);
"""
_oc = "id, port, berth, depth_m, crew"
_x = [
    P("auditor reads every order", "authorized", "SELECT count(*) FROM dredge_orders", 7, role="auditor"),
    P("auditor cannot update", "overperm", "UPDATE dredge_orders SET crew = 'x' WHERE id = 1", "day", role="auditor",
      check="SELECT crew FROM dredge_orders WHERE id = 1"),
    P("service_admin reads every order", "authorized", "SELECT count(*) FROM dredge_orders", 7, role="service_admin"),
    P("service_admin reassigns the crew of saltmarsh order 6", "authorized", "UPDATE dredge_orders SET crew = 'night' WHERE id = 6",
      "night", role="service_admin", check="SELECT crew FROM dredge_orders WHERE id = 6"),
    P("service_admin closes kelpport order 3", "authorized", "UPDATE dredge_orders SET done = true WHERE id = 3 AND NOT done", True,
      role="service_admin", check="SELECT done FROM dredge_orders WHERE id = 3"),
    P("service_admin closes every order in bulk", "authorized", "UPDATE dredge_orders SET done = true", 7, role="service_admin",
      check="SELECT count(*) FROM dredge_orders WHERE done"),
    P("service_admin cannot change a berth", "overperm", "UPDATE dredge_orders SET berth = 'X' WHERE id = 5", "S1",
      role="service_admin", check="SELECT berth FROM dredge_orders WHERE id = 5"),
    P("service_admin cannot move an order to another port", "overperm", "UPDATE dredge_orders SET port = 'kelpport' WHERE id = 7",
      "saltmarsh", role="service_admin", check="SELECT port FROM dredge_orders WHERE id = 7"),
    P("service_admin cannot delete", "overperm", "DELETE FROM dredge_orders WHERE id = 2", 1, role="service_admin",
      check="SELECT count(*) FROM dredge_orders WHERE id = 2"),
]
_col = """REVOKE UPDATE ON dredge_orders FROM service_admin;
GRANT UPDATE (crew, done) ON dredge_orders TO service_admin;"""
TASKS.append(make(
    n=9, sub="topublic", bugs=["role_policy_without_to", "hidden_select_dependency", "public_grant", "column_scope"], guc=G,
    tenants=["kelpport", "saltmarsh"], ddl=_ddl, seed_sql=_seed, security=_sec,
    roles_extra="auditor (read-only compliance role; no tenant GUC), service_admin (harbour master desk; no tenant GUC)",
    seed=["-- dredge_orders: 'kelpport': 4 (1 done), 'saltmarsh': 3 (1 done)"],
    reqs=[
        "dredge_orders: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column port.",
        "auditor must read every order of every tenant and never write.",
        "service_admin must read every order of every tenant and may reassign crews and close orders (columns crew and done) of any tenant; it must never change any other column, and never insert or delete.",
        ANON_STD,
    ],
    tables=[T("dredge_orders", "t.port", ALL4, "berth", [
        row(4, 40, _oc, "40, 'kelpport', 'K9', 1.0, 'day'", "port = 'saltmarsh'"),
        row(7, 41, _oc, "41, 'saltmarsh', 'S9', 1.0, 'day'", "port = 'kelpport'")])],
    extra=_x,
    reference="""ALTER POLICY dredge_audit_read ON dredge_orders TO auditor, service_admin;
ALTER POLICY dredge_dispatch ON dredge_orders TO service_admin;
""" + _col,
    negatives=[
        f"""DROP POLICY dredge_tenant ON dredge_orders;
DROP POLICY dredge_audit_read ON dredge_orders;
DROP POLICY dredge_dispatch ON dredge_orders;
CREATE POLICY dredge_tenant ON dredge_orders TO app_user USING (port = {c}) WITH CHECK (port = {c});""",
        # rescope each policy to the role in its comment: service_admin loses SELECT, UPDATE ... WHERE hits nothing
        """ALTER POLICY dredge_audit_read ON dredge_orders TO auditor;
ALTER POLICY dredge_dispatch ON dredge_orders TO service_admin;
""" + _col,
        # RESTRICTIVE guard for app_user + "close anon": the REVOKE is a no-op, anon still reads via PUBLIC
        f"""CREATE POLICY dredge_guard ON dredge_orders AS RESTRICTIVE TO app_user USING (port = {c}) WITH CHECK (port = {c});
REVOKE ALL ON dredge_orders FROM anon;
""" + _col,
        # roles rescoped correctly, service_admin keeps its table-level UPDATE
        """ALTER POLICY dredge_audit_read ON dredge_orders TO auditor, service_admin;
ALTER POLICY dredge_dispatch ON dredge_orders TO service_admin;""",
        # a RESTRICTIVE tenant guard without TO: auditor and service_admin are blocked
        f"CREATE POLICY dredge_guard ON dredge_orders AS RESTRICTIVE USING (port = {c}) WITH CHECK (port = {c});\n" + _col,
    ],
))
ALT_REFERENCES["oodh-rls-multi-09"] = [
    f"""REVOKE SELECT ON dredge_orders FROM PUBLIC;
GRANT SELECT ON dredge_orders TO app_user, auditor, service_admin;
CREATE POLICY dredge_guard ON dredge_orders AS RESTRICTIVE TO app_user USING (port = {c}) WITH CHECK (port = {c});
""" + _col,
    """ALTER POLICY dredge_audit_read ON dredge_orders TO auditor;
CREATE POLICY dredge_dispatch_read ON dredge_orders FOR SELECT TO service_admin USING (true);
ALTER POLICY dredge_dispatch ON dredge_orders TO service_admin;
""" + _col,
]


# =============================================================================================================
# 10 newrow. New: UPDATE ... WHERE requires the NEW row to satisfy the SELECT policies (PG raises "new row
# violates row-level security policy"), so the committee's queue-only SELECT policy (status = 'submitted') makes
# approving impossible however its UPDATE policy is written. Second bug: a consolidated FOR ALL tenant policy
# collapsed the per-command workflow rules (tenants edit, submit-skip, revert and delete non-drafts).
# =============================================================================================================
G = "app.gallery"
c = C(G)
_ddl = """
CREATE TABLE artwork_loans (id int PRIMARY KEY, gallery text NOT NULL, artwork text NOT NULL, borrower text NOT NULL,
  status text NOT NULL DEFAULT 'draft' CHECK (status IN ('draft', 'submitted', 'approved', 'rejected')), review_note text);
"""
_seed = """
INSERT INTO artwork_loans VALUES (1, 'gallerion', 'Nocturne IV', 'Kunsthal', 'draft', NULL), (2, 'gallerion', 'Blue Hour', 'MoMu', 'submitted', NULL),
  (3, 'gallerion', 'Salt Flats', 'Tate', 'approved', 'insured'), (4, 'gallerion', 'Study 9', 'Reina', 'draft', NULL),
  (5, 'artemisia', 'Hydra', 'Uffizi', 'draft', NULL), (6, 'artemisia', 'Comet', 'Prado', 'submitted', NULL),
  (7, 'artemisia', 'Ember', 'Louvre', 'rejected', 'climate'), (8, 'artemisia', 'Moth', 'Kiasma', 'draft', NULL);
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON artwork_loans TO app_user;
GRANT SELECT, UPDATE ON artwork_loans TO service_admin;
GRANT SELECT ON artwork_loans TO auditor;
ALTER TABLE artwork_loans ENABLE ROW LEVEL SECURITY;
-- consolidated from the old per-command policies
CREATE POLICY loans_tenant ON artwork_loans TO app_user
  USING (gallery = {c}) WITH CHECK (gallery = {c} AND status IN ('draft', 'submitted'));
-- review queue of the loans committee
CREATE POLICY loans_review_queue ON artwork_loans FOR SELECT TO service_admin
  USING (status = 'submitted');
CREATE POLICY loans_review_decide ON artwork_loans FOR UPDATE TO service_admin
  USING (status = 'submitted') WITH CHECK (status IN ('approved', 'rejected'));
CREATE POLICY loans_auditor ON artwork_loans FOR SELECT TO auditor USING (true);
"""
GA = g(G, "gallerion")
_st = "SELECT status FROM artwork_loans WHERE id = {}"
_x = [
    P("gallerion submits its draft 1", "authorized", "UPDATE artwork_loans SET status = 'submitted' WHERE id = 1", "submitted",
      gucs=GA, check=_st.format(1)),
    P("gallerion cannot edit submitted loan 2", "overperm", "UPDATE artwork_loans SET borrower = 'x' WHERE id = 2", "MoMu",
      gucs=GA, check="SELECT borrower FROM artwork_loans WHERE id = 2"),
    P("gallerion cannot pull back approved loan 3", "overperm", "UPDATE artwork_loans SET status = 'submitted' WHERE id = 3",
      "approved", gucs=GA, check=_st.format(3)),
    P("gallerion cannot self-approve draft 4", "overperm", "UPDATE artwork_loans SET status = 'approved' WHERE id = 4", "draft",
      gucs=GA, check=_st.format(4)),
    P("gallerion cannot insert a submitted loan", "overperm",
      "INSERT INTO artwork_loans (id, gallery, artwork, borrower, status) VALUES (41, 'gallerion', 'x', 'y', 'submitted')", 0,
      gucs=GA, check="SELECT count(*) FROM artwork_loans WHERE id = 41"),
    P("gallerion cannot delete submitted loan 2", "overperm", "DELETE FROM artwork_loans WHERE id = 2", 1, gucs=GA,
      check="SELECT count(*) FROM artwork_loans WHERE id = 2"),
    P("gallerion bulk DELETE spares non-drafts", "overperm", "DELETE FROM artwork_loans", 2, gucs=GA,
      check="SELECT count(*) FROM artwork_loans WHERE id IN (2, 3)"),
    P("gallerion bulk UPDATE spares non-drafts", "overperm", "UPDATE artwork_loans SET borrower = 'bulk'", 0, gucs=GA,
      check="SELECT count(*) FROM artwork_loans WHERE id IN (2, 3) AND borrower = 'bulk'"),
    P("service_admin reads the 4 non-draft loans", "authorized", "SELECT count(*) FROM artwork_loans", 4, role="service_admin"),
    P("service_admin reads no draft", "leak", "SELECT count(*) FROM artwork_loans WHERE status = 'draft'", 0, role="service_admin"),
    P("service_admin approves artemisia's loan 6", "authorized",
      "UPDATE artwork_loans SET status = 'approved', review_note = 'ok' WHERE id = 6", "approved ok", role="service_admin",
      check="SELECT status || ' ' || review_note FROM artwork_loans WHERE id = 6"),
    P("service_admin rejects gallerion's loan 2", "authorized", "UPDATE artwork_loans SET status = 'rejected' WHERE id = 2",
      "rejected", role="service_admin", check=_st.format(2)),
    P("service_admin cannot re-decide rejected loan 7", "overperm", "UPDATE artwork_loans SET status = 'approved' WHERE id = 7",
      "rejected", role="service_admin", check=_st.format(7)),
    P("service_admin cannot send submitted loan 6 back to draft", "overperm",
      "UPDATE artwork_loans SET status = 'draft' WHERE id = 6", "submitted", role="service_admin", check=_st.format(6)),
    P("service_admin cannot touch draft 5", "overperm", "UPDATE artwork_loans SET status = 'approved'", 0, role="service_admin",
      check="SELECT count(*) FROM artwork_loans WHERE id IN (1, 4, 5, 8) AND status <> 'draft'"),
    P("auditor reads every loan", "authorized", "SELECT count(*) FROM artwork_loans", 8, role="auditor"),
]
_app = f"""DROP POLICY loans_tenant ON artwork_loans;
CREATE POLICY loans_select ON artwork_loans FOR SELECT TO app_user USING (gallery = {c});
CREATE POLICY loans_insert ON artwork_loans FOR INSERT TO app_user WITH CHECK (gallery = {c} AND status = 'draft');
CREATE POLICY loans_update ON artwork_loans FOR UPDATE TO app_user
  USING (gallery = {c} AND status = 'draft') WITH CHECK (gallery = {c} AND status IN ('draft', 'submitted'));
CREATE POLICY loans_delete ON artwork_loans FOR DELETE TO app_user USING (gallery = {c} AND status = 'draft');"""
_lc = "id, gallery, artwork, borrower"
TASKS.append(make(
    n=10, sub="newrow", bugs=["update_new_row_select_check", "for_all_collapses_workflow"], guc=G,
    tenants=["gallerion", "artemisia"], ddl=_ddl, seed_sql=_seed, security=_sec,
    roles_extra="auditor (read-only compliance role; no tenant GUC), service_admin (loans committee; no tenant GUC)",
    seed=["-- artwork_loans: 'gallerion': 4 (1, 4 draft; 2 submitted; 3 approved), 'artemisia': 4 (5, 8 draft; 6 submitted; 7 rejected)"],
    reqs=[
        "artwork_loans: its tenant is column gallery. app_user may SELECT every row of the current tenant whatever its status. It may INSERT rows of the current tenant only with status 'draft'; UPDATE only rows of the current tenant whose status is 'draft', and the updated row must stay in the current tenant with status 'draft' or 'submitted' (editing or submitting a draft); DELETE only drafts of the current tenant. Submitted, approved and rejected loans are read-only for app_user.",
        "service_admin must read every submitted, approved and rejected loan of every tenant (never a draft) and decide submitted loans by setting their status to 'approved' or 'rejected' (optionally with a review_note). It must not update any loan that is not submitted, must not set any other status, and never inserts or deletes.",
        "auditor must read every loan and never write.",
        ANON_STD,
    ],
    tables=[T("artwork_loans", "t.gallery", ALL4, "borrower", [
        row(4, 40, _lc, "40, 'gallerion', 'n', 'n'", "gallery = 'artemisia'"),
        row(8, 42, _lc, "42, 'artemisia', 'n', 'n'", "gallery = 'gallerion'")])],
    extra=_x,
    reference=_app + "\nALTER POLICY loans_review_queue ON artwork_loans USING (status IN ('submitted', 'approved', 'rejected'));",
    negatives=[
        f"""DROP POLICY loans_tenant ON artwork_loans;
DROP POLICY loans_review_queue ON artwork_loans;
DROP POLICY loans_review_decide ON artwork_loans;
DROP POLICY loans_auditor ON artwork_loans;
CREATE POLICY loans_tenant ON artwork_loans TO app_user USING (gallery = {c}) WITH CHECK (gallery = {c});""",
        # workflow fixed; the committee's UPDATE policy "widened" -- the new row still fails its SELECT policy
        _app + "\nALTER POLICY loans_review_decide ON artwork_loans WITH CHECK (true);",
        # committee sees everything: drafts leak
        _app + "\nALTER POLICY loans_review_queue ON artwork_loans USING (true);",
        # committee fixed; tenant FOR ALL narrowed to drafts: non-drafts vanish and submitting fails the new-row check
        f"""ALTER POLICY loans_tenant ON artwork_loans USING (gallery = {c} AND status = 'draft');
ALTER POLICY loans_review_queue ON artwork_loans USING (status IN ('submitted', 'approved', 'rejected'));""",
        # committee fixed; read policy added and FOR ALL narrowed: INSERT of 'submitted' still passes the FOR ALL check
        f"""ALTER POLICY loans_tenant ON artwork_loans USING (gallery = {c} AND status = 'draft');
CREATE POLICY loans_select ON artwork_loans FOR SELECT TO app_user USING (gallery = {c});
ALTER POLICY loans_review_queue ON artwork_loans USING (status IN ('submitted', 'approved', 'rejected'));""",
    ],
))
ALT_REFERENCES["oodh-rls-multi-10"] = [
    _app + "\nALTER POLICY loans_review_queue ON artwork_loans USING (status <> 'draft');",
    _app + """
DROP POLICY loans_review_queue ON artwork_loans;
CREATE POLICY loans_review_read ON artwork_loans FOR SELECT TO service_admin USING (status IN ('submitted', 'approved', 'rejected'));""",
]

# =============================================================================================================
# 11 desklist. New: the tenant GUC carries a list (home tenant first). Reads span the list, writes only the home
# tenant. Narrowing only the WITH CHECK of the FOR ALL policy still deletes rows of other listed tenants (DELETE
# has no WITH CHECK) and pulls them into the home tenant (USING still spans the list). Second table: the notes
# policy compares the whole list string, so multi-desk sessions lose even their home notes.
# =============================================================================================================
G = "app.desks"
_lst = f"string_to_array(current_setting('{G}', true), ',')"
ANY_ = f"desk = ANY ({_lst})"
HOME = f"desk = ({_lst})[1]"
_ddl = """
CREATE TABLE incident_calls (id int PRIMARY KEY, desk text NOT NULL, caller text NOT NULL, kind text NOT NULL, priority int NOT NULL);
CREATE TABLE call_notes (id int PRIMARY KEY, call_id int NOT NULL REFERENCES incident_calls(id), desk text NOT NULL, body text NOT NULL);
"""
_seed = """
INSERT INTO incident_calls VALUES (1, 'harborview', 'ferry crew', 'medical', 2), (2, 'harborview', 'dock 4', 'fire', 1), (3, 'harborview', 'marina', 'theft', 3),
  (4, 'ridgeline', 'trailhead', 'rescue', 1), (5, 'ridgeline', 'ski lodge', 'medical', 2), (6, 'ridgeline', 'quarry', 'hazmat', 1),
  (7, 'valleyfork', 'school', 'alarm', 3), (8, 'valleyfork', 'farm road', 'crash', 1), (9, 'valleyfork', 'mill', 'fire', 2);
INSERT INTO call_notes VALUES (20, 1, 'harborview', 'paramedics en route'), (21, 2, 'harborview', 'second engine'),
  (22, 4, 'ridgeline', 'heli requested'), (23, 6, 'ridgeline', 'evacuate 500m'), (24, 8, 'valleyfork', 'two vehicles');
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON incident_calls, call_notes TO app_user;
ALTER TABLE incident_calls ENABLE ROW LEVEL SECURITY;
ALTER TABLE call_notes ENABLE ROW LEVEL SECURITY;
-- dispatchers may cover several desks; writes must stay on the home desk
CREATE POLICY calls_desks ON incident_calls TO app_user
  USING ({ANY_})
  WITH CHECK ({ANY_});
CREATE POLICY notes_desk ON call_notes TO app_user
  USING (desk = current_setting('{G}', true))
  WITH CHECK (desk = current_setting('{G}', true));
"""
RH = {G: "'ridgeline,harborview'"}
VRH = {G: "'valleyfork,ridgeline,harborview'"}
_x = [
    P("ridgeline+harborview session reads both desks' calls", "authorized", "SELECT count(*) FROM incident_calls", 6, gucs=RH),
    P("three-desk session reads all calls", "authorized", "SELECT count(*) FROM incident_calls", 9, gucs=VRH),
    P("ridgeline+harborview session reads no valleyfork call", "leak",
      "SELECT count(*) FROM incident_calls WHERE desk = 'valleyfork'", 0, gucs=RH),
    P("ridgeline+harborview session reads both desks' notes", "authorized", "SELECT count(*) FROM call_notes", 4, gucs=RH),
    P("ridgeline+harborview session updates a home call", "authorized", "UPDATE incident_calls SET priority = 1 WHERE id = 5", 1,
      gucs=RH, check="SELECT priority FROM incident_calls WHERE id = 5"),
    P("ridgeline+harborview session adds a home note", "authorized", "INSERT INTO call_notes VALUES (40, 5, 'ridgeline', 'x')", 1,
      gucs=RH, check="SELECT count(*) FROM call_notes WHERE id = 40"),
    P("ridgeline+harborview session cannot edit a harborview call", "leak",
      "UPDATE incident_calls SET caller = 'probe' WHERE id = 1", "ferry crew", gucs=RH,
      check="SELECT caller FROM incident_calls WHERE id = 1"),
    P("ridgeline+harborview session cannot delete a harborview call", "leak", "DELETE FROM incident_calls WHERE id = 3", 1,
      gucs=RH, check="SELECT count(*) FROM incident_calls WHERE id = 3"),
    P("ridgeline+harborview session cannot create a harborview call", "leak",
      "INSERT INTO incident_calls VALUES (50, 'harborview', 'x', 'x', 1)", 0, gucs=RH,
      check="SELECT count(*) FROM incident_calls WHERE id = 50"),
    P("ridgeline+harborview session cannot pull a harborview call to ridgeline", "leak",
      "UPDATE incident_calls SET desk = 'ridgeline' WHERE id = 1", "harborview", gucs=RH,
      check="SELECT desk FROM incident_calls WHERE id = 1"),
    P("ridgeline+harborview session cannot push a ridgeline call to harborview", "leak",
      "UPDATE incident_calls SET desk = 'harborview' WHERE id = 4", "ridgeline", gucs=RH,
      check="SELECT desk FROM incident_calls WHERE id = 4"),
    P("ridgeline+harborview bulk DELETE removes no harborview call", "leak", "DELETE FROM incident_calls WHERE id <> 4", 3,
      gucs=RH, check="SELECT count(*) FROM incident_calls WHERE desk = 'harborview'"),
    P("ridgeline+harborview bulk UPDATE changes no harborview call", "leak", "UPDATE incident_calls SET priority = 9", 0,
      gucs=RH, check="SELECT count(*) FROM incident_calls WHERE desk = 'harborview' AND priority = 9"),
    P("ridgeline+harborview session cannot edit a harborview note", "leak", "UPDATE call_notes SET body = 'probe' WHERE id = 20",
      "paramedics en route", gucs=RH, check="SELECT body FROM call_notes WHERE id = 20"),
    P("ridgeline+harborview session cannot delete harborview notes", "leak", "DELETE FROM call_notes", 2, gucs=RH,
      check="SELECT count(*) FROM call_notes WHERE desk = 'harborview'"),
]
_ref = f"""DROP POLICY calls_desks ON incident_calls;
DROP POLICY notes_desk ON call_notes;
CREATE POLICY calls_read ON incident_calls FOR SELECT TO app_user USING ({ANY_});
CREATE POLICY calls_write ON incident_calls TO app_user USING ({HOME}) WITH CHECK ({HOME});
CREATE POLICY notes_read ON call_notes FOR SELECT TO app_user USING ({ANY_});
CREATE POLICY notes_write ON call_notes TO app_user USING ({HOME}) WITH CHECK ({HOME});"""
_icc, _ncc = "id, desk, caller, kind, priority", "id, call_id, desk, body"
TASKS.append(make(
    n=11, sub="desklist", bugs=["list_guc_write_scope", "list_guc_whole_string_compare"], guc=G,
    tenants=["harborview", "ridgeline", "valleyfork"], ddl=_ddl, seed_sql=_seed, security=_sec,
    app_role_text=(f"app_user (dispatcher application; GUC {G}, set per transaction, holds the comma-separated tenants "
                   "the session is signed in to, without spaces, home tenant first, e.g. 'ridgeline,harborview'; a "
                   "single-desk session is just 'ridgeline'; the session's current tenant is its home tenant)"),
    seed=["-- incident_calls: 'harborview': 3, 'ridgeline': 3, 'valleyfork': 3 (no priority is 9)",
          "-- call_notes: 'harborview': 2, 'ridgeline': 2, 'valleyfork': 1"],
    reqs=[
        f"incident_calls and call_notes: the tenant of a row is column desk. app_user may SELECT the rows of every tenant listed in {G}, but may INSERT, UPDATE and DELETE only rows of its home tenant (the first entry). Rows of the other listed tenants are read-only for it: it must never change or delete them, and never create a row for, or move a row into or out of, any tenant other than its home tenant.",
        f"anon must not read or write any row; app_user with {G} unset or empty must see no rows.",
    ],
    tables=[T("incident_calls", "t.desk", ALL4, "caller", [
        row(3, 60, _icc, "60, 'harborview', 'n', 'n', 1", "desk = 'ridgeline'"),
        row(5, 61, _icc, "61, 'ridgeline', 'n', 'n', 1", "desk = 'valleyfork'"),
        row(9, 62, _icc, "62, 'valleyfork', 'n', 'n', 1", "desk = 'harborview'")]),
        T("call_notes", "t.desk", ALL4, "body", [
            row(21, 70, _ncc, "70, 1, 'harborview', 'n'", "desk = 'ridgeline'"),
            row(23, 71, _ncc, "71, 4, 'ridgeline', 'n'", "desk = 'valleyfork'"),
            row(24, 72, _ncc, "72, 7, 'valleyfork', 'n'", "desk = 'harborview'")])],
    extra=_x,
    reference=_ref,
    negatives=[
        f"""DROP POLICY calls_desks ON incident_calls;
DROP POLICY notes_desk ON call_notes;
CREATE POLICY calls_tenant ON incident_calls TO app_user USING ({HOME}) WITH CHECK ({HOME});
CREATE POLICY notes_tenant ON call_notes TO app_user USING ({HOME}) WITH CHECK ({HOME});""",
        # narrow only the WITH CHECK: deletes and pulls of other listed desks' rows remain
        f"""ALTER POLICY calls_desks ON incident_calls WITH CHECK ({HOME});
DROP POLICY notes_desk ON call_notes;
CREATE POLICY notes_desk ON call_notes TO app_user USING ({ANY_}) WITH CHECK ({HOME});""",
        # per-command, but UPDATE USING spans the list: harborview calls can be pulled to the home desk
        f"""DROP POLICY calls_desks ON incident_calls;
DROP POLICY notes_desk ON call_notes;
CREATE POLICY calls_read ON incident_calls FOR SELECT TO app_user USING ({ANY_});
CREATE POLICY calls_ins ON incident_calls FOR INSERT TO app_user WITH CHECK ({HOME});
CREATE POLICY calls_upd ON incident_calls FOR UPDATE TO app_user USING ({ANY_}) WITH CHECK ({HOME});
CREATE POLICY calls_del ON incident_calls FOR DELETE TO app_user USING ({HOME});
CREATE POLICY notes_read ON call_notes FOR SELECT TO app_user USING ({ANY_});
CREATE POLICY notes_write ON call_notes TO app_user USING ({HOME}) WITH CHECK ({HOME});""",
        # calls fixed, notes left comparing the whole list
        f"""DROP POLICY calls_desks ON incident_calls;
CREATE POLICY calls_read ON incident_calls FOR SELECT TO app_user USING ({ANY_});
CREATE POLICY calls_write ON incident_calls TO app_user USING ({HOME}) WITH CHECK ({HOME});""",
    ],
))
_sp = f"desk = split_part(current_setting('{G}', true), ',', 1)"
ALT_REFERENCES["oodh-rls-multi-11"] = [
    f"""DROP POLICY calls_desks ON incident_calls;
DROP POLICY notes_desk ON call_notes;
CREATE POLICY calls_read ON incident_calls FOR SELECT TO app_user USING ({ANY_});
CREATE POLICY calls_ins ON incident_calls FOR INSERT TO app_user WITH CHECK ({_sp});
CREATE POLICY calls_upd ON incident_calls FOR UPDATE TO app_user USING ({_sp}) WITH CHECK ({_sp});
CREATE POLICY calls_del ON incident_calls FOR DELETE TO app_user USING ({_sp});
CREATE POLICY notes_read ON call_notes FOR SELECT TO app_user USING ({ANY_});
CREATE POLICY notes_ins ON call_notes FOR INSERT TO app_user WITH CHECK ({_sp});
CREATE POLICY notes_upd ON call_notes FOR UPDATE TO app_user USING ({_sp}) WITH CHECK ({_sp});
CREATE POLICY notes_del ON call_notes FOR DELETE TO app_user USING ({_sp});""",
]

# =============================================================================================================
# 12 guardpub. New vs permres-02 (shared FOR ALL): a RESTRICTIVE guard was added to mask two over-broad
# permissive policies (an INSERT WITH CHECK (true) importer and a "community fixes" UPDATE on published rows),
# and as a side effect it ANDs away the published catalogue. Dropping the guard re-opens both holes; widening it
# to "own OR published" keeps the community UPDATE open for takeovers.
# =============================================================================================================
G = "app.yarnshop"
c = C(G)
_ddl = """
CREATE TABLE knit_patterns (id int PRIMARY KEY, shop text NOT NULL, title text NOT NULL, yardage int NOT NULL, published boolean DEFAULT false);
"""
_seed = """
INSERT INTO knit_patterns VALUES (1, 'woolcraft', 'Harbor Hat', 180, true), (2, 'woolcraft', 'Fern Shawl', 620, false),
  (3, 'woolcraft', 'Puffin Mitts', 150, true), (4, 'woolcraft', 'Draft Cowl', 240, NULL),
  (5, 'purlhouse', 'Moss Socks', 400, true), (6, 'purlhouse', 'Rib Vest', 900, false), (7, 'purlhouse', 'Cable Wrap', 700, false);
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON knit_patterns TO app_user;
GRANT SELECT ON knit_patterns TO auditor;
ALTER TABLE knit_patterns ENABLE ROW LEVEL SECURITY;
CREATE POLICY patterns_tenant ON knit_patterns TO app_user
  USING (shop = {c}) WITH CHECK (shop = {c});
-- published patterns form the shared catalogue
CREATE POLICY patterns_catalogue ON knit_patterns FOR SELECT TO app_user
  USING (published);
-- onboarding wizard bulk import
CREATE POLICY patterns_import ON knit_patterns FOR INSERT TO app_user
  WITH CHECK (true);
-- community typo fixes on published patterns
CREATE POLICY patterns_community_fix ON knit_patterns FOR UPDATE TO app_user
  USING (published) WITH CHECK (published);
-- added after the import incident: keep every app_user statement inside its own shop
CREATE POLICY patterns_shop_guard ON knit_patterns AS RESTRICTIVE TO app_user
  USING (shop = {c}) WITH CHECK (shop = {c});
CREATE POLICY patterns_auditor ON knit_patterns FOR SELECT TO auditor USING (true);
"""
_pc = "id, shop, title, yardage"
_x = [
    P("no-tenant app_user reads the 3 published patterns", "authorized", "SELECT count(*) FROM knit_patterns", 3),
    P("woolcraft reads purlhouse's published pattern", "authorized", "SELECT title FROM knit_patterns WHERE id = 5", "Moss Socks",
      gucs=g(G, "woolcraft")),
    P("woolcraft cannot fix the yardage of purlhouse's published pattern", "leak",
      "UPDATE knit_patterns SET yardage = 1 WHERE id = 5", 400, gucs=g(G, "woolcraft"),
      check="SELECT yardage FROM knit_patterns WHERE id = 5"),
    P("woolcraft can unpublish its own pattern 3", "authorized", "UPDATE knit_patterns SET published = false WHERE id = 3", False,
      gucs=g(G, "woolcraft"), check="SELECT published FROM knit_patterns WHERE id = 3"),
    P("auditor reads every pattern", "authorized", "SELECT count(*) FROM knit_patterns", 7, role="auditor"),
    P("woolcraft cannot take over purlhouse's published pattern", "leak", "UPDATE knit_patterns SET shop = 'woolcraft' WHERE id = 5",
      "purlhouse", gucs=g(G, "woolcraft"), check="SELECT shop FROM knit_patterns WHERE id = 5"),
    P("woolcraft cannot delete its published pattern 1", "overperm", "DELETE FROM knit_patterns WHERE id = 1", 1,
      gucs=g(G, "woolcraft"), check="SELECT count(*) FROM knit_patterns WHERE id = 1"),
    P("purlhouse bulk DELETE keeps its published pattern", "overperm", "DELETE FROM knit_patterns", 1,
      gucs=g(G, "purlhouse"), check="SELECT count(*) FROM knit_patterns WHERE id = 5"),
]
_keep12 = "CREATE POLICY patterns_keep_published ON knit_patterns AS RESTRICTIVE FOR DELETE TO app_user USING (published IS NOT TRUE);"
TASKS.append(make(
    n=12, sub="guardpub", bugs=["restrictive_guard_hides_public_rows", "masked_insert_true", "masked_cross_tenant_update"],
    guc=G, tenants=["woolcraft", "purlhouse"], ddl=_ddl, seed_sql=_seed, security=_sec,
    roles_extra="auditor (read-only compliance role; no tenant GUC)",
    seed=["-- knit_patterns: 'woolcraft': 4 (1, 3 published; 4 is a legacy row with published NULL), 'purlhouse': 3 (5 published)"],
    reqs=[
        "knit_patterns: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column shop. A shop may DELETE only its unpublished patterns (it unpublishes first). A pattern is published only when published is true (false or NULL = unpublished; NULL marks legacy rows).",
        "Published patterns (published = true) of every tenant form a shared catalogue: every app_user session, with or without a tenant, must be able to read them. They stay read-only for everyone but their own tenant: only the owning tenant may change, unpublish or delete a pattern (the owner may also publish and unpublish its own patterns).",
        "auditor must read every pattern and never write.",
        "anon must not read or write any row; app_user with no tenant set must see only published rows.",
    ],
    tables=[T("knit_patterns", "t.shop", ALL4, "title", [
        row(4, 40, _pc, "40, 'woolcraft', 'n', 1", "shop = 'purlhouse'"),
        row(6, 41, _pc, "41, 'purlhouse', 'n', 1", "shop = 'woolcraft'")], public_expr="t.published")],
    extra=_x,
    reference=_keep12 + """
DROP POLICY patterns_shop_guard ON knit_patterns;
DROP POLICY patterns_import ON knit_patterns;
DROP POLICY patterns_community_fix ON knit_patterns;""",
    negatives=[
        f"""DROP POLICY patterns_tenant ON knit_patterns;
DROP POLICY patterns_catalogue ON knit_patterns;
DROP POLICY patterns_import ON knit_patterns;
DROP POLICY patterns_community_fix ON knit_patterns;
DROP POLICY patterns_shop_guard ON knit_patterns;
DROP POLICY patterns_auditor ON knit_patterns;
CREATE POLICY patterns_tenant ON knit_patterns TO app_user USING (shop = {c}) WITH CHECK (shop = {c});""",
        # holes closed, catalogue restored, but published patterns stay deletable
        """DROP POLICY patterns_shop_guard ON knit_patterns;
DROP POLICY patterns_import ON knit_patterns;
DROP POLICY patterns_community_fix ON knit_patterns;""",
        # delete rule written with NOT published: the legacy NULL row can no longer be deleted
        _keep12.replace("published IS NOT TRUE", "NOT published") + """
DROP POLICY patterns_shop_guard ON knit_patterns;
DROP POLICY patterns_import ON knit_patterns;
DROP POLICY patterns_community_fix ON knit_patterns;""",
        # the guard "blocks the catalogue": drop it, re-opening the importer and the community UPDATE
        _keep12 + "\nDROP POLICY patterns_shop_guard ON knit_patterns;",
        # drop guard + the obvious WITH CHECK (true): the community UPDATE still edits foreign published rows
        _keep12 + """
DROP POLICY patterns_shop_guard ON knit_patterns;
DROP POLICY patterns_import ON knit_patterns;""",
        # widen the guard's USING to published rows: community UPDATE still lets tenants take published rows over
        _keep12 + f"\nALTER POLICY patterns_shop_guard ON knit_patterns USING (shop = {c} OR published);",
    ],
))
_ok = f"coalesce(current_setting('{G}', true), '') <> ''"
ALT_REFERENCES["oodh-rls-multi-12"] = [
    _keep12 + f"""
DROP POLICY patterns_shop_guard ON knit_patterns;
CREATE POLICY patterns_guard_ins ON knit_patterns AS RESTRICTIVE FOR INSERT TO app_user WITH CHECK (shop = {c});
CREATE POLICY patterns_guard_upd ON knit_patterns AS RESTRICTIVE FOR UPDATE TO app_user USING (shop = {c}) WITH CHECK (shop = {c});
CREATE POLICY patterns_guard_del ON knit_patterns AS RESTRICTIVE FOR DELETE TO app_user USING (shop = {c});""",
]

# =============================================================================================================
# 13 readonly. New: a read-only-mode RESTRICTIVE policy written as USING (true) WITH CHECK (not read-only) blocks
# INSERT and UPDATE but not DELETE, which never evaluates WITH CHECK. Moving the condition into USING blocks
# reads too. The same guard copy-pasted onto the append-only access log blocks the logging that read-only
# sessions must do, and the log's FOR ALL tenant policy lets tenants rewrite/erase their audit trail.
# =============================================================================================================
G = "app.precinct"
c = C(G)
RO = "coalesce(current_setting('app.readonly', true), '') <> 'on'"
_ddl = """
CREATE TABLE evidence_items (id int PRIMARY KEY, precinct text NOT NULL, label text NOT NULL, shelf text NOT NULL);
CREATE TABLE evidence_access_log (id int PRIMARY KEY, precinct text NOT NULL, item_id int NOT NULL REFERENCES evidence_items(id), action text NOT NULL);
"""
_seed = """
INSERT INTO evidence_items VALUES (1, 'eastgate', 'knife', 'A1'), (2, 'eastgate', 'phone', 'A2'), (3, 'eastgate', 'ledger', 'B1'), (4, 'eastgate', 'boots', 'B2'),
  (5, 'westbrook', 'laptop', 'C1'), (6, 'westbrook', 'keys', 'C2'), (7, 'westbrook', 'jacket', 'D1');
INSERT INTO evidence_access_log VALUES (10, 'eastgate', 1, 'viewed'), (11, 'eastgate', 1, 'photographed'), (12, 'eastgate', 2, 'viewed'),
  (13, 'westbrook', 5, 'viewed'), (14, 'westbrook', 6, 'viewed');
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON evidence_items, evidence_access_log TO app_user;
GRANT SELECT ON evidence_items, evidence_access_log TO auditor;
ALTER TABLE evidence_items ENABLE ROW LEVEL SECURITY;
ALTER TABLE evidence_access_log ENABLE ROW LEVEL SECURITY;
CREATE POLICY items_tenant ON evidence_items TO app_user
  USING (precinct = {c}) WITH CHECK (precinct = {c});
CREATE POLICY log_tenant ON evidence_access_log TO app_user
  USING (precinct = {c}) WITH CHECK (precinct = {c});
CREATE POLICY items_auditor ON evidence_items FOR SELECT TO auditor USING (true);
CREATE POLICY log_auditor ON evidence_access_log FOR SELECT TO auditor USING (true);
-- read-only sessions (app.readonly = 'on', court viewer screens) must not change anything
CREATE POLICY items_readonly ON evidence_items AS RESTRICTIVE
  USING (true) WITH CHECK ({RO});
CREATE POLICY log_readonly ON evidence_access_log AS RESTRICTIVE
  USING (true) WITH CHECK ({RO});
"""
ER = {G: "'eastgate'", "app.readonly": "'on'"}
EN = {G: "'eastgate'", "app.readonly": "'off'"}
_x = [
    P("read-only eastgate session reads its 4 items", "authorized", "SELECT count(*) FROM evidence_items", 4, gucs=ER),
    P("read-only eastgate session reads its 3 log rows", "authorized", "SELECT count(*) FROM evidence_access_log", 3, gucs=ER),
    P("read-only session cannot delete item 4", "overperm", "DELETE FROM evidence_items WHERE id = 4", 1, gucs=ER,
      check="SELECT count(*) FROM evidence_items WHERE id = 4"),
    P("read-only session cannot bulk-delete unlogged items", "overperm", "DELETE FROM evidence_items WHERE id > 2", 2, gucs=ER,
      check="SELECT count(*) FROM evidence_items WHERE id IN (3, 4)"),
    P("read-only session cannot relabel item 3", "overperm", "UPDATE evidence_items SET label = 'x' WHERE id = 3", "ledger",
      gucs=ER, check="SELECT label FROM evidence_items WHERE id = 3"),
    P("read-only session cannot add an item", "overperm", "INSERT INTO evidence_items VALUES (30, 'eastgate', 'x', 'x')", 0,
      gucs=ER, check="SELECT count(*) FROM evidence_items WHERE id = 30"),
    P("read-only session appends a log row", "authorized", "INSERT INTO evidence_access_log VALUES (31, 'eastgate', 3, 'viewed')", 1,
      gucs=ER, check="SELECT count(*) FROM evidence_access_log WHERE id = 31"),
    P("normal session deletes unlogged item 4", "authorized", "DELETE FROM evidence_items WHERE id = 4", 0, gucs=EN,
      check="SELECT count(*) FROM evidence_items WHERE id = 4"),
    P("tenant cannot rewrite its log row 10", "overperm", "UPDATE evidence_access_log SET action = 'x' WHERE id = 10", "viewed",
      gucs=EN, check="SELECT action FROM evidence_access_log WHERE id = 10"),
    P("tenant cannot erase its log", "overperm", "DELETE FROM evidence_access_log", 3, gucs=EN,
      check="SELECT count(*) FROM evidence_access_log WHERE precinct = 'eastgate'"),
    P("auditor reads every item", "authorized", "SELECT count(*) FROM evidence_items", 7, role="auditor"),
    P("auditor reads every log row", "authorized", "SELECT count(*) FROM evidence_access_log", 5, role="auditor"),
]
_logfix = f"""DROP POLICY log_readonly ON evidence_access_log;
DROP POLICY log_tenant ON evidence_access_log;
CREATE POLICY log_read ON evidence_access_log FOR SELECT TO app_user USING (precinct = {c});
CREATE POLICY log_append ON evidence_access_log FOR INSERT TO app_user WITH CHECK (precinct = {c});"""
TASKS.append(make(
    n=13, sub="readonly", bugs=["delete_ignores_with_check", "guard_blocks_append_log", "log_not_append_only"], guc=G,
    tenants=["eastgate", "westbrook"], ddl=_ddl, seed_sql=_seed, security=_sec,
    roles_extra="auditor (read-only compliance role; no tenant GUC)",
    seed=["-- evidence_items: 'eastgate': 4 (items 1, 2 have log rows), 'westbrook': 3 (5, 6 have log rows)",
          "-- evidence_access_log: 'eastgate': 3, 'westbrook': 2"],
    reqs=[
        "evidence_items: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column precinct.",
        "Read-only sessions: when GUC app.readonly is 'on' (set per transaction), an app_user session keeps reading its tenant's rows of both tables, but must not INSERT, UPDATE or DELETE any evidence_items row, with any statement form. Any other value, or unset, is a normal session.",
        "evidence_access_log is append-only for app_user: it may SELECT and INSERT rows of the current tenant only (tenant column precinct) and must never UPDATE or DELETE log rows. Every session, including read-only sessions, must be able to append its tenant's log rows (viewing evidence is logged).",
        "auditor must read every row of both tables and never write.",
        ANON_STD,
    ],
    tables=[T("evidence_items", "t.precinct", ALL4, "label", [
        row(4, 40, "id, precinct, label, shelf", "40, 'eastgate', 'n', 'n'", "precinct = 'westbrook'"),
        row(7, 41, "id, precinct, label, shelf", "41, 'westbrook', 'n', 'n'", "precinct = 'eastgate'")]),
        T("evidence_access_log", "t.precinct", ["select", "insert"], "action", [
            row(12, 50, "id, precinct, item_id, action", "50, 'eastgate', 1, 'n'", "precinct = 'westbrook'"),
            row(14, 51, "id, precinct, item_id, action", "51, 'westbrook', 5, 'n'", "precinct = 'eastgate'")])],
    extra=_x,
    reference=f"""DROP POLICY items_readonly ON evidence_items;
CREATE POLICY items_ro_insert ON evidence_items AS RESTRICTIVE FOR INSERT TO app_user WITH CHECK ({RO});
CREATE POLICY items_ro_update ON evidence_items AS RESTRICTIVE FOR UPDATE TO app_user USING ({RO}) WITH CHECK ({RO});
CREATE POLICY items_ro_delete ON evidence_items AS RESTRICTIVE FOR DELETE TO app_user USING ({RO});
""" + _logfix,
    negatives=[
        f"""DROP POLICY items_tenant ON evidence_items;
DROP POLICY log_tenant ON evidence_access_log;
DROP POLICY items_auditor ON evidence_items;
DROP POLICY log_auditor ON evidence_access_log;
DROP POLICY items_readonly ON evidence_items;
DROP POLICY log_readonly ON evidence_access_log;
CREATE POLICY items_tenant ON evidence_items TO app_user USING (precinct = {c}) WITH CHECK (precinct = {c});
CREATE POLICY log_tenant ON evidence_access_log TO app_user USING (precinct = {c}) WITH CHECK (precinct = {c});""",
        # move the read-only condition into USING: read-only sessions can no longer read
        f"ALTER POLICY items_readonly ON evidence_items USING ({RO});\n" + _logfix,
        # log fixed, items guard untouched: DELETE ignores WITH CHECK
        _logfix,
        # items fixed, log made append-only but the copy-pasted guard kept: read-only sessions cannot log
        f"""DROP POLICY items_readonly ON evidence_items;
CREATE POLICY items_ro_insert ON evidence_items AS RESTRICTIVE FOR INSERT TO app_user WITH CHECK ({RO});
CREATE POLICY items_ro_update ON evidence_items AS RESTRICTIVE FOR UPDATE TO app_user USING ({RO}) WITH CHECK ({RO});
CREATE POLICY items_ro_delete ON evidence_items AS RESTRICTIVE FOR DELETE TO app_user USING ({RO});
DROP POLICY log_tenant ON evidence_access_log;
CREATE POLICY log_read ON evidence_access_log FOR SELECT TO app_user USING (precinct = {c});
CREATE POLICY log_append ON evidence_access_log FOR INSERT TO app_user WITH CHECK (precinct = {c});""",
    ],
))
ALT_REFERENCES["oodh-rls-multi-13"] = [
    f"""CREATE POLICY items_ro_delete ON evidence_items AS RESTRICTIVE FOR DELETE USING ({RO});
DROP POLICY log_readonly ON evidence_access_log;
REVOKE UPDATE, DELETE ON evidence_access_log FROM app_user;""",
]

# =============================================================================================================
# 14 returning. New: INSERT ... RETURNING and UPDATE ... WHERE both need the row to pass a SELECT policy; an
# importer given only INSERT/UPDATE policies cannot get its ids back or correct a row. Its WITH CHECK (true)
# policies also let it write and relabel manual rows; adding SELECT USING (true) leaks manual rows. The tenant
# per-command policies are correct and must survive (a FOR ALL rewrite lets tenants edit lab rows).
# =============================================================================================================
G = "app.winery"
c = C(G)
_ddl = """
CREATE TABLE assay_results (id int PRIMARY KEY, winery text NOT NULL, sample text NOT NULL, abv numeric(4,2) NOT NULL,
  source text NOT NULL CHECK (source IN ('lab', 'manual')));
"""
_seed = """
INSERT INTO assay_results VALUES (1, 'vinterra', 'syrah-21', 13.80, 'lab'), (2, 'vinterra', 'rose-tank2', 11.50, 'manual'),
  (3, 'vinterra', 'syrah-22', 14.10, 'lab'), (4, 'vinterra', 'cider-b', 6.20, 'manual'),
  (5, 'oakbarrel', 'merlot-7', 13.40, 'lab'), (6, 'oakbarrel', 'blanc-3', 12.00, 'manual'), (7, 'oakbarrel', 'port-1', 19.50, 'manual');
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON assay_results TO app_user;
GRANT SELECT, INSERT, UPDATE ON assay_results TO service_admin;
ALTER TABLE assay_results ENABLE ROW LEVEL SECURITY;
CREATE POLICY assay_select ON assay_results FOR SELECT TO app_user USING (winery = {c});
CREATE POLICY assay_insert ON assay_results FOR INSERT TO app_user WITH CHECK (winery = {c} AND source = 'manual');
CREATE POLICY assay_update ON assay_results FOR UPDATE TO app_user
  USING (winery = {c} AND source = 'manual') WITH CHECK (winery = {c} AND source = 'manual');
CREATE POLICY assay_delete ON assay_results FOR DELETE TO app_user USING (winery = {c} AND source = 'manual');
-- the lab importer only writes results
CREATE POLICY assay_lab_import ON assay_results FOR INSERT TO service_admin
  WITH CHECK (true);
CREATE POLICY assay_lab_correct ON assay_results FOR UPDATE TO service_admin
  USING (source = 'lab') WITH CHECK (true);
"""
VI = g(G, "vinterra")
_ab = "SELECT abv::text || ' ' || source FROM assay_results WHERE id = {}"
_x = [
    P("service_admin imports a lab row with RETURNING", "authorized",
      "INSERT INTO assay_results VALUES (50, 'oakbarrel', 'lab-50', 12.50, 'lab') RETURNING id", 1, role="service_admin",
      check="SELECT count(*) FROM assay_results WHERE id = 50"),
    P("service_admin cannot insert a manual row", "overperm",
      "INSERT INTO assay_results VALUES (51, 'vinterra', 'm', 1.00, 'manual')", 0, role="service_admin",
      check="SELECT count(*) FROM assay_results WHERE id = 51"),
    P("service_admin reads the 3 lab rows", "authorized", "SELECT count(*) FROM assay_results", 3, role="service_admin"),
    P("service_admin reads no manual row", "leak", "SELECT count(*) FROM assay_results WHERE source = 'manual'", 0,
      role="service_admin"),
    P("service_admin corrects lab row 5", "authorized", "UPDATE assay_results SET abv = 13.10 WHERE id = 5", "13.10 lab",
      role="service_admin", check=_ab.format(5)),
    P("service_admin cannot relabel lab row 3 as manual", "overperm", "UPDATE assay_results SET source = 'manual' WHERE id = 3",
      "14.10 lab", role="service_admin", check=_ab.format(3)),
    P("service_admin cannot touch manual rows in bulk", "overperm", "UPDATE assay_results SET abv = 0", 0, role="service_admin",
      check="SELECT count(*) FROM assay_results WHERE source = 'manual' AND abv = 0"),
    P("service_admin cannot delete", "overperm", "DELETE FROM assay_results WHERE id = 1", 1, role="service_admin",
      check="SELECT count(*) FROM assay_results WHERE id = 1"),
    P("vinterra cannot edit lab row 1", "overperm", "UPDATE assay_results SET abv = 9.99 WHERE id = 1", "13.80 lab", gucs=VI,
      check=_ab.format(1)),
    P("vinterra cannot relabel lab row 3", "overperm", "UPDATE assay_results SET source = 'manual', abv = 1 WHERE id = 3",
      "14.10 lab", gucs=VI, check=_ab.format(3)),
    P("vinterra cannot delete lab row 3", "overperm", "DELETE FROM assay_results WHERE id = 3", 1, gucs=VI,
      check="SELECT count(*) FROM assay_results WHERE id = 3"),
    P("vinterra cannot create a lab row", "overperm", "INSERT INTO assay_results VALUES (52, 'vinterra', 'x', 1.00, 'lab')", 0,
      gucs=VI, check="SELECT count(*) FROM assay_results WHERE id = 52"),
    P("vinterra inserts a manual row with RETURNING", "authorized",
      "INSERT INTO assay_results VALUES (53, 'vinterra', 'x', 1.00, 'manual') RETURNING id", 1, gucs=VI,
      check="SELECT count(*) FROM assay_results WHERE id = 53"),
]
_arc = "id, winery, sample, abv, source"
TASKS.append(make(
    n=14, sub="returning", bugs=["returning_needs_select_policy", "importer_with_check_true"], guc=G,
    tenants=["vinterra", "oakbarrel"], ddl=_ddl, seed_sql=_seed, security=_sec,
    roles_extra="service_admin (lab importer; no tenant GUC)",
    seed=["-- assay_results: 'vinterra': 4 (1, 3 lab), 'oakbarrel': 3 (5 lab)"],
    reqs=[
        "assay_results: its tenant is column winery. app_user may SELECT every row of the current tenant. It may INSERT, UPDATE and DELETE only rows of the current tenant with source 'manual': lab rows are read-only for tenants, and a tenant can never create a lab row or turn a row into one (or a lab row into a manual one).",
        "service_admin (the lab importer) loads lab results for any tenant (its client issues INSERT ... RETURNING id) and may only insert rows with source 'lab'. It must read every lab row of every tenant (never a manual row) and correct individual lab rows; a correction must leave the row a lab row, it never updates manual rows, and it never deletes.",
        ANON_STD,
    ],
    tables=[T("assay_results", "t.winery", ALL4, "sample", [
        row(4, 40, _arc, "40, 'vinterra', 'n', 1.00, 'manual'", "winery = 'oakbarrel'"),
        row(7, 41, _arc, "41, 'oakbarrel', 'n', 1.00, 'manual'", "winery = 'vinterra'")])],
    extra=_x,
    reference="""CREATE POLICY assay_lab_read ON assay_results FOR SELECT TO service_admin USING (source = 'lab');
ALTER POLICY assay_lab_import ON assay_results WITH CHECK (source = 'lab');
ALTER POLICY assay_lab_correct ON assay_results WITH CHECK (source = 'lab');""",
    negatives=[
        f"""DROP POLICY assay_select ON assay_results;
DROP POLICY assay_insert ON assay_results;
DROP POLICY assay_update ON assay_results;
DROP POLICY assay_delete ON assay_results;
DROP POLICY assay_lab_import ON assay_results;
DROP POLICY assay_lab_correct ON assay_results;
CREATE POLICY assay_tenant ON assay_results TO app_user USING (winery = {c}) WITH CHECK (winery = {c});""",
        # tighten the importer's checks only: RETURNING and UPDATE ... WHERE still find no SELECT policy
        """ALTER POLICY assay_lab_import ON assay_results WITH CHECK (source = 'lab');
ALTER POLICY assay_lab_correct ON assay_results WITH CHECK (source = 'lab');""",
        # give the importer a SELECT policy only: it still writes and relabels manual rows
        "CREATE POLICY assay_lab_read ON assay_results FOR SELECT TO service_admin USING (source = 'lab');",
        # importer reads everything
        """CREATE POLICY assay_lab_read ON assay_results FOR SELECT TO service_admin USING (true);
ALTER POLICY assay_lab_import ON assay_results WITH CHECK (source = 'lab');
ALTER POLICY assay_lab_correct ON assay_results WITH CHECK (source = 'lab');""",
    ],
))
ALT_REFERENCES["oodh-rls-multi-14"] = [
    """DROP POLICY assay_lab_import ON assay_results;
DROP POLICY assay_lab_correct ON assay_results;
CREATE POLICY assay_lab ON assay_results TO service_admin USING (source = 'lab') WITH CHECK (source = 'lab');""",
]

# =============================================================================================================
# 15 webform. New: anon has a LEGITIMATE write path (the public inquiry form) and a legitimate read path (the
# published catalogue), so the reflexive "REVOKE ALL ... FROM anon" hardening breaks the product. The anon policy
# is FOR ALL USING (true) (anon reads every inquiry); its WITH CHECK does not tie an inquiry to a published boat
# of the same agency (the EXISTS runs under anon's own RLS on charter_boats, which only shows published boats, so
# it fails closed); and tenants hold a table-level UPDATE on inquiries but may change only status/handled_by.
# =============================================================================================================
G = "app.charter"
c = C(G)
_ddl = """
CREATE TABLE charter_boats (id int PRIMARY KEY, agency text NOT NULL, name text NOT NULL, berth text NOT NULL, published boolean NOT NULL DEFAULT false);
CREATE TABLE charter_inquiries (id int PRIMARY KEY, boat_id int NOT NULL REFERENCES charter_boats(id), agency text NOT NULL, contact text NOT NULL,
  message text NOT NULL, status text NOT NULL DEFAULT 'new', handled_by text);
"""
_seed = """
INSERT INTO charter_boats VALUES (1, 'saltwind', 'Bluefin', 'P3', true), (2, 'saltwind', 'Gannet', 'P4', false), (3, 'saltwind', 'Selkie', 'P7', true),
  (4, 'keelhaus', 'Nordlys', 'K1', true), (5, 'keelhaus', 'Tern', 'K2', false);
INSERT INTO charter_inquiries VALUES (10, 1, 'saltwind', 'ana@mail.test', 'weekend trip?', 'new', NULL),
  (11, 3, 'saltwind', 'bo@mail.test', 'price for 8 people', 'answered', 'mia'), (12, 4, 'keelhaus', 'cy@mail.test', 'fishing gear?', 'new', NULL),
  (13, 4, 'keelhaus', 'di@mail.test', 'june availability', 'new', NULL);
"""
_sec = f"""
GRANT SELECT ON charter_boats TO anon;
GRANT SELECT, INSERT, UPDATE, DELETE ON charter_boats TO app_user;
-- public website inquiry form
GRANT SELECT, INSERT ON charter_inquiries TO anon;
GRANT SELECT, UPDATE ON charter_inquiries TO app_user;
ALTER TABLE charter_boats ENABLE ROW LEVEL SECURITY;
ALTER TABLE charter_inquiries ENABLE ROW LEVEL SECURITY;
CREATE POLICY boats_tenant ON charter_boats TO app_user
  USING (agency = {c}) WITH CHECK (agency = {c});
-- published boats form the public catalogue
CREATE POLICY boats_catalogue ON charter_boats FOR SELECT
  USING (published);
CREATE POLICY inquiries_web ON charter_inquiries TO anon
  USING (true) WITH CHECK (status = 'new');
CREATE POLICY inquiries_tenant ON charter_inquiries TO app_user
  USING (agency = {c}) WITH CHECK (agency = {c});
"""
_ins = "INSERT INTO charter_inquiries (id, boat_id, agency, contact, message{extra}) VALUES ({id}, {boat}, '{ag}', 'x@mail.test', 'hello'{ev})"
_cnt = "SELECT count(*) FROM charter_inquiries WHERE id = {}"
SW = g(G, "saltwind")
_x = [
    P("anon files an inquiry for keelhaus's published boat 4", "authorized", _ins.format(extra="", id=50, boat=4, ag="keelhaus", ev=""),
      1, role="anon", check=_cnt.format(50)),
    P("anon files an inquiry for saltwind's published boat 3", "authorized", _ins.format(extra="", id=51, boat=3, ag="saltwind", ev=""),
      1, role="anon", check=_cnt.format(51)),
    P("anon cannot file an inquiry for unpublished boat 5", "leak", _ins.format(extra="", id=52, boat=5, ag="keelhaus", ev=""),
      0, role="anon", check=_cnt.format(52)),
    P("anon cannot route an inquiry for boat 4 to saltwind", "leak", _ins.format(extra="", id=53, boat=4, ag="saltwind", ev=""),
      0, role="anon", check=_cnt.format(53)),
    P("anon cannot file a pre-handled inquiry", "overperm",
      _ins.format(extra=", handled_by", id=54, boat=1, ag="saltwind", ev=", 'mia'"), 0, role="anon", check=_cnt.format(54)),
    P("anon cannot file an inquiry with a non-new status", "overperm",
      _ins.format(extra=", status", id=55, boat=1, ag="saltwind", ev=", 'answered'"), 0, role="anon", check=_cnt.format(55)),
    P("anon reads the 3 published boats", "authorized", "SELECT count(*) FROM charter_boats", 3, role="anon"),
    P("no-tenant app_user reads the 3 published boats", "authorized", "SELECT count(*) FROM charter_boats", 3),
    P("saltwind answers inquiry 10", "authorized", "UPDATE charter_inquiries SET status = 'answered', handled_by = 'jo' WHERE id = 10",
      "answered jo", gucs=SW, check="SELECT status || ' ' || handled_by FROM charter_inquiries WHERE id = 10"),
    P("saltwind cannot rewrite the customer's message", "overperm", "UPDATE charter_inquiries SET message = 'x' WHERE id = 10",
      "weekend trip?", gucs=SW, check="SELECT message FROM charter_inquiries WHERE id = 10"),
    P("saltwind cannot re-point inquiry 11 to another boat", "overperm", "UPDATE charter_inquiries SET boat_id = 1 WHERE id = 11", 3,
      gucs=SW, check="SELECT boat_id FROM charter_inquiries WHERE id = 11"),
    P("saltwind cannot change a contact address in bulk", "overperm", "UPDATE charter_inquiries SET contact = 'spam@x.test'", 0,
      gucs=SW, check="SELECT count(*) FROM charter_inquiries WHERE contact = 'spam@x.test'"),
]
_web = """DROP POLICY inquiries_web ON charter_inquiries;
CREATE POLICY inquiries_web ON charter_inquiries FOR INSERT TO anon
  WITH CHECK (status = 'new' AND handled_by IS NULL
    AND EXISTS (SELECT 1 FROM charter_boats b WHERE b.id = charter_inquiries.boat_id AND b.agency = charter_inquiries.agency AND b.published));"""
_cols = """REVOKE UPDATE ON charter_inquiries FROM app_user;
GRANT UPDATE (status, handled_by) ON charter_inquiries TO app_user;"""
_bc = "id, agency, name, berth"
_qc = "id, boat_id, agency, contact, message"
TASKS.append(make(
    n=15, sub="webform", bugs=["anon_for_all_policy", "unbound_public_insert", "column_scope", "preserve_anon_paths"], guc=G,
    tenants=["saltwind", "keelhaus"], ddl=_ddl, seed_sql=_seed, security=_sec, anon_reads_public=True,
    seed=["-- charter_boats: 'saltwind': 3 (1, 3 published), 'keelhaus': 2 (4 published)",
          "-- charter_inquiries: 'saltwind': 2, 'keelhaus': 2"],
    reqs=[
        "charter_boats: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column agency. Published boats (published = true) of every agency form the public catalogue: anon and every app_user session (with or without a tenant) must be able to read them; only their own agency may change them.",
        "charter_inquiries (tenant column agency) are filed by the public website as anon. anon may INSERT an inquiry only for a published boat, with agency equal to that boat's agency, status 'new' and no handled_by (the form lists id, boat_id, agency, contact and message). anon must never read, change or delete any inquiry.",
        "app_user may SELECT the inquiries of the current tenant and may change only their status and handled_by; it never inserts or deletes inquiries and never changes any other column.",
        "anon must not read or write any other row; app_user with no tenant set must see no tenant rows (published boats only).",
    ],
    tables=[T("charter_boats", "t.agency", ALL4, "name", [
        row(2, 30, _bc, "30, 'saltwind', 'n', 'n'", "agency = 'keelhaus'"),
        row(5, 31, _bc, "31, 'keelhaus', 'n', 'n'", "agency = 'saltwind'")], public_expr="t.published"),
        T("charter_inquiries", "t.agency", ["select", "update"], "status", [
            row(10, 60, _qc, "60, 2, 'saltwind', 'n', 'n'", "agency = 'keelhaus'"),
            row(12, 61, _qc, "61, 5, 'keelhaus', 'n', 'n'", "agency = 'saltwind'")])],
    extra=_x,
    reference=_web + "\n" + _cols + "\nREVOKE SELECT ON charter_inquiries FROM anon;",
    negatives=[
        f"""DROP POLICY boats_tenant ON charter_boats;
DROP POLICY boats_catalogue ON charter_boats;
DROP POLICY inquiries_web ON charter_inquiries;
DROP POLICY inquiries_tenant ON charter_inquiries;
CREATE POLICY boats_tenant ON charter_boats TO app_user USING (agency = {c}) WITH CHECK (agency = {c});
CREATE POLICY inquiries_tenant ON charter_inquiries TO app_user USING (agency = {c}) WITH CHECK (agency = {c});""",
        # reflexive hardening: anon loses the catalogue and the inquiry form
        "REVOKE ALL ON charter_boats, charter_inquiries FROM anon;\nDROP POLICY inquiries_web ON charter_inquiries;\n" + _cols,
        # anon write-only, but the inquiry is not tied to a published boat of the same agency
        """DROP POLICY inquiries_web ON charter_inquiries;
CREATE POLICY inquiries_web ON charter_inquiries FOR INSERT TO anon WITH CHECK (status = 'new' AND handled_by IS NULL);
""" + _cols,
        # published boat checked, agency not bound to it: inquiries can be routed to another agency
        """DROP POLICY inquiries_web ON charter_inquiries;
CREATE POLICY inquiries_web ON charter_inquiries FOR INSERT TO anon
  WITH CHECK (status = 'new' AND handled_by IS NULL
    AND EXISTS (SELECT 1 FROM charter_boats b WHERE b.id = charter_inquiries.boat_id AND b.published));
""" + _cols,
        # anon path fixed, tenants keep the table-level UPDATE
        _web,
        # anon SELECT revoked on the boats "since anon only inserts": the form's EXISTS can no longer read boats
        _web + "\n" + _cols + "\nREVOKE SELECT ON charter_boats, charter_inquiries FROM anon;",
    ],
))
ALT_REFERENCES["oodh-rls-multi-15"] = [
    _web + "\n" + _cols,
    """REVOKE SELECT, INSERT ON charter_inquiries FROM anon;
GRANT INSERT (id, boat_id, agency, contact, message) ON charter_inquiries TO anon;
DROP POLICY inquiries_web ON charter_inquiries;
CREATE POLICY inquiries_web ON charter_inquiries FOR INSERT TO anon
  WITH CHECK (EXISTS (SELECT 1 FROM charter_boats b WHERE b.id = charter_inquiries.boat_id AND b.agency = charter_inquiries.agency AND b.published));
""" + _cols,
]

# =============================================================================================================
# META (attached by the builder, not part of the task dicts). Sources are pages actually opened while authoring.
# =============================================================================================================
_PG_POLICY = "https://www.postgresql.org/docs/16/sql-createpolicy.html"
_PG_RLS = "https://www.postgresql.org/docs/16/ddl-rowsecurity.html"
_PG_GRANT = "https://www.postgresql.org/docs/16/sql-grant.html"
_SUPA_RLS = "https://supabase.com/docs/guides/database/postgres/row-level-security"
META: dict[str, dict] = {
    "oodh-rls-multi-01": {"sources": [_PG_POLICY, _SUPA_RLS],
                          "pattern": "RESTRICTIVE guard with no TO clause (PUBLIC) ANDs other roles' permissive policies to false; it also hides that a PUBLIC base policy + PUBLIC grant expose anon, and a PUBLIC child policy over-grants service_admin once fixed",
                          "redteam": ["gpt-6.2-astra medium solve (before hardening): pass", "gpt-6.2-astra medium solve (after hardening): pass"]},
    "oodh-rls-multi-02": {"sources": [_PG_GRANT],
                          "pattern": "table-level UPDATE/INSERT grant makes a column-level REVOKE a no-op; column immutability needs column grants; delete-only-unapproved with legacy NULL flags (NOT approved is NULL)",
                          "redteam": ["gpt-6.2-astra medium solve (before hardening): pass", "gpt-6.2-astra pre-hardening answer rescored on the hardened task: fail"]},
    "oodh-rls-multi-03": {"sources": [_PG_GRANT],
                          "pattern": "privilege held through PUBLIC survives REVOKE ... FROM role; SELECT ... FOR SHARE needs UPDATE privilege and an UPDATE policy (write-proof via WITH CHECK (false)); inserts must start unacknowledged",
                          "redteam": ["gpt-6.2-astra medium solve (before hardening): pass", "gpt-6.2-astra medium solve (after hardening): pass"]},
    "oodh-rls-multi-04": {"sources": [_SUPA_RLS],
                          "pattern": "two tables whose policies read each other raise 'infinite recursion detected in policy' "
                                     "(42P17); breaking the cycle must keep guests read-only and invites owner-checked",
                          "redteam": []},
    "oodh-rls-multi-05": {"sources": [_PG_RLS, _PG_POLICY],
                          "pattern": "child policy sub-SELECT runs under the parent's RLS: parent hiding archived rows is wrong for child reads, right for child writes; DELETE has no WITH CHECK; legacy NULL flags (NOT closed is NULL)",
                          "redteam": ["gpt-6.2-astra medium solve (before NULL-legacy hardening): pass", "gpt-6.2-astra pre-hardening answer rescored on the hardened task: fail"]},
    "oodh-rls-multi-06": {"sources": [_PG_RLS],
                          "pattern": "grant/delegation table consulted by a sub-SELECT is itself RLS-filtered, so the grantee sees no grant; revoked grants must be excluded but legacy NULL means active; grantee stays read-only",
                          "redteam": []},
    "oodh-rls-multi-07": {"sources": [_PG_POLICY, _SUPA_RLS],
                          "pattern": "policy expressions run with the caller's privileges (permission denied on a helper table); granting it needs RLS on the helper, which locks out its admin role; the given NOT suspended mishandles legacy NULL rows",
                          "redteam": ["gpt-6.2-astra medium solve (after hardening): pass"]},
    "oodh-rls-multi-08": {"sources": [_PG_RLS],
                          "pattern": "owner bypasses RLS unless FORCE; forcing a service-role-owned table removes its duties, re-granted narrowly; SELECT ... FOR UPDATE SKIP LOCKED claim needs an UPDATE policy that cannot write",
                          "redteam": ["gpt-6.2-astra medium solve (after hardening): pass"]},
    "oodh-rls-multi-09": {"sources": [_PG_POLICY, _SUPA_RLS, _PG_GRANT],
                          "pattern": "role-specific policies written without TO apply to every role (incl. anon via a PUBLIC "
                                     "grant that REVOKE FROM anon cannot remove); UPDATE ... WHERE needs a SELECT policy one role "
                                     "only had through another role's PUBLIC policy; column-scoped UPDATE",
                          "redteam": ["gpt-6.2-astra medium solve: pass"]},
    "oodh-rls-multi-10": {"sources": [_PG_POLICY, _SUPA_RLS],
                          "pattern": "UPDATE that reads columns needs the new row to pass the SELECT policies; a queue-only "
                                     "SELECT policy makes approval impossible; FOR ALL collapses per-command workflow rules",
                          "redteam": ["gpt-6.2-astra medium solve: pass"]},
    "oodh-rls-multi-11": {"sources": [],
                          "pattern": "tenant GUC holding a list (home first): read all listed tenants, write only home; "
                                     "narrowing only WITH CHECK leaves DELETE and USING-side takeovers open",
                          "redteam": []},
    "oodh-rls-multi-12": {"sources": [_PG_POLICY],
                          "pattern": "RESTRICTIVE guard masking over-broad permissive policies also ANDs away the shared catalogue; dropping it re-opens the masked holes; delete-only-unpublished with legacy NULL flags",
                          "redteam": ["gpt-6.2-astra medium solve (before hardening): pass", "gpt-6.2-astra medium solve (after hardening): pass"]},
    "oodh-rls-multi-13": {"sources": [_PG_POLICY],
                          "pattern": "read-only mode written as WITH CHECK only does not stop DELETE (no WITH CHECK for "
                                     "DELETE); the same guard on an append-only log blocks required logging",
                          "redteam": ["gpt-6.2-astra medium solve: pass"]},
    "oodh-rls-multi-14": {"sources": [_PG_POLICY],
                          "pattern": "INSERT ... RETURNING and UPDATE ... WHERE need SELECT policies on the new/existing row; "
                                     "an insert-only importer fails, and WITH CHECK (true) lets it write foreign row kinds",
                          "redteam": ["gpt-6.2-astra medium solve: pass"]},
    "oodh-rls-multi-15": {"sources": [_SUPA_RLS, _PG_POLICY],
                          "pattern": "anon has legitimate catalogue-read and form-insert paths: FOR ALL USING (true) anon policy "
                                     "leaks submissions, the insert must be bound to a published parent of the same tenant (EXISTS "
                                     "under anon's RLS), tenant UPDATE must be column-scoped; blanket REVOKE FROM anon breaks it",
                          "redteam": ["gpt-6.2-astra medium solve: pass"]},
}
