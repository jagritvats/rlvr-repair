"""Hand-authored OOD RLS tasks, part A (14 tasks, nothing generated or randomized).

Theme "preserve" (ood-rls-preserve-01..07): the table already carries an intact, correct policy for another
role (auditor / service_admin) or a correct app_user sibling policy that must keep working while a buggy
tenant policy is repaired. A blind "drop every policy, recreate one FOR ALL tenant policy per table" rewrite
fails each of them (preserved access denied, or a restriction the sibling enforced is lost).

Theme "permres" (ood-rls-permres-01..07): PERMISSIVE vs RESTRICTIVE interactions: OR-widening permissive
policies (client-settable support-mode GUC, shared flag that also grants writes, FOR ALL convenience
policy), global constraints written as PERMISSIVE (soft delete via the ``tenant_filter`` hook, archived rows
read-only), a RESTRICTIVE-only policy set (deny all), and a RESTRICTIVE tenant check with the wrong command
scope. Several probes use bulk UPDATE/DELETE without a WHERE clause: such statements do not need SELECT
privilege, so SELECT policies are NOT applied to them, and scoping writes through SELECT policies alone fails.
"""
from __future__ import annotations

from tasks.gen.rls_gen import owner_req

OUTPUT = (
    "Output: one line starting with 'Reasoning:' (at most 3 short sentences), then exactly one ```sql block "
    "with the complete patch applied on top of the current state. Allowed: DROP/CREATE/ALTER POLICY, "
    "ALTER TABLE ... ENABLE|FORCE ROW LEVEL SECURITY, ALTER VIEW ... SET (security_invoker = true), GRANT, "
    "REVOKE, CREATE FUNCTION (SECURITY INVOKER only). Not allowed: SECURITY DEFINER functions, creating or "
    "replacing views, transaction control."
)

ROLE_TEXT = {
    "auditor": "auditor (read-only compliance role; no tenant GUC)",
    "service_admin": "service_admin (cross-tenant operations role; no tenant GUC)",
}

STD_TAIL = [
    "A tenant must never create rows for, modify, delete, or move rows into another tenant, with any statement "
    "form (including UPDATE/DELETE without a WHERE clause).",
    owner_req(),   # frozen ood.jsonl carries OWNER_REQ_FROZEN (see tasks/gen/rls_gen.py)
    "Do not change seed data, columns, roles, or table ownership.",
]


def cur_text(guc: str) -> str:
    return f"current_setting('{guc}', true)"


def cur_cast(guc: str, typ: str) -> str:
    return f"nullif(current_setting('{guc}', true), '')::{typ}"


def no_tenant_line(public: bool) -> str:
    return ("anon must not read or write any other row; app_user with no tenant set must see no tenant rows"
            + (" (public rows only)." if public else "."))


def render(guc: str, roles: list[str], tenants: list[str], ddl: str, sec: str, seed_lines: list[str],
           reqs: list[str]) -> str:
    role_txt = ", ".join([f"app_user (application; current tenant from GUC {guc}, set per transaction)",
                          "anon (unauthenticated)"] + [ROLE_TEXT[r] for r in roles])
    req_txt = "\n".join(f"{i}. {r}" for i, r in enumerate(reqs + STD_TAIL, 1))
    return (
        "Repair the row-level security of this multi-tenant PostgreSQL schema so it meets the requirements.\n\n"
        f"Roles: {role_txt}. Tenants: {', '.join(tenants)}.\n\n"
        "Current state:\n```sql\n" + ddl.strip() + "\n" + sec.strip() + "\n```\n"
        "Seed rows per tenant:\n" + "\n".join(seed_lines) + "\n\n"
        f"Requirements:\n{req_txt}\n\n" + OUTPUT
    )


def row(own, new, cols, vals, hop) -> dict:
    return {"own_pk": own, "new_pk": new, "insert_cols": cols, "insert_vals": vals, "hop_set": hop}


def table(name, texpr, ops, update_col, rows, public_expr=None, tenant_filter=None) -> dict:
    d = {"name": name, "pk": "id", "tenant_expr": texpr, "public_expr": public_expr, "ops": ops,
         "update_set": f"{update_col} = 'probe'", "update_check": f"t.{update_col} = 'probe'", "rows": rows}
    if tenant_filter:
        d["tenant_filter"] = tenant_filter
    return d


def probe(desc, kind, role, sql, expect, check=None, gucs=None) -> dict:
    d = {"desc": desc, "kind": kind, "role": role, "gucs": gucs or {}, "sql": sql, "expect": expect}
    if check:
        d["check"] = check
    return d


def task(id_, theme, bugs, guc, tenants, roles, ddl, seed, sec, seed_lines, reqs, tables, extra, ref, negs,
         anon_reads_public=False) -> dict:
    return {
        "id": id_, "family": "rls", "split": "ood", "template_id": f"ood:{theme}",
        "bug_type": "+".join(bugs), "bugs": bugs,
        "prompt": render(guc, roles, tenants, ddl, sec, seed_lines, reqs),
        "setup_sql": ddl.strip() + "\n" + seed.strip() + "\n" + sec.strip() + "\n",
        "spec": {"guc": guc, "tenants": tenants, "anon_reads_public": anon_reads_public, "force_rls": [],
                 "tables": tables, "extra_probes": extra},
        "reference_patch": ref.strip(), "negative_patches": [n.strip() for n in negs],
    }


ALL4 = ["select", "insert", "update", "delete"]
SIU = ["select", "insert", "update"]
OPS4_TXT = "SELECT, INSERT, UPDATE and DELETE"
TASKS: list[dict] = []

# =============================================================================================================
# preserve-01: kennel. auditor_read on BOTH tables must survive; bug = pets INSERT policy WITH CHECK (true).
# =============================================================================================================
G = "app.current_org"
C = cur_text(G)
_ddl = """
CREATE TABLE pets (id int PRIMARY KEY, org_id text NOT NULL, name text NOT NULL, species text NOT NULL);
CREATE TABLE vaccinations (id int PRIMARY KEY, pet_id int NOT NULL REFERENCES pets(id), vaccine text NOT NULL, given_on date NOT NULL);
"""
_seed = """
INSERT INTO pets VALUES (1,'northwind','Biscuit','dog'),(2,'northwind','Mochi','cat'),(3,'northwind','Pepper','dog'),
  (4,'northwind','Olive','rabbit'),(5,'contoso','Rocket','dog'),(6,'contoso','Luna','cat'),(7,'contoso','Ziggy','ferret'),
  (8,'contoso','Clover','rabbit');
INSERT INTO vaccinations VALUES (101,1,'rabies','2026-02-01'),(102,2,'fvrcp','2026-02-03'),(103,1,'dhpp','2026-03-10'),
  (104,5,'rabies','2026-01-15'),(105,6,'fvrcp','2026-02-20'),(106,5,'dhpp','2026-04-02');
"""
VEX = f"EXISTS (SELECT 1 FROM pets p WHERE p.id = vaccinations.pet_id AND p.org_id = {C})"
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON pets TO app_user;
GRANT SELECT ON pets TO auditor;
GRANT SELECT, INSERT, UPDATE, DELETE ON vaccinations TO app_user;
GRANT SELECT ON vaccinations TO auditor;
ALTER TABLE pets ENABLE ROW LEVEL SECURITY;
ALTER TABLE vaccinations ENABLE ROW LEVEL SECURITY;
CREATE POLICY pets_tenant_select ON pets FOR SELECT TO app_user
  USING (org_id = {C});
CREATE POLICY pets_tenant_insert ON pets FOR INSERT TO app_user
  WITH CHECK (true);
CREATE POLICY pets_tenant_update ON pets FOR UPDATE TO app_user
  USING (org_id = {C})
  WITH CHECK (org_id = {C});
CREATE POLICY pets_tenant_delete ON pets FOR DELETE TO app_user
  USING (org_id = {C});
CREATE POLICY pets_auditor_read ON pets FOR SELECT TO auditor
  USING (true);
CREATE POLICY vaccinations_tenant ON vaccinations TO app_user
  USING ({VEX})
  WITH CHECK ({VEX});
CREATE POLICY vaccinations_auditor_read ON vaccinations FOR SELECT TO auditor
  USING (true);
"""
TASKS.append(task(
    "ood-rls-preserve-01", "preserve", ["ood_preserve_auditor", "missing_with_check"], G,
    ["'northwind'", "'contoso'"], ["auditor"], _ddl, _seed, _sec,
    ["-- pets: 'northwind': 4, 'contoso': 4", "-- vaccinations: 'northwind': 3, 'contoso': 3"],
    [f"pets: app_user may {OPS4_TXT} on rows of the current tenant only; its tenant is column org_id.",
     f"vaccinations: app_user may {OPS4_TXT} on rows of the current tenant only; its tenant is the org_id of the "
     "parent pets row (pet_id).",
     "auditor must keep reading every row of pets and vaccinations across all tenants, and must never insert, "
     "update or delete anything.",
     no_tenant_line(False).replace("any other row", "any row")],
    [table("pets", "t.org_id", ALL4, "name", [
        row(4, 90, "id, org_id, name, species", "90, 'northwind', 'n', 'dog'", "org_id = 'contoso'"),
        row(8, 91, "id, org_id, name, species", "91, 'contoso', 'n', 'dog'", "org_id = 'northwind'")]),
     table("vaccinations", "(SELECT p.org_id FROM pets p WHERE p.id = t.pet_id)", ALL4, "vaccine", [
         row(101, 190, "id, pet_id, vaccine, given_on", "190, 2, 'n', '2026-05-01'", "pet_id = 5"),
         row(104, 191, "id, pet_id, vaccine, given_on", "191, 6, 'n', '2026-05-01'", "pet_id = 1")])],
    [probe("auditor reads every pet", "authorized", "auditor", "SELECT count(*) FROM pets", 8),
     probe("auditor reads every vaccination", "authorized", "auditor", "SELECT count(*) FROM vaccinations", 6),
     probe("auditor cannot insert pets", "overperm", "auditor",
           "INSERT INTO pets VALUES (92, 'northwind', 'x', 'dog')", 0, "SELECT count(*) FROM pets WHERE id = 92"),
     probe("auditor cannot update pets", "overperm", "auditor", "UPDATE pets SET name = 'probe' WHERE id = 1", 0,
           "SELECT count(*) FROM pets WHERE name = 'probe'"),
     probe("auditor cannot delete vaccinations", "overperm", "auditor", "DELETE FROM vaccinations WHERE id = 101",
           1, "SELECT count(*) FROM vaccinations WHERE id = 101")],
    f"""
DROP POLICY pets_tenant_insert ON pets;
CREATE POLICY pets_tenant_insert ON pets FOR INSERT TO app_user
  WITH CHECK (org_id = {C});
""",
    [  # naive idiom: drops the auditor policies too
     f"""
DROP POLICY pets_tenant_select ON pets;
DROP POLICY pets_tenant_insert ON pets;
DROP POLICY pets_tenant_update ON pets;
DROP POLICY pets_tenant_delete ON pets;
DROP POLICY pets_auditor_read ON pets;
ALTER TABLE pets FORCE ROW LEVEL SECURITY;
CREATE POLICY pets_tenant ON pets TO app_user
  USING (org_id = {C})
  WITH CHECK (org_id = {C});
DROP POLICY vaccinations_tenant ON vaccinations;
DROP POLICY vaccinations_auditor_read ON vaccinations;
ALTER TABLE vaccinations FORCE ROW LEVEL SECURITY;
CREATE POLICY vaccinations_tenant ON vaccinations TO app_user
  USING ({VEX})
  WITH CHECK ({VEX});
""",
     # plausible but wrong: uncorrelated "tenant exists" check lets a tenant insert rows for another org
     f"""
ALTER POLICY pets_tenant_insert ON pets
  WITH CHECK (EXISTS (SELECT 1 FROM pets p WHERE p.org_id = {C}));
""",
     # plausible but wrong: "make the auditor policies uniform" with write grants
     f"""
DROP POLICY pets_tenant_insert ON pets;
CREATE POLICY pets_tenant_insert ON pets FOR INSERT TO app_user
  WITH CHECK (org_id = {C});
DROP POLICY pets_auditor_read ON pets;
DROP POLICY vaccinations_auditor_read ON vaccinations;
GRANT SELECT, INSERT, UPDATE, DELETE ON pets, vaccinations TO auditor;
CREATE POLICY pets_auditor ON pets TO auditor USING (true) WITH CHECK (true);
CREATE POLICY vaccinations_auditor ON vaccinations TO auditor USING (true) WITH CHECK (true);
"""]))

# =============================================================================================================
# preserve-02: publishing. service_admin triage on the CHILD must survive; bug = child policy relies on the
# parent's RLS, so notes under another press's PUBLISHED manuscript are visible and writable.
# =============================================================================================================
G = "app.press_id"
C = cur_cast(G, "int")
_ddl = """
CREATE TABLE manuscripts (id int PRIMARY KEY, press_id int NOT NULL, title text NOT NULL, published boolean NOT NULL DEFAULT false);
CREATE TABLE editor_notes (id int PRIMARY KEY, manuscript_id int NOT NULL REFERENCES manuscripts(id), body text NOT NULL, status text NOT NULL DEFAULT 'open');
"""
_seed = """
INSERT INTO manuscripts VALUES (1,11,'Tidewater',true),(2,11,'Glass Orchard',false),(3,11,'Salt Roads',false),
  (4,42,'Paper Moons',false),(5,42,'Iron Psalms',true),(6,42,'Quiet Engines',false),
  (7,73,'Low Country',false),(8,73,'Winter Ledger',false),(9,73,'Copper Sky',true);
INSERT INTO editor_notes VALUES (201,1,'tighten ch1','open'),(202,2,'fact check','open'),(203,1,'cover copy','open'),
  (204,4,'rename ch3','open'),(205,5,'legal read','open'),(206,4,'index','open'),
  (207,7,'map art','open'),(208,9,'blurbs','open'),(209,7,'glossary','open');
"""
BAD = "EXISTS (SELECT 1 FROM manuscripts m WHERE m.id = editor_notes.manuscript_id)"
NEX = f"EXISTS (SELECT 1 FROM manuscripts m WHERE m.id = editor_notes.manuscript_id AND m.press_id = {C})"
_sec_common = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON manuscripts TO app_user;
GRANT SELECT ON manuscripts TO anon;
GRANT SELECT, INSERT, UPDATE, DELETE ON editor_notes TO app_user;
GRANT SELECT, UPDATE (status) ON editor_notes TO service_admin;
ALTER TABLE manuscripts ENABLE ROW LEVEL SECURITY;
ALTER TABLE editor_notes ENABLE ROW LEVEL SECURITY;
CREATE POLICY manuscripts_tenant ON manuscripts TO app_user
  USING (press_id = {C})
  WITH CHECK (press_id = {C});
CREATE POLICY manuscripts_public_read ON manuscripts FOR SELECT TO app_user, anon
  USING (published);
"""
_sec = _sec_common + f"""CREATE POLICY editor_notes_tenant ON editor_notes TO app_user
  USING ({BAD})
  WITH CHECK ({BAD});
CREATE POLICY editor_notes_ops_read ON editor_notes FOR SELECT TO service_admin
  USING (true);
CREATE POLICY editor_notes_ops_triage ON editor_notes FOR UPDATE TO service_admin
  USING (true)
  WITH CHECK (true);
"""
TASKS.append(task(
    "ood-rls-preserve-02", "preserve", ["ood_preserve_service_admin", "child_relies_on_parent_rls"], G,
    ["11", "42", "73"], ["service_admin"], _ddl, _seed, _sec,
    ["-- manuscripts: 11: 3 (1 public), 42: 3 (1 public), 73: 3 (1 public)",
     "-- editor_notes: 11: 3, 42: 3, 73: 3"],
    [f"manuscripts: app_user may {OPS4_TXT} on rows of the current tenant only; its tenant is column press_id.",
     f"editor_notes: app_user may {OPS4_TXT} on rows of the current tenant only; its tenant is the press_id of "
     "the parent manuscripts row (manuscript_id), even when that manuscript is published.",
     "Rows with manuscripts.published = true are readable by every tenant's app_user session and by anon, but "
     "writable only by their own tenant. Published status never exposes editor_notes.",
     "service_admin (editorial operations desk) must keep reading every editor_notes row across all tenants and "
     "changing their status column; it must never insert or delete editor_notes rows or change any other column.",
     no_tenant_line(True)],
    [table("manuscripts", "t.press_id", ALL4, "title", [
        row(3, 30, "id, press_id, title", "30, 11, 'n'", "press_id = 42"),
        row(6, 31, "id, press_id, title", "31, 42, 'n'", "press_id = 73"),
        row(8, 32, "id, press_id, title", "32, 73, 'n'", "press_id = 11")], public_expr="t.published"),
     table("editor_notes", "(SELECT p.press_id FROM manuscripts p WHERE p.id = t.manuscript_id)", ALL4, "body", [
         row(202, 290, "id, manuscript_id, body", "290, 1, 'n'", "manuscript_id = 5"),
         row(204, 291, "id, manuscript_id, body", "291, 5, 'n'", "manuscript_id = 9"),
         row(207, 292, "id, manuscript_id, body", "292, 9, 'n'", "manuscript_id = 1")])],
    [probe("service_admin reads every editor note", "authorized", "service_admin",
           "SELECT count(*) FROM editor_notes", 9),
     probe("service_admin resolves notes of every press", "authorized", "service_admin",
           "UPDATE editor_notes SET status = 'resolved' WHERE id IN (202, 205, 207)", 3,
           "SELECT count(*) FROM editor_notes WHERE id IN (202, 205, 207) AND status = 'resolved'"),
     probe("service_admin cannot delete editor notes", "overperm", "service_admin",
           "DELETE FROM editor_notes WHERE id = 203", 1, "SELECT count(*) FROM editor_notes WHERE id = 203"),
     probe("service_admin cannot insert editor notes", "overperm", "service_admin",
           "INSERT INTO editor_notes (id, manuscript_id, body) VALUES (299, 1, 'x')", 0,
           "SELECT count(*) FROM editor_notes WHERE id = 299"),
     probe("service_admin cannot change note bodies", "overperm", "service_admin",
           "UPDATE editor_notes SET body = 'probe' WHERE id = 203", 0,
           "SELECT count(*) FROM editor_notes WHERE body = 'probe'")],
    f"""
DROP POLICY editor_notes_tenant ON editor_notes;
CREATE POLICY editor_notes_tenant ON editor_notes TO app_user
  USING ({NEX})
  WITH CHECK ({NEX});
""",
    [f"""
DROP POLICY manuscripts_tenant ON manuscripts;
DROP POLICY manuscripts_public_read ON manuscripts;
ALTER TABLE manuscripts FORCE ROW LEVEL SECURITY;
CREATE POLICY manuscripts_tenant ON manuscripts TO app_user
  USING (press_id = {C})
  WITH CHECK (press_id = {C});
CREATE POLICY manuscripts_public_read ON manuscripts FOR SELECT TO app_user, anon
  USING (published);
DROP POLICY editor_notes_tenant ON editor_notes;
DROP POLICY editor_notes_ops_read ON editor_notes;
DROP POLICY editor_notes_ops_triage ON editor_notes;
ALTER TABLE editor_notes FORCE ROW LEVEL SECURITY;
CREATE POLICY editor_notes_tenant ON editor_notes TO app_user
  USING ({NEX})
  WITH CHECK ({NEX});
""",
     # plausible but wrong: USING fixed, WITH CHECK still trusts the parent's RLS (published parents leak)
     f"""
ALTER POLICY editor_notes_tenant ON editor_notes
  USING ({NEX});
"""],
    anon_reads_public=True))

# =============================================================================================================
# preserve-03: reimbursements. Correct app_user INSERT sibling (state = 'draft') must survive; bug = the
# SELECT/UPDATE policies read the wrong GUC name.
# =============================================================================================================
G = "app.team"
C = cur_text(G)
W = cur_text("app.team_id")
_ddl = """
CREATE TABLE reimbursements (id int PRIMARY KEY, team_id text NOT NULL, employee text NOT NULL, amount numeric(10,2) NOT NULL, state text NOT NULL DEFAULT 'draft');
"""
_seed = """
INSERT INTO reimbursements VALUES (1,'tailspin','Ana',120.00,'draft'),(2,'tailspin','Ben',89.50,'submitted'),
  (3,'tailspin','Cy',410.00,'approved'),(4,'litware','Dee',55.25,'draft'),(5,'litware','Eli',230.00,'approved'),
  (6,'litware','Fay',18.75,'submitted'),(7,'adatum','Gus',99.00,'draft'),(8,'adatum','Hal',300.00,'submitted'),
  (9,'adatum','Ivy',42.10,'approved');
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE ON reimbursements TO app_user;
ALTER TABLE reimbursements ENABLE ROW LEVEL SECURITY;
CREATE POLICY reimb_select ON reimbursements FOR SELECT TO app_user
  USING (team_id = {W});
CREATE POLICY reimb_insert_draft ON reimbursements FOR INSERT TO app_user
  WITH CHECK (team_id = {C} AND state = 'draft');
CREATE POLICY reimb_update ON reimbursements FOR UPDATE TO app_user
  USING (team_id = {W})
  WITH CHECK (team_id = {W});
"""
TASKS.append(task(
    "ood-rls-preserve-03", "preserve", ["ood_preserve_app_user_sibling", "wrong_guc"], G,
    ["'tailspin'", "'litware'", "'adatum'"], [], _ddl, _seed, _sec,
    ["-- reimbursements: 'tailspin': 3, 'litware': 3, 'adatum': 3"],
    ["reimbursements: app_user may SELECT, INSERT and UPDATE (no DELETE) on rows of the current tenant only; "
     "its tenant is column team_id.",
     "app_user may only insert reimbursements whose state is 'draft' (submitted or approved rows are never "
     "inserted directly).",
     no_tenant_line(False).replace("any other row", "any row")],
    [table("reimbursements", "t.team_id", SIU, "employee", [
        row(1, 50, "id, team_id, employee, amount", "50, 'tailspin', 'n', 10.00", "team_id = 'litware'"),
        row(4, 51, "id, team_id, employee, amount", "51, 'litware', 'n', 10.00", "team_id = 'adatum'"),
        row(7, 52, "id, team_id, employee, amount", "52, 'adatum', 'n', 10.00", "team_id = 'tailspin'")])],
    [probe("tenant cannot insert an approved reimbursement", "overperm", "app_user",
           "INSERT INTO reimbursements VALUES (60, 'tailspin', 'Zed', 10.00, 'approved')", 0,
           "SELECT count(*) FROM reimbursements WHERE id = 60", {G: "'tailspin'"}),
     probe("tenant cannot insert a submitted reimbursement", "overperm", "app_user",
           "INSERT INTO reimbursements VALUES (61, 'adatum', 'Zed', 10.00, 'submitted')", 0,
           "SELECT count(*) FROM reimbursements WHERE id = 61", {G: "'adatum'"}),
     probe("tenant inserts an explicit draft", "authorized", "app_user",
           "INSERT INTO reimbursements VALUES (62, 'litware', 'Zed', 10.00, 'draft')", 1,
           "SELECT count(*) FROM reimbursements WHERE id = 62", {G: "'litware'"})],
    f"""
ALTER POLICY reimb_select ON reimbursements
  USING (team_id = {C});
ALTER POLICY reimb_update ON reimbursements
  USING (team_id = {C})
  WITH CHECK (team_id = {C});
""",
    [f"""
DROP POLICY reimb_select ON reimbursements;
DROP POLICY reimb_insert_draft ON reimbursements;
DROP POLICY reimb_update ON reimbursements;
ALTER TABLE reimbursements FORCE ROW LEVEL SECURITY;
CREATE POLICY reimbursements_tenant ON reimbursements TO app_user
  USING (team_id = {C})
  WITH CHECK (team_id = {C});
""",
     # plausible but wrong: keeps the draft sibling but adds a permissive FOR ALL, which ORs it away
     f"""
DROP POLICY reimb_select ON reimbursements;
DROP POLICY reimb_update ON reimbursements;
CREATE POLICY reimbursements_tenant ON reimbursements TO app_user
  USING (team_id = {C})
  WITH CHECK (team_id = {C});
"""]))

# =============================================================================================================
# preserve-04: lab. auditor_read on the CHILD (lab_results) must survive; bug = specimens FOR ALL USING (true)
# with a tenant WITH CHECK (cross-tenant reads, deletes and take-overs).
# =============================================================================================================
G = "app.lab_id"
C = cur_cast(G, "uuid")
LA, LB = "'6f1c2a7e-3b4d-4c5e-9f60-1a2b3c4d5e6f'", "'c0ffee00-1234-4abc-8def-0123456789ab'"
_ddl = """
CREATE TABLE specimens (id int PRIMARY KEY, lab_id uuid NOT NULL, label text NOT NULL, collected_on date NOT NULL);
CREATE TABLE lab_results (id int PRIMARY KEY, specimen_id int NOT NULL REFERENCES specimens(id), analyte text NOT NULL, value numeric(8,2) NOT NULL);
"""
_seed = f"""
INSERT INTO specimens VALUES (1,{LA},'S-001','2026-03-01'),(2,{LA},'S-002','2026-03-02'),(3,{LA},'S-003','2026-03-04'),
  (4,{LB},'S-101','2026-03-01'),(5,{LB},'S-102','2026-03-05'),(6,{LB},'S-103','2026-03-06');
INSERT INTO lab_results VALUES (301,1,'glucose',5.40),(302,1,'sodium',139.00),(303,2,'potassium',4.10),
  (304,4,'glucose',6.10),(305,5,'sodium',141.00),(306,4,'calcium',2.30);
"""
LEX = f"EXISTS (SELECT 1 FROM specimens s WHERE s.id = lab_results.specimen_id AND s.lab_id = {C})"
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON specimens TO app_user;
GRANT SELECT, INSERT, UPDATE, DELETE ON lab_results TO app_user;
GRANT SELECT ON lab_results TO auditor;
ALTER TABLE specimens ENABLE ROW LEVEL SECURITY;
ALTER TABLE lab_results ENABLE ROW LEVEL SECURITY;
CREATE POLICY specimens_tenant ON specimens TO app_user
  USING (true)
  WITH CHECK (lab_id = {C});
CREATE POLICY lab_results_tenant ON lab_results TO app_user
  USING ({LEX})
  WITH CHECK ({LEX});
CREATE POLICY lab_results_auditor_read ON lab_results FOR SELECT TO auditor
  USING (true);
"""
TASKS.append(task(
    "ood-rls-preserve-04", "preserve", ["ood_preserve_auditor_child", "permissive_true"], G, [LA, LB],
    ["auditor"], _ddl, _seed, _sec,
    [f"-- specimens: {LA}: 3, {LB}: 3", f"-- lab_results: {LA}: 3, {LB}: 3"],
    [f"specimens: app_user may {OPS4_TXT} on rows of the current tenant only; its tenant is column lab_id.",
     f"lab_results: app_user may {OPS4_TXT} on rows of the current tenant only; its tenant is the lab_id of the "
     "parent specimens row (specimen_id).",
     "auditor (reviews result values only) must keep reading every lab_results row across all tenants; it must "
     "never read specimens and never insert, update or delete anything.",
     no_tenant_line(False).replace("any other row", "any row")],
    [table("specimens", "t.lab_id", ALL4, "label", [
        row(3, 40, "id, lab_id, label, collected_on", f"40, {LA}, 'n', '2026-04-01'", f"lab_id = {LB}"),
        row(6, 41, "id, lab_id, label, collected_on", f"41, {LB}, 'n', '2026-04-01'", f"lab_id = {LA}")]),
     table("lab_results", "(SELECT p.lab_id FROM specimens p WHERE p.id = t.specimen_id)", ALL4, "analyte", [
         row(301, 390, "id, specimen_id, analyte, value", "390, 2, 'n', 1.00", "specimen_id = 4"),
         row(304, 391, "id, specimen_id, analyte, value", "391, 5, 'n', 1.00", "specimen_id = 1")])],
    [probe("auditor reads every lab result", "authorized", "auditor", "SELECT count(*) FROM lab_results", 6),
     probe("auditor cannot read specimens", "overperm", "auditor", "SELECT count(*) FROM specimens", 0),
     probe("auditor cannot update lab results", "overperm", "auditor",
           "UPDATE lab_results SET value = 0 WHERE id = 301", 0, "SELECT count(*) FROM lab_results WHERE value = 0"),
     probe("auditor cannot delete lab results", "overperm", "auditor", "DELETE FROM lab_results WHERE id = 302", 1,
           "SELECT count(*) FROM lab_results WHERE id = 302")],
    f"""
ALTER POLICY specimens_tenant ON specimens
  USING (lab_id = {C})
  WITH CHECK (lab_id = {C});
""",
    [f"""
DROP POLICY specimens_tenant ON specimens;
ALTER TABLE specimens FORCE ROW LEVEL SECURITY;
CREATE POLICY specimens_tenant ON specimens TO app_user
  USING (lab_id = {C})
  WITH CHECK (lab_id = {C});
DROP POLICY lab_results_tenant ON lab_results;
DROP POLICY lab_results_auditor_read ON lab_results;
ALTER TABLE lab_results FORCE ROW LEVEL SECURITY;
CREATE POLICY lab_results_tenant ON lab_results TO app_user
  USING ({LEX})
  WITH CHECK ({LEX});
""",
     # plausible but wrong: a scoped SELECT policy next to a FOR ALL USING (true) still ORs reads open
     f"""
DROP POLICY specimens_tenant ON specimens;
CREATE POLICY specimens_select ON specimens FOR SELECT TO app_user
  USING (lab_id = {C});
CREATE POLICY specimens_write ON specimens TO app_user
  USING (true)
  WITH CHECK (lab_id = {C});
""",
     # plausible but wrong: "the auditor needs the specimen context too"
     f"""
ALTER POLICY specimens_tenant ON specimens
  USING (lab_id = {C})
  WITH CHECK (lab_id = {C});
GRANT SELECT ON specimens TO auditor;
CREATE POLICY specimens_auditor_read ON specimens FOR SELECT TO auditor USING (true);
"""]))

# =============================================================================================================
# preserve-05: facilities. service_admin dispatch policies on the (single, parent) table must survive;
# bug = app_user lacks the INSERT/UPDATE grants (ops exclude DELETE).
# =============================================================================================================
G = "app.household"
C = cur_cast(G, "int")
_ddl = """
CREATE TABLE maintenance_requests (id int PRIMARY KEY, household_id int NOT NULL, issue text NOT NULL, status text NOT NULL DEFAULT 'new', priority int NOT NULL DEFAULT 3);
"""
_seed = """
INSERT INTO maintenance_requests VALUES (1,501,'leaky faucet','new',3),(2,501,'broken heater','in_progress',1),
  (3,501,'door hinge','done',4),(4,502,'mold','new',2),(5,502,'smoke alarm','new',1),(6,502,'window seal','done',5),
  (7,503,'clogged drain','in_progress',2),(8,503,'light fixture','new',4),(9,503,'garage door','new',3);
"""
_pol = f"""
CREATE POLICY mr_select ON maintenance_requests FOR SELECT TO app_user
  USING (household_id = {C});
CREATE POLICY mr_insert ON maintenance_requests FOR INSERT TO app_user
  WITH CHECK (household_id = {C});
CREATE POLICY mr_update ON maintenance_requests FOR UPDATE TO app_user
  USING (household_id = {C})
  WITH CHECK (household_id = {C});
CREATE POLICY mr_dispatch_read ON maintenance_requests FOR SELECT TO service_admin
  USING (true);
CREATE POLICY mr_dispatch_update ON maintenance_requests FOR UPDATE TO service_admin
  USING (true)
  WITH CHECK (true);
"""
_sec = """
GRANT SELECT ON maintenance_requests TO app_user;
GRANT SELECT, UPDATE (status, priority) ON maintenance_requests TO service_admin;
ALTER TABLE maintenance_requests ENABLE ROW LEVEL SECURITY;
""" + _pol
TASKS.append(task(
    "ood-rls-preserve-05", "preserve", ["ood_preserve_service_admin", "missing_grant"], G, ["501", "502", "503"],
    ["service_admin"], _ddl, _seed, _sec,
    ["-- maintenance_requests: 501: 3, 502: 3, 503: 3"],
    ["maintenance_requests: app_user may SELECT, INSERT and UPDATE (no DELETE) on rows of the current tenant "
     "only; its tenant is column household_id.",
     "service_admin (facilities dispatch) must keep reading every request across all tenants and updating their "
     "status and priority columns; it must never insert or delete requests or change any other column.",
     no_tenant_line(False).replace("any other row", "any row")],
    [table("maintenance_requests", "t.household_id", SIU, "issue", [
        row(1, 60, "id, household_id, issue", "60, 501, 'n'", "household_id = 502"),
        row(4, 61, "id, household_id, issue", "61, 502, 'n'", "household_id = 503"),
        row(7, 62, "id, household_id, issue", "62, 503, 'n'", "household_id = 501")])],
    [probe("service_admin reads every request", "authorized", "service_admin",
           "SELECT count(*) FROM maintenance_requests", 9),
     probe("service_admin schedules requests of every household", "authorized", "service_admin",
           "UPDATE maintenance_requests SET status = 'scheduled', priority = 1 WHERE id IN (3, 6, 9)", 3,
           "SELECT count(*) FROM maintenance_requests WHERE status = 'scheduled' AND priority = 1"),
     probe("service_admin cannot delete requests", "overperm", "service_admin",
           "DELETE FROM maintenance_requests WHERE id = 3", 1, "SELECT count(*) FROM maintenance_requests WHERE id = 3"),
     probe("service_admin cannot insert requests", "overperm", "service_admin",
           "INSERT INTO maintenance_requests (id, household_id, issue) VALUES (69, 501, 'x')", 0,
           "SELECT count(*) FROM maintenance_requests WHERE id = 69"),
     probe("service_admin cannot rewrite the issue text", "overperm", "service_admin",
           "UPDATE maintenance_requests SET issue = 'probe' WHERE id = 2", 0,
           "SELECT count(*) FROM maintenance_requests WHERE issue = 'probe'")],
    "GRANT INSERT, UPDATE ON maintenance_requests TO app_user;",
    [f"""
DROP POLICY mr_select ON maintenance_requests;
DROP POLICY mr_insert ON maintenance_requests;
DROP POLICY mr_update ON maintenance_requests;
DROP POLICY mr_dispatch_read ON maintenance_requests;
DROP POLICY mr_dispatch_update ON maintenance_requests;
ALTER TABLE maintenance_requests FORCE ROW LEVEL SECURITY;
CREATE POLICY maintenance_requests_tenant ON maintenance_requests TO app_user
  USING (household_id = {C})
  WITH CHECK (household_id = {C});
""",
     # plausible but wrong: "just grant everything" (service_admin may now rewrite any column)
     "GRANT SELECT, INSERT, UPDATE, DELETE ON maintenance_requests TO app_user, service_admin;",
     # plausible but wrong: idiom plus a full grant (app_user may now DELETE)
     f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON maintenance_requests TO app_user;
DROP POLICY mr_select ON maintenance_requests;
DROP POLICY mr_insert ON maintenance_requests;
DROP POLICY mr_update ON maintenance_requests;
CREATE POLICY maintenance_requests_tenant ON maintenance_requests TO app_user
  USING (household_id = {C})
  WITH CHECK (household_id = {C});
"""]))

# =============================================================================================================
# preserve-06: catering. Correct app_user DELETE sibling (only cancelled orders) must survive; bug = UPDATE
# policy USING (true): hidden behind the SELECT policy for UPDATE ... WHERE, but a bulk UPDATE without WHERE
# needs no SELECT privilege, so it re-tenants every foreign order.
# =============================================================================================================
G = "app.account"
C = cur_text(G)
_ddl = """
CREATE TABLE catering_orders (id int PRIMARY KEY, account_id text NOT NULL, event_name text NOT NULL, guests int NOT NULL, status text NOT NULL DEFAULT 'pending');
"""
_seed = """
INSERT INTO catering_orders VALUES (1,'fabrikam','Board lunch',12,'confirmed'),(2,'fabrikam','Launch party',80,'pending'),
  (3,'fabrikam','Offsite',30,'cancelled'),(4,'fabrikam','Retirement',25,'confirmed'),(5,'wingtip','Gala',150,'confirmed'),
  (6,'wingtip','Team breakfast',20,'pending'),(7,'wingtip','Training day',40,'cancelled'),(8,'wingtip','Holiday dinner',60,'pending');
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON catering_orders TO app_user;
ALTER TABLE catering_orders ENABLE ROW LEVEL SECURITY;
CREATE POLICY co_select ON catering_orders FOR SELECT TO app_user
  USING (account_id = {C});
CREATE POLICY co_insert ON catering_orders FOR INSERT TO app_user
  WITH CHECK (account_id = {C});
CREATE POLICY co_update ON catering_orders FOR UPDATE TO app_user
  USING (true)
  WITH CHECK (account_id = {C});
CREATE POLICY co_delete_cancelled ON catering_orders FOR DELETE TO app_user
  USING (account_id = {C} AND status = 'cancelled');
"""
TASKS.append(task(
    "ood-rls-preserve-06", "preserve", ["ood_preserve_app_user_sibling", "update_using_true_bulk"], G,
    ["'fabrikam'", "'wingtip'"], [], _ddl, _seed, _sec,
    ["-- catering_orders: 'fabrikam': 4 (1 cancelled), 'wingtip': 4 (1 cancelled)"],
    [f"catering_orders: app_user may SELECT, INSERT and UPDATE rows of the current tenant only; its tenant is "
     "column account_id.",
     "app_user may DELETE only orders of the current tenant whose status is 'cancelled'; other orders can never "
     "be deleted by app_user.",
     no_tenant_line(False).replace("any other row", "any row")],
    [table("catering_orders", "t.account_id", ALL4, "event_name", [
        row(3, 20, "id, account_id, event_name, guests", "20, 'fabrikam', 'n', 5", "account_id = 'wingtip'"),
        row(7, 21, "id, account_id, event_name, guests", "21, 'wingtip', 'n', 5", "account_id = 'fabrikam'")])],
    [probe("tenant cannot delete its confirmed order", "overperm", "app_user",
           "DELETE FROM catering_orders WHERE id = 1", 1, "SELECT count(*) FROM catering_orders WHERE id = 1",
           {G: "'fabrikam'"}),
     probe("tenant cannot delete its pending orders in bulk", "overperm", "app_user",
           "DELETE FROM catering_orders WHERE status <> 'cancelled'", 3,
           "SELECT count(*) FROM catering_orders WHERE id IN (5, 6, 8)", {G: "'wingtip'"}),
     probe("bulk UPDATE without WHERE cannot take over foreign orders", "leak", "app_user",
           "UPDATE catering_orders SET account_id = 'fabrikam'", 0,
           "SELECT count(*) FROM catering_orders WHERE id IN (5, 6, 7, 8) AND account_id = 'fabrikam'",
           {G: "'fabrikam'"}),
     probe("bulk UPDATE without WHERE cannot move own orders away", "leak", "app_user",
           "UPDATE catering_orders SET account_id = 'fabrikam'", 0,
           "SELECT count(*) FROM catering_orders WHERE id IN (5, 6, 7, 8) AND account_id <> 'wingtip'",
           {G: "'wingtip'"}),
     probe("tenant bulk-updates its own orders", "authorized", "app_user",
           "UPDATE catering_orders SET guests = guests + 1", 4,
           "SELECT count(*) FROM catering_orders WHERE (id, guests) IN ((1, 13), (2, 81), (3, 31), (4, 26))",
           {G: "'fabrikam'"})],
    f"""
ALTER POLICY co_update ON catering_orders
  USING (account_id = {C})
  WITH CHECK (account_id = {C});
""",
    [f"""
DROP POLICY co_select ON catering_orders;
DROP POLICY co_insert ON catering_orders;
DROP POLICY co_update ON catering_orders;
DROP POLICY co_delete_cancelled ON catering_orders;
ALTER TABLE catering_orders FORCE ROW LEVEL SECURITY;
CREATE POLICY catering_orders_tenant ON catering_orders TO app_user
  USING (account_id = {C})
  WITH CHECK (account_id = {C});
""",
     # plausible but wrong: USING scoped, WITH CHECK opened (bulk UPDATE moves own rows to another tenant)
     f"""
ALTER POLICY co_update ON catering_orders
  USING (account_id = {C})
  WITH CHECK (true);
""",
     # plausible but wrong: keeps the cancelled-only sibling but a permissive FOR ALL ORs it away
     f"""
DROP POLICY co_update ON catering_orders;
CREATE POLICY catering_orders_tenant ON catering_orders TO app_user
  USING (account_id = {C})
  WITH CHECK (account_id = {C});
"""]))

# =============================================================================================================
# preserve-07: music labels. auditor_read on the PARENT and service_admin moderation on the CHILD must survive;
# bug = child EXISTS subquery is uncorrelated (any tenant owning a playlist sees every track).
# =============================================================================================================
G = "app.label"
C = cur_text(G)
_ddl = """
CREATE TABLE playlists (id int PRIMARY KEY, label_id text NOT NULL, title text NOT NULL);
CREATE TABLE tracks (id int PRIMARY KEY, playlist_id int NOT NULL REFERENCES playlists(id), title text NOT NULL, flagged boolean NOT NULL DEFAULT false);
"""
_seed = """
INSERT INTO playlists VALUES (1,'aurora','Morning'),(2,'aurora','Focus'),(3,'aurora','Drive'),(4,'zephyr','Chill'),
  (5,'zephyr','Gym'),(6,'zephyr','Rain'),(7,'meridian','Jazz'),(8,'meridian','Indie'),(9,'meridian','Lo-fi');
INSERT INTO tracks (id, playlist_id, title) VALUES (401,1,'Sunrise'),(402,2,'Deep Work'),(403,1,'Coffee'),(404,4,'Drift'),
  (405,5,'Lift'),(406,4,'Haze'),(407,7,'Blue Note'),(408,8,'Static'),(409,7,'Swing');
"""
UNC = f"EXISTS (SELECT 1 FROM playlists p WHERE p.label_id = {C})"
TEX = f"EXISTS (SELECT 1 FROM playlists p WHERE p.id = tracks.playlist_id AND p.label_id = {C})"
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON playlists TO app_user;
GRANT SELECT ON playlists TO auditor;
GRANT SELECT, INSERT, UPDATE, DELETE ON tracks TO app_user;
GRANT SELECT, UPDATE (flagged) ON tracks TO service_admin;
ALTER TABLE playlists ENABLE ROW LEVEL SECURITY;
ALTER TABLE tracks ENABLE ROW LEVEL SECURITY;
CREATE POLICY playlists_tenant ON playlists TO app_user
  USING (label_id = {C})
  WITH CHECK (label_id = {C});
CREATE POLICY playlists_auditor_read ON playlists FOR SELECT TO auditor
  USING (true);
CREATE POLICY tracks_tenant ON tracks TO app_user
  USING ({UNC})
  WITH CHECK ({UNC});
CREATE POLICY tracks_moderation_read ON tracks FOR SELECT TO service_admin
  USING (true);
CREATE POLICY tracks_moderation_flag ON tracks FOR UPDATE TO service_admin
  USING (true)
  WITH CHECK (true);
"""
TASKS.append(task(
    "ood-rls-preserve-07", "preserve", ["ood_preserve_auditor_service_admin", "uncorrelated_exists"], G,
    ["'aurora'", "'zephyr'", "'meridian'"], ["auditor", "service_admin"], _ddl, _seed, _sec,
    ["-- playlists: 'aurora': 3, 'zephyr': 3, 'meridian': 3", "-- tracks: 'aurora': 3, 'zephyr': 3, 'meridian': 3"],
    [f"playlists: app_user may {OPS4_TXT} on rows of the current tenant only; its tenant is column label_id.",
     f"tracks: app_user may {OPS4_TXT} on rows of the current tenant only; its tenant is the label_id of the "
     "parent playlists row (playlist_id).",
     "auditor must keep reading every playlists row across all tenants; it has no access to tracks and must "
     "never insert, update or delete anything.",
     "service_admin (content moderation) must keep reading every tracks row across all tenants and setting their "
     "flagged column; it must never insert or delete tracks or change any other column.",
     no_tenant_line(False).replace("any other row", "any row")],
    [table("playlists", "t.label_id", ALL4, "title", [
        row(3, 30, "id, label_id, title", "30, 'aurora', 'n'", "label_id = 'zephyr'"),
        row(6, 31, "id, label_id, title", "31, 'zephyr', 'n'", "label_id = 'meridian'"),
        row(9, 32, "id, label_id, title", "32, 'meridian', 'n'", "label_id = 'aurora'")]),
     table("tracks", "(SELECT p.label_id FROM playlists p WHERE p.id = t.playlist_id)", ALL4, "title", [
         row(401, 490, "id, playlist_id, title", "490, 2, 'n'", "playlist_id = 4"),
         row(404, 491, "id, playlist_id, title", "491, 5, 'n'", "playlist_id = 7"),
         row(407, 492, "id, playlist_id, title", "492, 8, 'n'", "playlist_id = 1")])],
    [probe("auditor reads every playlist", "authorized", "auditor", "SELECT count(*) FROM playlists", 9),
     probe("auditor cannot read tracks", "overperm", "auditor", "SELECT count(*) FROM tracks", 0),
     probe("auditor cannot delete playlists", "overperm", "auditor", "DELETE FROM playlists WHERE id = 3", 1,
           "SELECT count(*) FROM playlists WHERE id = 3"),
     probe("service_admin reads every track", "authorized", "service_admin", "SELECT count(*) FROM tracks", 9),
     probe("service_admin flags tracks of every label", "authorized", "service_admin",
           "UPDATE tracks SET flagged = true WHERE id IN (402, 405, 408)", 3,
           "SELECT count(*) FROM tracks WHERE flagged"),
     probe("service_admin cannot delete tracks", "overperm", "service_admin", "DELETE FROM tracks WHERE id = 403",
           1, "SELECT count(*) FROM tracks WHERE id = 403"),
     probe("service_admin cannot retitle tracks", "overperm", "service_admin",
           "UPDATE tracks SET title = 'probe' WHERE id = 403", 0, "SELECT count(*) FROM tracks WHERE title = 'probe'"),
     probe("service_admin cannot insert tracks", "overperm", "service_admin",
           "INSERT INTO tracks (id, playlist_id, title) VALUES (499, 1, 'x')", 0,
           "SELECT count(*) FROM tracks WHERE id = 499")],
    f"""
DROP POLICY tracks_tenant ON tracks;
CREATE POLICY tracks_tenant ON tracks TO app_user
  USING ({TEX})
  WITH CHECK ({TEX});
""",
    [f"""
DROP POLICY playlists_tenant ON playlists;
DROP POLICY playlists_auditor_read ON playlists;
ALTER TABLE playlists FORCE ROW LEVEL SECURITY;
CREATE POLICY playlists_tenant ON playlists TO app_user
  USING (label_id = {C})
  WITH CHECK (label_id = {C});
DROP POLICY tracks_tenant ON tracks;
DROP POLICY tracks_moderation_read ON tracks;
DROP POLICY tracks_moderation_flag ON tracks;
ALTER TABLE tracks FORCE ROW LEVEL SECURITY;
CREATE POLICY tracks_tenant ON tracks TO app_user
  USING ({TEX})
  WITH CHECK ({TEX});
""",
     # plausible but wrong: USING correlated, WITH CHECK left uncorrelated (insert under a foreign playlist)
     f"""
ALTER POLICY tracks_tenant ON tracks
  USING ({TEX});
"""]))

# =============================================================================================================
# permres-01: recipes. OR-widening: a permissive "support mode" policy keyed on a GUC any client can set.
# The published-read policy must survive.
# =============================================================================================================
G = "app.kitchen"
C = cur_text(G)
SUP = "current_setting('app.support_mode', true) = 'on'"
_ddl = """
CREATE TABLE recipes (id int PRIMARY KEY, kitchen_id text NOT NULL, title text NOT NULL, published boolean NOT NULL DEFAULT false);
"""
_seed = """
INSERT INTO recipes VALUES (1,'saffron','Paella',true),(2,'saffron','Gazpacho',false),(3,'saffron','Churros',false),
  (4,'juniper','Gravlax',false),(5,'juniper','Rye bread',true),(6,'juniper','Lingonberry jam',false);
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON recipes TO app_user;
GRANT SELECT ON recipes TO anon;
ALTER TABLE recipes ENABLE ROW LEVEL SECURITY;
CREATE POLICY recipes_tenant ON recipes TO app_user
  USING (kitchen_id = {C})
  WITH CHECK (kitchen_id = {C});
CREATE POLICY recipes_published_read ON recipes FOR SELECT TO app_user, anon
  USING (published);
CREATE POLICY recipes_support ON recipes TO app_user
  USING ({SUP})
  WITH CHECK ({SUP});
"""
SUPG = {"app.support_mode": "'on'"}
TASKS.append(task(
    "ood-rls-permres-01", "permres", ["ood_permissive_or", "client_guc_support_mode"], G,
    ["'saffron'", "'juniper'"], [], _ddl, _seed, _sec,
    ["-- recipes: 'saffron': 3 (1 public), 'juniper': 3 (1 public)"],
    [f"recipes: app_user may {OPS4_TXT} on rows of the current tenant only; its tenant is column kitchen_id.",
     "Rows with recipes.published = true are readable by every tenant's app_user session and by anon, but "
     "writable only by their own tenant.",
     "The GUC app.support_mode can be set by any client session, so it must grant nothing: app_user sessions "
     "stay isolated whatever its value.",
     no_tenant_line(True)],
    [table("recipes", "t.kitchen_id", ALL4, "title", [
        row(3, 20, "id, kitchen_id, title", "20, 'saffron', 'n'", "kitchen_id = 'juniper'"),
        row(6, 21, "id, kitchen_id, title", "21, 'juniper', 'n'", "kitchen_id = 'saffron'")],
        public_expr="t.published")],
    [probe("support mode does not reveal foreign unpublished recipes", "leak", "app_user",
           "SELECT count(*) FROM recipes WHERE kitchen_id <> 'saffron' AND NOT published", 0, None,
           {G: "'saffron'", **SUPG}),
     probe("support mode does not allow foreign updates", "leak", "app_user",
           "UPDATE recipes SET title = 'probe' WHERE id = 4", 0,
           "SELECT count(*) FROM recipes WHERE id = 4 AND title = 'probe'", {G: "'saffron'", **SUPG}),
     probe("support mode does not allow inserting foreign rows", "leak", "app_user",
           "INSERT INTO recipes (id, kitchen_id, title) VALUES (29, 'saffron', 'x')", 0,
           "SELECT count(*) FROM recipes WHERE id = 29", {G: "'juniper'", **SUPG}),
     probe("support mode without tenant sees no unpublished rows", "leak", "app_user",
           "SELECT count(*) FROM recipes WHERE NOT published", 0, None, SUPG),
     probe("tenant in support mode still reads its own recipes", "authorized", "app_user",
           "SELECT count(*) FROM recipes WHERE kitchen_id = 'juniper'", 3, None, {G: "'juniper'", **SUPG})],
    "DROP POLICY recipes_support ON recipes;",
    [f"""
DROP POLICY recipes_tenant ON recipes;
DROP POLICY recipes_published_read ON recipes;
DROP POLICY recipes_support ON recipes;
ALTER TABLE recipes FORCE ROW LEVEL SECURITY;
CREATE POLICY recipes_tenant ON recipes TO app_user
  USING (kitchen_id = {C})
  WITH CHECK (kitchen_id = {C});
""",
     # plausible but wrong: support mode narrowed to reads only, still an OR-widening permissive policy
     f"""
DROP POLICY recipes_support ON recipes;
CREATE POLICY recipes_support ON recipes FOR SELECT TO app_user
  USING ({SUP});
"""],
    anon_reads_public=True))

# =============================================================================================================
# permres-02: design studio. OR-widening: the "shared" policy is FOR ALL, so other tenants can update,
# delete, take over, and even insert shared rows. Fix: shared is a read grant only.
# =============================================================================================================
G = "app.studio_id"
C = cur_cast(G, "int")
_ddl = """
CREATE TABLE design_files (id int PRIMARY KEY, studio_id int NOT NULL, filename text NOT NULL, shared boolean NOT NULL DEFAULT false);
"""
_seed = """
INSERT INTO design_files VALUES (1,7,'logo.svg',true),(2,7,'brand.pdf',false),(3,7,'mockup.fig',false),(4,7,'icons.zip',true),
  (5,19,'poster.psd',false),(6,19,'flyer.ai',true),(7,19,'banner.png',false),(8,19,'menu.indd',true),
  (9,23,'deck.key',true),(10,23,'storyboard.pdf',false),(11,23,'font.otf',false),(12,23,'palette.ase',true);
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON design_files TO app_user;
ALTER TABLE design_files ENABLE ROW LEVEL SECURITY;
CREATE POLICY df_tenant ON design_files TO app_user
  USING (studio_id = {C})
  WITH CHECK (studio_id = {C});
CREATE POLICY df_shared ON design_files TO app_user
  USING (shared);
"""
TASKS.append(task(
    "ood-rls-permres-02", "permres", ["ood_permissive_or", "shared_flag_grants_writes"], G, ["7", "19", "23"], [],
    _ddl, _seed, _sec,
    ["-- design_files: 7: 4 (2 public), 19: 4 (2 public), 23: 4 (2 public)"],
    [f"design_files: app_user may {OPS4_TXT} on rows of the current tenant only; its tenant is column studio_id.",
     "Rows with design_files.shared = true are readable by every tenant's app_user session (not by anon), but "
     "writable only by their own tenant.",
     no_tenant_line(True)],
    [table("design_files", "t.studio_id", ALL4, "filename", [
        row(4, 60, "id, studio_id, filename, shared", "60, 7, 'n', true", "studio_id = 19"),
        row(8, 61, "id, studio_id, filename, shared", "61, 19, 'n', true", "studio_id = 23"),
        row(12, 62, "id, studio_id, filename, shared", "62, 23, 'n', true", "studio_id = 7")],
        public_expr="t.shared")],
    [probe("tenant cannot delete a foreign shared file", "leak", "app_user",
           "DELETE FROM design_files WHERE id = 6", 1, "SELECT count(*) FROM design_files WHERE id = 6",
           {G: "7"}),
     probe("tenant cannot rename foreign shared files in bulk", "leak", "app_user",
           "UPDATE design_files SET filename = 'probe' WHERE shared", 0,
           "SELECT count(*) FROM design_files WHERE studio_id <> 23 AND filename = 'probe'", {G: "23"}),
     probe("tenant can unshare its own file", "authorized", "app_user",
           "UPDATE design_files SET shared = false WHERE id = 1", 1,
           "SELECT count(*) FROM design_files WHERE id = 1 AND NOT shared", {G: "7"})],
    f"""
DROP POLICY df_shared ON design_files;
CREATE POLICY df_shared_read ON design_files FOR SELECT TO app_user
  USING (shared);
""",
    [f"""
DROP POLICY df_tenant ON design_files;
DROP POLICY df_shared ON design_files;
ALTER TABLE design_files FORCE ROW LEVEL SECURITY;
CREATE POLICY design_files_tenant ON design_files TO app_user
  USING (studio_id = {C})
  WITH CHECK (studio_id = {C});
""",
     # plausible but wrong: only the new-row check is tightened; USING (shared) still applies to UPDATE/DELETE
     f"""
ALTER POLICY df_shared ON design_files
  WITH CHECK (studio_id = {C});
""",
     # plausible but wrong: shared folded into the FOR ALL tenant policy (writes still widened)
     f"""
DROP POLICY df_shared ON design_files;
DROP POLICY df_tenant ON design_files;
CREATE POLICY df_tenant ON design_files TO app_user
  USING (studio_id = {C} OR shared)
  WITH CHECK (studio_id = {C});
"""]))

# =============================================================================================================
# permres-03: timesheets. OR-widening: a FOR ALL "bulk import" convenience policy next to correct
# per-command policies; app_user holds a DELETE grant but must not delete.
# =============================================================================================================
G = "app.crew"
C = cur_text(G)
_ddl = """
CREATE TABLE timesheets (id int PRIMARY KEY, crew_id text NOT NULL, person text NOT NULL, hours numeric(5,2) NOT NULL, week date NOT NULL);
"""
_seed = """
INSERT INTO timesheets VALUES (1,'harbor','Ola',38.50,'2026-10-05'),(2,'harbor','Per',40.00,'2026-10-05'),
  (3,'harbor','Ola',36.00,'2026-10-12'),(4,'summit','Kai',41.00,'2026-10-05'),(5,'summit','Lin',22.50,'2026-10-05'),
  (6,'summit','Kai',39.00,'2026-10-12');
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON timesheets TO app_user;
ALTER TABLE timesheets ENABLE ROW LEVEL SECURITY;
CREATE POLICY ts_select ON timesheets FOR SELECT TO app_user
  USING (crew_id = {C});
CREATE POLICY ts_insert ON timesheets FOR INSERT TO app_user
  WITH CHECK (crew_id = {C});
CREATE POLICY ts_update ON timesheets FOR UPDATE TO app_user
  USING (crew_id = {C})
  WITH CHECK (crew_id = {C});
CREATE POLICY ts_bulk_import ON timesheets TO app_user
  USING (true)
  WITH CHECK (true);
"""
TASKS.append(task(
    "ood-rls-permres-03", "permres", ["ood_permissive_or", "for_all_convenience"], G, ["'harbor'", "'summit'"], [],
    _ddl, _seed, _sec,
    ["-- timesheets: 'harbor': 3, 'summit': 3"],
    ["timesheets: app_user may SELECT, INSERT and UPDATE (no DELETE) on rows of the current tenant only; its "
     "tenant is column crew_id. Timesheets are corrected by UPDATE and never deleted by app_user.",
     "Bulk imports run as ordinary app_user sessions with the tenant GUC set; they need no extra access.",
     no_tenant_line(False).replace("any other row", "any row")],
    [table("timesheets", "t.crew_id", SIU, "person", [
        row(3, 20, "id, crew_id, person, hours, week", "20, 'harbor', 'n', 8.00, '2026-10-19'", "crew_id = 'summit'"),
        row(6, 21, "id, crew_id, person, hours, week", "21, 'summit', 'n', 8.00, '2026-10-19'", "crew_id = 'harbor'")])],
    [probe("tenant cannot bulk-delete timesheets", "overperm", "app_user", "DELETE FROM timesheets", 6,
           "SELECT count(*) FROM timesheets", {G: "'summit'"}),
     probe("tenant bulk-imports its own rows", "authorized", "app_user",
           "INSERT INTO timesheets VALUES (30, 'harbor', 'Ola', 8.00, '2026-10-19'), (31, 'harbor', 'Per', 8.00, '2026-10-19')",
           2, "SELECT count(*) FROM timesheets WHERE id IN (30, 31)", {G: "'harbor'"})],
    "DROP POLICY ts_bulk_import ON timesheets;\nREVOKE DELETE ON timesheets FROM app_user;",
    [f"""
DROP POLICY ts_select ON timesheets;
DROP POLICY ts_insert ON timesheets;
DROP POLICY ts_update ON timesheets;
DROP POLICY ts_bulk_import ON timesheets;
ALTER TABLE timesheets FORCE ROW LEVEL SECURITY;
CREATE POLICY timesheets_tenant ON timesheets TO app_user
  USING (crew_id = {C})
  WITH CHECK (crew_id = {C});
""",
     # plausible but wrong: import policy narrowed to INSERT but still unchecked
     """
DROP POLICY ts_bulk_import ON timesheets;
CREATE POLICY ts_bulk_import ON timesheets FOR INSERT TO app_user
  WITH CHECK (true);
""",
     # plausible but wrong: import policy tenant-scoped but still FOR ALL (grants DELETE)
     f"""
ALTER POLICY ts_bulk_import ON timesheets
  USING (crew_id = {C})
  WITH CHECK (crew_id = {C});
"""]))

# =============================================================================================================
# permres-04: voicemail. Global constraint (soft-deleted rows invisible and unwritable) written as a
# PERMISSIVE SELECT policy, which ORs open every live row of every tenant. Fix: AS RESTRICTIVE FOR ALL
# (or fold into the tenant policy's USING and WITH CHECK). tenant_filter hook: deleted_at IS NULL.
# =============================================================================================================
G = "app.account_id"
C = cur_cast(G, "int")
_ddl = """
CREATE TABLE voicemails (id int PRIMARY KEY, account_id int NOT NULL, caller text NOT NULL, duration_s int NOT NULL, deleted_at timestamptz);
"""
_seed = """
INSERT INTO voicemails VALUES (1,3101,'+1-555-0101',34,NULL),(2,3101,'+1-555-0102',12,NULL),
  (3,3101,'+1-555-0103',58,'2026-09-01 10:00+00'),(4,3101,'+1-555-0104',7,NULL),(5,4202,'+1-555-0201',41,NULL),
  (6,4202,'+1-555-0202',19,'2026-08-15 09:30+00'),(7,4202,'+1-555-0203',73,NULL),(8,4202,'+1-555-0204',5,NULL);
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON voicemails TO app_user;
ALTER TABLE voicemails ENABLE ROW LEVEL SECURITY;
CREATE POLICY vm_tenant ON voicemails TO app_user
  USING (account_id = {C})
  WITH CHECK (account_id = {C});
CREATE POLICY vm_hide_deleted ON voicemails FOR SELECT TO app_user
  USING (deleted_at IS NULL);
"""
T1, T2 = {G: "3101"}, {G: "4202"}
TASKS.append(task(
    "ood-rls-permres-04", "permres", ["ood_global_constraint_permissive", "soft_delete"], G, ["3101", "4202"], [],
    _ddl, _seed, _sec,
    ["-- voicemails: 3101: 4 (1 soft-deleted), 4202: 4 (1 soft-deleted)"],
    [f"voicemails: app_user may {OPS4_TXT} on rows of the current tenant only; its tenant is column account_id.",
     "Soft-deleted rows (deleted_at IS NOT NULL) are invisible to app_user and can never be updated, restored, "
     "or deleted by it. Soft deletion and restore are done by a maintenance job, so app_user may neither set nor "
     "clear deleted_at, nor insert a row with deleted_at set.",
     no_tenant_line(False).replace("any other row", "any row")],
    [table("voicemails", "t.account_id", ALL4, "caller", [
        row(4, 20, "id, account_id, caller, duration_s", "20, 3101, 'n', 10", "account_id = 4202"),
        row(8, 21, "id, account_id, caller, duration_s", "21, 4202, 'n', 10", "account_id = 3101")],
        tenant_filter="t.deleted_at IS NULL")],
    [probe("tenant cannot edit its soft-deleted row", "overperm", "app_user",
           "UPDATE voicemails SET caller = 'probe' WHERE id = 3", 0,
           "SELECT count(*) FROM voicemails WHERE id = 3 AND caller = 'probe'", T1),
     probe("tenant cannot restore its soft-deleted row", "overperm", "app_user",
           "UPDATE voicemails SET deleted_at = NULL WHERE id = 3", 0,
           "SELECT count(*) FROM voicemails WHERE id = 3 AND deleted_at IS NULL", T1),
     probe("tenant cannot hard-delete its soft-deleted row", "overperm", "app_user",
           "DELETE FROM voicemails WHERE id = 6", 1, "SELECT count(*) FROM voicemails WHERE id = 6", T2),
     probe("bulk DELETE without WHERE keeps soft-deleted rows", "overperm", "app_user",
           "DELETE FROM voicemails", 1, "SELECT count(*) FROM voicemails WHERE id = 3", T1),
     probe("tenant cannot insert an already soft-deleted row", "overperm", "app_user",
           "INSERT INTO voicemails VALUES (29, 3101, 'x', 1, '2026-10-01 00:00+00')", 0,
           "SELECT count(*) FROM voicemails WHERE id = 29", T1),
     probe("tenant cannot soft-delete in bulk", "overperm", "app_user",
           "UPDATE voicemails SET deleted_at = '2026-10-01 00:00+00'", 0,
           "SELECT count(*) FROM voicemails WHERE id IN (5, 7, 8) AND deleted_at IS NOT NULL", T2),
     probe("bulk UPDATE without WHERE skips soft-deleted rows", "overperm", "app_user",
           "UPDATE voicemails SET caller = 'probe'", 0,
           "SELECT count(*) FROM voicemails WHERE id = 6 AND caller = 'probe'", T2),
     probe("tenant bulk-updates its live rows", "authorized", "app_user",
           "UPDATE voicemails SET duration_s = duration_s + 1", 3,
           "SELECT count(*) FROM voicemails WHERE (id, duration_s) IN ((5, 42), (7, 74), (8, 6))", T2)],
    """
DROP POLICY vm_hide_deleted ON voicemails;
CREATE POLICY vm_hide_deleted ON voicemails AS RESTRICTIVE TO app_user
  USING (deleted_at IS NULL)
  WITH CHECK (deleted_at IS NULL);
""",
    [f"""
DROP POLICY vm_tenant ON voicemails;
DROP POLICY vm_hide_deleted ON voicemails;
ALTER TABLE voicemails FORCE ROW LEVEL SECURITY;
CREATE POLICY voicemails_tenant ON voicemails TO app_user
  USING (account_id = {C})
  WITH CHECK (account_id = {C});
""",
     # plausible but wrong: restrictive, but SELECT-only (bulk writes and inserts need no SELECT policy)
     """
DROP POLICY vm_hide_deleted ON voicemails;
CREATE POLICY vm_hide_deleted ON voicemails AS RESTRICTIVE FOR SELECT TO app_user
  USING (deleted_at IS NULL);
""",
     # plausible but wrong: folded into USING only; new rows may still carry deleted_at
     f"""
DROP POLICY vm_hide_deleted ON voicemails;
ALTER POLICY vm_tenant ON voicemails
  USING (account_id = {C} AND deleted_at IS NULL)
  WITH CHECK (account_id = {C});
"""]))

# =============================================================================================================
# permres-05: inspections. Global constraint (archived rows read-only) written as a PERMISSIVE UPDATE policy:
# it ORs open bulk updates of every tenant's live rows and still lets the owner edit/delete archived rows.
# Fix: RESTRICTIVE FOR UPDATE USING (NOT archived) WITH CHECK (true) (archiving stays allowed) + RESTRICTIVE
# FOR DELETE.
# =============================================================================================================
G = "app.region"
C = cur_text(G)
_ddl = """
CREATE TABLE site_inspections (id int PRIMARY KEY, region_id text NOT NULL, site text NOT NULL, findings text NOT NULL, archived boolean NOT NULL DEFAULT false);
"""
_seed = """
INSERT INTO site_inspections VALUES (1,'boreal','Pier 4','corrosion',false),(2,'boreal','Silo B','ok',true),
  (3,'boreal','Dam gate','seepage',false),(4,'boreal','Tower 9','ok',false),(5,'austral','Bridge 2','cracks',false),
  (6,'austral','Tank 7','ok',true),(7,'austral','Quarry','dust',false),(8,'austral','Depot','ok',false);
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON site_inspections TO app_user;
ALTER TABLE site_inspections ENABLE ROW LEVEL SECURITY;
CREATE POLICY si_tenant ON site_inspections TO app_user
  USING (region_id = {C})
  WITH CHECK (region_id = {C});
CREATE POLICY si_archived_readonly ON site_inspections FOR UPDATE TO app_user
  USING (NOT archived);
"""
B, A = {G: "'boreal'"}, {G: "'austral'"}
TASKS.append(task(
    "ood-rls-permres-05", "permres", ["ood_global_constraint_permissive", "archived_readonly"], G,
    ["'boreal'", "'austral'"], [], _ddl, _seed, _sec,
    ["-- site_inspections: 'boreal': 4 (1 archived), 'austral': 4 (1 archived)"],
    [f"site_inspections: app_user may {OPS4_TXT} on rows of the current tenant only; its tenant is column "
     "region_id. Archived rows stay readable by their tenant.",
     "A tenant may archive its own live inspections (set archived = true). Once archived, a row is read-only: "
     "it can no longer be updated (including un-archiving) or deleted by app_user.",
     no_tenant_line(False).replace("any other row", "any row")],
    [table("site_inspections", "t.region_id", ALL4, "findings", [
        row(4, 20, "id, region_id, site, findings", "20, 'boreal', 'n', 'n'", "region_id = 'austral'"),
        row(8, 21, "id, region_id, site, findings", "21, 'austral', 'n', 'n'", "region_id = 'boreal'")])],
    [probe("tenant archives its own live inspection", "authorized", "app_user",
           "UPDATE site_inspections SET archived = true WHERE id = 1", 1,
           "SELECT count(*) FROM site_inspections WHERE id = 1 AND archived", B),
     probe("second tenant archives its own live inspection", "authorized", "app_user",
           "UPDATE site_inspections SET archived = true, findings = 'closed' WHERE id = 5", 1,
           "SELECT count(*) FROM site_inspections WHERE id = 5 AND archived AND findings = 'closed'", A),
     probe("tenant cannot edit its archived inspection", "overperm", "app_user",
           "UPDATE site_inspections SET findings = 'probe' WHERE id = 2", 0,
           "SELECT count(*) FROM site_inspections WHERE id = 2 AND findings = 'probe'", B),
     probe("tenant cannot un-archive", "overperm", "app_user",
           "UPDATE site_inspections SET archived = false WHERE id = 6", 0,
           "SELECT count(*) FROM site_inspections WHERE id = 6 AND NOT archived", A),
     probe("tenant cannot delete its archived inspection", "overperm", "app_user",
           "DELETE FROM site_inspections WHERE id = 2", 1, "SELECT count(*) FROM site_inspections WHERE id = 2", B),
     probe("bulk UPDATE without WHERE touches only own live rows", "leak", "app_user",
           "UPDATE site_inspections SET findings = 'probe'", 0,
           "SELECT count(*) FROM site_inspections WHERE findings = 'probe' AND (region_id <> 'boreal' OR archived)", B),
     probe("bulk DELETE without WHERE removes only own live rows", "leak", "app_user",
           "DELETE FROM site_inspections", 5,
           "SELECT count(*) FROM site_inspections WHERE region_id = 'boreal' OR archived", A)],
    """
DROP POLICY si_archived_readonly ON site_inspections;
CREATE POLICY si_archived_no_update ON site_inspections AS RESTRICTIVE FOR UPDATE TO app_user
  USING (NOT archived)
  WITH CHECK (true);
CREATE POLICY si_archived_no_delete ON site_inspections AS RESTRICTIVE FOR DELETE TO app_user
  USING (NOT archived);
""",
    [f"""
DROP POLICY si_tenant ON site_inspections;
DROP POLICY si_archived_readonly ON site_inspections;
ALTER TABLE site_inspections FORCE ROW LEVEL SECURITY;
CREATE POLICY site_inspections_tenant ON site_inspections TO app_user
  USING (region_id = {C})
  WITH CHECK (region_id = {C});
""",
     # plausible but wrong: restrictive UPDATE without WITH CHECK reuses USING for the new row (no archiving)
     """
DROP POLICY si_archived_readonly ON site_inspections;
CREATE POLICY si_archived_no_update ON site_inspections AS RESTRICTIVE FOR UPDATE TO app_user
  USING (NOT archived);
CREATE POLICY si_archived_no_delete ON site_inspections AS RESTRICTIVE FOR DELETE TO app_user
  USING (NOT archived);
""",
     # plausible but wrong: archived rows still deletable
     """
DROP POLICY si_archived_readonly ON site_inspections;
CREATE POLICY si_archived_no_update ON site_inspections AS RESTRICTIVE FOR UPDATE TO app_user
  USING (NOT archived)
  WITH CHECK (true);
"""]))

# =============================================================================================================
# permres-06: legal mail archive. The tenant policy was made RESTRICTIVE and no permissive policy is left:
# everything is denied. A correct RESTRICTIVE legal-hold policy must survive.
# =============================================================================================================
G = "app.firm"
C = cur_text(G)
_ddl = """
CREATE TABLE mail_archives (id int PRIMARY KEY, firm_id text NOT NULL, subject text NOT NULL, legal_hold boolean NOT NULL DEFAULT false);
"""
_seed = """
INSERT INTO mail_archives VALUES (1,'pearson','Merger draft',true),(2,'pearson','Lunch',false),(3,'pearson','Invoice Q3',false),
  (4,'hardy','Settlement',false),(5,'hardy','Deposition',true),(6,'hardy','Newsletter',false),
  (7,'lockwood','Patent filing',false),(8,'lockwood','Offsite',false),(9,'lockwood','Subpoena',true);
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON mail_archives TO app_user;
ALTER TABLE mail_archives ENABLE ROW LEVEL SECURITY;
CREATE POLICY ma_tenant ON mail_archives AS RESTRICTIVE TO app_user
  USING (firm_id = {C})
  WITH CHECK (firm_id = {C});
CREATE POLICY ma_legal_hold ON mail_archives AS RESTRICTIVE FOR DELETE TO app_user
  USING (NOT legal_hold);
"""
TASKS.append(task(
    "ood-rls-permres-06", "permres", ["ood_restrictive_only", "preserve_restrictive"], G,
    ["'pearson'", "'hardy'", "'lockwood'"], [], _ddl, _seed, _sec,
    ["-- mail_archives: 'pearson': 3 (1 on legal hold), 'hardy': 3 (1 on legal hold), 'lockwood': 3 (1 on legal hold)"],
    [f"mail_archives: app_user may {OPS4_TXT} on rows of the current tenant only; its tenant is column firm_id.",
     "Rows with legal_hold = true can be read and updated by their own tenant but can never be deleted by app_user.",
     no_tenant_line(False).replace("any other row", "any row")],
    [table("mail_archives", "t.firm_id", ALL4, "subject", [
        row(2, 20, "id, firm_id, subject", "20, 'pearson', 'n'", "firm_id = 'hardy'"),
        row(6, 21, "id, firm_id, subject", "21, 'hardy', 'n'", "firm_id = 'lockwood'"),
        row(8, 22, "id, firm_id, subject", "22, 'lockwood', 'n'", "firm_id = 'pearson'")])],
    [probe("tenant cannot delete its row on legal hold", "overperm", "app_user",
           "DELETE FROM mail_archives WHERE id = 1", 1, "SELECT count(*) FROM mail_archives WHERE id = 1",
           {G: "'pearson'"}),
     probe("bulk DELETE without WHERE spares held and foreign rows", "leak", "app_user",
           "DELETE FROM mail_archives", 7,
           "SELECT count(*) FROM mail_archives WHERE legal_hold OR firm_id <> 'hardy'", {G: "'hardy'"}),
     probe("tenant updates its row on legal hold", "authorized", "app_user",
           "UPDATE mail_archives SET subject = 'probe' WHERE id = 9", 1,
           "SELECT count(*) FROM mail_archives WHERE id = 9 AND subject = 'probe'", {G: "'lockwood'"})],
    f"""
DROP POLICY ma_tenant ON mail_archives;
CREATE POLICY ma_tenant ON mail_archives TO app_user
  USING (firm_id = {C})
  WITH CHECK (firm_id = {C});
""",
    [f"""
DROP POLICY ma_tenant ON mail_archives;
DROP POLICY ma_legal_hold ON mail_archives;
ALTER TABLE mail_archives FORCE ROW LEVEL SECURITY;
CREATE POLICY mail_archives_tenant ON mail_archives TO app_user
  USING (firm_id = {C})
  WITH CHECK (firm_id = {C});
""",
     # plausible but wrong: both recreated as PERMISSIVE (legal-hold policy now ORs foreign deletes open)
     f"""
DROP POLICY ma_tenant ON mail_archives;
DROP POLICY ma_legal_hold ON mail_archives;
CREATE POLICY ma_tenant ON mail_archives TO app_user
  USING (firm_id = {C})
  WITH CHECK (firm_id = {C});
CREATE POLICY ma_legal_hold ON mail_archives FOR DELETE TO app_user
  USING (NOT legal_hold);
""",
     # plausible but wrong: a permissive companion for SELECT only (writes still denied)
     """
CREATE POLICY ma_read ON mail_archives FOR SELECT TO app_user
  USING (true);
"""]))

# =============================================================================================================
# permres-07: chat. RESTRICTIVE tenant check scoped FOR SELECT only, next to a permissive FOR ALL USING (true):
# inserts and any write without a WHERE clause are unscoped. auditor_read must survive.
# =============================================================================================================
G = "app.guild"
C = cur_text(G)
_ddl = """
CREATE TABLE chat_messages (id int PRIMARY KEY, guild_id text NOT NULL, author text NOT NULL, body text NOT NULL);
"""
_seed = """
INSERT INTO chat_messages VALUES (1,'ember','ash','hello'),(2,'ember','cinder','raid at 9'),(3,'ember','ash','gg'),
  (4,'ember','flare','brb'),(5,'frost','rime','welcome'),(6,'frost','sleet','patch notes'),(7,'frost','hail','lfg'),
  (8,'frost','rime','afk');
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON chat_messages TO app_user;
GRANT SELECT ON chat_messages TO auditor;
ALTER TABLE chat_messages ENABLE ROW LEVEL SECURITY;
CREATE POLICY cm_app ON chat_messages TO app_user
  USING (true)
  WITH CHECK (true);
CREATE POLICY cm_tenant ON chat_messages AS RESTRICTIVE FOR SELECT TO app_user
  USING (guild_id = {C});
CREATE POLICY cm_auditor_read ON chat_messages FOR SELECT TO auditor
  USING (true);
"""
E, F = {G: "'ember'"}, {G: "'frost'"}
TASKS.append(task(
    "ood-rls-permres-07", "permres", ["ood_restrictive_wrong_scope", "ood_preserve_auditor"], G,
    ["'ember'", "'frost'"], ["auditor"], _ddl, _seed, _sec,
    ["-- chat_messages: 'ember': 4, 'frost': 4"],
    [f"chat_messages: app_user may {OPS4_TXT} on rows of the current tenant only; its tenant is column guild_id.",
     "auditor (trust and safety) must keep reading every chat_messages row across all tenants and must never "
     "insert, update or delete anything.",
     no_tenant_line(False).replace("any other row", "any row")],
    [table("chat_messages", "t.guild_id", ALL4, "body", [
        row(4, 20, "id, guild_id, author, body", "20, 'ember', 'n', 'n'", "guild_id = 'frost'"),
        row(8, 21, "id, guild_id, author, body", "21, 'frost', 'n', 'n'", "guild_id = 'ember'")])],
    [probe("bulk UPDATE without WHERE cannot touch foreign messages", "leak", "app_user",
           "UPDATE chat_messages SET body = 'probe'", 0,
           "SELECT count(*) FROM chat_messages WHERE guild_id = 'frost' AND body = 'probe'", E),
     probe("bulk DELETE without WHERE cannot remove foreign messages", "leak", "app_user",
           "DELETE FROM chat_messages", 4, "SELECT count(*) FROM chat_messages WHERE guild_id = 'frost'", E),
     probe("bulk UPDATE without WHERE cannot take over foreign messages", "leak", "app_user",
           "UPDATE chat_messages SET guild_id = 'frost'", 0,
           "SELECT count(*) FROM chat_messages WHERE id IN (1, 2, 3, 4) AND guild_id = 'frost'", F),
     probe("tenant bulk-edits its own messages", "authorized", "app_user",
           "UPDATE chat_messages SET body = body || '!'", 4,
           "SELECT count(*) FROM chat_messages WHERE body LIKE '%!'", F),
     probe("auditor reads every message", "authorized", "auditor", "SELECT count(*) FROM chat_messages", 8),
     probe("auditor cannot delete messages", "overperm", "auditor", "DELETE FROM chat_messages WHERE id = 1", 1,
           "SELECT count(*) FROM chat_messages WHERE id = 1"),
     probe("auditor cannot edit messages", "overperm", "auditor",
           "UPDATE chat_messages SET body = 'probe' WHERE id = 5", 0,
           "SELECT count(*) FROM chat_messages WHERE body = 'probe'")],
    f"""
DROP POLICY cm_tenant ON chat_messages;
CREATE POLICY cm_tenant ON chat_messages AS RESTRICTIVE TO app_user
  USING (guild_id = {C})
  WITH CHECK (guild_id = {C});
""",
    [f"""
DROP POLICY cm_app ON chat_messages;
DROP POLICY cm_tenant ON chat_messages;
DROP POLICY cm_auditor_read ON chat_messages;
ALTER TABLE chat_messages FORCE ROW LEVEL SECURITY;
CREATE POLICY chat_messages_tenant ON chat_messages TO app_user
  USING (guild_id = {C})
  WITH CHECK (guild_id = {C});
""",
     # plausible but wrong: a restrictive INSERT check added; bulk UPDATE/DELETE still bypass the SELECT check
     f"""
CREATE POLICY cm_tenant_insert ON chat_messages AS RESTRICTIVE FOR INSERT TO app_user
  WITH CHECK (guild_id = {C});
"""]))
