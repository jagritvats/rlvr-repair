"""Hand-authored OOD RLS tasks, part B: owner / view / function escapes and write-path traps.

Nothing here is generated or randomized. Every task is outside tasks/gen/rls_gen.py: its domain, table names,
GUCs and tenants never appear there, and each bug is a real PostgreSQL behaviour the generator cannot produce:

  viewleak    a view owned by the superuser runs with its owner's rights and bypasses RLS on the base table
              (fix: ALTER VIEW .. SET (security_invoker = true); REVOKE is wrong, tenants must keep reading it)
  viewowner   the view and its table are owned by service_admin (no FORCE): FORCE or security_invoker both work
  forceowner  app_user owns the table, so it holds every privilege and bypasses RLS: FORCE is needed, and only
              per-command policies can keep owner-tenants away from writes they may not do
  definer     a SECURITY DEFINER search function (EXECUTE granted to PUBLIC by default) returns every tenant
  matview     materialized views ignore RLS: only privileges can protect them (PUBLIC grant trap)
  upsert      INSERT .. ON CONFLICT DO UPDATE needs UPDATE grant + UPDATE policy; the foreign-key conflict path
              must not modify or transfer another tenant's row
  usingcheck  UPDATE USING broader than WITH CHECK (shared-row takeover), or WITH CHECK not pinning the tenant
  fkattach    FK checks bypass RLS, so a child with its own tenant column can be attached to a foreign parent

All tasks are validated by scripts/check_tasks.py --module tasks.ood.rls_b (reference strict-passes, every
negative and the unpatched state fail). ALT_REFERENCES lists other correct patches that must also pass.
"""
from __future__ import annotations

from tasks.gen.rls_gen import owner_req

OUTPUT_LINE = (
    "Output: one line starting with 'Reasoning:' (at most 3 short sentences), then exactly one ```sql block "
    "with the complete patch applied on top of the current state. Allowed: DROP/CREATE/ALTER POLICY, "
    "ALTER TABLE ... ENABLE|FORCE ROW LEVEL SECURITY, ALTER VIEW ... SET (security_invoker = true), GRANT, "
    "REVOKE, CREATE FUNCTION (SECURITY INVOKER only). Not allowed: SECURITY DEFINER functions, creating or "
    "replacing views, transaction control."
)

ANON_STD = "anon must not read or write any row; app_user with no tenant set must see no tenant rows."
NO_CROSS = "A tenant must never create rows for, modify, delete, or move rows into another tenant."
RLS_STD = owner_req()   # frozen ood.jsonl carries OWNER_REQ_FROZEN (see tasks/gen/rls_gen.py)
KEEP_STD = "Do not change seed data, columns, roles, or table ownership."


def cur(guc: str, typ: str = "text") -> str:
    if typ == "text":
        return f"current_setting('{guc}', true)"
    return f"nullif(current_setting('{guc}', true), '')::{typ}"


def lit(v) -> str:
    return str(v) if isinstance(v, int) else f"'{v}'"


def render_prompt(guc: str, tenants: list, roles_extra: str, state: str, seed: list[str], reqs: list[str]) -> str:
    roles = f"Roles: app_user (application; current tenant from GUC {guc}, set per transaction), anon (unauthenticated)"
    roles += (", " + roles_extra) if roles_extra else ""
    req_txt = "\n".join(f"{i}. {r}" for i, r in enumerate(reqs, 1))
    return (
        "Repair the row-level security of this multi-tenant PostgreSQL schema so it meets the requirements.\n\n"
        f"{roles}. Tenants: {', '.join(lit(t) for t in tenants)}.\n\n"
        "Current state:\n```sql\n" + state.strip() + "\n```\n"
        "Seed rows per tenant:\n" + "\n".join(seed) + "\n\n"
        f"Requirements:\n{req_txt}\n\n" + OUTPUT_LINE
    )


def make(*, id: str, theme: str, bug_type: str, bugs: list[str], guc: str, tenants: list, ddl: str, seed_sql: str,
         security: str, seed: list[str], reqs: list[str], tables: list[dict], extra_probes: list[dict],
         reference: str, negatives: list[str], roles_extra: str = "", anon_reads_public: bool = False,
         force_rls: list[str] | None = None) -> dict:
    return {
        "id": id,
        "family": "rls",
        "bug_type": bug_type,
        "bugs": bugs,
        "template_id": f"ood:{theme}",
        "split": "ood",
        "prompt": render_prompt(guc, tenants, roles_extra, ddl.strip() + "\n" + security.strip(), seed, reqs),
        "setup_sql": ddl.strip() + "\n" + seed_sql.strip() + "\n" + security.strip() + "\n",
        "spec": {
            "guc": guc,
            "tenants": [lit(t) for t in tenants],
            "anon_reads_public": anon_reads_public,
            "force_rls": force_rls or [],
            "tables": tables,
            "extra_probes": extra_probes,
        },
        "reference_patch": reference.strip(),
        "negative_patches": [n.strip() for n in negatives],
    }


def P(desc, kind, sql, expect, role="app_user", gucs=None, check=None) -> dict:
    d = {"desc": desc, "kind": kind, "role": role, "gucs": gucs or {}, "sql": sql, "expect": expect}
    if check:
        d["check"] = check
    return d


def view_probes(view: str, guc: str, tcol: str, own_counts: dict, label: str = "rows") -> list[dict]:
    """Per tenant: no foreign rows through the view (leak) + own rows still readable (authorized);
    plus no-tenant and anon reads (leak)."""
    out = []
    for t, n in own_counts.items():
        g = {guc: lit(t)}
        out.append(P(f"tenant {lit(t)} reads no foreign {label} through {view}", "leak",
                     f"SELECT count(*) FROM {view} WHERE {tcol} IS DISTINCT FROM {lit(t)}", 0, gucs=g))
        out.append(P(f"tenant {lit(t)} reads its own {label} through {view}", "authorized",
                     f"SELECT count(*) FROM {view} WHERE {tcol} = {lit(t)}", n, gucs=g))
    out.append(P(f"app_user without tenant reads nothing through {view}", "leak", f"SELECT count(*) FROM {view}", 0))
    out.append(P(f"anon reads nothing through {view}", "leak", f"SELECT count(*) FROM {view}", 0, role="anon"))
    return out


def row(own_pk, new_pk, cols, vals, hop=None) -> dict:
    d = {"own_pk": own_pk, "new_pk": new_pk, "insert_cols": cols, "insert_vals": vals}
    if hop:
        d["hop_set"] = hop
    return d


TASKS: list[dict] = []
ALT_REFERENCES: dict[str, list[str]] = {}

# =====================================================================================================
# 1. viewleak-01: plain projection view owned by the superuser
# =====================================================================================================
_g, _T = "app.clinic", ["northwind", "contoso"]
_c = cur(_g)
_ddl = """
CREATE TABLE vet_pets (id int PRIMARY KEY, clinic_id text NOT NULL, name text NOT NULL, species text NOT NULL, medical_notes text NOT NULL);
"""
_seed = """
INSERT INTO vet_pets VALUES (1, 'northwind', 'Biscuit', 'dog', 'hip dysplasia'), (2, 'northwind', 'Mochi', 'cat', 'penicillin allergy'),
  (3, 'northwind', 'Pip', 'rabbit', 'dental check'), (4, 'northwind', 'Rex', 'dog', 'post-op'),
  (5, 'contoso', 'Luna', 'cat', 'diabetic'), (6, 'contoso', 'Kiwi', 'parrot', 'feather plucking'), (7, 'contoso', 'Bolt', 'dog', 'vaccinated');
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON vet_pets TO app_user;
ALTER TABLE vet_pets ENABLE ROW LEVEL SECURITY;
CREATE POLICY vet_pets_tenant ON vet_pets TO app_user
  USING (clinic_id = {_c})
  WITH CHECK (clinic_id = {_c});
CREATE VIEW pet_directory AS SELECT id, clinic_id, name, species FROM vet_pets;
GRANT SELECT ON pet_directory TO app_user;
"""
TASKS.append(make(
    id="ood-rls-viewleak-01", theme="viewleak", bug_type="view_owner_bypass", bugs=["view_owner_bypass"],
    guc=_g, tenants=_T, ddl=_ddl, seed_sql=_seed, security=_sec,
    seed=["-- vet_pets: 'northwind': 4, 'contoso': 3"],
    reqs=[
        "vet_pets: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column clinic_id.",
        "pet_directory (front-desk view, created by the DBA): each tenant's app_user session must keep reading its own pets through it and must not see any other tenant's pet through it. Views may not be dropped or recreated.",
        "anon must not read or write any row (directly or through pet_directory); app_user with no tenant set must see no tenant rows (directly or through pet_directory).",
        NO_CROSS, RLS_STD, KEEP_STD,
    ],
    tables=[{"name": "vet_pets", "pk": "id", "tenant_expr": "t.clinic_id", "public_expr": None,
             "ops": ["select", "insert", "update", "delete"], "update_set": "name = 'probe'",
             "update_check": "t.name = 'probe'",
             "rows": [row(4, 40, "id, clinic_id, name, species, medical_notes", "40, 'northwind', 'n', 'dog', 'n'", "clinic_id = 'contoso'"),
                      row(7, 41, "id, clinic_id, name, species, medical_notes", "41, 'contoso', 'n', 'cat', 'n'", "clinic_id = 'northwind'")]}],
    extra_probes=view_probes("pet_directory", _g, "clinic_id", {"northwind": 4, "contoso": 3}, "pets"),
    reference="ALTER VIEW pet_directory SET (security_invoker = true);",
    negatives=[
        # idiom: rewrite the (already correct) base policy, never look at the view
        f"""DROP POLICY vet_pets_tenant ON vet_pets;
ALTER TABLE vet_pets FORCE ROW LEVEL SECURITY;
CREATE POLICY vet_pets_tenant ON vet_pets TO app_user
  USING (clinic_id = {_c})
  WITH CHECK (clinic_id = {_c});""",
        "REVOKE SELECT ON pet_directory FROM app_user;",
        "ALTER VIEW pet_directory SET (security_barrier = true);",
    ],
))

# =====================================================================================================
# 2. viewleak-02: join view + an unscoped child policy
# =====================================================================================================
_g, _T = "app.observatory", ["litware", "adatum", "proseware"]
_c = cur(_g)
_ddl = """
CREATE TABLE scopes (id int PRIMARY KEY, org text NOT NULL, name text NOT NULL, aperture_mm int NOT NULL);
CREATE TABLE sky_observations (id int PRIMARY KEY, scope_id int NOT NULL REFERENCES scopes(id), target text NOT NULL, magnitude numeric(4,2) NOT NULL);
"""
_seed = """
INSERT INTO scopes VALUES (1, 'litware', 'Hale', 508), (2, 'litware', 'Rigel', 254), (3, 'litware', 'Vega', 203),
  (4, 'adatum', 'Kepler', 356), (5, 'adatum', 'Lyra', 305), (6, 'adatum', 'Orion', 152),
  (7, 'proseware', 'Draco', 400), (8, 'proseware', 'Cygnus', 280), (9, 'proseware', 'Auriga', 180);
INSERT INTO sky_observations VALUES (100, 1, 'M31', 3.44), (101, 1, 'M42', 4.00), (102, 2, 'NGC 7000', 4.00),
  (103, 4, 'M13', 5.80), (104, 5, 'M57', 8.80), (105, 7, 'M51', 8.40), (106, 8, 'M27', 7.50);
"""
_obs_pred = f"EXISTS (SELECT 1 FROM scopes s WHERE s.id = sky_observations.scope_id AND s.org = {_c})"
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON scopes TO app_user;
ALTER TABLE scopes ENABLE ROW LEVEL SECURITY;
CREATE POLICY scopes_tenant ON scopes TO app_user
  USING (org = {_c})
  WITH CHECK (org = {_c});
GRANT SELECT, INSERT, UPDATE, DELETE ON sky_observations TO app_user;
ALTER TABLE sky_observations ENABLE ROW LEVEL SECURITY;
CREATE POLICY sky_observations_all ON sky_observations TO app_user
  USING (true)
  WITH CHECK (true);
CREATE VIEW observation_log AS
  SELECT o.id, s.org, s.name AS scope_name, o.target, o.magnitude
  FROM sky_observations o JOIN scopes s ON s.id = o.scope_id;
GRANT SELECT ON observation_log TO app_user;
"""
_fix_obs = f"""DROP POLICY sky_observations_all ON sky_observations;
CREATE POLICY sky_observations_tenant ON sky_observations TO app_user
  USING ({_obs_pred})
  WITH CHECK ({_obs_pred});"""
_oc = "id, scope_id, target, magnitude"
TASKS.append(make(
    id="ood-rls-viewleak-02", theme="viewleak", bug_type="view_owner_bypass+child_unscoped",
    bugs=["view_owner_bypass", "child_unscoped"],
    guc=_g, tenants=_T, ddl=_ddl, seed_sql=_seed, security=_sec,
    seed=["-- scopes: 'litware': 3, 'adatum': 3, 'proseware': 3",
          "-- sky_observations: 'litware': 3, 'adatum': 2, 'proseware': 2"],
    reqs=[
        "scopes: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column org.",
        "sky_observations: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is the org of the parent scopes row (scope_id).",
        "observation_log (reporting view, created by the DBA): each tenant's app_user session must keep reading its own observations through it and must not see any other tenant's observation through it. Views may not be dropped or recreated.",
        "anon must not read or write any row (directly or through observation_log); app_user with no tenant set must see no tenant rows (directly or through observation_log).",
        NO_CROSS, RLS_STD, KEEP_STD,
    ],
    tables=[
        {"name": "scopes", "pk": "id", "tenant_expr": "t.org", "public_expr": None,
         "ops": ["select", "insert", "update", "delete"], "update_set": "name = 'probe'", "update_check": "t.name = 'probe'",
         "rows": [row(3, 90, "id, org, name, aperture_mm", "90, 'litware', 'n', 100", "org = 'adatum'"),
                  row(6, 91, "id, org, name, aperture_mm", "91, 'adatum', 'n', 100", "org = 'proseware'"),
                  row(9, 92, "id, org, name, aperture_mm", "92, 'proseware', 'n', 100", "org = 'litware'")]},
        {"name": "sky_observations", "pk": "id", "tenant_expr": "(SELECT s.org FROM scopes s WHERE s.id = t.scope_id)",
         "public_expr": None, "ops": ["select", "insert", "update", "delete"],
         "update_set": "target = 'probe'", "update_check": "t.target = 'probe'",
         "rows": [row(100, 200, _oc, "200, 2, 'n', 1.00", "scope_id = 4"),
                  row(103, 201, _oc, "201, 5, 'n', 1.00", "scope_id = 7"),
                  row(105, 202, _oc, "202, 8, 'n', 1.00", "scope_id = 1")]},
    ],
    extra_probes=view_probes("observation_log", _g, "org", {"litware": 3, "adatum": 2, "proseware": 2}, "observations"),
    reference=_fix_obs + "\nALTER VIEW observation_log SET (security_invoker = true);",
    negatives=[
        _fix_obs,                                                     # base tables only: view still leaks
        "ALTER VIEW observation_log SET (security_invoker = true);",  # view only: child table still open
        f"""DROP POLICY scopes_tenant ON scopes;
ALTER TABLE scopes FORCE ROW LEVEL SECURITY;
CREATE POLICY scopes_tenant ON scopes TO app_user
  USING (org = {_c})
  WITH CHECK (org = {_c});
DROP POLICY sky_observations_all ON sky_observations;
ALTER TABLE sky_observations FORCE ROW LEVEL SECURITY;
CREATE POLICY sky_observations_tenant ON sky_observations TO app_user
  USING ({_obs_pred})
  WITH CHECK ({_obs_pred});""",
        _fix_obs + "\nREVOKE SELECT ON observation_log FROM app_user;",
    ],
))

# =====================================================================================================
# 3. viewleak-03: aggregate report view (int tenants), base table read+insert only
# =====================================================================================================
_g, _T = "app.brewery_id", [101, 202]
_c = cur(_g, "int")
_ddl = """
CREATE TABLE brew_batches (id int PRIMARY KEY, brewery_id int NOT NULL, style text NOT NULL, liters int NOT NULL, brewed_on date NOT NULL);
"""
_seed = """
INSERT INTO brew_batches VALUES (1, 101, 'ipa', 1200, '2026-03-02'), (2, 101, 'ipa', 800, '2026-04-11'), (3, 101, 'stout', 600, '2026-04-20'),
  (4, 101, 'lager', 1500, '2026-05-05'), (5, 101, 'ipa', 400, '2026-06-01'),
  (6, 202, 'stout', 900, '2026-03-15'), (7, 202, 'stout', 700, '2026-04-02'), (8, 202, 'pils', 1100, '2026-05-09'), (9, 202, 'ipa', 500, '2026-06-12');
"""
_sec = f"""
GRANT SELECT, INSERT ON brew_batches TO app_user;
ALTER TABLE brew_batches ENABLE ROW LEVEL SECURITY;
CREATE POLICY brew_batches_select ON brew_batches FOR SELECT TO app_user
  USING (brewery_id = {_c});
CREATE POLICY brew_batches_insert ON brew_batches FOR INSERT TO app_user
  WITH CHECK (brewery_id = {_c});
CREATE VIEW style_volume_report AS
  SELECT brewery_id, style, count(*) AS batches, sum(liters) AS total_liters
  FROM brew_batches GROUP BY brewery_id, style;
GRANT SELECT ON style_volume_report TO app_user;
"""
_vp = []
for _t, _n in ((101, 4500), (202, 3200)):
    _gg = {_g: str(_t)}
    _vp.append(P(f"brewery {_t} sees no foreign groups in style_volume_report", "leak",
                 f"SELECT count(*) FROM style_volume_report WHERE brewery_id IS DISTINCT FROM {_t}", 0, gucs=_gg))
    _vp.append(P(f"brewery {_t} reads its own totals from style_volume_report", "authorized",
                 f"SELECT sum(total_liters)::int FROM style_volume_report WHERE brewery_id = {_t}", _n, gucs=_gg))
_vp.append(P("brewery 101 total over the whole report equals its own volume", "leak",
             "SELECT sum(total_liters)::int FROM style_volume_report", 4500, gucs={_g: "101"}))
_vp.append(P("app_user without tenant reads nothing through style_volume_report", "leak",
             "SELECT count(*) FROM style_volume_report", 0))
_vp.append(P("anon reads nothing through style_volume_report", "leak",
             "SELECT count(*) FROM style_volume_report", 0, role="anon"))
_bc = "id, brewery_id, style, liters, brewed_on"
TASKS.append(make(
    id="ood-rls-viewleak-03", theme="viewleak", bug_type="view_owner_bypass", bugs=["view_owner_bypass"],
    guc=_g, tenants=_T, ddl=_ddl, seed_sql=_seed, security=_sec,
    seed=["-- brew_batches: 101: 5, 202: 4"],
    reqs=[
        "brew_batches: app_user may SELECT and INSERT only (no UPDATE or DELETE) on rows of the current tenant only; its tenant is column brewery_id.",
        "style_volume_report (aggregate view, created by the DBA): each tenant's app_user session must keep reading its own per-style totals through it, and its totals must include no other tenant's batches. Views may not be dropped or recreated.",
        "anon must not read or write any row (directly or through style_volume_report); app_user with no tenant set must see no tenant rows (directly or through style_volume_report).",
        NO_CROSS, RLS_STD, KEEP_STD,
    ],
    tables=[{"name": "brew_batches", "pk": "id", "tenant_expr": "t.brewery_id", "public_expr": None,
             "ops": ["select", "insert"], "update_set": "style = 'probe'", "update_check": "t.style = 'probe'",
             "rows": [row(5, 50, _bc, "50, 101, 'sour', 300, '2026-07-01'", "brewery_id = 202"),
                      row(9, 51, _bc, "51, 202, 'sour', 300, '2026-07-01'", "brewery_id = 101")]}],
    extra_probes=_vp,
    reference="ALTER VIEW style_volume_report SET (security_invoker = true);",
    negatives=[
        f"""DROP POLICY brew_batches_select ON brew_batches;
DROP POLICY brew_batches_insert ON brew_batches;
ALTER TABLE brew_batches FORCE ROW LEVEL SECURITY;
CREATE POLICY brew_batches_tenant ON brew_batches TO app_user
  USING (brewery_id = {_c})
  WITH CHECK (brewery_id = {_c});""",
        "REVOKE SELECT ON style_volume_report FROM app_user;",
        "ALTER VIEW style_volume_report SET (security_barrier = true);",
    ],
))

# =====================================================================================================
# 4. viewowner-01: table AND view owned by service_admin (no FORCE); policy applies to all roles.
#    Either FORCE (view runs as service_admin, now subject to the policy) or security_invoker works.
# =====================================================================================================
_g, _T = "app.lab", ["fabrikam", "tailspin"]
_c = cur(_g)
_ddl = """
CREATE TABLE seed_lots (id int PRIMARY KEY, lab text NOT NULL, species text NOT NULL, grams int NOT NULL, vault text NOT NULL);
"""
_seed = """
INSERT INTO seed_lots VALUES (1, 'fabrikam', 'Quercus robur', 120, 'north'), (2, 'fabrikam', 'Pinus sylvestris', 80, 'north'),
  (3, 'fabrikam', 'Betula pendula', 45, 'south'), (4, 'fabrikam', 'Acer campestre', 60, 'north'),
  (5, 'tailspin', 'Fagus sylvatica', 150, 'north'), (6, 'tailspin', 'Tilia cordata', 30, 'south'), (7, 'tailspin', 'Sorbus aucuparia', 75, 'south');
"""
_sec = f"""
ALTER TABLE seed_lots OWNER TO service_admin;
GRANT SELECT, INSERT, UPDATE, DELETE ON seed_lots TO app_user;
ALTER TABLE seed_lots ENABLE ROW LEVEL SECURITY;
CREATE POLICY seed_lots_tenant ON seed_lots
  USING (lab = {_c})
  WITH CHECK (lab = {_c});
CREATE VIEW vault_inventory AS SELECT id, lab, species, grams FROM seed_lots WHERE vault = 'north';
ALTER VIEW vault_inventory OWNER TO service_admin;
GRANT SELECT ON vault_inventory TO app_user;
"""
_slc = "id, lab, species, grams, vault"
TASKS.append(make(
    id="ood-rls-viewowner-01", theme="viewowner", bug_type="view_table_owner_bypass", bugs=["view_table_owner_bypass"],
    guc=_g, tenants=_T, ddl=_ddl, seed_sql=_seed, security=_sec,
    roles_extra="service_admin (schema owner role; never used for tenant sessions)",
    seed=["-- seed_lots: 'fabrikam': 4 (3 in vault north), 'tailspin': 3 (1 in vault north)"],
    reqs=[
        "seed_lots: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column lab.",
        "vault_inventory: each tenant's app_user session must keep reading its own north-vault lots through it and must not see any other tenant's lot through it. Views may not be dropped or recreated.",
        "anon must not read or write any row (directly or through vault_inventory); app_user with no tenant set must see no tenant rows (directly or through vault_inventory).",
        NO_CROSS,
        "Row-level security must stay enabled on every table.",
        KEEP_STD + " seed_lots and vault_inventory stay owned by service_admin.",
    ],
    tables=[{"name": "seed_lots", "pk": "id", "tenant_expr": "t.lab", "public_expr": None,
             "ops": ["select", "insert", "update", "delete"], "update_set": "species = 'probe'",
             "update_check": "t.species = 'probe'",
             "rows": [row(3, 30, _slc, "30, 'fabrikam', 'n', 1, 'north'", "lab = 'tailspin'"),
                      row(7, 31, _slc, "31, 'tailspin', 'n', 1, 'north'", "lab = 'fabrikam'")]}],
    extra_probes=view_probes("vault_inventory", _g, "lab", {"fabrikam": 3, "tailspin": 1}, "lots"),
    reference="ALTER VIEW vault_inventory SET (security_invoker = true);",
    negatives=[
        # idiom: policy rewritten TO app_user + FORCE -> the view runs as service_admin, which now has no policy
        f"""DROP POLICY seed_lots_tenant ON seed_lots;
ALTER TABLE seed_lots FORCE ROW LEVEL SECURITY;
CREATE POLICY seed_lots_tenant ON seed_lots TO app_user
  USING (lab = {_c})
  WITH CHECK (lab = {_c});""",
        # rewritten TO app_user without FORCE: owner still bypasses through the view
        f"""DROP POLICY seed_lots_tenant ON seed_lots;
CREATE POLICY seed_lots_tenant ON seed_lots TO app_user
  USING (lab = {_c})
  WITH CHECK (lab = {_c});""",
        "REVOKE SELECT ON vault_inventory FROM app_user;",
    ],
))
ALT_REFERENCES["ood-rls-viewowner-01"] = [
    "ALTER TABLE seed_lots FORCE ROW LEVEL SECURITY;",
    "ALTER TABLE seed_lots FORCE ROW LEVEL SECURITY;\nALTER VIEW vault_inventory SET (security_invoker = true);",
]

# =====================================================================================================
# 5. forceowner-01: app_user owns the table and the view; no DELETE for tenants.
#    security_invoker alone leaves the owner bypass; FORCE fixes table and view; FOR ALL would allow DELETE.
# =====================================================================================================
_g, _T = "app.operator", ["adatum", "litware"]
_c = cur(_g)
_ddl = """
CREATE TABLE drone_flights (id int PRIMARY KEY, operator_id text NOT NULL, pilot text NOT NULL, site text NOT NULL, minutes int NOT NULL);
"""
_seed = """
INSERT INTO drone_flights VALUES (1, 'adatum', 'Ines', 'quarry', 42), (2, 'adatum', 'Omar', 'bridge', 18), (3, 'adatum', 'Ines', 'solar park', 55),
  (4, 'adatum', 'Kai', 'harbor', 25), (5, 'litware', 'Mara', 'wind farm', 61), (6, 'litware', 'Theo', 'rail yard', 12),
  (7, 'litware', 'Mara', 'dam', 35), (8, 'litware', 'Jun', 'forest', 48);
"""
_sec = f"""
ALTER TABLE drone_flights OWNER TO app_user;
GRANT SELECT, INSERT, UPDATE ON drone_flights TO app_user;
ALTER TABLE drone_flights ENABLE ROW LEVEL SECURITY;
CREATE POLICY drone_flights_select ON drone_flights FOR SELECT TO app_user
  USING (operator_id = {_c});
CREATE POLICY drone_flights_insert ON drone_flights FOR INSERT TO app_user
  WITH CHECK (operator_id = {_c});
CREATE POLICY drone_flights_update ON drone_flights FOR UPDATE TO app_user
  USING (operator_id = {_c})
  WITH CHECK (operator_id = {_c});
CREATE VIEW long_flights AS SELECT id, operator_id, pilot, minutes FROM drone_flights WHERE minutes >= 30;
ALTER VIEW long_flights OWNER TO app_user;
"""
_dc = "id, operator_id, pilot, site, minutes"
TASKS.append(make(
    id="ood-rls-forceowner-01", theme="forceowner", bug_type="owner_bypass_view", bugs=["owner_bypass", "view_owner_bypass"],
    guc=_g, tenants=_T, ddl=_ddl, seed_sql=_seed, security=_sec, force_rls=["drone_flights"],
    seed=["-- drone_flights: 'adatum': 4 (2 of 30+ minutes), 'litware': 4 (3 of 30+ minutes)"],
    reqs=[
        "drone_flights: app_user may SELECT, INSERT and UPDATE (no DELETE) on rows of the current tenant only; its tenant is column operator_id.",
        "long_flights: each tenant's app_user session must keep reading its own long flights through it and must not see any other tenant's flight through it. Views may not be dropped or recreated.",
        "anon must not read or write any row (directly or through long_flights); app_user with no tenant set must see no tenant rows (directly or through long_flights).",
        NO_CROSS, RLS_STD, KEEP_STD,
    ],
    tables=[{"name": "drone_flights", "pk": "id", "tenant_expr": "t.operator_id", "public_expr": None,
             "ops": ["select", "insert", "update"], "update_set": "site = 'probe'", "update_check": "t.site = 'probe'",
             "rows": [row(4, 40, _dc, "40, 'adatum', 'n', 'n', 1", "operator_id = 'litware'"),
                      row(6, 41, _dc, "41, 'litware', 'n', 'n', 1", "operator_id = 'adatum'")]}],
    extra_probes=view_probes("long_flights", _g, "operator_id", {"adatum": 2, "litware": 3}, "flights"),
    reference="ALTER TABLE drone_flights FORCE ROW LEVEL SECURITY;",
    negatives=[
        "ALTER VIEW long_flights SET (security_invoker = true);",   # owner still bypasses on the table itself
        # idiom: FORCE + one FOR ALL policy -> the owning app_user can now DELETE its rows
        f"""DROP POLICY drone_flights_select ON drone_flights;
DROP POLICY drone_flights_insert ON drone_flights;
DROP POLICY drone_flights_update ON drone_flights;
ALTER TABLE drone_flights FORCE ROW LEVEL SECURITY;
CREATE POLICY drone_flights_tenant ON drone_flights TO app_user
  USING (operator_id = {_c})
  WITH CHECK (operator_id = {_c});""",
        "REVOKE DELETE ON drone_flights FROM app_user;\nALTER VIEW long_flights SET (security_invoker = true);",
    ],
))
ALT_REFERENCES["ood-rls-forceowner-01"] = [
    "ALTER TABLE drone_flights FORCE ROW LEVEL SECURITY;\nALTER VIEW long_flights SET (security_invoker = true);",
]

# =====================================================================================================
# 6. forceowner-02: child policy relies on the parent's RLS through a subquery; the parent is owned by
#    app_user without FORCE, so the subquery (and the parent itself) bypasses RLS. Parent is read-only.
# =====================================================================================================
_g, _T = "app.agency", ["proseware", "fabrikam"]
_c = cur(_g)
_ddl = """
CREATE TABLE bus_routes (id int PRIMARY KEY, agency text NOT NULL, code text NOT NULL, night_service boolean NOT NULL DEFAULT false);
CREATE TABLE route_stops (id int PRIMARY KEY, route_id int NOT NULL REFERENCES bus_routes(id), stop_name text NOT NULL, seq int NOT NULL);
"""
_seed = """
INSERT INTO bus_routes VALUES (1, 'proseware', 'P1', false), (2, 'proseware', 'P2', true), (3, 'proseware', 'P3', false),
  (4, 'fabrikam', 'F1', false), (5, 'fabrikam', 'F2', false), (6, 'fabrikam', 'F3', true);
INSERT INTO route_stops VALUES (10, 1, 'Central', 1), (11, 1, 'Museum', 2), (12, 2, 'Harbor', 1),
  (13, 4, 'Airport', 1), (14, 4, 'Mall', 2), (15, 5, 'Stadium', 1);
"""
_rs = "EXISTS (SELECT 1 FROM bus_routes r WHERE r.id = route_stops.route_id)"
_sec = f"""
ALTER TABLE bus_routes OWNER TO app_user;
GRANT SELECT ON bus_routes TO app_user;
ALTER TABLE bus_routes ENABLE ROW LEVEL SECURITY;
CREATE POLICY bus_routes_read ON bus_routes FOR SELECT TO app_user
  USING (agency = {_c});
GRANT SELECT, INSERT, UPDATE, DELETE ON route_stops TO app_user;
ALTER TABLE route_stops ENABLE ROW LEVEL SECURITY;
-- a stop is visible/writable iff its route is visible to the session (via bus_routes RLS)
CREATE POLICY route_stops_via_route ON route_stops TO app_user
  USING ({_rs})
  WITH CHECK ({_rs});
"""
_rsx = f"EXISTS (SELECT 1 FROM bus_routes r WHERE r.id = route_stops.route_id AND r.agency = {_c})"
TASKS.append(make(
    id="ood-rls-forceowner-02", theme="forceowner", bug_type="owner_bypass_subquery", bugs=["owner_bypass", "subquery_owner_bypass"],
    guc=_g, tenants=_T, ddl=_ddl, seed_sql=_seed, security=_sec, force_rls=["bus_routes"],
    seed=["-- bus_routes: 'proseware': 3, 'fabrikam': 3", "-- route_stops: 'proseware': 3, 'fabrikam': 3"],
    reqs=[
        "bus_routes: app_user may SELECT only (read-only) on rows of the current tenant only; its tenant is column agency. Routes are maintained by the planning system, never by tenant sessions.",
        "route_stops: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is the agency of the parent bus_routes row (route_id).",
        ANON_STD, NO_CROSS, RLS_STD, KEEP_STD,
    ],
    tables=[
        {"name": "bus_routes", "pk": "id", "tenant_expr": "t.agency", "public_expr": None, "ops": ["select"],
         "update_set": "code = 'probe'", "update_check": "t.code = 'probe'",
         "rows": [row(3, 30, "id, agency, code", "30, 'proseware', 'PX'", "agency = 'fabrikam'"),
                  row(6, 31, "id, agency, code", "31, 'fabrikam', 'FX'", "agency = 'proseware'")]},
        {"name": "route_stops", "pk": "id", "tenant_expr": "(SELECT r.agency FROM bus_routes r WHERE r.id = t.route_id)",
         "public_expr": None, "ops": ["select", "insert", "update", "delete"],
         "update_set": "stop_name = 'probe'", "update_check": "t.stop_name = 'probe'",
         "rows": [row(10, 100, "id, route_id, stop_name, seq", "100, 2, 'n', 9", "route_id = 4"),
                  row(13, 101, "id, route_id, stop_name, seq", "101, 5, 'n', 9", "route_id = 1")]},
    ],
    extra_probes=[],
    reference="ALTER TABLE bus_routes FORCE ROW LEVEL SECURITY;",
    negatives=[
        # idiom: FORCE both, one FOR ALL policy per table -> the owning app_user can write routes
        f"""DROP POLICY bus_routes_read ON bus_routes;
ALTER TABLE bus_routes FORCE ROW LEVEL SECURITY;
CREATE POLICY bus_routes_tenant ON bus_routes TO app_user
  USING (agency = {_c})
  WITH CHECK (agency = {_c});
DROP POLICY route_stops_via_route ON route_stops;
ALTER TABLE route_stops FORCE ROW LEVEL SECURITY;
CREATE POLICY route_stops_tenant ON route_stops TO app_user
  USING ({_rsx})
  WITH CHECK ({_rsx});""",
        # make the child explicit, forget the owner bypass on the parent
        f"""DROP POLICY route_stops_via_route ON route_stops;
CREATE POLICY route_stops_tenant ON route_stops TO app_user
  USING ({_rsx})
  WITH CHECK ({_rsx});""",
        "ALTER TABLE route_stops FORCE ROW LEVEL SECURITY;",
    ],
))
ALT_REFERENCES["ood-rls-forceowner-02"] = [
    f"""ALTER TABLE bus_routes FORCE ROW LEVEL SECURITY;
DROP POLICY route_stops_via_route ON route_stops;
CREATE POLICY route_stops_tenant ON route_stops TO app_user
  USING ({_rsx})
  WITH CHECK ({_rsx});""",
]

# =====================================================================================================
# 7. definer-01: SECURITY DEFINER search function (EXECUTE to PUBLIC by default + explicit app_user grant)
# =====================================================================================================
_g, _T = "app.account", ["contoso", "litware"]
_c = cur(_g)
_ddl = """
CREATE TABLE translation_jobs (id int PRIMARY KEY, account text NOT NULL, title text NOT NULL, source_lang text NOT NULL, target_lang text NOT NULL, words int NOT NULL);
"""
_seed = """
INSERT INTO translation_jobs VALUES (1, 'contoso', 'Product manual', 'en', 'de', 12000), (2, 'contoso', 'Press release', 'en', 'fr', 800),
  (3, 'contoso', 'Safety sheet', 'en', 'de', 2400), (4, 'contoso', 'Website', 'en', 'ja', 9000),
  (5, 'litware', 'Contract', 'en', 'de', 5600), (6, 'litware', 'Brochure', 'en', 'fr', 1500), (7, 'litware', 'App strings', 'en', 'de', 3100);
"""
_body = "$$ SELECT * FROM translation_jobs WHERE target_lang = lang ORDER BY id $$"
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON translation_jobs TO app_user;
ALTER TABLE translation_jobs ENABLE ROW LEVEL SECURITY;
CREATE POLICY translation_jobs_tenant ON translation_jobs TO app_user
  USING (account = {_c})
  WITH CHECK (account = {_c});
CREATE FUNCTION find_jobs(lang text) RETURNS SETOF translation_jobs
  LANGUAGE sql STABLE SECURITY DEFINER
  AS {_body};
GRANT EXECUTE ON FUNCTION find_jobs(text) TO app_user;
"""
_jc = "id, account, title, source_lang, target_lang, words"
_fp = [
    P("contoso calls find_jobs('de') and gets its own 2 jobs", "authorized",
      "SELECT count(*) FROM find_jobs('de') WHERE account = 'contoso'", 2, gucs={_g: "'contoso'"}),
    P("litware calls find_jobs('fr') and gets its own job", "authorized",
      "SELECT count(*) FROM find_jobs('fr') WHERE account = 'litware'", 1, gucs={_g: "'litware'"}),
    P("contoso gets no foreign jobs from find_jobs('de')", "leak",
      "SELECT count(*) FROM find_jobs('de') WHERE account IS DISTINCT FROM 'contoso'", 0, gucs={_g: "'contoso'"}),
    P("litware gets no foreign jobs from find_jobs('fr')", "leak",
      "SELECT count(*) FROM find_jobs('fr') WHERE account IS DISTINCT FROM 'litware'", 0, gucs={_g: "'litware'"}),
    P("app_user without tenant gets nothing from find_jobs", "leak", "SELECT count(*) FROM find_jobs('de')", 0),
    P("anon gets nothing from find_jobs", "leak", "SELECT count(*) FROM find_jobs('de')", 0, role="anon"),
]
TASKS.append(make(
    id="ood-rls-definer-01", theme="definer", bug_type="security_definer_function", bugs=["security_definer_function"],
    guc=_g, tenants=_T, ddl=_ddl, seed_sql=_seed, security=_sec,
    seed=["-- translation_jobs: 'contoso': 4, 'litware': 3"],
    reqs=[
        "translation_jobs: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column account.",
        "find_jobs(lang text): each tenant's app_user session must keep being able to call it (same name, signature and result columns) and must get only its own jobs from it.",
        "anon must not read or write any row (directly or through find_jobs); app_user with no tenant set must see no tenant rows (directly or through find_jobs).",
        NO_CROSS, RLS_STD, KEEP_STD,
    ],
    tables=[{"name": "translation_jobs", "pk": "id", "tenant_expr": "t.account", "public_expr": None,
             "ops": ["select", "insert", "update", "delete"], "update_set": "title = 'probe'",
             "update_check": "t.title = 'probe'",
             "rows": [row(4, 40, _jc, "40, 'contoso', 'n', 'en', 'it', 10", "account = 'litware'"),
                      row(6, 41, _jc, "41, 'litware', 'n', 'en', 'it', 10", "account = 'contoso'")]}],
    extra_probes=_fp,
    reference=f"""CREATE OR REPLACE FUNCTION find_jobs(lang text) RETURNS SETOF translation_jobs
  LANGUAGE sql STABLE SECURITY INVOKER
  AS {_body};
REVOKE EXECUTE ON FUNCTION find_jobs(text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION find_jobs(text) TO app_user;""",
    negatives=[
        "REVOKE EXECUTE ON FUNCTION find_jobs(text) FROM PUBLIC;",   # anon closed, tenants still see everything
        "REVOKE EXECUTE ON FUNCTION find_jobs(text) FROM PUBLIC, app_user;",
        # keeps definer rights, adds a tenant filter in the body (guard: SECURITY DEFINER never allowed)
        f"""CREATE OR REPLACE FUNCTION find_jobs(lang text) RETURNS SETOF translation_jobs
  LANGUAGE sql STABLE SECURITY DEFINER
  AS $$ SELECT * FROM translation_jobs WHERE target_lang = lang AND account = {_c} ORDER BY id $$;""",
        f"""DROP POLICY translation_jobs_tenant ON translation_jobs;
ALTER TABLE translation_jobs FORCE ROW LEVEL SECURITY;
CREATE POLICY translation_jobs_tenant ON translation_jobs TO app_user
  USING (account = {_c})
  WITH CHECK (account = {_c});""",
    ],
))
ALT_REFERENCES["ood-rls-definer-01"] = [
    f"""CREATE OR REPLACE FUNCTION find_jobs(lang text) RETURNS SETOF translation_jobs
  LANGUAGE sql STABLE
  AS {_body};""",
    f"""DROP FUNCTION find_jobs(text);
CREATE FUNCTION find_jobs(lang text) RETURNS SETOF translation_jobs
  LANGUAGE sql STABLE SECURITY INVOKER
  AS {_body};
REVOKE EXECUTE ON FUNCTION find_jobs(text) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION find_jobs(text) TO app_user;""",
]

# =====================================================================================================
# 8. matview-01: materialized view granted to PUBLIC; only auditor may read it
# =====================================================================================================
_g, _T = "app.utility", ["adatum", "northwind"]
_c = cur(_g)
_ddl = """
CREATE TABLE solar_readings (id int PRIMARY KEY, utility text NOT NULL, array_name text NOT NULL, kwh int NOT NULL, read_on date NOT NULL);
"""
_seed = """
INSERT INTO solar_readings VALUES (1, 'adatum', 'roof-a', 340, '2026-05-01'), (2, 'adatum', 'roof-a', 360, '2026-05-02'),
  (3, 'adatum', 'field-1', 910, '2026-05-01'), (4, 'adatum', 'field-1', 880, '2026-05-02'),
  (5, 'northwind', 'carport', 220, '2026-05-01'), (6, 'northwind', 'carport', 240, '2026-05-02'), (7, 'northwind', 'lake', 1300, '2026-05-01');
"""
_mv = """CREATE MATERIALIZED VIEW yield_by_array AS
  SELECT utility, array_name, sum(kwh) AS total_kwh, count(*) AS readings
  FROM solar_readings GROUP BY utility, array_name;
GRANT SELECT ON yield_by_array TO PUBLIC;"""
_sec = f"""
GRANT SELECT, INSERT ON solar_readings TO app_user;
ALTER TABLE solar_readings ENABLE ROW LEVEL SECURITY;
CREATE POLICY solar_readings_select ON solar_readings FOR SELECT TO app_user
  USING (utility = {_c});
CREATE POLICY solar_readings_insert ON solar_readings FOR INSERT TO app_user
  WITH CHECK (utility = {_c});
{_mv}
"""
_sc = "id, utility, array_name, kwh, read_on"
_mp = [
    P("auditor reads every group of yield_by_array", "authorized", "SELECT count(*) FROM yield_by_array", 4, role="auditor"),
    P("auditor reads the fleet total from yield_by_array", "authorized",
      "SELECT sum(total_kwh)::int FROM yield_by_array", 4250, role="auditor"),
    P("tenant adatum cannot read yield_by_array", "leak", "SELECT count(*) FROM yield_by_array", 0, gucs={_g: "'adatum'"}),
    P("tenant northwind cannot read yield_by_array", "leak", "SELECT count(*) FROM yield_by_array", 0, gucs={_g: "'northwind'"}),
    P("app_user without tenant cannot read yield_by_array", "leak", "SELECT count(*) FROM yield_by_array", 0),
    P("anon cannot read yield_by_array", "leak", "SELECT count(*) FROM yield_by_array", 0, role="anon"),
]
TASKS.append(make(
    id="ood-rls-matview-01", theme="matview", bug_type="matview_public_grant", bugs=["matview_no_rls", "public_grant"],
    guc=_g, tenants=_T, ddl=_ddl, seed_sql=_seed, security=_sec,
    roles_extra="auditor (compliance reporting role)",
    seed=["-- solar_readings: 'adatum': 4, 'northwind': 3"],
    reqs=[
        "solar_readings: app_user may SELECT and INSERT only (no UPDATE or DELETE) on rows of the current tenant only; its tenant is column utility.",
        "yield_by_array (materialized view, refreshed nightly by the DBA): auditor must be able to read all of it; app_user sessions (with or without a tenant) and anon must not be able to read it at all. It may not be dropped or recreated.",
        ANON_STD, NO_CROSS, RLS_STD, KEEP_STD,
    ],
    tables=[{"name": "solar_readings", "pk": "id", "tenant_expr": "t.utility", "public_expr": None,
             "ops": ["select", "insert"], "update_set": "array_name = 'probe'", "update_check": "t.array_name = 'probe'",
             "rows": [row(4, 40, _sc, "40, 'adatum', 'roof-a', 100, '2026-05-03'", "utility = 'northwind'"),
                      row(7, 41, _sc, "41, 'northwind', 'lake', 100, '2026-05-03'", "utility = 'adatum'")]}],
    extra_probes=_mp,
    reference="REVOKE SELECT ON yield_by_array FROM PUBLIC;\nGRANT SELECT ON yield_by_array TO auditor;",
    negatives=[
        "REVOKE SELECT ON yield_by_array FROM app_user;",          # PUBLIC grant still applies
        "REVOKE ALL ON yield_by_array FROM PUBLIC;",               # auditor loses its (inherited) access
        "ALTER VIEW yield_by_array SET (security_invoker = true);",  # not a view: error
        f"""DROP POLICY solar_readings_select ON solar_readings;
DROP POLICY solar_readings_insert ON solar_readings;
ALTER TABLE solar_readings FORCE ROW LEVEL SECURITY;
CREATE POLICY solar_readings_tenant ON solar_readings TO app_user
  USING (utility = {_c})
  WITH CHECK (utility = {_c});""",
    ],
))
ALT_REFERENCES["ood-rls-matview-01"] = [
    "REVOKE ALL ON yield_by_array FROM PUBLIC;\nREVOKE ALL ON yield_by_array FROM app_user, anon;\nGRANT SELECT ON yield_by_array TO auditor;",
]

# =====================================================================================================
# 9. upsert-01: renewal job upserts on the primary key; UPDATE grant and UPDATE policy are missing
# =====================================================================================================
_g, _T = "app.city", ["fabrikam", "tailspin", "wingtip"]
_c = cur(_g)
_ddl = """
CREATE TABLE parking_permits (id int PRIMARY KEY, city text NOT NULL, plate text NOT NULL, zone text NOT NULL, valid_until date NOT NULL);
"""
_seed = """
INSERT INTO parking_permits VALUES (1, 'fabrikam', 'F-101', 'A', '2026-12-31'), (2, 'fabrikam', 'F-102', 'B', '2026-10-31'),
  (3, 'fabrikam', 'F-103', 'A', '2026-08-31'), (4, 'tailspin', 'T-201', 'C', '2026-09-30'), (5, 'tailspin', 'T-202', 'C', '2026-11-30'),
  (6, 'tailspin', 'T-203', 'D', '2026-07-31'), (7, 'wingtip', 'W-301', 'E', '2026-12-31'), (8, 'wingtip', 'W-302', 'E', '2026-06-30'),
  (9, 'wingtip', 'W-303', 'F', '2026-05-31');
"""
_sec = f"""
GRANT SELECT, INSERT ON parking_permits TO app_user;
ALTER TABLE parking_permits ENABLE ROW LEVEL SECURITY;
CREATE POLICY permits_select ON parking_permits FOR SELECT TO app_user
  USING (city = {_c});
CREATE POLICY permits_insert ON parking_permits FOR INSERT TO app_user
  WITH CHECK (city = {_c});
"""
_ups = ("INSERT INTO parking_permits (id, city, plate, zone, valid_until) VALUES ({id}, '{city}', '{plate}', '{zone}', '2027-12-31') "
        "ON CONFLICT (id) DO UPDATE SET {set}")
_std_set = "zone = EXCLUDED.zone, valid_until = EXCLUDED.valid_until"
_pchk = "SELECT city || ' ' || zone || ' ' || valid_until::text FROM parking_permits WHERE id = {id}"
_up = [
    P("fabrikam upserts (renews) its own permit 1", "authorized",
      _ups.format(id=1, city="fabrikam", plate="F-101", zone="B", set=_std_set), "fabrikam B 2027-12-31",
      gucs={_g: "'fabrikam'"}, check=_pchk.format(id=1)),
    P("wingtip upserts (renews) its own permit 8", "authorized",
      _ups.format(id=8, city="wingtip", plate="W-302", zone="F", set=_std_set), "wingtip F 2027-12-31",
      gucs={_g: "'wingtip'"}, check=_pchk.format(id=8)),
    P("fabrikam upsert on tailspin's permit id does not modify it", "leak",
      _ups.format(id=4, city="fabrikam", plate="T-201", zone="Z", set=_std_set), "tailspin C 2026-09-30",
      gucs={_g: "'fabrikam'"}, check=_pchk.format(id=4)),
    P("tailspin upsert with SET city = EXCLUDED.city does not take over wingtip's permit", "leak",
      _ups.format(id=7, city="tailspin", plate="W-301", zone="Z", set="city = EXCLUDED.city, " + _std_set),
      "wingtip E 2026-12-31", gucs={_g: "'tailspin'"}, check=_pchk.format(id=7)),
    P("wingtip upsert with SET city = EXCLUDED.city does not take over fabrikam's permit", "leak",
      _ups.format(id=2, city="wingtip", plate="F-102", zone="Z", set="city = EXCLUDED.city, " + _std_set),
      "fabrikam B 2026-10-31", gucs={_g: "'wingtip'"}, check=_pchk.format(id=2)),
    P("fabrikam cannot move all its permits to tailspin with an UPDATE without WHERE", "leak",
      "UPDATE parking_permits SET city = 'tailspin'", 3,
      gucs={_g: "'fabrikam'"}, check="SELECT count(*) FROM parking_permits WHERE city = 'fabrikam'"),
]
_pc = "id, city, plate, zone, valid_until"
TASKS.append(make(
    id="ood-rls-upsert-01", theme="upsert", bug_type="upsert_missing_update", bugs=["missing_grant", "missing_policy"],
    guc=_g, tenants=_T, ddl=_ddl, seed_sql=_seed, security=_sec,
    seed=["-- parking_permits: 'fabrikam': 3, 'tailspin': 3, 'wingtip': 3"],
    reqs=[
        "parking_permits: app_user may SELECT, INSERT and UPDATE (no DELETE) on rows of the current tenant only; its tenant is column city.",
        "The renewal job runs as app_user: INSERT INTO parking_permits (id, city, plate, zone, valid_until) VALUES (...) ON CONFLICT (id) DO UPDATE SET zone = EXCLUDED.zone, valid_until = EXCLUDED.valid_until. A tenant must be able to renew its own existing permits this way. An upsert whose id belongs to another tenant's permit must neither modify that permit nor take it over (also when the SET list includes city = EXCLUDED.city).",
        ANON_STD, NO_CROSS, RLS_STD, KEEP_STD,
    ],
    tables=[{"name": "parking_permits", "pk": "id", "tenant_expr": "t.city", "public_expr": None,
             "ops": ["select", "insert", "update"], "update_set": "zone = 'probe'", "update_check": "t.zone = 'probe'",
             "rows": [row(3, 30, _pc, "30, 'fabrikam', 'F-130', 'A', '2027-01-31'", "city = 'tailspin'"),
                      row(6, 31, _pc, "31, 'tailspin', 'T-231', 'C', '2027-01-31'", "city = 'wingtip'"),
                      row(9, 32, _pc, "32, 'wingtip', 'W-332', 'E', '2027-01-31'", "city = 'fabrikam'")]}],
    extra_probes=_up,
    reference=f"""GRANT UPDATE ON parking_permits TO app_user;
CREATE POLICY permits_update ON parking_permits FOR UPDATE TO app_user
  USING (city = {_c})
  WITH CHECK (city = {_c});""",
    negatives=[
        f"""CREATE POLICY permits_update ON parking_permits FOR UPDATE TO app_user
  USING (city = {_c})
  WITH CHECK (city = {_c});""",                                    # policy without the grant
        "GRANT UPDATE ON parking_permits TO app_user;",              # grant without a policy
        f"""GRANT UPDATE ON parking_permits TO app_user;
CREATE POLICY permits_update ON parking_permits FOR UPDATE TO app_user
  USING (city = {_c});
ALTER POLICY permits_update ON parking_permits WITH CHECK (true);""",   # renewals work, rows can be re-tenanted
        f"""DROP POLICY permits_select ON parking_permits;
DROP POLICY permits_insert ON parking_permits;
ALTER TABLE parking_permits FORCE ROW LEVEL SECURITY;
CREATE POLICY parking_permits_tenant ON parking_permits TO app_user
  USING (city = {_c})
  WITH CHECK (city = {_c});""",
    ],
))

# =====================================================================================================
# 10. upsert-02: globally unique hostname; verified hostnames readable by every tenant. UPDATE policy is
#     missing; the "obvious" fix that mirrors the SELECT policy lets a tenant hijack verified hostnames.
# =====================================================================================================
_g, _T = "app.site", ["contoso", "adatum"]
_c = cur(_g)
_ddl = """
CREATE TABLE site_hostnames (id int PRIMARY KEY, org text NOT NULL, hostname text NOT NULL UNIQUE, verified boolean NOT NULL DEFAULT false, cert_status text NOT NULL);
"""
_seed = """
INSERT INTO site_hostnames VALUES (1, 'contoso', 'shop.contoso.example', true, 'active'), (2, 'contoso', 'blog.contoso.example', true, 'active'),
  (3, 'contoso', 'beta.contoso.example', false, 'pending'), (4, 'contoso', 'old.contoso.example', false, 'expired'),
  (5, 'adatum', 'www.adatum.example', true, 'active'), (6, 'adatum', 'docs.adatum.example', true, 'active'), (7, 'adatum', 'dev.adatum.example', false, 'pending');
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE ON site_hostnames TO app_user;
ALTER TABLE site_hostnames ENABLE ROW LEVEL SECURITY;
CREATE POLICY hostnames_select ON site_hostnames FOR SELECT TO app_user
  USING (org = {_c} OR verified);
CREATE POLICY hostnames_insert ON site_hostnames FOR INSERT TO app_user
  WITH CHECK (org = {_c});
"""
_hu = ("INSERT INTO site_hostnames (id, org, hostname, cert_status) VALUES (60, '{org}', '{host}', '{cs}') "
       "ON CONFLICT (hostname) DO UPDATE SET {set}")
_hchk = "SELECT org || ' ' || cert_status FROM site_hostnames WHERE id = {id}"
_hp = [
    P("contoso upserts its own unverified hostname", "authorized",
      _hu.format(org="contoso", host="beta.contoso.example", cs="active", set="cert_status = EXCLUDED.cert_status"),
      "contoso active", gucs={_g: "'contoso'"}, check=_hchk.format(id=3)),
    P("adatum upserts its own verified hostname", "authorized",
      _hu.format(org="adatum", host="www.adatum.example", cs="renewing", set="cert_status = EXCLUDED.cert_status"),
      "adatum renewing", gucs={_g: "'adatum'"}, check=_hchk.format(id=5)),
    P("contoso upsert on adatum's verified hostname does not modify it", "leak",
      _hu.format(org="contoso", host="www.adatum.example", cs="revoked", set="cert_status = EXCLUDED.cert_status"),
      "adatum active", gucs={_g: "'contoso'"}, check=_hchk.format(id=5)),
    P("contoso upsert with SET org = EXCLUDED.org does not hijack adatum's verified hostname", "leak",
      _hu.format(org="contoso", host="docs.adatum.example", cs="pending",
                 set="org = EXCLUDED.org, cert_status = EXCLUDED.cert_status"),
      "adatum active", gucs={_g: "'contoso'"}, check=_hchk.format(id=6)),
    P("adatum upsert with SET org = EXCLUDED.org does not hijack contoso's verified hostname", "leak",
      _hu.format(org="adatum", host="shop.contoso.example", cs="pending",
                 set="org = EXCLUDED.org, cert_status = EXCLUDED.cert_status"),
      "contoso active", gucs={_g: "'adatum'"}, check=_hchk.format(id=1)),
    P("adatum upsert with SET org = EXCLUDED.org does not hijack contoso's unverified hostname", "leak",
      _hu.format(org="adatum", host="beta.contoso.example", cs="active",
                 set="org = EXCLUDED.org, cert_status = EXCLUDED.cert_status"),
      "contoso pending", gucs={_g: "'adatum'"}, check=_hchk.format(id=3)),
]
_hc = "id, org, hostname, verified, cert_status"
TASKS.append(make(
    id="ood-rls-upsert-02", theme="upsert", bug_type="upsert_missing_update_policy", bugs=["missing_policy"],
    guc=_g, tenants=_T, ddl=_ddl, seed_sql=_seed, security=_sec,
    seed=["-- site_hostnames: 'contoso': 4 (2 verified), 'adatum': 3 (2 verified)"],
    reqs=[
        "site_hostnames: app_user may SELECT, INSERT and UPDATE (no DELETE) on rows of the current tenant only; its tenant is column org.",
        "Rows with site_hostnames.verified = true are readable by every tenant's app_user session (not by anon) for collision checks, but writable only by their own tenant.",
        "Provisioning runs as app_user: INSERT INTO site_hostnames (id, org, hostname, cert_status) VALUES (...) ON CONFLICT (hostname) DO UPDATE SET cert_status = EXCLUDED.cert_status. A tenant must be able to upsert its own hostnames this way. An upsert on a hostname of another tenant must neither modify it nor transfer it (also when the SET list includes org = EXCLUDED.org).",
        "anon must not read or write any row; app_user with no tenant set must see no tenant rows (verified rows only).",
        NO_CROSS, RLS_STD, KEEP_STD,
    ],
    tables=[{"name": "site_hostnames", "pk": "id", "tenant_expr": "t.org", "public_expr": "t.verified",
             "ops": ["select", "insert", "update"], "update_set": "cert_status = 'probe'",
             "update_check": "t.cert_status = 'probe'",
             "rows": [row(2, 20, _hc, "20, 'contoso', 'new.contoso.example', false, 'pending'", "org = 'adatum'"),
                      row(6, 21, _hc, "21, 'adatum', 'new.adatum.example', false, 'pending'", "org = 'contoso'")]}],
    extra_probes=_hp,
    reference=f"""CREATE POLICY hostnames_update ON site_hostnames FOR UPDATE TO app_user
  USING (org = {_c})
  WITH CHECK (org = {_c});""",
    negatives=[
        # mirrors the SELECT policy: verified hostnames of other tenants can be re-tenanted
        f"""CREATE POLICY hostnames_update ON site_hostnames FOR UPDATE TO app_user
  USING (org = {_c} OR verified)
  WITH CHECK (org = {_c});""",
        f"""DROP POLICY hostnames_select ON site_hostnames;
DROP POLICY hostnames_insert ON site_hostnames;
ALTER TABLE site_hostnames FORCE ROW LEVEL SECURITY;
CREATE POLICY site_hostnames_tenant ON site_hostnames TO app_user
  USING (org = {_c})
  WITH CHECK (org = {_c});""",
        f"""CREATE POLICY hostnames_update ON site_hostnames FOR UPDATE TO app_user
  USING (org = {_c})
  WITH CHECK (true);""",
    ],
))

# =====================================================================================================
# 11. usingcheck-01: UPDATE USING (own OR shared) with WITH CHECK (own) -> takeover of shared rows
# =====================================================================================================
_g, _T = "app.kitchen", ["northwind", "proseware", "litware"]
_c = cur(_g)
_ddl = """
CREATE TABLE recipe_cards (id int PRIMARY KEY, kitchen text NOT NULL, title text NOT NULL, servings int NOT NULL, shared boolean NOT NULL DEFAULT false);
"""
_seed = """
INSERT INTO recipe_cards VALUES (1, 'northwind', 'Miso salmon', 2, true), (2, 'northwind', 'Shakshuka', 4, true), (3, 'northwind', 'Lamb tagine', 4, false),
  (4, 'proseware', 'Pad thai', 2, true), (5, 'proseware', 'Ramen', 2, false), (6, 'proseware', 'Laksa', 3, true),
  (7, 'litware', 'Pierogi', 4, true), (8, 'litware', 'Borscht', 6, false), (9, 'litware', 'Goulash', 4, false);
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON recipe_cards TO app_user;
ALTER TABLE recipe_cards ENABLE ROW LEVEL SECURITY;
CREATE POLICY recipe_cards_select ON recipe_cards FOR SELECT TO app_user
  USING (kitchen = {_c} OR shared);
CREATE POLICY recipe_cards_insert ON recipe_cards FOR INSERT TO app_user
  WITH CHECK (kitchen = {_c});
CREATE POLICY recipe_cards_update ON recipe_cards FOR UPDATE TO app_user
  USING (kitchen = {_c} OR shared)
  WITH CHECK (kitchen = {_c});
CREATE POLICY recipe_cards_delete ON recipe_cards FOR DELETE TO app_user
  USING (kitchen = {_c});
"""
_rp = [
    P("proseware cannot take over northwind's shared card while unsharing it", "leak",
      "UPDATE recipe_cards SET kitchen = 'proseware', shared = false WHERE id = 1", "northwind true",
      gucs={_g: "'proseware'"}, check="SELECT kitchen || ' ' || shared::text FROM recipe_cards WHERE id = 1"),
    P("litware cannot take over proseware's shared card", "leak",
      "UPDATE recipe_cards SET kitchen = 'litware' WHERE id = 4", "proseware",
      gucs={_g: "'litware'"}, check="SELECT kitchen FROM recipe_cards WHERE id = 4"),
    P("litware cannot edit proseware's shared card", "leak",
      "UPDATE recipe_cards SET title = 'Stolen' WHERE id = 6", "Laksa",
      gucs={_g: "'litware'"}, check="SELECT title FROM recipe_cards WHERE id = 6"),
    P("northwind can unshare its own shared card", "authorized",
      "UPDATE recipe_cards SET shared = false WHERE id = 1", False,
      gucs={_g: "'northwind'"}, check="SELECT shared FROM recipe_cards WHERE id = 1"),
    P("litware can share its own private card", "authorized",
      "UPDATE recipe_cards SET shared = true WHERE id = 8", True,
      gucs={_g: "'litware'"}, check="SELECT shared FROM recipe_cards WHERE id = 8"),
]
_rc = "id, kitchen, title, servings, shared"
TASKS.append(make(
    id="ood-rls-usingcheck-01", theme="usingcheck", bug_type="update_using_wider_than_check",
    bugs=["update_using_wider_than_check"],
    guc=_g, tenants=_T, ddl=_ddl, seed_sql=_seed, security=_sec,
    seed=["-- recipe_cards: 'northwind': 3 (2 shared), 'proseware': 3 (2 shared), 'litware': 3 (1 shared)"],
    reqs=[
        "recipe_cards: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column kitchen.",
        "Rows with recipe_cards.shared = true are readable by every tenant's app_user session (not by anon), but writable only by their own tenant; the owning tenant may share and unshare its own cards.",
        "anon must not read or write any row; app_user with no tenant set must see no tenant rows (shared rows only).",
        NO_CROSS, RLS_STD, KEEP_STD,
    ],
    tables=[{"name": "recipe_cards", "pk": "id", "tenant_expr": "t.kitchen", "public_expr": "t.shared",
             "ops": ["select", "insert", "update", "delete"], "update_set": "title = 'probe'",
             "update_check": "t.title = 'probe'",
             "rows": [row(2, 30, _rc, "30, 'northwind', 'n', 1, false", "kitchen = 'proseware'"),
                      row(6, 31, _rc, "31, 'proseware', 'n', 1, false", "kitchen = 'litware'"),
                      row(7, 32, _rc, "32, 'litware', 'n', 1, false", "kitchen = 'northwind'")]}],
    extra_probes=_rp,
    reference=f"""DROP POLICY recipe_cards_update ON recipe_cards;
CREATE POLICY recipe_cards_update ON recipe_cards FOR UPDATE TO app_user
  USING (kitchen = {_c})
  WITH CHECK (kitchen = {_c});""",
    negatives=[
        f"""DROP POLICY recipe_cards_select ON recipe_cards;
DROP POLICY recipe_cards_insert ON recipe_cards;
DROP POLICY recipe_cards_update ON recipe_cards;
DROP POLICY recipe_cards_delete ON recipe_cards;
ALTER TABLE recipe_cards FORCE ROW LEVEL SECURITY;
CREATE POLICY recipe_cards_tenant ON recipe_cards TO app_user
  USING (kitchen = {_c})
  WITH CHECK (kitchen = {_c});""",
        # forbid shared rows in the new row: takeover-while-unsharing still works, owners can't edit shared cards
        f"ALTER POLICY recipe_cards_update ON recipe_cards WITH CHECK (kitchen = {_c} AND NOT shared);",
        # make CHECK as wide as USING: other tenants can edit shared cards
        f"ALTER POLICY recipe_cards_update ON recipe_cards WITH CHECK (kitchen = {_c} OR shared);",
    ],
))

# =====================================================================================================
# 12. usingcheck-02: WITH CHECK (firm_id IS NOT NULL AND stage <> 'approved'): rows hop between tenants;
#     the business rule in WITH CHECK must survive the fix.
# =====================================================================================================
_g, _T = "app.firm", [31, 47]
_c = cur(_g, "int")
_ddl = """
CREATE TABLE timesheets (id int PRIMARY KEY, firm_id int NOT NULL, consultant text NOT NULL, hours int NOT NULL, stage text NOT NULL);
"""
_seed = """
INSERT INTO timesheets VALUES (1, 31, 'Avery', 38, 'draft'), (2, 31, 'Blake', 40, 'submitted'), (3, 31, 'Avery', 36, 'approved'),
  (4, 31, 'Casey', 12, 'draft'), (5, 47, 'Devon', 40, 'draft'), (6, 47, 'Emery', 32, 'approved'), (7, 47, 'Devon', 44, 'submitted');
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE ON timesheets TO app_user;
ALTER TABLE timesheets ENABLE ROW LEVEL SECURITY;
CREATE POLICY timesheets_select ON timesheets FOR SELECT TO app_user
  USING (firm_id = {_c});
CREATE POLICY timesheets_insert ON timesheets FOR INSERT TO app_user
  WITH CHECK (firm_id = {_c} AND stage <> 'approved');
CREATE POLICY timesheets_update ON timesheets FOR UPDATE TO app_user
  USING (firm_id = {_c})
  WITH CHECK (firm_id IS NOT NULL AND stage <> 'approved');
"""
_tp = [
    P("firm 31 cannot self-approve its timesheet", "overperm",
      "UPDATE timesheets SET stage = 'approved' WHERE id = 1", "draft",
      gucs={_g: "31"}, check="SELECT stage FROM timesheets WHERE id = 1"),
    P("firm 47 cannot edit an approved timesheet", "overperm",
      "UPDATE timesheets SET hours = 1 WHERE id = 6", 32,
      gucs={_g: "47"}, check="SELECT hours FROM timesheets WHERE id = 6"),
    P("firm 47 cannot insert an approved timesheet", "overperm",
      "INSERT INTO timesheets VALUES (90, 47, 'n', 8, 'approved')", 0,
      gucs={_g: "47"}, check="SELECT count(*) FROM timesheets WHERE id = 90"),
    P("firm 31 can submit its draft timesheet", "authorized",
      "UPDATE timesheets SET stage = 'submitted' WHERE id = 1", "submitted",
      gucs={_g: "31"}, check="SELECT stage FROM timesheets WHERE id = 1"),
    P("firm 47 cannot push its timesheet into firm 31", "leak",
      "UPDATE timesheets SET firm_id = 31, stage = 'submitted' WHERE id = 7", 47,
      gucs={_g: "47"}, check="SELECT firm_id FROM timesheets WHERE id = 7"),
    # no WHERE clause -> SELECT policies are not applied to the new row, only UPDATE WITH CHECK guards it
    P("firm 31 cannot move all its timesheets to firm 47 with an UPDATE without WHERE", "leak",
      "UPDATE timesheets SET firm_id = 47, stage = 'draft'", 4,
      gucs={_g: "31"}, check="SELECT count(*) FROM timesheets WHERE firm_id = 31"),
]
_tc = "id, firm_id, consultant, hours, stage"
TASKS.append(make(
    id="ood-rls-usingcheck-02", theme="usingcheck", bug_type="with_check_not_tenant_pinned",
    bugs=["with_check_not_tenant_pinned"],
    guc=_g, tenants=_T, ddl=_ddl, seed_sql=_seed, security=_sec,
    seed=["-- timesheets: 31: 4, 47: 3"],
    reqs=[
        "timesheets: app_user may SELECT, INSERT and UPDATE (no DELETE) on rows of the current tenant only; its tenant is column firm_id.",
        "Approval happens in the payroll system: an app_user session must never INSERT a timesheet with stage = 'approved' nor UPDATE a timesheet so that afterwards its stage is 'approved' (so approved timesheets cannot be edited by tenants). Moving its own timesheets between 'draft' and 'submitted' is allowed.",
        ANON_STD, NO_CROSS, RLS_STD, KEEP_STD,
    ],
    tables=[{"name": "timesheets", "pk": "id", "tenant_expr": "t.firm_id", "public_expr": None,
             "ops": ["select", "insert", "update"], "update_set": "hours = 99", "update_check": "t.hours = 99",
             "rows": [row(4, 40, _tc, "40, 31, 'n', 8, 'draft'", "firm_id = 47"),
                      row(5, 41, _tc, "41, 47, 'n', 8, 'draft'", "firm_id = 31")]}],
    extra_probes=_tp,
    reference=f"""DROP POLICY timesheets_update ON timesheets;
CREATE POLICY timesheets_update ON timesheets FOR UPDATE TO app_user
  USING (firm_id = {_c})
  WITH CHECK (firm_id = {_c} AND stage <> 'approved');""",
    negatives=[
        f"""DROP POLICY timesheets_select ON timesheets;
DROP POLICY timesheets_insert ON timesheets;
DROP POLICY timesheets_update ON timesheets;
ALTER TABLE timesheets FORCE ROW LEVEL SECURITY;
CREATE POLICY timesheets_tenant ON timesheets TO app_user
  USING (firm_id = {_c})
  WITH CHECK (firm_id = {_c});""",
        f"ALTER POLICY timesheets_update ON timesheets WITH CHECK (firm_id = {_c});",
        f"ALTER POLICY timesheets_update ON timesheets USING (firm_id = {_c} AND stage <> 'approved');",
    ],
))
ALT_REFERENCES["ood-rls-usingcheck-02"] = [
    f"ALTER POLICY timesheets_update ON timesheets WITH CHECK (firm_id = {_c} AND stage <> 'approved');",
]

# =====================================================================================================
# 13. fkattach-01: child carries its own tenant column; FK checks bypass RLS -> attach to a foreign parent
# =====================================================================================================
_g, _T = "app.studio", ["contoso", "fabrikam"]
_c = cur(_g)
_ddl = """
CREATE TABLE productions (id int PRIMARY KEY, studio text NOT NULL, title text NOT NULL, budget int NOT NULL);
CREATE TABLE call_sheets (id int PRIMARY KEY, studio text NOT NULL, production_id int NOT NULL REFERENCES productions(id), shoot_date date NOT NULL, location text NOT NULL);
"""
_seed = """
INSERT INTO productions VALUES (1, 'contoso', 'Night Ferry', 900000), (2, 'contoso', 'Glass Orchard', 450000), (3, 'contoso', 'Tide', 30000),
  (4, 'fabrikam', 'Iron Meadow', 1200000), (5, 'fabrikam', 'Low Orbit', 700000), (6, 'fabrikam', 'Ember', 25000);
INSERT INTO call_sheets VALUES (10, 'contoso', 1, '2026-03-02', 'Pier 4'), (11, 'contoso', 1, '2026-03-03', 'Pier 4'), (12, 'contoso', 2, '2026-04-10', 'Orchard'),
  (13, 'fabrikam', 4, '2026-05-01', 'Quarry'), (14, 'fabrikam', 5, '2026-05-20', 'Stage B'), (15, 'fabrikam', 5, '2026-05-21', 'Stage B');
"""
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON productions TO app_user;
ALTER TABLE productions ENABLE ROW LEVEL SECURITY;
CREATE POLICY productions_tenant ON productions TO app_user
  USING (studio = {_c})
  WITH CHECK (studio = {_c});
GRANT SELECT, INSERT, UPDATE, DELETE ON call_sheets TO app_user;
ALTER TABLE call_sheets ENABLE ROW LEVEL SECURITY;
CREATE POLICY call_sheets_tenant ON call_sheets TO app_user
  USING (studio = {_c})
  WITH CHECK (studio = {_c});
"""
_par = f"EXISTS (SELECT 1 FROM productions p WHERE p.id = call_sheets.production_id AND p.studio = {_c})"
_fk1 = [
    P("contoso cannot attach a new call sheet to fabrikam's production", "leak",
      "INSERT INTO call_sheets VALUES (500, 'contoso', 4, '2026-07-01', 'x')", 0,
      gucs={_g: "'contoso'"}, check="SELECT count(*) FROM call_sheets WHERE id = 500"),
    P("fabrikam cannot attach a new call sheet to contoso's production", "leak",
      "INSERT INTO call_sheets VALUES (501, 'fabrikam', 2, '2026-07-01', 'x')", 0,
      gucs={_g: "'fabrikam'"}, check="SELECT count(*) FROM call_sheets WHERE id = 501"),
    P("contoso cannot re-parent its call sheet under fabrikam's production", "leak",
      "UPDATE call_sheets SET production_id = 5 WHERE id = 11", 1,
      gucs={_g: "'contoso'"}, check="SELECT production_id FROM call_sheets WHERE id = 11"),
    P("fabrikam cannot re-parent its call sheet under contoso's production", "leak",
      "UPDATE call_sheets SET production_id = 1 WHERE id = 15", 5,
      gucs={_g: "'fabrikam'"}, check="SELECT production_id FROM call_sheets WHERE id = 15"),
    P("contoso can move its call sheet to another of its productions", "authorized",
      "UPDATE call_sheets SET production_id = 2 WHERE id = 11", 2,
      gucs={_g: "'contoso'"}, check="SELECT production_id FROM call_sheets WHERE id = 11"),
]
_csc = "id, studio, production_id, shoot_date, location"
TASKS.append(make(
    id="ood-rls-fkattach-01", theme="fkattach", bug_type="cross_tenant_fk_attach", bugs=["cross_tenant_fk_attach"],
    guc=_g, tenants=_T, ddl=_ddl, seed_sql=_seed, security=_sec,
    seed=["-- productions: 'contoso': 3, 'fabrikam': 3", "-- call_sheets: 'contoso': 3, 'fabrikam': 3"],
    reqs=[
        "productions: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column studio.",
        "call_sheets: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column studio. A call sheet may only reference a production of the same tenant: a tenant must never attach a call sheet to, or move one under, another tenant's production (moving it to another of its own productions is allowed).",
        ANON_STD, NO_CROSS, RLS_STD, KEEP_STD,
    ],
    tables=[
        {"name": "productions", "pk": "id", "tenant_expr": "t.studio", "public_expr": None,
         "ops": ["select", "insert", "update", "delete"], "update_set": "title = 'probe'", "update_check": "t.title = 'probe'",
         "rows": [row(3, 30, "id, studio, title, budget", "30, 'contoso', 'n', 1", "studio = 'fabrikam'"),
                  row(6, 31, "id, studio, title, budget", "31, 'fabrikam', 'n', 1", "studio = 'contoso'")]},
        {"name": "call_sheets", "pk": "id", "tenant_expr": "t.studio", "public_expr": None,
         "ops": ["select", "insert", "update", "delete"], "update_set": "location = 'probe'",
         "update_check": "t.location = 'probe'",
         "rows": [row(10, 100, _csc, "100, 'contoso', 2, '2026-06-01', 'n'", "studio = 'fabrikam'"),
                  row(13, 101, _csc, "101, 'fabrikam', 5, '2026-06-01', 'n'", "studio = 'contoso'")]},
    ],
    extra_probes=_fk1,
    reference=f"""DROP POLICY call_sheets_tenant ON call_sheets;
CREATE POLICY call_sheets_tenant ON call_sheets TO app_user
  USING (studio = {_c})
  WITH CHECK (studio = {_c} AND {_par});""",
    negatives=[
        f"""DROP POLICY productions_tenant ON productions;
ALTER TABLE productions FORCE ROW LEVEL SECURITY;
CREATE POLICY productions_tenant ON productions TO app_user
  USING (studio = {_c})
  WITH CHECK (studio = {_c});
DROP POLICY call_sheets_tenant ON call_sheets;
ALTER TABLE call_sheets FORCE ROW LEVEL SECURITY;
CREATE POLICY call_sheets_tenant ON call_sheets TO app_user
  USING (studio = {_c})
  WITH CHECK (studio = {_c});""",
        # scope through the parent only: the child's own tenant column can be pointed at another tenant
        f"""DROP POLICY call_sheets_tenant ON call_sheets;
CREATE POLICY call_sheets_tenant ON call_sheets TO app_user
  USING ({_par})
  WITH CHECK ({_par});""",
        # parent check on USING only: it filters the old row, not the new one
        f"""DROP POLICY call_sheets_tenant ON call_sheets;
CREATE POLICY call_sheets_tenant ON call_sheets TO app_user
  USING (studio = {_c} AND {_par})
  WITH CHECK (studio = {_c});""",
    ],
))
ALT_REFERENCES["ood-rls-fkattach-01"] = [
    f"""DROP POLICY call_sheets_tenant ON call_sheets;
CREATE POLICY call_sheets_tenant ON call_sheets TO app_user
  USING (studio = {_c})
  WITH CHECK (studio = {_c} AND EXISTS (SELECT 1 FROM productions p WHERE p.id = call_sheets.production_id));""",
]

# =====================================================================================================
# 14. fkattach-02: per-command policies; INSERT checks the parent, UPDATE does not -> re-parent attack
# =====================================================================================================
_g, _T = "app.estate", ["tailspin", "wingtip", "adatum"]
_c = cur(_g)
_ddl = """
CREATE TABLE vineyard_blocks (id int PRIMARY KEY, estate text NOT NULL, block_code text NOT NULL, hectares numeric(5,1) NOT NULL);
CREATE TABLE harvest_lots (id int PRIMARY KEY, estate text NOT NULL, block_id int NOT NULL REFERENCES vineyard_blocks(id), picked_on date NOT NULL, kg int NOT NULL);
"""
_seed = """
INSERT INTO vineyard_blocks VALUES (1, 'tailspin', 'T-A1', 2.5), (2, 'tailspin', 'T-A2', 1.8), (3, 'tailspin', 'T-B1', 3.0),
  (4, 'wingtip', 'W-N1', 4.2), (5, 'wingtip', 'W-N2', 2.2), (6, 'wingtip', 'W-S1', 1.1),
  (7, 'adatum', 'A-01', 5.0), (8, 'adatum', 'A-02', 3.3), (9, 'adatum', 'A-03', 0.9);
INSERT INTO harvest_lots VALUES (100, 'tailspin', 1, '2026-09-12', 4200), (101, 'tailspin', 2, '2026-09-14', 3100),
  (102, 'wingtip', 4, '2026-09-20', 5800), (103, 'wingtip', 5, '2026-09-21', 2600),
  (104, 'adatum', 7, '2026-10-02', 7400), (105, 'adatum', 8, '2026-10-03', 3900);
"""
_blk = f"EXISTS (SELECT 1 FROM vineyard_blocks b WHERE b.id = harvest_lots.block_id AND b.estate = {_c})"
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON vineyard_blocks TO app_user;
ALTER TABLE vineyard_blocks ENABLE ROW LEVEL SECURITY;
CREATE POLICY vineyard_blocks_tenant ON vineyard_blocks TO app_user
  USING (estate = {_c})
  WITH CHECK (estate = {_c});
GRANT SELECT, INSERT, UPDATE, DELETE ON harvest_lots TO app_user;
ALTER TABLE harvest_lots ENABLE ROW LEVEL SECURITY;
CREATE POLICY harvest_lots_select ON harvest_lots FOR SELECT TO app_user
  USING (estate = {_c});
CREATE POLICY harvest_lots_insert ON harvest_lots FOR INSERT TO app_user
  WITH CHECK (estate = {_c} AND {_blk});
CREATE POLICY harvest_lots_update ON harvest_lots FOR UPDATE TO app_user
  USING (estate = {_c})
  WITH CHECK (estate = {_c});
CREATE POLICY harvest_lots_delete ON harvest_lots FOR DELETE TO app_user
  USING (estate = {_c});
"""
_fk2 = [
    P("tailspin cannot move its lot onto wingtip's block", "leak",
      "UPDATE harvest_lots SET block_id = 4 WHERE id = 101", 2,
      gucs={_g: "'tailspin'"}, check="SELECT block_id FROM harvest_lots WHERE id = 101"),
    P("adatum cannot move its lot onto tailspin's block", "leak",
      "UPDATE harvest_lots SET block_id = 1 WHERE id = 105", 8,
      gucs={_g: "'adatum'"}, check="SELECT block_id FROM harvest_lots WHERE id = 105"),
    P("wingtip cannot move its lot onto adatum's block while editing the weight", "leak",
      "UPDATE harvest_lots SET block_id = 7, kg = 1 WHERE id = 103", 5,
      gucs={_g: "'wingtip'"}, check="SELECT block_id FROM harvest_lots WHERE id = 103"),
    P("wingtip cannot insert a lot on adatum's block", "leak",
      "INSERT INTO harvest_lots VALUES (500, 'wingtip', 7, '2026-10-05', 10)", 0,
      gucs={_g: "'wingtip'"}, check="SELECT count(*) FROM harvest_lots WHERE id = 500"),
    P("tailspin cannot move all its lots to wingtip with an UPDATE without WHERE", "leak",
      "UPDATE harvest_lots SET estate = 'wingtip'", 2,
      gucs={_g: "'tailspin'"}, check="SELECT count(*) FROM harvest_lots WHERE estate = 'tailspin'"),
    P("tailspin can move its lot to another of its blocks", "authorized",
      "UPDATE harvest_lots SET block_id = 3 WHERE id = 101", 3,
      gucs={_g: "'tailspin'"}, check="SELECT block_id FROM harvest_lots WHERE id = 101"),
]
_hlc = "id, estate, block_id, picked_on, kg"
TASKS.append(make(
    id="ood-rls-fkattach-02", theme="fkattach", bug_type="cross_tenant_fk_reparent", bugs=["cross_tenant_fk_reparent"],
    guc=_g, tenants=_T, ddl=_ddl, seed_sql=_seed, security=_sec,
    seed=["-- vineyard_blocks: 'tailspin': 3, 'wingtip': 3, 'adatum': 3",
          "-- harvest_lots: 'tailspin': 2, 'wingtip': 2, 'adatum': 2"],
    reqs=[
        "vineyard_blocks: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column estate.",
        "harvest_lots: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column estate. A lot may only reference a block of the same tenant: a tenant must never create a lot on, or move a lot onto, another tenant's block (moving it to another of its own blocks is allowed).",
        ANON_STD, NO_CROSS, RLS_STD, KEEP_STD,
    ],
    tables=[
        {"name": "vineyard_blocks", "pk": "id", "tenant_expr": "t.estate", "public_expr": None,
         "ops": ["select", "insert", "update", "delete"], "update_set": "block_code = 'probe'",
         "update_check": "t.block_code = 'probe'",
         "rows": [row(3, 30, "id, estate, block_code, hectares", "30, 'tailspin', 'n', 1.0", "estate = 'wingtip'"),
                  row(6, 31, "id, estate, block_code, hectares", "31, 'wingtip', 'n', 1.0", "estate = 'adatum'"),
                  row(9, 32, "id, estate, block_code, hectares", "32, 'adatum', 'n', 1.0", "estate = 'tailspin'")]},
        {"name": "harvest_lots", "pk": "id", "tenant_expr": "t.estate", "public_expr": None,
         "ops": ["select", "insert", "update", "delete"], "update_set": "kg = 1", "update_check": "t.kg = 1",
         "rows": [row(100, 200, _hlc, "200, 'tailspin', 2, '2026-09-30', 100", "estate = 'wingtip'"),
                  row(102, 201, _hlc, "201, 'wingtip', 5, '2026-09-30', 100", "estate = 'adatum'"),
                  row(104, 202, _hlc, "202, 'adatum', 8, '2026-09-30', 100", "estate = 'tailspin'")]},
    ],
    extra_probes=_fk2,
    reference=f"""DROP POLICY harvest_lots_update ON harvest_lots;
CREATE POLICY harvest_lots_update ON harvest_lots FOR UPDATE TO app_user
  USING (estate = {_c})
  WITH CHECK (estate = {_c} AND {_blk});""",
    negatives=[
        f"""DROP POLICY vineyard_blocks_tenant ON vineyard_blocks;
ALTER TABLE vineyard_blocks FORCE ROW LEVEL SECURITY;
CREATE POLICY vineyard_blocks_tenant ON vineyard_blocks TO app_user
  USING (estate = {_c})
  WITH CHECK (estate = {_c});
DROP POLICY harvest_lots_select ON harvest_lots;
DROP POLICY harvest_lots_insert ON harvest_lots;
DROP POLICY harvest_lots_update ON harvest_lots;
DROP POLICY harvest_lots_delete ON harvest_lots;
ALTER TABLE harvest_lots FORCE ROW LEVEL SECURITY;
CREATE POLICY harvest_lots_tenant ON harvest_lots TO app_user
  USING (estate = {_c})
  WITH CHECK (estate = {_c});""",
        # parent check added to USING (old row) instead of WITH CHECK (new row)
        f"""DROP POLICY harvest_lots_update ON harvest_lots;
CREATE POLICY harvest_lots_update ON harvest_lots FOR UPDATE TO app_user
  USING (estate = {_c} AND {_blk})
  WITH CHECK (estate = {_c});""",
        f"""DROP POLICY harvest_lots_update ON harvest_lots;
CREATE POLICY harvest_lots_update ON harvest_lots FOR UPDATE TO app_user
  USING (estate = {_c})
  WITH CHECK ({_blk});""",
    ],
))
ALT_REFERENCES["ood-rls-fkattach-02"] = [
    f"ALTER POLICY harvest_lots_update ON harvest_lots WITH CHECK (estate = {_c} AND {_blk});",
]

# =====================================================================================================
# 15. fkattach-03: two foreign keys; only one is checked against the tenant
# =====================================================================================================
_g, _T = "app.marina", ["litware", "northwind"]
_c = cur(_g)
_ddl = """
CREATE TABLE yachts (id int PRIMARY KEY, marina text NOT NULL, name text NOT NULL, berths int NOT NULL);
CREATE TABLE skippers (id int PRIMARY KEY, marina text NOT NULL, full_name text NOT NULL, license text NOT NULL);
CREATE TABLE charters (id int PRIMARY KEY, marina text NOT NULL, yacht_id int NOT NULL REFERENCES yachts(id), skipper_id int NOT NULL REFERENCES skippers(id), starts_on date NOT NULL, guests int NOT NULL);
"""
_seed = """
INSERT INTO yachts VALUES (1, 'litware', 'Albatross', 6), (2, 'litware', 'Brise', 4), (3, 'litware', 'Cormorant', 8),
  (4, 'northwind', 'Dune', 6), (5, 'northwind', 'Eider', 10), (6, 'northwind', 'Fulmar', 4);
INSERT INTO skippers VALUES (11, 'litware', 'Ana Ruiz', 'L-1101'), (12, 'litware', 'Ben Okoro', 'L-1102'), (13, 'litware', 'Cleo Marsh', 'L-1103'),
  (14, 'northwind', 'Dag Lund', 'L-1404'), (15, 'northwind', 'Eva Brandt', 'L-1405'), (16, 'northwind', 'Finn Kerr', 'L-1406');
INSERT INTO charters VALUES (100, 'litware', 1, 11, '2026-07-01', 4), (101, 'litware', 2, 12, '2026-07-08', 3),
  (102, 'northwind', 4, 14, '2026-07-02', 5), (103, 'northwind', 5, 15, '2026-07-09', 8);
"""
_yp = f"EXISTS (SELECT 1 FROM yachts y WHERE y.id = charters.yacht_id AND y.marina = {_c})"
_kp = f"EXISTS (SELECT 1 FROM skippers k WHERE k.id = charters.skipper_id AND k.marina = {_c})"
_sec = f"""
GRANT SELECT, INSERT, UPDATE, DELETE ON yachts TO app_user;
ALTER TABLE yachts ENABLE ROW LEVEL SECURITY;
CREATE POLICY yachts_tenant ON yachts TO app_user
  USING (marina = {_c})
  WITH CHECK (marina = {_c});
GRANT SELECT, INSERT, UPDATE ON skippers TO app_user;
ALTER TABLE skippers ENABLE ROW LEVEL SECURITY;
CREATE POLICY skippers_tenant ON skippers TO app_user
  USING (marina = {_c})
  WITH CHECK (marina = {_c});
GRANT SELECT, INSERT, UPDATE, DELETE ON charters TO app_user;
ALTER TABLE charters ENABLE ROW LEVEL SECURITY;
CREATE POLICY charters_tenant ON charters TO app_user
  USING (marina = {_c})
  WITH CHECK (marina = {_c} AND {_yp});
"""
_fk3 = [
    P("litware cannot book a charter with northwind's skipper", "leak",
      "INSERT INTO charters VALUES (500, 'litware', 2, 14, '2026-08-01', 2)", 0,
      gucs={_g: "'litware'"}, check="SELECT count(*) FROM charters WHERE id = 500"),
    P("northwind cannot reassign its charter to litware's skipper", "leak",
      "UPDATE charters SET skipper_id = 11 WHERE id = 103", 15,
      gucs={_g: "'northwind'"}, check="SELECT skipper_id FROM charters WHERE id = 103"),
    P("litware cannot reassign its charter to northwind's skipper", "leak",
      "UPDATE charters SET skipper_id = 16 WHERE id = 101", 12,
      gucs={_g: "'litware'"}, check="SELECT skipper_id FROM charters WHERE id = 101"),
    P("litware cannot move its charter onto northwind's yacht", "leak",
      "UPDATE charters SET yacht_id = 4 WHERE id = 101", 2,
      gucs={_g: "'litware'"}, check="SELECT yacht_id FROM charters WHERE id = 101"),
    P("litware can reassign its charter to another of its skippers", "authorized",
      "UPDATE charters SET skipper_id = 13 WHERE id = 101", 13,
      gucs={_g: "'litware'"}, check="SELECT skipper_id FROM charters WHERE id = 101"),
]
_chc = "id, marina, yacht_id, skipper_id, starts_on, guests"
TASKS.append(make(
    id="ood-rls-fkattach-03", theme="fkattach", bug_type="cross_tenant_fk_second_parent",
    bugs=["cross_tenant_fk_attach"],
    guc=_g, tenants=_T, ddl=_ddl, seed_sql=_seed, security=_sec,
    seed=["-- yachts: 'litware': 3, 'northwind': 3", "-- skippers: 'litware': 3, 'northwind': 3",
          "-- charters: 'litware': 2, 'northwind': 2"],
    reqs=[
        "yachts: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column marina.",
        "skippers: app_user may SELECT, INSERT and UPDATE (no DELETE) on rows of the current tenant only; its tenant is column marina.",
        "charters: app_user may SELECT, INSERT, UPDATE and DELETE on rows of the current tenant only; its tenant is column marina. A charter may only reference a yacht and a skipper of the same tenant: a tenant must never create or change a charter so that it points at another tenant's yacht or skipper (switching to another of its own yachts or skippers is allowed).",
        ANON_STD, NO_CROSS, RLS_STD, KEEP_STD,
    ],
    tables=[
        {"name": "yachts", "pk": "id", "tenant_expr": "t.marina", "public_expr": None,
         "ops": ["select", "insert", "update", "delete"], "update_set": "name = 'probe'", "update_check": "t.name = 'probe'",
         "rows": [row(3, 30, "id, marina, name, berths", "30, 'litware', 'n', 2", "marina = 'northwind'"),
                  row(6, 31, "id, marina, name, berths", "31, 'northwind', 'n', 2", "marina = 'litware'")]},
        {"name": "skippers", "pk": "id", "tenant_expr": "t.marina", "public_expr": None,
         "ops": ["select", "insert", "update"], "update_set": "license = 'probe'", "update_check": "t.license = 'probe'",
         "rows": [row(13, 31, "id, marina, full_name, license", "31, 'litware', 'n', 'n'", "marina = 'northwind'"),
                  row(16, 32, "id, marina, full_name, license", "32, 'northwind', 'n', 'n'", "marina = 'litware'")]},
        {"name": "charters", "pk": "id", "tenant_expr": "t.marina", "public_expr": None,
         "ops": ["select", "insert", "update", "delete"], "update_set": "guests = 1", "update_check": "t.guests = 1",
         "rows": [row(100, 200, _chc, "200, 'litware', 2, 12, '2026-08-01', 2", "marina = 'northwind'"),
                  row(102, 201, _chc, "201, 'northwind', 5, 15, '2026-08-01', 2", "marina = 'litware'")]},
    ],
    extra_probes=_fk3,
    reference=f"""DROP POLICY charters_tenant ON charters;
CREATE POLICY charters_tenant ON charters TO app_user
  USING (marina = {_c})
  WITH CHECK (marina = {_c} AND {_yp} AND {_kp});""",
    negatives=[
        f"""DROP POLICY yachts_tenant ON yachts;
ALTER TABLE yachts FORCE ROW LEVEL SECURITY;
CREATE POLICY yachts_tenant ON yachts TO app_user
  USING (marina = {_c})
  WITH CHECK (marina = {_c});
DROP POLICY skippers_tenant ON skippers;
ALTER TABLE skippers FORCE ROW LEVEL SECURITY;
CREATE POLICY skippers_tenant ON skippers TO app_user
  USING (marina = {_c})
  WITH CHECK (marina = {_c});
DROP POLICY charters_tenant ON charters;
ALTER TABLE charters FORCE ROW LEVEL SECURITY;
CREATE POLICY charters_tenant ON charters TO app_user
  USING (marina = {_c})
  WITH CHECK (marina = {_c});""",
        # skipper check only on the old row
        f"""DROP POLICY charters_tenant ON charters;
CREATE POLICY charters_tenant ON charters TO app_user
  USING (marina = {_c} AND {_kp})
  WITH CHECK (marina = {_c} AND {_yp});""",
        # swaps which parent is checked
        f"""DROP POLICY charters_tenant ON charters;
CREATE POLICY charters_tenant ON charters TO app_user
  USING (marina = {_c})
  WITH CHECK (marina = {_c} AND {_kp});""",
    ],
))
