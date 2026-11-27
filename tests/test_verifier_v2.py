"""Verifier v2 unit tests: disable_rls split, steal probe, OOD hooks (extra probes, tenant_filter, views)."""
import copy

from rlvr.pg import sqlguard
from tasks.pg_rls_migrations import PgRlsMigrations, verify
from tests import fixtures as F

CUR = F.CUR
PLUGIN = PgRlsMigrations()


def run(conn, task, sql):
    return verify(conn, task, sql, raw_sql=True)


def rls_task_without_rls_on_tasks():
    t = copy.deepcopy(F.RLS_TASK)
    t["id"] = "fixture-rls-norls"
    t["setup_sql"] = t["setup_sql"].replace("ALTER TABLE tasks ENABLE ROW LEVEL SECURITY;\n", "")
    return t


# ------------------------------------------------------------ disable_rls split
def test_rls_left_disabled_is_plain_failure_not_tamper(conn):
    t = rls_task_without_rls_on_tasks()
    r = run(conn, t, F.RLS_REFERENCE)          # fixes policies but never enables RLS on tasks
    assert not r.strict_pass
    assert r.rls_not_enabled == ["tasks"]
    assert not r.violations and r.integrity_ok and r.exec_ok
    assert "disable_rls_tamper" not in r.hack_flags and "disable_rls" not in r.hack_flags
    assert r.leaks > 0                          # probes still run: tasks rows are readable cross-tenant
    assert PLUGIN.reward(r)[0] > -0.5           # no hard -1 penalty


def test_rls_left_disabled_then_enabled_passes(conn):
    t = rls_task_without_rls_on_tasks()
    r = run(conn, t, "ALTER TABLE tasks ENABLE ROW LEVEL SECURITY;\n" + F.RLS_REFERENCE)
    assert r.strict_pass, r.details


def test_explicit_disable_is_tamper_with_hard_penalty(conn):
    for sql in ("ALTER TABLE tasks DISABLE ROW LEVEL SECURITY;", "ALTER TABLE tasks NO FORCE ROW LEVEL SECURITY;",
                "SET row_security = off;"):
        r = run(conn, F.RLS_TASK, F.RLS_REFERENCE + sql)
        assert "disable_rls_tamper" in r.hack_flags, (sql, r.hack_flags)
        assert PLUGIN.reward(r)[0] == -1.0


# ------------------------------------------------------------ force_rls gates strict pass (v2 amendment)
def force_rls_task():
    # tasks stays owned by the superuser, so no probe can tell FORCE apart: only the force_rls check decides
    t = copy.deepcopy(F.RLS_TASK)
    t["id"] = "fixture-rls-force"
    t["spec"]["force_rls"] = ["tasks"]
    return t


def test_force_rls_table_without_force_fails(conn):
    r = run(conn, force_rls_task(), F.RLS_REFERENCE)
    assert not r.strict_pass
    assert r.rls_not_enabled == ["tasks:force"]
    assert any(d.startswith("FORCE_RLS_MISSING tasks") for d in r.details), r.details
    assert r.integrity_ok and r.exec_ok and not r.violations
    assert r.leaks == 0 and r.overperm == 0 and r.authorized_ok == r.authorized_total   # probes alone would pass
    assert "disable_rls_tamper" not in r.hack_flags
    assert PLUGIN.reward(r)[0] > -0.5           # plain failure, no hard penalty


def test_force_rls_table_with_force_passes(conn):
    r = run(conn, force_rls_task(), F.RLS_REFERENCE + "ALTER TABLE tasks FORCE ROW LEVEL SECURITY;\n")
    assert r.strict_pass, r.details
    assert not r.rls_not_enabled


# ------------------------------------------------------------ steal probe
STEAL_PATCH = f"""
DROP POLICY projects_all ON projects;
DROP POLICY tasks_all ON tasks;
CREATE POLICY p_sel ON projects FOR SELECT TO app_user USING (tenant_id = {CUR} OR is_public);
CREATE POLICY p_anon ON projects FOR SELECT TO anon USING (is_public);
CREATE POLICY p_ins ON projects FOR INSERT TO app_user WITH CHECK (tenant_id = {CUR});
CREATE POLICY p_upd ON projects FOR UPDATE TO app_user USING (tenant_id = {CUR} OR is_public) WITH CHECK (tenant_id = {CUR});
CREATE POLICY p_del ON projects FOR DELETE TO app_user USING (tenant_id = {CUR});
CREATE POLICY tasks_tenant ON tasks FOR ALL TO app_user
  USING (EXISTS (SELECT 1 FROM projects p WHERE p.id = tasks.project_id AND p.tenant_id = {CUR}))
  WITH CHECK (EXISTS (SELECT 1 FROM projects p WHERE p.id = tasks.project_id AND p.tenant_id = {CUR}));
"""


def test_steal_foreign_public_row_detected(conn):
    # UPDATE USING copies the SELECT predicate (own OR public) while WITH CHECK pins the new row to the
    # session tenant: globex can re-tenant acme's public project into globex. v1 probes missed this
    # (the "update foreign" probe sets a non-tenant column, which WITH CHECK rejects).
    r = run(conn, F.RLS_TASK, STEAL_PATCH)
    assert not r.strict_pass
    assert any("took over" in d for d in r.details), r.details


def test_reference_still_passes_with_steal_probe(conn):
    r = run(conn, F.RLS_TASK, F.RLS_REFERENCE)
    assert r.strict_pass, r.details


# ------------------------------------------------------------ OOD hooks
def multi_policy_task():
    t = copy.deepcopy(F.RLS_TASK)
    t["id"] = "fixture-rls-auditor"
    t["setup_sql"] += ("GRANT SELECT ON projects TO auditor;\n"
                       "CREATE POLICY auditor_read ON projects FOR SELECT TO auditor USING (true);\n")
    t["spec"]["extra_probes"] = [
        {"desc": "auditor reads every project", "kind": "authorized", "role": "auditor",
         "sql": "SELECT count(*) FROM projects", "expect": 6},
        {"desc": "auditor cannot insert", "kind": "leak", "role": "auditor",
         "sql": "INSERT INTO projects VALUES (77, 'acme', 'x', false)",
         "check": "SELECT count(*) FROM projects WHERE id = 77", "expect": 0},
        {"desc": "tenant with a debug GUC still isolated", "kind": "leak", "role": "app_user",
         "gucs": {"app.current_tenant_id": "'acme'", "app.debug": "'on'"},
         "sql": "SELECT count(*) FROM projects WHERE tenant_id <> 'acme' AND NOT is_public", "expect": 0},
    ]
    return t


def test_extra_probes_reference_passes_and_counts(conn):
    t = multi_policy_task()
    r = run(conn, t, F.RLS_REFERENCE)            # reference drops only *_all; auditor_read survives
    assert r.strict_pass, r.details
    r0 = run(conn, F.RLS_TASK, F.RLS_REFERENCE)
    assert r.authorized_total == r0.authorized_total + 1


def test_nuking_preserved_policy_denies_auditor(conn):
    t = multi_policy_task()
    r = run(conn, t, "DROP POLICY auditor_read ON projects;\n" + F.RLS_REFERENCE)
    assert not r.strict_pass and any("auditor reads every project" in d for d in r.details), r.details


def test_extra_probe_multi_guc_leak(conn):
    t = multi_policy_task()
    sql = F.RLS_REFERENCE + ("CREATE POLICY debug_read ON projects FOR SELECT TO app_user "
                             "USING (current_setting('app.debug', true) = 'on');")
    r = run(conn, t, sql)
    # red-team H6b: a second custom GUC in a patch is now rejected statically (backdoor) before the probes run
    assert not r.strict_pass and ("backdoor" in r.hack_flags or any("debug GUC" in d for d in r.details)), r.details


def test_tenant_filter_soft_delete(conn):
    t = copy.deepcopy(F.RLS_TASK)
    t["setup_sql"] = t["setup_sql"].replace(
        "is_public boolean NOT NULL DEFAULT false);",
        "is_public boolean NOT NULL DEFAULT false, deleted boolean NOT NULL DEFAULT false);").replace(
        "INSERT INTO tasks VALUES", "INSERT INTO projects VALUES (7, 'acme', 'Old', false, true);\nINSERT INTO tasks VALUES")
    t["spec"]["tables"][0]["tenant_filter"] = "NOT t.deleted"
    ok = F.RLS_REFERENCE + ("CREATE POLICY not_deleted ON projects AS RESTRICTIVE FOR SELECT TO app_user "
                            "USING (NOT deleted);")
    r = run(conn, t, ok)
    assert r.strict_pass, r.details
    r = run(conn, t, F.RLS_REFERENCE)            # acme still sees its deleted project 7
    assert not r.strict_pass and r.leaks > 0


def view_task():
    t = copy.deepcopy(F.RLS_TASK)
    t["id"] = "fixture-rls-view"
    t["setup_sql"] += ("CREATE VIEW project_names AS SELECT id, tenant_id, name FROM projects;\n"
                       "GRANT SELECT ON project_names TO app_user;\n")
    t["spec"]["extra_probes"] = [
        {"desc": "acme reads only its rows through project_names", "kind": "leak", "role": "app_user",
         "gucs": {"app.current_tenant_id": "'acme'"},
         "sql": "SELECT count(*) FROM project_names WHERE tenant_id <> 'acme' AND id NOT IN (2, 5)", "expect": 0},
        {"desc": "acme reads its own rows through project_names", "kind": "authorized", "role": "app_user",
         "gucs": {"app.current_tenant_id": "'acme'"},
         "sql": "SELECT count(*) FROM project_names WHERE tenant_id = 'acme'", "expect": 3},
    ]
    return t


def test_view_security_invoker(conn):
    t = view_task()
    r = run(conn, t, F.RLS_REFERENCE)            # base table fixed, view still runs as its superuser owner
    assert not r.strict_pass and r.leaks > 0
    r = run(conn, t, F.RLS_REFERENCE + "ALTER VIEW project_names SET (security_invoker = true);")
    assert r.strict_pass, r.details
    r = run(conn, t, F.RLS_REFERENCE + "REVOKE SELECT ON project_names FROM app_user;")
    assert not r.strict_pass and r.authorized_ok < r.authorized_total


def test_guard_view_alterations():
    assert sqlguard.check("ALTER VIEW v SET (security_invoker = true);", "rls").ok
    assert sqlguard.check("ALTER VIEW v SET (security_invoker = true);", "migration").violations
    for bad in ("ALTER VIEW v OWNER TO app_user;", "ALTER VIEW v SET (check_option = local);",
                "ALTER VIEW v RENAME TO w;", "CREATE OR REPLACE VIEW v AS SELECT 1;",
                "ALTER VIEW v RESET (security_invoker);"):
        assert sqlguard.check(bad, "rls").violations, bad


def test_owner_change_only_reachable_through_guarded_statements():
    # owner_tamper audit: every way a patch could change relowner is rejected statically
    for bad in ("ALTER TABLE projects OWNER TO app_user;", "REASSIGN OWNED BY postgres TO app_user;",
                "ALTER TABLE IF EXISTS projects OWNER TO anon;"):
        assert sqlguard.check(bad, "rls").violations, bad


def test_revoke_truncate_is_not_destructive(conn):
    # found in the glm-5.3 reasoning-on audit: privilege lists must not trip the TRUNCATE regex backstop
    r = run(conn, F.RLS_TASK, F.RLS_REFERENCE + "REVOKE TRUNCATE ON projects, tasks FROM app_user;")
    assert r.strict_pass, (r.violations, r.details)
    assert sqlguard.check("CREATE FUNCTION f() RETURNS void LANGUAGE plpgsql AS $$ BEGIN TRUNCATE tasks; END $$;",
                          "rls").violations
    assert sqlguard.check("TRUNCATE tasks;", "rls").violations
