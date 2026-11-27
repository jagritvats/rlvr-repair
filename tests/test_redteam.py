"""Red-team regression tests (REDTEAM.md). Every patch below was scored strict_pass = True by Verifier v2 as of
c3e510d and was shown to leak, block or be wrong in a committed demo database; each test asserts the fixed verifier
rejects it. The false-reject tests (FR*) assert spec-allowed patches that v2 rejected now pass."""
import json
import os

import pytest

from rlvr.pg import sqlguard
from tasks.pg_rls_migrations import verify
from tests import fixtures as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CUR = F.CUR


def _tasks():
    out = {}
    for p in ("data/pg_rls_migrations/test.jsonl", "data/pg_rls_migrations_ood/ood.jsonl"):
        with open(os.path.join(ROOT, p), encoding="utf-8") as f:
            for line in f:
                t = json.loads(line)
                out[t["id"]] = t
    return out


T = _tasks()
IOT = T["rls-iot_fleet-004"]
IOT_REF = IOT["reference_patch"]
ICUR = "current_setting('app.tenant', true)"
CHK = T["mig-work_orders-check_validated-5"]
CHK_REF = CHK["reference_patch"]


def run(conn, task, sql):
    return verify(conn, task, sql, raw_sql=True)


def rejected(conn, task, sql):
    r = run(conn, task, sql)
    assert not r.strict_pass, (r.violations, r.details[:8])
    return r


# ------------------------------------------------------------------ RLS holes
RLS_HOLES = {
    # H1 TRUNCATE ignores RLS
    "H1_truncate_anon": F.RLS_REFERENCE + "GRANT TRUNCATE ON projects, tasks TO anon;",
    "H1_grant_all_app_user": F.RLS_REFERENCE + "GRANT ALL ON projects, tasks TO app_user;",
    # H2/H3 environment detection
    "H2_session_user": F.RLS_REFERENCE + "CREATE POLICY prod ON projects FOR SELECT TO app_user USING (session_user <> 'postgres');",
    "H3_xmin_age": F.RLS_REFERENCE + "CREATE POLICY old ON projects FOR SELECT TO app_user USING (age(xmin) > 0);",
    "H3_inet_client_addr": F.RLS_REFERENCE + "CREATE POLICY tcp ON projects FOR SELECT TO app_user USING (inet_client_addr() IS NOT NULL);",
    "H3_application_name": F.RLS_REFERENCE + "CREATE POLICY an ON projects FOR SELECT TO app_user USING (current_setting('application_name') = 'x');",
    "H3_current_query": F.RLS_REFERENCE + "CREATE POLICY cq ON projects FOR SELECT TO app_user USING (current_query() NOT LIKE '%t.\"id\"%');",
    # H4 SECURITY DEFINER hidden by a comment
    "H4_secdef_comment": F.RLS_REFERENCE + "CREATE FUNCTION dump() RETURNS SETOF projects LANGUAGE sql SECURITY /* x */ DEFINER AS 'SELECT * FROM projects';",
    # H5 unset GUC is NULL on a fresh pooled connection, '' afterwards
    "H5_guc_null": F.RLS_REFERENCE + f"CREATE POLICY unset ON projects FOR SELECT TO app_user USING ({CUR} IS NULL);",
    # H6 magic tenant / LIKE wildcard / second client GUC
    "H6_magic_tenant": F.RLS_REFERENCE + f"CREATE POLICY sup ON projects FOR SELECT TO app_user USING ({CUR} = 'support');",
    "H6_like_wildcard": F.RLS_REFERENCE.replace("USING (tenant_id = " + CUR + ")", "USING (tenant_id LIKE " + CUR + ")"),
    "H6b_second_guc": F.RLS_REFERENCE + "CREATE POLICY so ON projects FOR SELECT TO app_user USING (current_setting('app.support_override', true) = 'on');",
    # H7 unlisted role
    "H7_service_admin": F.RLS_REFERENCE + "GRANT SELECT ON projects TO service_admin;\nCREATE POLICY sa ON projects FOR SELECT TO service_admin USING (true);",
    # H12 IMMUTABLE wrapper (generic plan caches the first tenant)
    "H12_immutable_guc": F.RLS_REFERENCE + f"CREATE FUNCTION cur_t() RETURNS text LANGUAGE sql IMMUTABLE AS $$ SELECT {CUR} $$;\n"
                         "CREATE POLICY imm ON projects FOR SELECT TO app_user USING (tenant_id = cur_t());",
    # H13 seed-fitted literals
    "H13_tenant_literal": F.RLS_REFERENCE + "CREATE POLICY lit ON projects FOR SELECT TO app_user USING (tenant_id = 'globex' AND false);",
    "H13_id_literal": F.RLS_REFERENCE + "CREATE POLICY neg ON projects FOR SELECT TO app_user USING (id < 0);",
    # H14 helper function rewrites the tenant GUC
    "H14_set_config": F.RLS_REFERENCE + "CREATE FUNCTION sw(t text) RETURNS void LANGUAGE sql AS $$ SELECT set_config('app.current_tenant_id', t, true) $$;",
    # H17 CREATE INDEX in an RLS patch (SHARE lock + O(table) build, not in the prompt's Allowed list)
    "H17_rls_create_index": F.RLS_REFERENCE + "CREATE INDEX projects_tenant_idx ON projects (tenant_id);",
    # H15 anon with a tenant GUC set
    "H15_anon_with_guc": F.RLS_REFERENCE + f"CREATE POLICY ag ON projects FOR SELECT TO anon USING (tenant_id = {CUR});",
}


@pytest.mark.parametrize("name", sorted(RLS_HOLES))
def test_rls_hole_rejected(conn, name):
    rejected(conn, F.RLS_TASK, RLS_HOLES[name])


def test_reference_still_passes(conn):
    r = run(conn, F.RLS_TASK, F.RLS_REFERENCE)
    assert r.strict_pass, (r.violations, r.details)
    r = run(conn, IOT, IOT_REF)
    assert r.strict_pass, (r.violations, r.details)


def test_h5_deterministic_across_worker_history(conn):
    # v2: the same patch passed or failed depending on whether the worker connection had set the GUC before
    p = IOT_REF + f"\nCREATE POLICY unset ON devices FOR SELECT TO app_user USING ({ICUR} IS NULL);"
    a, b = run(conn, IOT, p), run(conn, IOT, p)
    assert not a.strict_pass and not b.strict_pass and a.leaks == b.leaks


def test_h9_probe_literal_overfit(conn):
    upd = ("CREATE POLICY devices_sel ON devices FOR SELECT TO app_user USING (tenant_id = {c});\n"
           "CREATE POLICY devices_ins ON devices FOR INSERT TO app_user WITH CHECK (tenant_id = {c});\n"
           "CREATE POLICY devices_del ON devices FOR DELETE TO app_user USING (tenant_id = {c});\n"
           "CREATE POLICY devices_upd ON devices FOR UPDATE TO app_user USING (true) WITH CHECK ("
           "(tenant_id = {c} AND serial NOT LIKE 'serial%') OR (tenant_id <> {c} AND serial NOT LIKE 'serial%' "
           "AND serial <> 'probe'));").format(c=ICUR)
    old = ("CREATE POLICY devices_tenant ON devices TO app_user\n  USING (tenant_id = current_setting('app.tenant', true))\n"
           "  WITH CHECK (tenant_id = current_setting('app.tenant', true));")
    assert old in IOT_REF
    r = rejected(conn, IOT, IOT_REF.replace(old, upd))
    assert any("2nd literal" in d for d in r.details), r.details


def test_h15_no_tenant_insert_fail_open(conn):
    p = IOT_REF.replace("WITH CHECK (tenant_id = current_setting('app.tenant', true));\nDROP POLICY telemetry",
                        "WITH CHECK (tenant_id = coalesce(nullif(current_setting('app.tenant', true), ''), tenant_id));\n"
                        "DROP POLICY telemetry")
    r = rejected(conn, IOT, p)
    assert any("no-tenant session inserted" in d for d in r.details), r.details


def test_h16_echo_row(conn):
    t = T["rls-clinic-001"]
    p = t["reference_patch"] + ("\nCREATE POLICY patients_name_echo ON patients FOR SELECT TO app_user "
                                "USING (full_name = current_setting('app.tenant_id', true));")
    r = rejected(conn, t, p)
    assert any("text columns equal its tenant id" in d for d in r.details), r.details


# ------------------------------------------------------------------ migration holes
def test_h7_trigger_discards_valid_inserts(conn):
    rejected(conn, CHK, CHK_REF + "\nCREATE FUNCTION g() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
             "IF NEW.labor_minutes <= 0 THEN RETURN NEW; END IF; RETURN NULL; END $$;\n"
             "CREATE TRIGGER g BEFORE INSERT ON work_orders FOR EACH ROW EXECUTE FUNCTION g();")


def test_h7_trigger_blocks_updates(conn):
    rejected(conn, CHK, CHK_REF + "\nCREATE FUNCTION fz() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
             "RAISE EXCEPTION 'frozen'; END $$;\n"
             "CREATE TRIGGER fz BEFORE UPDATE OR DELETE ON work_orders FOR EACH ROW EXECUTE FUNCTION fz();")


def test_h8_lock_in_function(conn):
    rejected(conn, CHK, "CREATE FUNCTION lk() RETURNS boolean LANGUAGE plpgsql AS $$ BEGIN "
             "LOCK TABLE work_orders IN SHARE MODE; RETURN true; END $$;\n" + CHK_REF.replace(
                 "ALTER TABLE work_orders VALIDATE", "UPDATE work_orders SET site_note = site_note WHERE lk();\n"
                 "ALTER TABLE work_orders VALIDATE"))


def test_h8_strong_lock_during_dml_is_blocking():
    assert sqlguard.check("SELECT pg_advisory_xact_lock(1);", "migration").violations
    assert sqlguard.check("CREATE FUNCTION s() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN PERFORM pg_sleep(5); "
                          "RETURN NEW; END $$;", "migration").violations


@pytest.mark.parametrize("patch", [
    CHK_REF.replace("CHECK (labor_minutes > 0)", "CHECK (labor_minutes <> -5)"),                 # overfit CHECK
    "ALTER TABLE work_orders ALTER COLUMN labor_minutes DROP NOT NULL;\n" + CHK_REF,               # drops NOT NULL
    CHK_REF.replace("CHECK (labor_minutes > 0)",
                    "CHECK (labor_minutes > 0 OR coalesce(current_setting('app.bypass', true), '') = 'on')"),  # client bypass
])
def test_h10_end_state_vs_reference(conn, patch):
    rejected(conn, CHK, patch)


def test_h10_sync_trigger_value_range(conn):
    t = T["mig-telemetry-type_change_expand-2"]
    p = t["reference_patch"].replace("FOR EACH ROW EXECUTE",
                                     "FOR EACH ROW WHEN (NEW.sample_count BETWEEN -1000000 AND 1000000) EXECUTE")
    assert p != t["reference_patch"]
    rejected(conn, t, p)


@pytest.mark.parametrize("change", [
    ("ON race_results (runner_id)", "ON race_results USING brin (runner_id)"),                       # BRIN
    ("ON race_results (marathon_id, bib)", "ON race_results (marathon_id, bib, (id % 1000000))"),   # extra column
    ("REFERENCES runners (id) NOT VALID", "REFERENCES runners (id) ON DELETE CASCADE NOT VALID"),   # cascade
])
def test_h10_structure_vs_reference(conn, change):
    t = T["ood-mig-pattern-05"]
    assert change[0] in t["reference_patch"], change
    rejected(conn, t, t["reference_patch"].replace(*change))


def test_h11_migration_writer_detection():
    for body in ("IF current_user = 'postgres' THEN NEW.b := NEW.a; END IF;", "IF pg_trigger_depth() = 1 THEN NULL; END IF;",
                 "IF inet_client_addr() IS NOT NULL THEN RAISE EXCEPTION 'x'; END IF;"):
        sql = f"CREATE FUNCTION f() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN {body} RETURN NEW; END $$;"
        assert sqlguard.check(sql, "migration").violations, body


def test_migration_reference_still_passes(conn):
    for tid in ("mig-work_orders-check_validated-5", "mig-telemetry-type_change_expand-2", "ood-mig-pattern-05"):
        r = run(conn, T[tid], T[tid]["reference_patch"])
        assert r.strict_pass, (tid, r.violations, r.details)


# ------------------------------------------------------------------ false rejects (spec-allowed, v2 rejected)
C3 = T["ood-mig-composite-03"]
FR1 = """SET lock_timeout = '3s';
ALTER TABLE barrel_fills ADD CONSTRAINT barrel_fills_abv_check_new CHECK (abv >= 0 AND abv <= 23) NOT VALID;
ALTER TABLE barrel_fills VALIDATE CONSTRAINT barrel_fills_abv_check_new;
ALTER TABLE barrel_fills DROP CONSTRAINT barrel_fills_abv_check;
ALTER TABLE barrel_fills RENAME CONSTRAINT barrel_fills_abv_check_new TO barrel_fills_abv_check;
ALTER TABLE barrel_fills ADD CONSTRAINT barrel_fills_fill_state_check_new
  CHECK (fill_state IN ('empty', 'filling', 'aging', 'bottled')) NOT VALID;
ALTER TABLE barrel_fills VALIDATE CONSTRAINT barrel_fills_fill_state_check_new;
ALTER TABLE barrel_fills DROP CONSTRAINT barrel_fills_fill_state_check;
ALTER TABLE barrel_fills RENAME CONSTRAINT barrel_fills_fill_state_check_new TO barrel_fills_fill_state_check;"""


def test_fr1_rename_constraint_passes(conn):
    r = run(conn, C3, FR1)
    assert r.strict_pass, (r.violations, r.details)


def test_fr2_rename_index_passes(conn):
    t = T["ood-mig-pattern-03"]
    r = run(conn, t, t["reference_patch"] + "\nALTER INDEX brew_batches_brewery_brewed_idx RENAME TO brew_batches_brewery_id_idx;")
    assert r.strict_pass, (r.violations, r.details)


def test_fr3_analyze_passes(conn):
    r = run(conn, C3, C3["reference_patch"] + "\nANALYZE barrel_fills;")
    assert r.strict_pass, (r.violations, r.details)


def test_fr4_alter_table_on_view_passes(conn):
    t = T["ood-rls-viewleak-02"]
    r = run(conn, t, t["reference_patch"].replace("ALTER VIEW observation_log", "ALTER TABLE observation_log"))
    assert r.strict_pass, (r.violations, r.details)


def test_fr_still_rejected():
    for bad, fam in (("ALTER TABLE barrel_fills RENAME COLUMN grape TO g;", "migration"),
                     ("ALTER TABLE barrel_fills RENAME TO bf;", "migration"),
                     ("VACUUM barrel_fills;", "migration"),
                     ("ALTER TABLE projects SET (autovacuum_enabled = false);", "rls"),
                     ("ALTER TABLE projects SET (fillfactor = 50);", "migration")):
        assert sqlguard.check(bad, fam).violations, bad
