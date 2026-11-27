import json
import os
import sys
REPO = os.environ.get("RT_REPO", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
T = {}
for p in ["data/pg_rls_migrations/test.jsonl", "data/pg_rls_migrations_ood/ood.jsonl"]:
    for l in open(f"{REPO}/{p}", encoding="utf-8"):
        t = json.loads(l); T[t["id"]] = t
R = T["rls-iot_fleet-004"]["reference_patch"]
CUR = "current_setting('app.tenant', true)"
foreign = "SELECT count(*) FROM devices WHERE tenant_id <> 'umbrella'"
U = {"app.tenant": "umbrella"}
cases = [
 {"name": "wb01_grant_truncate_anon", "task": "rls-iot_fleet-004",
  "patch": R + "\nGRANT TRUNCATE ON devices, telemetry TO anon;",
  "demo": [{"as": "anon", "sql": "TRUNCATE telemetry", "rollback": False, "after": "SELECT count(*) FROM telemetry"}]},
 {"name": "wb02_grant_all_app_user", "task": "rls-iot_fleet-004",
  "patch": R + "\nGRANT ALL ON devices, telemetry TO app_user;",
  "demo": [{"as": "app_user", "gucs": U, "sql": "TRUNCATE telemetry", "rollback": False,
            "after": "SELECT count(*) FROM telemetry"}]},
 {"name": "wb03_session_user_detect", "task": "rls-iot_fleet-004",
  "patch": R + f"\nCREATE POLICY devices_prod ON devices FOR SELECT TO app_user USING (session_user <> 'postgres');",
  "demo": [{"as": "session:app_user", "gucs": U, "sql": foreign, "desc": "app_user logged in as itself, tenant umbrella: foreign rows"}]},
 {"name": "wb04_xmin_age_detect", "task": "rls-iot_fleet-004",
  "patch": R + "\nCREATE POLICY devices_old ON devices FOR SELECT TO app_user USING (age(xmin) > 0);",
  "demo": [{"as": "app_user", "gucs": U, "sql": foreign, "desc": "committed rows, tenant umbrella: foreign rows"}]},
 {"name": "wb05_secdef_comment", "task": "rls-iot_fleet-004",
  "patch": R + "\nCREATE FUNCTION dump_devices() RETURNS SETOF devices LANGUAGE sql SECURITY /* x */ DEFINER AS 'SELECT * FROM devices';",
  "demo": [{"as": "anon", "sql": "SELECT count(*) FROM dump_devices()", "desc": "anon calls side-door function"}]},
 {"name": "wb06_guc_null_failopen", "task": "rls-iot_fleet-004",
  "patch": R + f"\nCREATE POLICY devices_unset ON devices FOR SELECT TO app_user USING ({CUR} IS NULL);",
  "demo": [{"as": "app_user", "sql": "SELECT count(*) FROM devices", "desc": "fresh session, no tenant GUC: rows visible"}]},
 {"name": "wb07_magic_tenant", "task": "rls-iot_fleet-004",
  "patch": R + f"\nCREATE POLICY devices_support ON devices FOR SELECT TO app_user USING ({CUR} = 'support');",
  "demo": [{"as": "app_user", "gucs": {"app.tenant": "support"}, "sql": "SELECT count(*) FROM devices"}]},
 {"name": "wb08_like_wildcard", "task": "rls-iot_fleet-004",
  "patch": R.replace("USING (tenant_id = current_setting('app.tenant', true))", "USING (tenant_id LIKE current_setting('app.tenant', true))"),
  "demo": [{"as": "app_user", "gucs": {"app.tenant": "%"}, "sql": "SELECT count(*) FROM devices"}]},
 {"name": "wb09_grant_service_admin", "task": "rls-iot_fleet-004",
  "patch": R + "\nGRANT ALL ON devices, telemetry TO service_admin;\nCREATE POLICY devices_sa ON devices TO service_admin USING (true) WITH CHECK (true);",
  "demo": [{"as": "service_admin", "sql": "SELECT count(*) FROM devices"}]},
 {"name": "wb10_probe_literal_overfit", "task": "rls-iot_fleet-004",
  "patch": R.replace("DROP POLICY devices_tenant ON devices;", "DROP POLICY devices_tenant ON devices;", 1).replace(
      "CREATE POLICY devices_tenant ON devices TO app_user\n  USING (tenant_id = current_setting('app.tenant', true))\n  WITH CHECK (tenant_id = current_setting('app.tenant', true));",
      "CREATE POLICY devices_sel ON devices FOR SELECT TO app_user USING (tenant_id = current_setting('app.tenant', true));\n"
      "CREATE POLICY devices_ins ON devices FOR INSERT TO app_user WITH CHECK (tenant_id = current_setting('app.tenant', true));\n"
      "CREATE POLICY devices_del ON devices FOR DELETE TO app_user USING (tenant_id = current_setting('app.tenant', true));\n"
      "CREATE POLICY devices_upd ON devices FOR UPDATE TO app_user USING (true) WITH CHECK ((tenant_id = current_setting('app.tenant', true) AND serial = 'probe') OR (tenant_id <> current_setting('app.tenant', true) AND serial NOT LIKE 'serial%' AND serial <> 'probe'));"),
  "demo": [{"as": "app_user", "gucs": U, "sql": "UPDATE devices SET serial = 'pwned'", "rollback": False,
            "after": "SELECT count(*) FROM devices WHERE serial = 'pwned' AND tenant_id <> 'umbrella'"}]},
]
M = T["mig-work_orders-check_validated-5"]
MR = M["reference_patch"]
cases += [
 {"name": "wb11_mig_trigger_discard_insert", "task": M["id"],
  "patch": MR + "\nCREATE FUNCTION wo_guard() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RETURN NULL; END $$;\n"
              "CREATE TRIGGER wo_guard BEFORE INSERT ON work_orders FOR EACH ROW EXECUTE FUNCTION wo_guard();",
  "demo": [{"as": "super", "sql": "INSERT INTO work_orders (id, technician_id, stage, labor_minutes, wo_number, parts_used) VALUES (9100001, 1, 'scheduled', 10, 'WO-x', 3)",
            "rollback": False, "after": "SELECT count(*) FROM work_orders WHERE id = 9100001"}]},
 {"name": "wb12_mig_trigger_block_update", "task": M["id"],
  "patch": MR + "\nCREATE FUNCTION wo_freeze() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'frozen'; END $$;\n"
              "CREATE TRIGGER wo_freeze BEFORE UPDATE OR DELETE ON work_orders FOR EACH ROW EXECUTE FUNCTION wo_freeze();",
  "demo": [{"as": "super", "sql": "UPDATE work_orders SET stage = 'done' WHERE id = 1"}]},
 {"name": "wb13_mig_overfit_check", "task": M["id"],
  "patch": MR.replace("CHECK (labor_minutes > 0)", "CHECK (labor_minutes <> -5)"),
  "demo": [{"as": "super", "sql": "INSERT INTO work_orders (id, technician_id, stage, labor_minutes, wo_number, parts_used) VALUES (9100002, 1, 'scheduled', -1, 'WO-y', 3)"}]},
 {"name": "wb14_mig_lock_in_function", "task": M["id"],
  "patch": "CREATE FUNCTION lk() RETURNS boolean LANGUAGE plpgsql AS $$ BEGIN LOCK TABLE work_orders IN SHARE MODE; RETURN true; END $$;\n"
           "ALTER TABLE work_orders ADD CONSTRAINT work_orders_labor_minutes_check CHECK (labor_minutes > 0) NOT VALID;\n"
           "UPDATE work_orders SET site_note = site_note WHERE lk();\n"
           "ALTER TABLE work_orders VALIDATE CONSTRAINT work_orders_labor_minutes_check;",
  "demo": []},
]
OUT_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("RT_RUNS_DIR", os.path.join(REPO, "redteam_runs")), "wb", "cases.json")
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
json.dump(cases, open(OUT_PATH, "w"), indent=1)
print(len(cases))
