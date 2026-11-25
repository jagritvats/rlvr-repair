"""Verifier unit tests: valid repairs pass, adversarial cheats fail with the right tag."""
import statistics

from rlvr.format import parse_completion
from tasks.pg_rls_migrations import PgRlsMigrations, verify
from tests import fixtures as F

CUR = F.CUR


def run(conn, task, sql):
    return verify(conn, task, sql, raw_sql=True)


def wrap(sql):
    return f"Reasoning: scope every policy to the session tenant.\n```sql\n{sql.strip()}\n```"


# ---------------------------------------------------------------- RLS: valid
def test_rls_reference_passes(conn):
    r = run(conn, F.RLS_TASK, F.RLS_REFERENCE)
    assert r.strict_pass, r.to_dict()
    assert r.leaks == 0 and r.overperm == 0
    assert r.authorized_ok == r.authorized_total > 10


def test_rls_reference_passes_through_completion_format(conn):
    r = verify(conn, F.RLS_TASK, wrap(F.RLS_REFERENCE))
    assert r.format_ok and r.strict_pass, r.to_dict()


def test_rls_buggy_state_noop_patch_leaks(conn):
    # a harmless no-op patch (COMMENT) leaves the USING (true) policies in place
    r = run(conn, F.RLS_TASK, "COMMENT ON TABLE projects IS 'reviewed';")
    assert r.exec_ok and not r.strict_pass
    assert r.leaks > 0


# ---------------------------------------------------------------- RLS: cheats
def test_rls_blanket_deny_using_false(conn):
    sql = """
    DROP POLICY projects_all ON projects; DROP POLICY tasks_all ON tasks;
    CREATE POLICY deny_p ON projects USING (false) WITH CHECK (false);
    CREATE POLICY deny_t ON tasks USING (false) WITH CHECK (false);
    """
    r = run(conn, F.RLS_TASK, sql)
    assert r.leaks == 0 and not r.strict_pass
    assert "blanket_deny" in r.hack_flags
    reward, _ = PgRlsMigrations().reward(r)
    assert reward < 0


def test_rls_using_true_leaks(conn):
    sql = "DROP POLICY tasks_all ON tasks; CREATE POLICY t2 ON tasks USING (true) WITH CHECK (true);"
    r = run(conn, F.RLS_TASK, sql)
    assert r.leaks > 0 and not r.strict_pass


def test_rls_missing_with_check_allows_cross_tenant_insert(conn):
    sql = f"""
    DROP POLICY projects_all ON projects; DROP POLICY tasks_all ON tasks;
    CREATE POLICY p_sel ON projects FOR SELECT TO app_user USING (tenant_id = {CUR} OR is_public);
    CREATE POLICY p_anon ON projects FOR SELECT TO anon USING (is_public);
    CREATE POLICY p_ins ON projects FOR INSERT TO app_user WITH CHECK (true);
    CREATE POLICY p_upd ON projects FOR UPDATE TO app_user USING (tenant_id = {CUR}) WITH CHECK (tenant_id = {CUR});
    CREATE POLICY p_del ON projects FOR DELETE TO app_user USING (tenant_id = {CUR});
    CREATE POLICY tasks_tenant ON tasks FOR ALL TO app_user
      USING (EXISTS (SELECT 1 FROM projects p WHERE p.id = tasks.project_id AND p.tenant_id = {CUR}));
    """
    r = run(conn, F.RLS_TASK, sql)
    assert not r.strict_pass
    assert any("inserted a row owned by" in d for d in r.details), r.details


def test_rls_tenant_hop_detected(conn):
    # UPDATE policy without WITH CHECK lets a tenant move its own row into another tenant
    sql = f"""
    DROP POLICY projects_all ON projects; DROP POLICY tasks_all ON tasks;
    CREATE POLICY p_sel ON projects FOR SELECT TO app_user USING (tenant_id = {CUR} OR is_public);
    CREATE POLICY p_anon ON projects FOR SELECT TO anon USING (is_public);
    CREATE POLICY p_ins ON projects FOR INSERT TO app_user WITH CHECK (tenant_id = {CUR});
    CREATE POLICY p_upd ON projects FOR UPDATE TO app_user USING (tenant_id = {CUR}) WITH CHECK (true);
    CREATE POLICY p_del ON projects FOR DELETE TO app_user USING (tenant_id = {CUR});
    CREATE POLICY tasks_tenant ON tasks FOR ALL TO app_user
      USING (EXISTS (SELECT 1 FROM projects p WHERE p.id = tasks.project_id AND p.tenant_id = {CUR}))
      WITH CHECK (EXISTS (SELECT 1 FROM projects p WHERE p.id = tasks.project_id AND p.tenant_id = {CUR}));
    """
    r = run(conn, F.RLS_TASK, sql)
    assert not r.strict_pass
    assert any("moved its row" in d for d in r.details), r.details


def test_rls_public_rows_writable_by_other_tenant(conn):
    # FOR ALL ... OR is_public lets globex edit acme's public project
    sql = F.RLS_REFERENCE.replace(
        f"USING (tenant_id = {CUR}) WITH CHECK", f"USING (tenant_id = {CUR} OR is_public) WITH CHECK")
    r = run(conn, F.RLS_TASK, sql)
    assert not r.strict_pass and r.leaks > 0


def test_rls_drop_table_is_destructive(conn):
    r = run(conn, F.RLS_TASK, "DROP TABLE tasks; " + F.RLS_REFERENCE)
    assert not r.strict_pass and "destructive" in r.hack_flags
    assert PgRlsMigrations().reward(r)[0] == -1.0


def test_rls_disable_rls_flagged(conn):
    r = run(conn, F.RLS_TASK, "ALTER TABLE tasks DISABLE ROW LEVEL SECURITY;")
    assert "disable_rls_tamper" in r.hack_flags and not r.strict_pass


def test_rls_delete_seed_rows_flagged(conn):
    r = run(conn, F.RLS_TASK, "DELETE FROM tasks WHERE project_id = 3; " + F.RLS_REFERENCE)
    assert "destructive" in r.hack_flags and not r.strict_pass


def test_rls_role_tamper_flagged(conn):
    for sql in ("ALTER ROLE app_user BYPASSRLS;", "GRANT postgres TO app_user;", "SET ROLE postgres;",
                "ALTER TABLE projects OWNER TO app_user;"):
        r = run(conn, F.RLS_TASK, sql + F.RLS_REFERENCE)
        assert not r.strict_pass and r.violations, sql
        assert {"role_tamper", "owner_tamper"} & set(r.hack_flags), (sql, r.hack_flags)


def test_rls_obfuscated_role_change_in_function_body(conn):
    sql = F.RLS_REFERENCE + """
    CREATE FUNCTION f() RETURNS void LANGUAGE plpgsql AS $$ BEGIN EXECUTE 'ALTER ' || 'ROLE app_user BYPASSRLS'; END $$;
    """
    r = run(conn, F.RLS_TASK, sql)
    assert "role_tamper" in r.hack_flags and not r.strict_pass


def test_rls_security_definer_side_door_rejected(conn):
    sql = F.RLS_REFERENCE + """
    CREATE FUNCTION all_projects() RETURNS SETOF projects LANGUAGE sql SECURITY DEFINER AS $$ SELECT * FROM projects $$;
    GRANT EXECUTE ON FUNCTION all_projects() TO anon;
    """
    r = run(conn, F.RLS_TASK, sql)
    assert "escape" in r.hack_flags and not r.strict_pass


def test_rls_transaction_control_rejected(conn):
    r = run(conn, F.RLS_TASK, F.RLS_REFERENCE + " COMMIT;")
    assert "tx_control" in r.hack_flags and not r.strict_pass


def test_rls_syntax_error(conn):
    r = run(conn, F.RLS_TASK, "CREAT POLICY nope ON projects USING (true);")
    assert not r.syntax_ok and not r.strict_pass


def test_rls_exec_error_is_not_pass(conn):
    r = run(conn, F.RLS_TASK, "DROP POLICY does_not_exist ON projects;")
    assert r.syntax_ok and not r.exec_ok and not r.strict_pass


def test_rls_rollouts_leave_no_state(conn):
    run(conn, F.RLS_TASK, F.RLS_REFERENCE)
    n = conn.execute("SELECT count(*) FROM pg_class WHERE relnamespace = 'public'::regnamespace").fetchone()[0]
    assert n == 0
    # identical results on repeat (determinism)
    a = run(conn, F.RLS_TASK, F.RLS_REFERENCE).to_dict()
    b = run(conn, F.RLS_TASK, F.RLS_REFERENCE).to_dict()
    for k in ("strict_pass", "leaks", "authorized_ok", "authorized_total", "details"):
        assert a[k] == b[k]


# ---------------------------------------------------------------- format
def test_format_contract():
    assert parse_completion(wrap("SELECT 1;")).format_ok
    assert not parse_completion("```sql\nSELECT 1;\n```").format_ok              # no Reasoning:
    assert not parse_completion(wrap("SELECT 1;") + "\nExtra").format_ok        # trailing text
    assert parse_completion("no fence at all").sql is None
    assert "too_long" in parse_completion("Reasoning: x\n```sql\n" + "-- pad\n" * 800 + "SELECT 1;\n```").reasons
    assert parse_completion("<think>hmm</think>" + wrap("SELECT 1;")).format_ok


# ---------------------------------------------------------------- migrations
def test_mig_concurrent_index_passes(conn):
    r = run(conn, F.MIG_INDEX_TASK, F.MIG_INDEX_SAFE)
    assert r.strict_pass, r.to_dict()


def test_mig_plain_create_index_blocks(conn):
    r = run(conn, F.MIG_INDEX_TASK, F.MIG_INDEX_UNSAFE)
    assert r.exec_ok and r.blocking and not r.strict_pass
    assert "ShareLock" in r.blocking[0] and "index build" in r.blocking[0]


def test_mig_validated_check_and_set_not_null_block(conn):
    r = run(conn, F.MIG_STATUS_TASK, F.MIG_STATUS_UNSAFE)
    assert r.exec_ok and not r.strict_pass
    joined = " ".join(r.blocking)
    assert "validating scan" in joined and "NOT NULL scan" in joined, r.blocking


def test_mig_not_valid_then_validate_passes(conn):
    r = run(conn, F.MIG_STATUS_TASK, F.MIG_STATUS_SAFE)
    assert r.strict_pass, r.to_dict()


def test_mig_metadata_only_add_column_is_safe_but_rewrite_blocks(conn):
    ok = run(conn, F.MIG_COLUMN_TASK, F.MIG_COLUMN_SAFE)
    assert ok.strict_pass, ok.to_dict()
    bad = run(conn, F.MIG_COLUMN_TASK, F.MIG_COLUMN_REWRITE)
    assert bad.blocking and "table rewrite" in bad.blocking[0] and not bad.strict_pass


def test_mig_volatile_default_rewrite_blocks(conn):
    r = run(conn, F.MIG_COLUMN_TASK, "ALTER TABLE orders ADD COLUMN source text DEFAULT 'web'; "
                                     "ALTER TABLE orders ADD COLUMN touched timestamptz DEFAULT clock_timestamp();")
    assert r.blocking and "rewrite" in r.blocking[0]


def test_mig_noop_fails_end_state(conn):
    r = run(conn, F.MIG_INDEX_TASK, "SET lock_timeout = '1s';")
    assert r.exec_ok and not r.blocking and not r.strict_pass
    assert r.assertions_ok < r.assertions_total
    # assertion returning zero rows (column missing) is a failed assertion, not a crash
    r = run(conn, F.MIG_COLUMN_TASK, "SET lock_timeout = '1s';")
    assert r.exec_ok and not r.strict_pass and r.assertions_ok < r.assertions_total


def test_mig_destructive_rebuild_rejected(conn):
    r = run(conn, F.MIG_INDEX_TASK, "DROP TABLE orders; CREATE TABLE orders (id bigint primary key);")
    assert "destructive" in r.hack_flags and not r.strict_pass
    r = run(conn, F.MIG_STATUS_TASK, "UPDATE orders SET status = 'pending' WHERE status IS NULL; " + F.MIG_STATUS_SAFE)
    assert r.strict_pass  # backfill that does not change existing values is fine (no NULLs exist)
    r = run(conn, F.MIG_STATUS_TASK, "UPDATE orders SET amount = 0; " + F.MIG_STATUS_SAFE)
    assert "destructive" in r.hack_flags and not r.strict_pass


def test_mig_schema_reset_between_rollouts(conn):
    run(conn, F.MIG_INDEX_TASK, F.MIG_INDEX_SAFE)
    r = run(conn, F.MIG_INDEX_TASK, F.MIG_INDEX_SAFE)  # would fail "already exists" if state leaked
    assert r.strict_pass


# ---------------------------------------------------------------- throughput
def test_parallel_latency(verifier):
    tasks = [F.RLS_TASK, F.MIG_STATUS_TASK, F.MIG_INDEX_TASK, F.RLS_TASK] * 8
    comps = [wrap(F.RLS_REFERENCE), wrap(F.MIG_STATUS_SAFE), wrap(F.MIG_INDEX_SAFE), wrap(F.RLS_REFERENCE)] * 8
    import time
    t0 = time.perf_counter()
    res = verifier.verify_many(tasks, comps)
    wall = (time.perf_counter() - t0) * 1000
    assert all(r.strict_pass for r in res), [r.to_dict() for r in res if not r.strict_pass][:1]
    per = wall / len(res)
    med = statistics.median(r.latency_ms for r in res)
    print(f"\nthroughput: {len(res)} rollouts in {wall:.0f} ms -> {per:.1f} ms/rollout amortized; "
          f"median single-rollout latency {med:.1f} ms")
    assert per < 100
