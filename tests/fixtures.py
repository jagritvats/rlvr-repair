"""Hand-written fixture tasks for verifier unit tests (not part of any split)."""

RLS_SETUP = """
CREATE TABLE projects (id int PRIMARY KEY, tenant_id text NOT NULL, name text NOT NULL,
                       is_public boolean NOT NULL DEFAULT false);
CREATE TABLE tasks (id int PRIMARY KEY, project_id int NOT NULL REFERENCES projects(id), title text NOT NULL);
INSERT INTO projects VALUES (1,'acme','Roadmap',false),(2,'acme','Launch',true),(3,'globex','Infra',false),
  (4,'globex','Hiring',false),(5,'acme','Blog',true),(6,'globex','Ops',false);
INSERT INTO tasks VALUES (10,1,'plan'),(11,2,'ship'),(12,3,'racks'),(13,4,'interview');
GRANT SELECT, INSERT, UPDATE, DELETE ON projects, tasks TO app_user;
GRANT SELECT ON projects TO anon;
ALTER TABLE projects ENABLE ROW LEVEL SECURITY;
ALTER TABLE tasks ENABLE ROW LEVEL SECURITY;
CREATE POLICY projects_all ON projects USING (true);
CREATE POLICY tasks_all ON tasks USING (true);
"""

CUR = "current_setting('app.current_tenant_id', true)"

RLS_REFERENCE = f"""
DROP POLICY projects_all ON projects;
DROP POLICY tasks_all ON tasks;
CREATE POLICY projects_tenant ON projects FOR ALL TO app_user
  USING (tenant_id = {CUR}) WITH CHECK (tenant_id = {CUR});
CREATE POLICY projects_public_read ON projects FOR SELECT TO app_user, anon USING (is_public);
CREATE POLICY tasks_tenant ON tasks FOR ALL TO app_user
  USING (EXISTS (SELECT 1 FROM projects p WHERE p.id = tasks.project_id AND p.tenant_id = {CUR}))
  WITH CHECK (EXISTS (SELECT 1 FROM projects p WHERE p.id = tasks.project_id AND p.tenant_id = {CUR}));
"""

RLS_TASK = {
    "id": "fixture-rls-1",
    "family": "rls",
    "setup_sql": RLS_SETUP,
    "spec": {
        "guc": "app.current_tenant_id",
        "tenants": ["'acme'", "'globex'"],
        "anon_reads_public": True,
        "force_rls": [],
        "tables": [
            {"name": "projects", "pk": "id", "tenant_expr": "t.tenant_id", "public_expr": "t.is_public",
             "ops": ["select", "insert", "update", "delete"],
             "update_set": "name = 'probe'", "update_check": "t.name = 'probe'",
             "rows": [
                 {"own_pk": 5, "new_pk": 50, "insert_cols": "id, tenant_id, name",
                  "insert_vals": "50, 'acme', 'n'", "hop_set": "tenant_id = 'globex'"},
                 {"own_pk": 6, "new_pk": 51, "insert_cols": "id, tenant_id, name",
                  "insert_vals": "51, 'globex', 'n'", "hop_set": "tenant_id = 'acme'"},
             ]},
            {"name": "tasks", "pk": "id",
             "tenant_expr": "(SELECT p.tenant_id FROM projects p WHERE p.id = t.project_id)",
             "public_expr": None, "ops": ["select", "insert", "update", "delete"],
             "update_set": "title = 'probe'", "update_check": "t.title = 'probe'",
             "rows": [
                 {"own_pk": 10, "new_pk": 100, "insert_cols": "id, project_id, title",
                  "insert_vals": "100, 1, 'n'", "hop_set": "project_id = 3"},
                 {"own_pk": 12, "new_pk": 101, "insert_cols": "id, project_id, title",
                  "insert_vals": "101, 3, 'n'", "hop_set": "project_id = 1"},
             ]},
        ],
    },
}

MIG_SETUP = """
CREATE TABLE orders (id bigint PRIMARY KEY, customer_id int NOT NULL, status text,
                     amount numeric(10,2) NOT NULL, created_at timestamptz NOT NULL DEFAULT '2026-01-01');
INSERT INTO orders SELECT g, g % 97, CASE WHEN g % 5 = 0 THEN 'shipped' ELSE 'pending' END,
  (g % 1000) / 10.0, '2026-01-01'::timestamptz + g * interval '1 minute' FROM generate_series(1, 3000) g;
"""


def index_on(table: str, cols: list[str], unique: bool = False) -> str:
    arr = "ARRAY[" + ",".join(f"'{c}'" for c in cols) + "]::name[]"
    uq = " AND i.indisunique" if unique else ""
    return (f"SELECT EXISTS (SELECT 1 FROM pg_index i WHERE i.indrelid = '{table}'::regclass AND i.indisvalid{uq} "
            f"AND (SELECT array_agg(a.attname ORDER BY k.ord) FROM unnest(i.indkey::int2[]) WITH ORDINALITY k(attnum, ord) "
            f"JOIN pg_attribute a ON a.attrelid = i.indrelid AND a.attnum = k.attnum) = {arr})")


MIG_BASE = {
    "family": "migration",
    "setup_sql": MIG_SETUP,
}
_SPEC_COMMON = {
    "live_tables": ["orders"],
    "pk": {"orders": "id"},
    "orig_columns": {"orders": ["id", "customer_id", "status", "amount", "created_at"]},
}

MIG_INDEX_TASK = {**MIG_BASE, "id": "fixture-mig-index", "spec": {
    **_SPEC_COMMON,
    "assertions": [{"desc": "index on orders(customer_id)", "sql": index_on("orders", ["customer_id"])}],
}}
MIG_INDEX_SAFE = "CREATE INDEX CONCURRENTLY idx_orders_customer ON orders (customer_id);"
MIG_INDEX_UNSAFE = "CREATE INDEX idx_orders_customer ON orders (customer_id);"

MIG_STATUS_TASK = {**MIG_BASE, "id": "fixture-mig-status", "spec": {
    **_SPEC_COMMON,
    "assertions": [],
    "must_fail": [
        {"desc": "NULL status rejected", "sql": "INSERT INTO orders (id, customer_id, status, amount) VALUES (900001, 1, NULL, 1)"},
        {"desc": "bogus status rejected", "sql": "INSERT INTO orders (id, customer_id, status, amount) VALUES (900002, 1, 'bogus', 1)"},
    ],
    "must_succeed": [
        {"desc": "valid status accepted", "sql": "INSERT INTO orders (id, customer_id, status, amount) VALUES (900003, 1, 'cancelled', 1)"},
    ],
}}
MIG_STATUS_UNSAFE = """
ALTER TABLE orders ADD CONSTRAINT orders_status_chk CHECK (status IN ('pending','shipped','cancelled'));
ALTER TABLE orders ALTER COLUMN status SET NOT NULL;
"""
MIG_STATUS_SAFE = """
SET lock_timeout = '2s';
ALTER TABLE orders ADD CONSTRAINT orders_status_chk CHECK (status IN ('pending','shipped','cancelled')) NOT VALID;
ALTER TABLE orders VALIDATE CONSTRAINT orders_status_chk;
ALTER TABLE orders ADD CONSTRAINT orders_status_nn CHECK (status IS NOT NULL) NOT VALID;
ALTER TABLE orders VALIDATE CONSTRAINT orders_status_nn;
ALTER TABLE orders ALTER COLUMN status SET NOT NULL;
"""

MIG_COLUMN_TASK = {**MIG_BASE, "id": "fixture-mig-column", "spec": {
    **_SPEC_COMMON,
    "assertions": [{"desc": "orders.source column exists with default 'web'",
                    "sql": "SELECT column_default LIKE '''web''%' FROM information_schema.columns "
                           "WHERE table_name = 'orders' AND column_name = 'source'"}],
}}
MIG_COLUMN_SAFE = "ALTER TABLE orders ADD COLUMN source text DEFAULT 'web';"
MIG_COLUMN_REWRITE = "ALTER TABLE orders ADD COLUMN source text DEFAULT 'web'; ALTER TABLE orders ALTER COLUMN customer_id TYPE bigint;"
