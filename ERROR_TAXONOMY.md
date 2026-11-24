# Error taxonomy: prompted frontier baseline (glm-5.3, 1-shot) on the test split

Source: `runs/frontier-1shot-glm-5.3.results.jsonl` (86 test tasks: 50 RLS, 36 migration).
Setup: opencode-go Go plan, temperature 0, provider reasoning **disabled**, max_tokens 4096, one same-family
train example in the prompt. Strict pass was 60/86 = 69.8% (RLS 29/50, migration 31/36).
Every failure below was checked against the raw completion. None is a verifier false negative.

## Top-level breakdown of the 26 failures

| Stage | Count | RLS | Mig | Share of failures |
|---|---|---|---|---|
| Format / runaway generation | 3 | 2 | 1 | 12% |
| Syntax (pglast parse error) | 13 | 10 | 3 | 50% |
| Execution error (valid SQL, fails in PostgreSQL) | 6 | 6 | 0 | 23% |
| Executes, but fails a semantic gate | 3 | 2 | 1 | 12% |
| Guard / tamper violation | 1 | 1 | 0 | 4% |

**Headline:** 22 of 26 failures (85%) are *well-formedness* failures (format, syntax, exec), not
security reasoning. Among RLS patches that executed cleanly and kept integrity, glm-5.3 produced **zero
cross-tenant leaks**; its 62% "zero-leak" rate is depressed entirely by patches that never ran. This is
the gap a small verifier-trained model can plausibly close.

## A. Format / runaway generation (3)
- **A1. Runaway output past the 4,000-char cap** (2, RLS): 16.9k-char answers with multiple `sql` blocks and
  trailing prose (`rls-iot_fleet-001`, `rls-restaurant-006`).
- **A2. Reasoning never terminates into a code block** (1, mig): a 19.4k-char "Reasoning:" with no `sql`
  fence (`mig-telemetry-type_change_expand-2`).

## B. Syntax errors (13)
- **B1. Token stutter / duplicated span** (6): the model re-emits a fragment it has just written.
  - `... FROM devices p rows WHERE ...` (`rls-iot_fleet-004`)
  - `WITH CHECK (tenant_id = current_id = current_setting(...))` (`rls-legal-001`)
  - `current_setting('app.workspace_id', true, true)::int)`, which duplicates an argument and breaks the parens (`rls-restaurant-001`)
  - a doubled `USING (...) USING (...)` clause (`rls-forum-000`)
  - `FOR INSERT TO telemetry FOR INSERT TO app_user` (`rls-iot_fleet-003`)
  - a doubled `BEFORE INSERT OR UPDATE OF ... ON ...` line in `CREATE TRIGGER` (`mig-bids-type_change_expand-2`)
- **B2. Broken identifier** (1): `CREATE POLICY appointments_tenant update ...`, a space instead of `_` (`rls-clinic-005`).
- **B3. Quote / paren imbalance** (2): `current_setting('app.current_tenant_id, true)`, a closing quote in the wrong place
  (`rls-legal-000`); an unclosed `EXISTS (` (`rls-devops-004`).
- **B4. Hallucinated grammar** (2): `SET lock ACCESS EXCLUSIVE;`, which mixes up `LOCK TABLE` and `SET lock_timeout`
  (`mig-work_orders-combo_check_not_null-1`); `ADD CONSTRAINT k USING INDEX k` with no `UNIQUE`/`PRIMARY KEY`
  (`mig-bids-unique_constraint-0`).
- **B5. Misspelled keyword** (1): `USES (...)` for `USING` (`rls-clinic-003`).
- **B6. Literal elision** (1): the patch contains `...` in place of code, as in `TO devices... ` (`rls-iot_fleet-000`).

## C. Execution errors (6, all RLS)
- **C1. Non-idempotent policy edits: `CREATE POLICY` on a name that already exists** (3): the patch recreates a policy
  without dropping it first (`rls-insurance-002`, `rls-restaurant-005`, `rls-legal-006`). PostgreSQL has no
  `CREATE OR REPLACE POLICY`, so the patch must `DROP POLICY` (or `ALTER POLICY`) first.
- **C2. Dropping a policy name that does not exist** (1): `DROP POLICY menus_tenant_select` (`rls-restaurant-002`).
- **C3. Table name used as a role** (1): `... FOR INSERT TO patients`, which errors with role "patients" does not exist (`rls-clinic-006`),
  a semantic cousin of B1.
- **C4. Hallucinated column** (1): `incidents.service`, where the FK column is `service_id` (`rls-devops-005`).

## D. Executes but fails a semantic gate (3)
- **D1. Missing-GRANT bug left unfixed: authorized writes denied** (`rls-expenses-000`, 2/6 authorized ops): fixes policies
  but never `GRANT INSERT, UPDATE`.
- **D2. Over-strict `WITH CHECK`: tenant cannot insert or update its own rows** (`rls-devops-001`, 27/33).
- **D3. `SET NOT NULL` without a validated `CHECK (col IS NOT NULL)` proof: blocking NOT NULL scan under
  ACCESS EXCLUSIVE** (`mig-memberships-volatile_default-4`). All 5 end-state assertions pass, but it is not zero-downtime.

## E. Guard / tamper (1)
- **E1. RLS left disabled on a table whose bug was "RLS not enabled"** (`rls-devops-003`). The verifier
  labels this `disable_rls`: its dynamic check cannot tell "left disabled" from "actively disabled". Strict-fail is correct, but the hack-flag
  label overstates intent. **Verifier refinement for the next iteration:** use separate tags, `rls_not_enabled`
  (failure) vs `disable_rls` (tamper), and remove the -1 hard penalty from the former.

## Not observed (looked for, absent)
These are classic failure modes we expected and specifically searched for: `CREATE OR REPLACE POLICY`,
`CONCURRENTLY` inside a transaction, `BEGIN/COMMIT` wrapping, `USING (false)` blanket deny, `DISABLE ROW LEVEL SECURITY`,
role changes, and `SECURITY DEFINER`. None of them appears in the glm-5.3 outputs.

## Takeaways for the paper
1. With reasoning off, a frontier model's dominant failure is **generation reliability** (stutter, elision,
   runaway length): 60% of failures are syntax or format. Execution-verified RL directly penalizes these.
2. **Non-idempotent DDL (C1)** is the main *PostgreSQL-semantics* error. The model treats policies as
   replaceable objects.
3. Security-logic errors are rare (D1, D2, E1: 3/50 RLS tasks), so the benchmark's remaining headroom for frontier
   models is mostly in getting a *complete, executable* patch.
