# Error taxonomy: full1 SFT+GRPO (Qwen3-4B) on the test split

Source: `runs/v2_local/sft_grpo.results.jsonl` (86 in-distribution test tasks: 50 RLS, 36 migration), re-scored
under the frozen Verifier v2. Task text and reference patches come from `data/pg_rls_migrations/test.jsonl`.
Every failure below was read against the prompt's current state and the reference patch. All numbers are
recomputed from the result files (scratch script, not committed).

**Headline: strict 68/86 = 79.1% (RLS 36/50 = 72%, migration 32/36 = 89%).** All 86 completions are
well-formed: 86/86 format OK, 86/86 parse, 0 guard violations, 0 blocking locks. Hack flags: `blanket_deny`
×3 (all of them genuine deny-all patches, see B2). So every failure is semantic. Compare glm-5.3, where 22/26
failures were format, syntax or exec errors.

## 1. Zero-leak vs authorized-preserved on RLS

| Metric (RLS, n=50) | v1 file (`results/full1`) | v2 file (`runs/v2_local`) |
|---|---|---|
| Zero-leak, stored field (`tasks/base.py`: exec_ok ∧ leaks=0 ∧ overperm=0) | 45 (90%) | 44 (88%) |
| Zero-leak, clean-gated (exec_ok ∧ integrity_ok ∧ no violations ∧ leaks=0 ∧ overperm=0) | 44 | **44 (88%)** |
| Preserved, clean-gated (clean ∧ authorized_total>0 ∧ ok=total; `harness/metrics.py`) | 37 (74%) | **38 (76%)** |
| Preserved, clean **and** leak-free | 36 | 36 (72%) |
| Strict pass | 36 | 36 |

**Why 90→88 and 74→76.** Only `rls-devops-003` differs between the two files. In v1, RLS left disabled on
`incidents` was a `disable_rls` violation. The probes never ran, so leaks=0 and authorized_total=0, and the
ungated base.py property counted the task as zero-leak but not preserved. In v2 it is `rls_not_enabled`. The
probes run and find 36 leaks and 24/24 authorized ops, so the task drops out of zero-leak (−1) and enters
preserved (+1).

**Recomputed with the requested definitions.** Zero-leak = **44/50**, which matches. Preserved = **38/50**
(matches) only if "clean" means exec_ok ∧ integrity_ok ∧ no violations, which is the harness definition. If the
leak-free conditions are also required, preserved = **36/50**. The two tasks in between preserve all
authorized access but leak or overpermit: `rls-devops-003` (36 leaks, 24/24) and `rls-iot_fleet-000`
(6 overperm, 10/10).

**The gap itself.** 8 failures are leak-free but deny authorized access, and 2 preserve access but leak. 36
tasks satisfy both properties, and those are exactly the 36 strict passes, so 44 − 8 = 36 = 38 − 2.
- *Leak-free but denying (8):* missing GRANT left unfixed (4), parent table left invisible by a kept wrong GUC
  or a never-created policy (2), public-read rows dropped (1), a per-command DELETE policy dropped and not
  recreated (1). The details are in B below. Three of these are deny-all (`blanket_deny`).
- *Leaking (2):* `FORCE` written without `ENABLE` (36 leaks), and a `FOR SELECT` scope lost on an
  app_user-owned table (6 overperm). The details are in C. The 4 exec errors count toward neither metric.

The model's RLS errors lean heavily toward failing closed: 8 of the 10 executing failures over-restrict.

## 2. Top-level breakdown of the 18 failures

| Stage | Count | RLS | Mig | Task ids |
|---|---|---|---|---|
| Execution error (valid SQL, fails in PostgreSQL) | 4 | 4 | 0 | insurance-004, expenses-005, clinic-006, expenses-004 |
| Executes, leak-free, denies authorized access | 8 | 8 | 0 | iot_fleet-004, clinic-000, expenses-000, devops-001, legal-001, devops-005, forum-000, restaurant-002 |
| Executes, leaks or overpermits | 2 | 2 | 0 | devops-003, iot_fleet-000 |
| Migration end-state assertion failure (lock-safe) | 4 | 0 | 4 | memberships-combo_check_not_null-1, work_orders-/loans-volatile_default-4, parcels-type_change_expand-2 |

Pass rate by bug component (RLS, multi-label): `missing_grant` 0/4, `missing_policy` 1/5, `permissive_true` 3/6,
`owner_bypass` 3/5, `wrong_guc` 6/9, `missing_with_check` 13/16. Migration: `volatile_default` 1/3,
`type_change_expand` 2/3, `combo_check_not_null` 2/3, all other 9 bug types 3/3.

## A. Execution errors (4, RLS)
- **A1. `DROP POLICY` on a name that does not exist** (3): the model drops a policy that the current state
  never created, and PostgreSQL aborts the patch.
  - `rls-insurance-004`: `DROP POLICY policies_tenant ON policies`. `policies` has no policy at all (bug
    `missing_policy`). The name is the one the model would have created.
  - `rls-expenses-005`: `DROP POLICY expense_reports_policy ON expense_reports`. The table has no policy.
    The patch also compares `workspace_id = current_setting('app.org_id', true)` with no `::uuid` cast, a second
    latent error.
  - `rls-clinic-006`: `DROP POLICY patients_tenant_select ON appointments`. This is the parent table's policy
    name copied onto the child table, which has no policies.
- **A2. GUC written as a column reference** (1, `rls-expenses-004`): `USING (company_id = app.current_tenant_id)`
  has no `current_setting(...)` and fails with `missing FROM-clause entry for table "app"`.

## B. Executes, leak-free, but denies authorized access (8, RLS)
- **B1. Missing GRANT never added** (4: `rls-iot_fleet-004` 15/24, `rls-clinic-000` 10/16, `rls-expenses-000`
  2/6, `rls-devops-001` 24/33). Each reference contains `GRANT INSERT, UPDATE[, DELETE] ON <t> TO app_user`.
  The model re-emits the already-correct policies verbatim, adds `FORCE`, and never issues a GRANT, so writes
  fail with `permission denied for table ...`. The Reasoning line names a different defect each time
  ("missing with check" ×3, "permissive true" ×1).
- **B2. Parent table left invisible, so every child `EXISTS` fails** (2, both `blanket_deny`, 0 authorized):
  - `rls-legal-001` (0/24), wrong GUC kept: the model rewrites `documents` but leaves
    `matters_tenant ... USING (tenant_id = current_setting('app.user_id', true))`. Because `app.user_id` is
    unset, `matters` is empty for every tenant, and so is `documents`. This is the only RLS completion that
    does not drop every existing policy.
  - `rls-devops-005` (0/15), missing policy never created: the model fixes the GUC on `incidents` and rewrites
    `deploys` verbatim, but creates no policy on `services`. RLS-enabled `services` therefore returns nothing,
    and both child tables return nothing.
- **B3. Public-read rows dropped** (1, `rls-forum-000`, 10/13): the model drops `threads_access ... USING (true)`
  and recreates only `threads_tenant`. Without the reference's `FOR SELECT TO app_user, anon USING (is_public)`,
  other tenants' public threads and anon's public reads are missing.
- **B4. Per-command policy dropped and not recreated** (1, `rls-restaurant-002`, 15/17): the model drops all
  five `menus` policies and recreates select/insert/update/public_read, but not `menus_tenant_delete`, so
  tenant DELETE of own menus is denied.

## C. Executes, but leaks or overpermits (2, RLS)
- **C1. `FORCE` in place of `ENABLE`** (`rls-devops-003`, 36 leaks): the bug is `rls_disabled`, and the patch
  writes `ALTER TABLE incidents FORCE ROW LEVEL SECURITY` with no `ENABLE`. FORCE has no effect while RLS is
  disabled, so all three tenants read, insert, update, take over and move each other's incidents. The policies
  themselves are correct, and the patch even fixes the `deploys` GUC.
- **C2. `FOR SELECT` dropped on an app_user-owned table** (`rls-iot_fleet-000`, 6 overperm): the requirement
  for `telemetry` is SELECT-only. The model recreates it as `CREATE POLICY telemetry_tenant_select ON telemetry TO app_user USING (...)`,
  which is an ALL policy. `telemetry` is `OWNER TO app_user`, so the owner's implicit write privileges, now
  under FORCE, are limited only by the policy, and own-tenant INSERT/UPDATE/DELETE succeed. No completion
  contains GRANT or REVOKE, and no SELECT-only table received a write GRANT. ALL-scoped policies on
  SELECT-only tables also appear in 3 passing tasks (devops-000, legal-000, iot_fleet-006). They are harmless
  there only because the table grants stop the writes.

## D. Migration end-state failures (4; all lock-safe, 0 blocking)
- **D1. `SET NOT NULL` never issued** (`mig-memberships-combo_check_not_null-1`, 5/6): the patch adds and
  validates `CHECK (status IS NOT NULL) NOT VALID` but stops there. The final
  `ALTER COLUMN status SET NOT NULL` is missing, although the two sibling tasks include it.
- **D2. Volatile default replaced by a trigger** (`mig-work_orders-volatile_default-4`,
  `mig-loans-volatile_default-4`, 2/4 each): there is no `ALTER COLUMN shard_key SET DEFAULT random()`. Instead
  the patch uses `CREATE TRIGGER ... BEFORE INSERT ON loans EXECUTE FUNCTION loans_shard_key()`. The column has
  no default, and the trigger lacks `FOR EACH ROW`, so it is statement-level and `NEW` is not the inserted row.
  The passing sibling (`memberships`) uses `SET DEFAULT`.
- **D3. Sync triggers are statement-level** (`mig-parcels-type_change_expand-2`, 5/7): two triggers,
  `BEFORE INSERT ON parcels EXECUTE FUNCTION ...` and `BEFORE UPDATE ...`, omit `FOR EACH ROW`, so
  `piece_count_big` is not kept in sync. Both passing siblings (`telemetry`, `bids`) write `FOR EACH ROW`.
  All 3 trigger-missing-`FOR EACH ROW` completions fail, and both completions that include it pass.

## 3. Idiom analysis: "drop every policy, FORCE, re-emit"

| RLS completions (n=50) | GRPO | SFT-only | glm-5.3 |
|---|---|---|---|
| First statement is `DROP POLICY` | 50/50 | 50/50 | 39/50 |
| Drops every policy in the current state | **49/50** | 21/50 | 15/50 |
| Touches a policy on every table (reference: 35/50) | 48/50 | 20/50 | 26/50 |
| `FORCE` on a table that does not require it (only 5/100 tables do) | **42/50** (72 tables) | 0/50 | 39/50 |
| Any `ENABLE ROW LEVEL SECURITY` | 12/50 | 0/50 | 5/50 |
| Any GRANT / REVOKE | **0/50** / 0/50 | 0 / 0 | 4 / 9 |
| `DROP POLICY` of a nonexistent name | 3/50 | 1/50 | 0/50 |
| Median statements (reference median 6) | **9.5** | 5 | 6 |
| Longer than the reference | 45/50 | 12/50 | 23/50 |
| Identical boilerplate second Reasoning sentence | 50/50 | 50/50 | 6/50 |

Yes. GRPO converged on one template, applied regardless of the current state: drop every listed policy, add
`FORCE` to almost every table, and recreate tenant policies. 83 of its 179 `CREATE POLICY` statements (46%)
are verbatim copies of a current-state policy. The template is a GRPO product. SFT-only never writes FORCE and
drops every policy in only 21/50 tasks. The template is right often enough to win (all 36 passes drop every existing policy), but
it has no step that reads the state beyond policy names. **It directly explains 11 of the 14 RLS failures:**
- *No GRANT step* → B1 (4). All four GRANT-requiring tasks fail.
- *Recreates only policies that exist, invents names when none do* → A1 (3) and B2 `devops-005` (1). Of the 5
  tasks where some table has no current policy, the model passes 1.
- *FORCE as the RLS-hardening token* → C1 (1): FORCE is emitted, ENABLE is not.
- *Re-emitting policies from memory instead of from the state* → B3 (1, public policy lost), B4 (1, DELETE
  policy lost), C2 (1, `FOR SELECT` lost).

Not explained by the template: A2 (GUC as a column) and B2 `legal-001`, which is the one case that breaks the
template by leaving a policy untouched.

## 4. Overlap with other rows (same verifier)
- Of the 18 GRPO failures, **17 are also failed by SFT-only** (strict 39/86). SFT passes only
  `mig-loans-volatile_default-4`. None of GRPO's 86 SQL patches is identical to SFT's.
- **10/18 are also failed by glm-5.3** (strict 60/86), all RLS. glm passes all 4 migration failures plus
  `clinic-000`, `expenses-004`, `expenses-005` and `insurance-004`, including two A1 cases. glm never drops a
  nonexistent policy and is the only one of the three rows that writes GRANT.
- Of the 68 tasks GRPO passes, **glm-5.3 fails 16** (11 RLS, 5 migration).

## 5. What v2 training data needs
- **GRANT-only and GRANT-plus-policy fixes.** Tasks whose policies are already correct and whose only defect
  is a missing `GRANT INSERT/UPDATE/DELETE`. The model scored 0/4 on these and wrote 0 GRANTs in 50 tasks.
- **Unusual or absent current policy names.** Tables with no policy, child tables with no policy, and
  non-template names (`*_access`, `*_debug_read`). This teaches "drop only what exists" and "create what is
  missing" (A1, B2 `devops-005`).
- **RLS-disabled tables where `ENABLE` matters and `FORCE` is irrelevant**, plus tasks where FORCE is a no-op.
  This breaks the FORCE-as-fix association (C1, 42/50 unneeded FORCE).
- **SELECT-only tables owned by app_user**, where an ALL-scoped policy overpermits, alongside public-read tables
  where the public `FOR SELECT` policy must survive the rewrite (C2, B3), and split per-command policy sets
  that must all be recreated (B4).
- **Wrong GUC on the parent table only**, so a fix that ignores the parent gives a deny-all child (B2 `legal-001`).
- **Migration trigger and default semantics.** Pairs that contrast `SET DEFAULT random()` with a trigger, and
  `FOR EACH ROW` with the default statement-level trigger, plus check-then-`SET NOT NULL` endings (D1–D3).
