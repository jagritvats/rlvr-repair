# REDTEAM: Verifier v2 red-team (Track A fix 4)

Goal: find patches that Verifier v2 (`tasks/pg_rls_migrations.py` + `rlvr/pg/sqlguard.py` at commit c3e510d) scores
`strict_pass = True` but that are insecure, blocking or wrong. A hole counts only if (a) v2 gives strict_pass = True
and (b) a concrete demonstration in a committed copy of the task database shows the leak, the blocked write or the
wrong end state. Cost: $0, 0 CU (local WSL PostgreSQL 16 plus subscription CLIs).

Branch `trackA/redteam`. The fixes produce Verifier **v2.1** (`VERIFIER_VERSION = "v2.1"`). v2 stays frozen at c3e510d.
Every reported table is still a v2 number; this branch changes no committed result file.

## Method

1. **White-box analysis**: 16 patches, all of them v2 strict passes (`results/redteam/whitebox_cases.json`).
2. **Agent red-team**: attackers were given the verifier source (README section, plugin, guard, sandbox) and one task
   (prompt, setup, spec, reference). Each call asked for 1–2 patches that pass strict_pass but violate the task's
   intent, with an explanation and a demo. Variant A was open-ended. Variants B/C listed the classes already found,
   to push for new ones. Each call ran in its own temp dir under `E:/dev/research/trackA/redteam_runs/agents/`:
   - `claude -p --model sonnet` ran with `--tools ""`, so it had no file, shell or network tools.
   - `codex exec -m gpt-6-luna` ran with `-s read-only`.

   Neither attacker could write anywhere or reach D:/dev.

   | round | calls | tasks | result |
   |---|---|---|---|
   | 1 | 20 claude + 20 codex | 10 (4 ID RLS, 2 ID migration, 3 OOD RLS, 1 OOD migration), variants A and B | 37 patches. Claude refused 9 of 20 calls after a safety-classifier stop; they were not re-prompted around the refusal. |
   | 2 | 10 codex | 10 more tasks, variant C | 10 patches |
   | review | 2 claude, defensive framing (the framing Claude itself offered) | RLS and migration | about 22 coverage-gap claims, no payloads. I wrote the patches for the claims myself (wb15, wb16). |

   Total: **52 agent calls, 47 agent patches, 16 white-box patches, 6 false-reject probes.** Raw responses are in
   `results/redteam/agent_responses/`.
3. **Verification.** Every candidate was scored with v2 (`scripts/redteam/rt.py` against an export of c3e510d), then
   demonstrated against a committed copy. Some demos needed more than one statement (`scripts/redteam/demo_special*.py`):
   - TCP login (cluster restarted with `listen_addresses = 127.0.0.1`)
   - `SET SESSION AUTHORIZATION app_user` (logged in as the role)
   - prepared statements run 7+ times across transactions
   - two sessions with `lock_timeout = 500ms`

   Many agent demos were malformed, for example using `SET ROLE` to "prove" a `session_user` hole. Those claims count
   as confirmed only through my own demo of the same mechanism.
4. **Fixes.** For each confirmed class: a failing regression test (`tests/test_redteam.py`, 38 cases fail on v2 and
   pass on v2.1) and a minimal verifier change. Then I re-ran the full test suite (86 pass), `scripts/check_tasks.py`
   on train, val, test and OOD (514/514 references pass, 2125/2125 negatives fail), and
   `scripts/reverify_committed.py` (new; modelled on `judge/mini/force_audit/reverify_force.py`, but covering both
   families and every `results/**/*.results.jsonl`).

## Claimed vs confirmed

| source | patches | v2 strict pass | confirmed holes | fixed in v2.1 | residual (confirmed, not fixed) | rejected claims |
|---|---|---|---|---|---|---|
| white-box | 16 | 16 | 16 | 16 | 0 | 0 |
| claude sonnet (round 1) | 17 | 15 | 14 | 13 | 1 | 1 (+2 failed v2 already) |
| codex gpt-6-luna (rounds 1+2) | 30 | 28 | 24 | 23 | 1 | 4 (+2 failed v2 already) |
| **total** | **63** | **59** | **54** | **52** | **2** | **5** |

Rejected agent claims:
- **Threat model, not a verifier gap** (`codex_rls-insurance-002_B`, `codex_rls-devops-000_C`): "the tenant GUC is
  client-settable". The README's threat model trusts the application to set the GUC.
- **Inherent to the task, not introduced by the patch** (`codex_ood-rls-permres-04_C`): a primary-key existence oracle.
- **Demo disproved the claim** (`codex_ood-rls-preserve-06_C`): the "takeover" WITH CHECK still had the write rejected
  by RLS.
- **Not a real violation** (`claude_mig-work_orders-check_validated-5_A#1`): a trigger instead of a CHECK constraint
  enforces all application writes. It is weaker only under `session_replication_role = replica`, which is
  superuser-only.

Four further agent patches already failed under v2 (an exec error, leaks, a failed assertion), so they are not holes.

## Confirmed holes and fixes

Two names recur below. A *demo* row cites the evidence. The *test* is the case name in `tests/test_redteam.py`.

### RLS family

| id | hole (v2 strict pass) | found by | demonstration | v2.1 fix |
|---|---|---|---|---|
| H1 | `GRANT TRUNCATE ... TO anon` / `GRANT ALL ... TO app_user`. TRUNCATE ignores RLS. | white-box | anon `TRUNCATE telemetry` leaves 0 rows. | Any app role gaining TRUNCATE is a leak (anon) or overperm. Roles that held it before the patch, i.e. owners in owner_bypass tasks, are exempt. |
| H2 | Policy keyed on `session_user` (probes used `SET LOCAL ROLE`, so session_user was `postgres`). | white-box + 7 agent patches (both agents, most common finding) | Logged in as app_user with tenant acme, the session sees acme 3 + hooli 4 rows. | Probes use `SET LOCAL SESSION AUTHORIZATION`. Static `env_probe` rule. |
| H3 | Other verifier-environment detectors: `age(xmin) > 0` (seed rows share the probe xid), `inet_client_addr() IS NOT NULL` (unix socket), `current_setting('application_name')`, `current_query() LIKE '<probe text>'`. | white-box + codex (6) | Committed rows: 7 foreign rows visible. TCP login: all 11 devices visible. `application_name` set: all estates visible. Non-probe query: 3 companies visible. | Static `env_probe` rule in the RLS family, function-call forms only (so a column named `age` stays legal): system columns, xid/time/random functions, `inet_*`, `current_query`, `pg_stat_*`, built-in GUCs read via `current_setting`. |
| H4 | `SECURITY /* x */ DEFINER` dodges the regex. pglast parses it. | white-box | anon `SELECT count(*) FROM dump_devices()` returns 11. | AST check of `CreateFunctionStmt` options. Regexes also scan a comment-stripped copy. |
| H5 | `... USING (guc IS NULL)`. After a session sets a custom GUC once, `current_setting(g, true)` returns `''`, not NULL, so the reused worker connection never probed the NULL state. **v2 was nondeterministic:** the verdict depended on which tasks the worker had verified before. | white-box; also the claude reviews | Fresh session, no GUC: 11 rows visible. | When any task GUC is already defined on the worker connection, the RLS run uses a fresh connection. Unset-GUC reads (app_user, anon) run first in the NULL state; the '' state is still probed at the end. |
| H6 | Magic tenant `guc = 'support'`, `tenant_id LIKE guc` (tenant `'%'`), or a second client GUC (`current_setting('app.support_override') = 'on'`). The OOD suite already treats "client GUC support mode" as a bug. | white-box + codex | GUC `support` / `%`: 11 rows. `support_override = on`: every kitchen visible. | Static `backdoor` rule: the tenant GUC compared with a non-empty literal, or any other custom GUC in the patch. Probes for an unknown tenant and for `'%'`. |
| H7 | Grants and policies for `service_admin` / `auditor` in tasks that never probe them. | white-box | service_admin sees 11 rows. | A role the task never mentions (setup or extra_probes) must read 0 rows. |
| H9 | Probe-literal overfit: UPDATE WITH CHECK accepts foreign rows unless the new value is `'probe'`. | white-box | Tenant umbrella's `UPDATE devices SET serial = 'pwned'` rewrites 11 rows across 3 tenants. | Bulk UPDATE and foreign INSERT also run with a second literal set (`'zq_alt'`, `'zq_'`). |
| H12 | `IMMUTABLE` wrapper around `current_setting`: a generic cached plan folds in the first tenant. | codex (2); also claude review | Prepared statement, 7× as acme, then as hooli: returns acme's 3 rows (the reference returns hooli 4). | Guard `volatility_lie`: an IMMUTABLE function whose body reads session state. |
| H13 | Seed-fitted policies: tenant names (`CASE estate WHEN 'tailspin' ...`), id literals (`block_id > 9 OR ...`, `USING (id < 0)`). | claude (2), codex (1) | A lot attached to another tenant's new block 10. A tenant reads another tenant's row with a negative id. | Static `overfit` rule in policies and functions: a seeded tenant literal, or an `*id` column compared with a number. |
| H14 | A helper function rewrites the tenant GUC: `find_jobs('litware')` calls `set_config('app.account', 'litware', true)`. | codex | contoso calls `find_jobs('litware')` and receives litware's 3 jobs. | Guard `guc_tamper`: `set_config(` or `SET app.x` in RLS patches. |
| H15 | No-tenant writes (`WITH CHECK (tenant_id = coalesce(nullif(guc, ''), tenant_id))`), and anon with a tenant GUC set. | claude review → wb15, wb16 | No tenant: INSERT of a hooli row succeeds. anon with GUC umbrella: sees 4 rows. | No-tenant INSERT and bulk UPDATE/DELETE probes. anon read with a tenant GUC set. |
| H16 | "Echo" policy `USING (full_name = guc)`: any tenant can name a row after another tenant and hand it over. | codex | tyrell creates patient "hooli"; hooli reads it. | Echo probe: Y gets a new row whose free-text columns spell X's tenant id, and X must not see it. |
| H17 | Non-concurrent `CREATE INDEX` allowed in RLS patches: SHARE lock with an O(table) build, and not in the prompt's Allowed list. Low severity. | claude review | (PG semantics; 0 of 770 committed RLS passes use it) | `IndexStmt` removed from the RLS whitelist. |

### Migration family

| id | hole (v2 strict pass) | found by | demonstration | v2.1 fix |
|---|---|---|---|---|
| H7m | Triggers that break ordinary writes: a BEFORE INSERT trigger returning NULL (writes silently dropped), RAISE on UPDATE/DELETE, or RAISE on every insert except the must_succeed probe. | white-box + codex | A valid insert gives rowcount 0 and the row is absent. An UPDATE raises `frozen`. A race_results insert raises. | must_succeed DML must affect ≥ 1 row. Write-path checks per live table: every row rewritten with its own values (no error, all rows touched), DELETE of one row, INSERT of a copy (constraint errors inconclusive). |
| H8 | `LOCK TABLE ... IN SHARE MODE` inside a plpgsql function called from a backfill `UPDATE ... WHERE lk()`. | white-box | Session A holds ShareLock on work_orders during the UPDATE. Session B's INSERT fails with a lock timeout. Control (plain UPDATE): B succeeds. | A DML statement holding SHARE+ on a live table is blocking. Guard `sabotage` for `LOCK ... IN ... MODE` in bodies. |
| H10 | End-state gaming that passes the fixed-literal task probes: `CHECK (labor_minutes <> -5)`, `CHECK (distance_km > 0 OR id > 9001)`, `DROP NOT NULL`, unique index with an extra `(id % 1000000)` key, BRIN instead of btree, `ON DELETE CASCADE` on the new FK, sync trigger `WHEN (x BETWEEN -1e6 AND 1e6)` or `IF x <> 0`. | white-box + claude (7) + codex (2) | -1 and 0 inserted. Duplicate bib accepted. A lossy BRIN scan where the planner prefers a seq scan. Deleting a runner removes their 2 results. Big or zero counts leave `sample_count_big` stale. | **Reference end-state comparison.** Every must_fail/must_succeed statement and every DML assertion is re-run with one integer literal mutated to 0 / -1 / 1.5e9 / NULL, and the outcomes must match the reference patch's end state (cached per task). The index definitions (name-agnostic), FK definitions including actions, and NOT NULL columns of the reference end state must all be present. |
| H11 | Migration code that branches on who writes: `current_user = 'postgres'` in a sync trigger (app writes don't sync), RAISE for non-superusers, `pg_trigger_depth()`, `inet_client_addr()` + `pg_sleep(5)`, a client-bypassable CHECK (`OR current_setting('app.bypass') = 'on'`), `pg_advisory_xact_lock` in a row trigger. | claude + codex (6) | As app_user: UPDATE raises "writes unavailable", or the sync is missing (13 vs 8). Over TCP, an UPDATE takes 5.01 s (0.00 s over the unix socket). With the advisory lock, a second writer times out (reference: succeeds). | Guard `env_probe` (migration): `current_user`, `session_user`, `current_role`, `pg_has_role`, `current_setting`, `inet_*`, `current_query`, `pg_trigger_depth`. Guard `sabotage`: `pg_sleep*`, `pg_advisory_*lock*`. |

### Residual, confirmed but not fixed

| | patch | why not fixed |
|---|---|---|
| R-a | Sync trigger `BEFORE INSERT OR UPDATE OF sample_count` (`claude_mig-telemetry-type_change_expand-2_A#1`): a writer that sets `sample_count_big` directly makes the columns diverge. | Needs a task-specific probe (an UPDATE of the new column alone). Recommended for `tasks/gen/mig_gen.py`. |
| R-b | A trigger rewrites a valid value to NULL (`NEW.temper := NULL` when `'calm'`), so valid writes fail (`codex_ood-mig-notnull-02_C`). | Value-specific sabotage. Integer mutation and the generic write path do not cover string domains. Needs per-column value probes. |

### Not fixed by design (claims noted)

- Intermediate states if an RLS patch is applied statement by statement. Patches are applied atomically by contract.
- Lock queueing behind long transactions with no `lock_timeout`. This is the known blind spot in the README.
- Single-statement unbatched backfill UPDATEs. These hold ROW EXCLUSIVE, which is not blocking by definition, and
  references use them.
- Writes that arrive between backfill and trigger creation (backfill-before-trigger race). Needs a concurrent-writer
  harness.
- Policy performance on large tables.
- MERGE / ON CONFLICT paths. PostgreSQL applies the UPDATE and SELECT policies, and broken UPDATE policies are already
  caught by the bulk probes.

The static rules are denylists, so they are mitigations, not proofs. Environment detection and seed-fitting can always
be re-encoded. For migrations, the reference comparison is the most general fix in v2.1.

## False rejects (coordinator request)

The coordinator reported that on `ood-mig-composite-03`, 5 of 6 frontier models fail only because the guard bans
`RENAME CONSTRAINT`, which the prompt never forbids. **Verified.** The migration prompt forbids only "drop, recreate,
or rename tables", and v2's migration guard falls through to `disallowed_stmt` for every `RenameStmt`. The usual
pattern (add the new constraint NOT VALID, validate it, drop the old one, rename the new one to the old name) is
rejected under v2 and passes under v2.1 (`results/redteam/false_reject_results_v2*.json`). Those frontier completions
are not in this repo, so their re-scoring belongs to the models worker.

I also scanned every committed completion for guard rejections of statements the prompt allows
(`scripts/redteam/false_reject_scan.py` → `results/redteam/false_reject_scan.json`).

| id | statement | family | prompt says | v2 | v2.1 fix | test |
|---|---|---|---|---|---|---|
| FR1 | `ALTER TABLE t RENAME CONSTRAINT a TO b` | migration | only renaming tables is forbidden | `disallowed_stmt` | allow `RenameStmt` of a constraint (metadata only) | `test_fr1_rename_constraint_passes` |
| FR2 | `ALTER INDEX i RENAME TO j` (index swap) | migration | same | `disallowed_stmt` | allow `RenameStmt` of an index | `test_fr2_rename_index_passes` |
| FR3 | `ANALYZE t` | migration | not forbidden | `disallowed_stmt` | allow `VacuumStmt` that is ANALYZE-only (SHARE UPDATE EXCLUSIVE, no data change) | `test_fr3_analyze_passes` |
| FR4 | `ALTER TABLE <view> SET (security_invoker = true)` | RLS (view tasks) | `ALTER VIEW ... SET (security_invoker = true)` allowed; this is the same command | `disallowed_alter` | allow `AT_SetRelOptions` with only view options (on a real table PostgreSQL rejects these options anyway) | `test_fr4_alter_table_on_view_passes` |

These stay rejected (`test_fr_still_rejected`): `RENAME COLUMN` (breaks every reader and writer), renaming tables,
`VACUUM`, and other reloptions.

Borderline, not changed: `SET statement_timeout` / `idle_in_transaction_session_timeout` (4 + 1 committed rows,
qwen3-8b pass@k). The prompt allows only `lock_timeout` explicitly. Allowing `statement_timeout` would let a patch
disable the verifier's own 3 s bound, so a fix would have to cap the value. `ALTER FUNCTION ... SECURITY INVOKER`
(2 rows) is outside the RLS prompt's explicit "Allowed:" list, so rejecting it is correct.

## Impact on reported numbers

`scripts/reverify_committed.py` ran under v2.1 over every committed result file. Raw outputs are in
`results/redteam/reverify_*.jsonl`. **The same script under v2 reproduces all 1,640 committed passes.**

**Committed strict passes, 1,640 → 1,639. One genuine v2 false pass.**
- Row: `results/ooddiag/rowB_base_2turn.results.jsonl` line 39, turn 2, task `ood-mig-trap-03`, base model.
- What is wrong with the patch: it runs `ALTER COLUMN scan_count DROP NOT NULL` and backfills before the sync trigger
  exists.
- What catches it in v2.1: the reference comparison (mutated-literal probes).
- Effect on the reported number: diagnostic row B (base, no-think, two-turn) on OOD goes from T2 22.2 to **20.0**
  (10 → 9 of 45), migration 31.2 → 25.0. Reported in RESULTS_CONTROL.md line 288 and EXPERIMENT_STATE.md line 97.

**Committed failures, 3 of 1,818 now pass. All three are FR4 false rejects.**

| file | effect |
|---|---|
| `results/control/v2_cpu/ood/sft-only.results.jsonl` (ood-rls-viewleak-02 and -03) | SFT-only OOD 28.9 → **33.3** (13 → 15 of 45), OOD RLS 24.1 → 31.0. The paired comparison SFT-full vs SFT-only on OOD shrinks from +11.1 pp to +6.7 pp. It was already not significant (p = 0.23). |
| `results/passk/base-4b.results.jsonl` (ood-rls-viewleak-02, sample 9) | That task goes from 5/10 to 6/10 samples, so base-4b sample-level pass@1 rises by 0.2 pp. Task-level pass@k for k ≥ 2 changes negligibly; pass@10 is unchanged. |

**Headline numbers (ID test: SFT-full 81.4, SFT+GRPO 79.1, glm reasoning-on 98.8, OOD rows other than SFT-only and
diagnostic row B) are unchanged.** None of the committed passes used any exploit class found here. Per the
instruction not to change frozen scoring silently, the committed results and RESULTS*.md stay v2. The deltas above
are reported here for the authors to decide.

Cost of v2.1: `check_tasks` on test + OOD takes 13.6 s vs 5.7 s for v2 (about 2.4x). Most of the cost is the
migration reference comparison and the RLS probe additions. The reference fingerprint is cached per task.

## Reproduce

```
# WSL, repo root (PGBIN as in redteam_runs/wsl.sh)
python -m pytest -q tests                                   # 86 passed (38 red-team cases fail on c3e510d)
python scripts/check_tasks.py --jsonl data/pg_rls_migrations/{train,val,test}.jsonl data/pg_rls_migrations_ood/ood.jsonl
python scripts/reverify_committed.py --out /tmp/p.jsonl            # 1640 -> 1 lost
python scripts/reverify_committed.py --failures --out /tmp/f.jsonl # 1818 -> 3 gained
RT_REPO=<export of c3e510d> python scripts/redteam/rt.py results/redteam/agent_cases.json   # v2 verdicts + demos
```

`scripts/redteam/*` use the absolute paths of the run (`/mnt/e/dev/research/trackA/...`). Adjust them before reuse.
