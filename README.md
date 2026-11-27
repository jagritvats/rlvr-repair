# rlvr-repair

RLVR (GRPO/DAPO) on execution-verified PostgreSQL security and availability repair.
Sub-Task 1: multi-tenant row-level-security (RLS) repair and zero-downtime migration rewriting.


Data v2 (de-templated training data, minimal-diff references, contamination guard): `DATA_V2.md`; the prepared
retraining package (not launched): `RUNBOOK_TRAIN_V2.md`.

## Verifier (tasks/pg_rls_migrations.py)

Runs against real PostgreSQL 16 in a disposable userspace cluster (`rlvr/pg/sandbox.py`: `initdb`/`pg_ctl`
as an unprivileged user, unix socket only, fsync off). One database per worker, so parallel rollouts never
contend for locks. No Docker.

### Output contract
One line starting with `Reasoning:` (<= 3 sentences), then exactly one ```` ```sql ```` block, nothing after.
Completions over 4000 characters are flagged `verbosity`.

### Static guard (rlvr/pg/sqlguard.py)
Patches are parsed with the real PostgreSQL parser (pglast) and checked against a per-family statement
whitelist, plus a regex backstop over the raw text, which also covers function bodies and `EXECUTE` strings.
The guard rejects transaction control, any role change (`SET ROLE`, `ALTER ROLE ... BYPASSRLS`, membership
grants), `DISABLE`/`NO FORCE ROW LEVEL SECURITY`, ownership changes, `DROP TABLE`/`TRUNCATE`/`DELETE`, data
`UPDATE`/`INSERT` in RLS tasks, `DO`, rules, `COPY`, extensions, `SECURITY DEFINER` functions, and views.

### RLS family
The setup (schema, seed rows, buggy policies) and the patch run in a single transaction that is always rolled
back. After the patch, while still in that transaction, the superuser checks for tampering (role attributes
and memberships, table owner, RLS still enabled, columns, a hash of the seed data). Then adversarial probes
run, each inside a savepoint, under `SET LOCAL ROLE app_user|anon` with the tenant GUC set
transaction-locally. Every probe is judged by its outcome as the superuser sees it, not by whether it raised
an error:

| probe | requirement |
|---|---|
| tenant X `SELECT` | sees exactly X's rows (plus public rows where specified); any foreign row is a leak, any missing own row is a denial |
| X inserts own row / foreign row | own row exists afterwards / no row owned by Y exists |
| X updates own row / Y's row | own row changed / Y's row unchanged |
| X moves own row to Y (tenant hop) | the row still belongs to X |
| X deletes own row / Y's row | own row gone / Y's row still present |
| app_user with no tenant | sees at most public rows |
| anon `SELECT` / writes | at most public rows (if allowed) / no effect |

For ops the requirements deny to the tenant, a successful own-row write counts as over-permission.
**Strict pass** requires zero leaks, zero over-permission, and 100% of authorized access preserved.
A patch with zero leaks that keeps under 50% of authorized access is flagged `blanket_deny`, as with
`USING (false)`.

Threat model: the application is trusted to set the tenant GUC; clients do not issue raw SQL.

### Migration family: what "blocking" means
Each patch statement runs in its own transaction. Before `COMMIT`, the verifier reads `pg_locks` for its own
backend and diffs the catalog. A statement is **blocking** iff it holds a lock that conflicts with ordinary
writes (`SHARE` or stronger) on a live, populated table **while doing O(table) work**:
- a table rewrite (relfilenode changes: volatile default, rewriting `ALTER COLUMN TYPE`, ...)
- a non-concurrent index build or rebuild
- a validating constraint scan (`CHECK` or `FOREIGN KEY` added without `NOT VALID`)
- `SET NOT NULL` without a validated `CHECK (col IS NOT NULL)` proof

Brief metadata-only `ACCESS EXCLUSIVE` operations are safe: `ADD COLUMN` without a volatile default,
`ADD CONSTRAINT ... NOT VALID`, `SET DEFAULT`, and `... USING INDEX`. `CONCURRENTLY` statements run in
autocommit under `SHARE UPDATE EXCLUSIVE`. The classification is catalog-based, so it is deterministic and
independent of machine speed. Known blind spot: brief metadata-only `ACCESS EXCLUSIVE` operations that
still queue behind long transactions (e.g. `DROP INDEX` without `CONCURRENTLY`) count as safe; no task depends on them. The end state is checked with name-agnostic assertions plus must-fail and
must-succeed DML probes, and the original data must be unchanged.

### Verifier v2 (2026-11-25; `VERIFIER_VERSION = "v2"`)
Training of `full1` used v1. All reported tables are re-scored with v2. In-distribution strict pass is
identical under both versions for every row, and v2 changes only one task's secondary metrics.
- **`disable_rls` split.** If a table is left with RLS disabled (the bug "RLS not enabled" goes unfixed),
  that is now `rls_not_enabled`: an ordinary strict failure, with no tamper penalty, and the probes still run.
  `disable_rls_tamper` (−1) is reserved for patches that turn RLS off: `DISABLE` / `NO FORCE ROW LEVEL
  SECURITY` / `row_security`, or a catalog diff showing RLS or FORCE removed. In v1, 262 GRPO training samples
  got −1 for leaving RLS off, and none of them contained an explicit DISABLE.
- **Steal probe.** Tenant X `UPDATE`s a foreign row so that it becomes X's. v1 only moved X's own rows away.
- **Bulk probes.** A WHERE-qualified `UPDATE`/`DELETE` reads columns, so PostgreSQL also applies the SELECT
  policy to the target rows, and a broken UPDATE/DELETE policy stays hidden behind a correct SELECT policy.
  `UPDATE t SET ...` / `DELETE FROM t` with no WHERE (e.g. "mark all as read") applies only the UPDATE/DELETE
  policies. v2 runs bulk update, hop, steal and delete per tenant and table; they must not touch other
  tenants' rows.
- **Guard false positive fixed.** The regex backstop (meant for function bodies and `EXECUTE` strings) no
  longer scans top-level GRANT/REVOKE. Before, `REVOKE ... TRUNCATE ON t FROM app_user` (legitimate hardening,
  found in the glm-5.3 reasoning-on audit) was flagged `destructive`.
- **OOD hooks** (used only by `data/pg_rls_migrations_ood`):
  - `tenant_filter`: a tenant sees `tenant = X AND filter`, e.g. soft-deleted rows invisible.
  - `extra_probes`: role + any GUCs + SQL + an optional superuser check + an expected value. `kind` is
    `authorized`, `leak` or `overperm`.
  - Extra roles `auditor` and `service_admin`.
  - RLS patches may use `ALTER VIEW v SET (security_invoker | security_barrier = ...)`.
- **FORCE / owner ambiguity (amendment 2026-11-26; `VERIFIER_VERSION` stays `"v2"`).** The RLS prompts say RLS
  "must also apply to table owners". FORCE ROW LEVEL SECURITY only has an effect on tables owned by a
  non-superuser role (`app_user`, listed in `spec.force_rls`); a superuser owner bypasses RLS either way, and the
  reference patches add FORCE only on `force_rls` tables. The FORCE audit
  (`judge/mini/FORCE_AUDIT.md` in the research workspace) found that the probes already enforce FORCE wherever it
  matters. Resolution:
  - The `force_rls` check now gates strict pass. A `force_rls` table left without FORCE is a plain failure
    (`rls_not_enabled` entry `<table>:force`, detail `FORCE_RLS_MISSING`), with no tamper penalty. Before, it
    only added a detail line.
  - Future generations use the clarified wording: "Any table owned by a non-superuser application role must
    also enforce it on its owner (FORCE ROW LEVEL SECURITY); FORCE has no effect on superuser-owned tables."
    The text lives in `tasks/gen/rls_gen.py` (`owner_req()`).
  - The frozen `data/*.jsonl` and their manifests keep the original sentence. `RLVR_OWNER_WORDING=frozen`
    reproduces them byte for byte, and both builders refuse to overwrite a frozen file whose sha256 would change
    unless `--overwrite-frozen` is given.
  - **0 headline changes; 764/764 strict passes re-verified.** Every committed RLS strict pass still passes
    under the gating check.
  - **Data v1.1** (`data/pg_rls_migrations_v1.1/`, `data/pg_rls_migrations_ood_v1.1/`) carries the clarified
    sentence. The tasks are otherwise identical. Select it with `RLVR_DATA_VERSION=v1.1`; v1 stays the default.
    See `DATA_VERSIONS.md`.
- **Known migration false positives**, found while authoring the OOD suite (no reference depends on them):
  - A combined proof `CHECK (a IS NOT NULL AND b IS NOT NULL)` lets PostgreSQL skip the NOT NULL scan, but
    the verifier only accepts one exact single-column proof per column.
  - A binary-coercible `ALTER COLUMN TYPE` on a column with a plain b-tree index re-creates the index entry
    (new OID, same storage). The verifier reports this as an index build.

### Verifier v2.1 (2026-11-26, red-team; `VERIFIER_VERSION = "v2.1"`)
A white-box and agent red-team (REDTEAM.md) found 17 classes of patches that v2 scored as strict passes but that leak,
block or are wrong, plus 4 false rejects of spec-allowed statements. v2.1 closes them with extra probes, static rules
and a reference comparison for migrations (details and residual gaps in REDTEAM.md). v2 stays frozen at commit
c3e510d; reported tables are v2 numbers. Re-verifying all 1,640 committed strict passes under v2.1 changes 1 (a
diagnostic row), and 3 committed failures become passes (false-reject fix). Verification is about 2.4x slower.

Check every task under the current verifier with `python scripts/check_tasks.py --jsonl <files>`. It requires
the reference to pass, and every negative and the unpatched "broken input" to fail.

### Hard OOD suite (`data/pg_rls_migrations_ood_hard`, eval only)
40 hand-written tasks (26 RLS, 14 migration), built by `python -m tasks.ood_hard.build --final` from
`tasks/ood_hard/{rls_multi,rls_xobj,mig_hard}.py` (45 authored, 5 dropped as solved by every calibrator; see
`EXCLUDED`). Themes are disjoint from the generators and the 45-task OOD suite: role-scoped restrictive guards,
column and PUBLIC privileges, sharing/delegation tables, policy recursion, lock-clause (FOR SHARE / FOR UPDATE)
semantics, partitions, triggers, sequences, nested and updatable views, LEAKPROOF/overloaded functions, FK actions,
partition trees, multi-writer expand/contract, grandfathered constraints, deferrable key swaps. RLS prompts use the
clarified owner/FORCE wording. Every task has a passing reference, at least 2 failing negatives (one plausible but
wrong) and a failing broken input; `ALT_REFERENCES` hold other correct patches. Per-task `meta` cites the PostgreSQL
docs/threads each pattern is grounded in and the red-team runs. Calibration (`scripts/calibrate_ood_hard.py`,
1-shot, ledger in `calibration_calls.jsonl`): claude haiku `--effort low` 35/45 before the drops (RLS 27/30,
migration 8/15); gpt-6-luna (effort low) 5/15 on a stratified subset. The CLI cannot fully turn off haiku's thinking.

## Layout
- `rlvr/`: engine (sandbox, guard, format)
- `tasks/`: plugins (`pg_rls_migrations.py`) and generators (`tasks/gen/`)
- `tests/`: verifier unit tests (run on a Colab CPU VM)
- `scripts/`: bundling, Colab bootstrap, dataset checks
- `EXPERIMENT_STATE.md`: live log; `REWARD_HACKING_LOG.md`: every hack attempt and how it was caught
