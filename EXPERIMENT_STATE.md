# EXPERIMENT_STATE

Live log for the Colab-only 4B RLVR validation sprint (Track A, Sub-Task 1: Postgres RLS + zero-downtime migrations).

## Budget
| when (UTC) | event | balance (CU) |
|---|---|---|
| 2026-11-25 | start of sprint, `colab usage` | 200.00 (account shows 200, not 100) |

Sprint cap: 15 CU total for Day-1 validation. CPU VMs are used for Phases 0-1.

## Phase 0: CLI check and verifier proof (CPU VM `dev-cpu`)
- colab CLI 0.8.0. `exec`/`run` support `--timeout 0`, `--env`. Git Bash needs `MSYS_NO_PATHCONV=1` or remote paths get rewritten.
- VM: Ubuntu 24.04, 2 vCPU, 12 GB, Python 3.13, root. apt `postgresql-16`; clusters run via `runuser -u postgres` (initdb refuses root).
- Verifier: `rlvr/pg/sandbox.py` (cluster + per-worker DBs), `rlvr/pg/sqlguard.py` (pglast whitelist + regex backstop), `tasks/pg_rls_migrations.py` (RLS probes in a rolled-back txn; migration per-statement pg_locks + catalog diff).
- `pytest tests` on dev-cpu: **28 passed** (valid repairs, USING(false), USING(true), missing WITH CHECK, tenant hop, public-row write, DROP TABLE, DISABLE RLS, DELETE seed, role tamper x4, obfuscated EXECUTE, COMMIT, syntax, CREATE INDEX blocking, validated CHECK/SET NOT NULL blocking, rewrite blocking, volatile default, no-op, destructive migration, state isolation, throughput).
- Latency (1 worker): RLS ~110-120 ms, migration 60-90 ms; 2 workers amortized 86 ms/rollout.

## Next
- Phase 1: generators (RLS, migration), build dataset, 100% sanity on dev-cpu.
