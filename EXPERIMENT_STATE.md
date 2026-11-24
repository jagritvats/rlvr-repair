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
- Latency before batching (1 worker): RLS ~110-120 ms, migration 60-90 ms; 2 workers amortized 86 ms/rollout.
- After batching probe/catalog round trips: RLS ~38 ms, migration 28-42 ms; 2 workers amortized **26.5 ms/rollout** on the 2-vCPU VM (L4 VM has 12 vCPU).
- Guard extended: SECURITY DEFINER functions and views rejected (unprobed RLS side doors). 29 tests pass.
- **Phase 0 complete.**

## Phase 1 (in progress)
- Parallel forks: RLS generator (`tasks/gen/rls_gen.py`, session gen-rls), migration generator (`tasks/gen/mig_gen.py`, session gen-mig), training/eval harness (session harness-cpu, CPU-only API checks). Each fork uses an isolated `colab --config` file and stops its own CPU VM.
- Long GPU phases will run as detached processes on a persistent L4 session polled by short `colab exec` calls, so a sleeping laptop cannot kill a run.
