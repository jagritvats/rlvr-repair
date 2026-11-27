# Data v2: de-templated training data for Track A

`data/pg_rls_migrations_v2/` is a regenerated training distribution for the RLS-repair and zero-downtime-migration
tasks. The task format, the verifier (frozen Verifier v2) and the OOD suites are unchanged. **No model has been
trained on it yet.** `RUNBOOK_TRAIN_V2.md` has the prepared retraining package.

## Why

v1's 343 training tasks are templated.
- SFT reaches loss 0.009, and 81% test strict, by imitation.
- Every RLS reference patch has the same shape: drop every policy of each touched table, then re-create them
  (99% of v1 RLS references drop all policies of some table).
- GRPO collapsed onto that template. It drops every existing policy in 49/50 test tasks, writes FORCE where it is
  not needed (42/50), and writes no GRANT or REVOKE at all.

So RL had no headroom over SFT. See `GRPO_ERROR_TAXONOMY.md` §3 and §5, and `RESULTS_CONTROL.md`, "What v2
training needs". v2 changes the training distribution so that the template is wrong.
- The reference fixes only what is broken.
- Preserved objects are probed, so dropping and re-creating everything now fails.

## Contents

| Split | Tasks | RLS | Migration | Themes | sha256 |
|---|---:|---:|---:|---:|---|
| train | 2,500 | 1,500 | 1,000 | 106 | see `manifest.json` |
| val | 160 | 100 | 60 | 14 | see `manifest.json` |
| test | 320 | 200 | 120 | 23 | see `manifest.json` |

- 143 themes are split 74/10/16 by theme. No theme and no table name is shared across splits, or with OOD,
  hard15, the hard suite, or the v1 val/test names.
- Each task carries 1–3 bugs: 776 tasks have 1, 1,091 have 2, 633 have 3 (train).
- There are 11,311 negative patches in train, plus the implicit broken-input no-op.
- The task format is unchanged: `id`, `family`, `split`, `template_id`, `bug_type`, `bugs`, `setup_sql`, `spec`,
  `prompt`, `reference_patch`, `negative_patches`. v2 adds three fields:
  - `reference_reasoning`: a task-specific 'Reasoning:' line. `harness/contract.py` now uses it as the SFT target
    instead of v1's boilerplate sentence.
  - `mechanism`: the bugs plus the preserved roles.
  - `meta`: the generator's shape record, the drop-all template, and whether that template is a negative here.
- `RLVR_DATA_VERSION=v2` selects the splits. Its OOD suite is the clarified-wording v1.1 copy of the frozen 45.
  `v2+grok` is reserved for the Grok ablation (see "Grok").
- Build: `python scripts/build_dataset_v2.py`. It is deterministic, and committed files are frozen behind
  `manifest.json` sha256. The manifest also records the sha256 of every generator source file, and
  `tests/test_gen_v2.py` fails if a generator file changes without a rebuild.

## Design (`tasks/gen_v2/`)

Everything is programmatic: hand-written vocabularies and templates, filled by seeded random draws. **No LLM wrote
any task, patch or prompt** (see "Provenance").

### RLS family (`rls_v2.py`)

**Schema shape**, drawn per task:
- 1–4 tables from one theme. The train split has 172 tasks with 1 table, 410 with 2, 908 with 3, 10 with 4. Four
  tables rarely fit the 6,200-character prompt cap.
- Random parent links:
  - FK chains up to two hops, where the tenant is inherited from the parent or grandparent (162 tasks with a
    two-hop table).
  - Denormalized tenant columns on child tables (420 tasks).
  - Several roots.
- Random primary-key names (`id`, `<entity>_id`, `<entity>_no`) and FK column names (`_id`, `_ref`, `_key`).
- 2–4 random payload columns drawn from 11 types: text, varchar(n), int, smallint, bigint, numeric(p,s), date,
  timestamptz, boolean, jsonb, text[].
- Tenant key type: text, int, bigint or uuid (591 / 309 / 304 / 296). There are 16 tenant-column names and
  47 tenant names.
- Ownership: about 20% of tables are owned by `app_user` (650 tasks). FORCE is required on those and only on those
  (`spec.force_rls`, with the clarified owner wording).
- Optional extras:
  - HASH or RANGE partitioned tables (177 tasks).
  - Schema-qualified tables in 10 schema names (338 tasks).
  - A `security_invoker` reporting view with its own probe (209 tasks).
  - A SECURITY INVOKER helper function that returns the tenant (388 tasks).
- Partitions, views and functions are correct context only. They are never the bug locus (see "Contamination").

**Roles and GUCs.**
- `app_user` is always present.
- Per table, three more roles appear with their own grants and policies, all of which must be preserved:
  - `anon`: public rows (325 tasks).
  - `auditor`: cross-tenant, read-only (789 tasks).
  - `service_admin`: cross-tenant read and write (640 tasks).
- These are probed with extra probes: auditor reads all rows but cannot update or delete; service_admin reads all
  rows, updates any row and deletes a row.
- 22 tenant GUC names, 6 wrong-GUC names.

**Policy layout.**
- One FOR ALL policy, or per-command policies. Any table's ops are one of 6 subsets of the four commands.
- Five naming conventions, including quoted human-readable names (`"Tenants read own pets"`-style), plus template
  names for the preserved roles.
- Three predicate styles:
  - inline `current_setting(...)`
  - the `(SELECT current_setting(...))` initplan wrapper recommended for performance [S4]
  - a helper function
- EXISTS or IN joins for inherited tenants.
- Shuffled policy order, and compact or multi-line rendering.

**Bugs.** There are 23 kinds. Each task gets 1–3 of them, at most one per (table, component). Each kind is
localized to one object, and the reference fixes only that object:

| Bug | Minimal fix | Train count |
|---|---|---:|
| `rogue_policy`: extra permissive policy with USING (true), incl. Supabase's "Enable read access for all users" | `DROP POLICY` that one | 283 |
| `missing_tenant_policies` (RLS on, default deny [S1]) | `CREATE POLICY` | 180 |
| `missing_cmd_policy` (one per-command policy absent) | one `CREATE POLICY` | 86 |
| `wrong_guc`, `fail_open` (falls back to every row when the GUC is unset [S4]), `pattern_match` (LIKE), `wrong_join`, `unscoped`, `missing_with_check` (WITH CHECK defaults to USING only when omitted [S2]), `public_or_writes` | `ALTER POLICY ... USING/WITH CHECK` (70%) or DROP+CREATE of that one policy | 173 / 112 / 106 / 63 / 189 / 167 / 10 |
| `wrong_role` (policy TO anon/auditor/service_admin) | `ALTER POLICY ... TO app_user` | 208 |
| `cmd_scope` (FOR ALL on an app_user-owned table with restricted ops; the command can't be altered [S3]) | DROP + per-command CREATEs | 34 |
| `rls_disabled` (incl. FORCE set, ENABLE missing) | `ENABLE` only | 298 |
| `owner_bypass` (app_user-owned, no FORCE [S1]) | `FORCE` only | 53 |
| `anon_overgrant` | `REVOKE` + `DROP POLICY` | 289 |
| `missing_grant` | `GRANT` only | 185 |
| `extra_grant` (write privilege + FOR ALL policy) | `REVOKE` only | 63 |
| `missing_auditor_policy` / `auditor_grant_missing` / `auditor_overgrant` | CREATE / GRANT / REVOKE only | 76 / 73 / 76 |
| `service_grant_missing` / `missing_service_policy` / `missing_public_policy` | GRANT / CREATE / CREATE | 64 / 61 / 49 |

Applicability rules keep every bug observable by the probes. One example: a leak that only a DELETE policy lets
through is not probe-observable on a table that child rows reference. The bulk DELETE fails on the FK, and the
WHERE-qualified DELETE is filtered by the SELECT policy. So leak-type bugs never target DELETE policies of
referenced tables.

**Negatives**, per task:
- The no-op.
- **The GRPO drop-all template.** For every table: drop every existing policy, FORCE, and re-create tenant
  policies (here even with correct predicates), with no GRANT or REVOKE. It is added only where it fails a preserve
  probe, which is **1,464 / 1,500 RLS train tasks (97.6%)**. The template now earns the failure reward instead of
  +1.
- Partial fixes, one per bug, on multi-bug tasks.
- An over-fix that also drops a preserved auditor, service or public policy.
- A plausible wrong predicate (fail-open, unscoped, or a decoy GUC). For `rls_disabled` this is FORCE instead of
  ENABLE.

**Prompts.** Sections come from 12 intros and 4–6 headings each. Each role description has 3–4 variants, and each
requirement type has 2–3. There are 4 output-instruction paraphrases, each with the same contract and the same
allowed / not-allowed lists. The list style (numbered, dashed or lettered) and section order vary. A
"change only what is broken" hint appears in 60% of tasks.

### Migration family (`mig_v2.py`)

- 1–3 live tables per task (463 / 530 / 7 in train). Column-role names and types are random: 8 status sets with
  text or varchar, 8 amount columns of integer, bigint or numeric, 8 unique keys, 6 timestamps and 7 quantities.
- 0–3 nullable decoration columns of 9 types.
- Parent tables come from the theme.
- Pre-existing indexes must survive in 593 tasks (asserted).
- **1–3 blocking steps.** These are the 12 v1 patterns plus `check_new_column`, combined across tables, and placed
  among **0–3 steps that are already lock-safe**: nullable or constant-default ADD COLUMN, SET DEFAULT,
  CONCURRENTLY index, DROP NOT NULL, COMMENT, SET lock_timeout. The order is random.
- The reference **keeps every safe step verbatim** and rewrites only the blocking ones:
  - NOT VALID + VALIDATE [S5]
  - CONCURRENTLY [S6]
  - a CHECK proof before SET NOT NULL [S5]
  - expand with a FOR EACH ROW trigger
  - SET DEFAULT, then backfill
- Negatives:
  - the unsafe migration
  - each step's plausible wrong rewrite, the others correct: wrong index columns, NOT VALID left unvalidated,
    a statement-level trigger, a missing backfill, a missing final SET NOT NULL
  - the reference with a safe step omitted
  - the reference plus a DROP of the pre-existing index
- Partitioned tables are excluded from the migration family. CREATE INDEX CONCURRENTLY is not supported on them
  [S6], and they are a hard-suite theme.

## Checks

| Check | Result |
|---|---|
| Every reference passes and every negative fails under Verifier v2 (`scripts/check_tasks.py`, WSL PostgreSQL 16.2) | **2,980 / 2,980 references pass; 16,473 / 16,473 negatives (incl. broken-input no-ops) fail** (19,454 rollouts, 27 min). The one failure on the first full run, a drop-all negative that legitimately fixed an `extra_grant` task, led to a fix in the template predictor, and that task was re-verified. |
| `pytest` (full suite, incl. `tests/test_gen_v2.py` with an execution sample of every family × bug-count per split) | **59 passed** (WSL, PostgreSQL 16.2) |
| CPU dry run of the `trainv2` Colab phase (plan-only training, oracle completions, real verifier) | 100% strict on id_v2_test 320, ood_v1 45, ood_v11 45, v1_test 86 |

## Diversity vs v1

`python scripts/diversity_v2.py --tiny-model` writes `diversity_metrics.json`. The size-dependent metrics are
computed at the v1 train size (343 tasks), averaged over 5 subsamples of v2.

| Metric | v1.1 train | v2 train |
|---|---:|---:|
| Distinct schema structures, RLS: abstracted DDL skeletons / tasks (full set) | 44 / 200 (0.22) | 1,499 / 1,500 (0.999) |
| Distinct schema structures, migration: DDL skeletons / tasks | 9 / 143 (0.06) | 917 / 1,000 (0.92) |
| Same, at equal size (343 tasks): RLS / migration ratio | 0.22 / 0.06 | 1.00 / 0.97 |
| Reference patches, distinct-n raw (n = 1 / 2 / 3 / 4) | 0.023 / 0.063 / 0.109 / 0.150 | 0.081 / 0.230 / 0.369 / 0.473 |
| Reference patches, distinct-n with names abstracted (n = 1 / 2 / 3 / 4) | 0.0026 / 0.0061 / 0.0089 / 0.0113 | 0.0044 / 0.0124 / 0.0216 / 0.0341 |
| RLS: normalized token edit distance, reference vs drop-all template (median / mean) | 0.44 / 0.38 | **0.85 / 0.80** |
| RLS: share of references that drop every policy of some table / of every table | 0.99 / 0.57 | **0.065 / 0.005** |
| RLS: share with GRANT or REVOKE / ALTER POLICY / FORCE | 0.16 / 0.00 / 0.14 | 0.46 / 0.42 / 0.04 |
| RLS: median statements per reference | 6 | 2 |
| Prompt text distinct-n (n = 2 / 3 / 4) | 0.022 / 0.035 / 0.048 | 0.073 / 0.114 / 0.152 |
| Distinct intro lines / output-instruction paragraphs (343 tasks) | 2 / 2 | 19 / 7 |
| gzip ratio of concatenated references, raw / abstracted (higher means less redundant) | 0.079 / 0.024 | 0.152 / 0.048 |
| Held-out reference, extra xz bits per char given the train references (memorization proxy) | 0.956 | 1.075 |
| Tiny char-GRU (128 units, 600 steps, CPU; trained on references of 343 tasks): train / held-out bits per char, gap | 0.30 / 1.42, gap 1.12 | 0.63 / 1.57, gap 0.95 |

How to read the table:
- The structural measures change by 4–15x. The edit-distance and idiom rows show the template is gone from the
  references: only 0.5% still drop every policy.
- The compression and tiny-model proxies move in the expected direction, but by less:
  - v2 references are harder to fit. Train bits per char double.
  - v2 references are less predictable from train. Held-out bits per char rise.
  - The memorization gap shrinks.
- References stay formulaic SQL, so a 4B model will still fit them. What changed is that copying a template no
  longer earns reward.
- torch 2.11 CPU was available locally, so the tiny-model proxy ran.

## Contamination report

The guard (`tasks/gen_v2/contamination.py`) is mandatory: `build_dataset_v2.py` fails the build on any hit.
`contamination_report.json` has the details. It checks against:
- OOD v1 (45)
- OOD v1.1 (45)
- hard15 (by id, a subset of the 45)
- **the hard OOD suite** (`E:/dev/research/trackA/hard_tasks`). The modules are imported read-only, the built jsonl
  is read, and the sources are regex-scanned. At final check it had 45 tasks: `mig_hard`, `rls_multi`,
  `rls_xobj`; id-list sha256 `ed947be3b5de8a55...`.
- the v1 val/test names. This keeps v1 test a clean held-out set for v2 models.

| Gate | Threshold | v2 max (task, closest reference) | v1 train max (baseline) |
|---|---|---|---|
| Blocked names (769 table/view/function/index/trigger/schema names) and theme words (238, e.g. vineyard, brewery, kiln, turbine) | 0 hits | 0 | n/a |
| Lexical: 8-gram Jaccard of setup DDL/security + reference | ≤ 0.10 | **0.067** (rls orchestra-0929, ood-rls-preserve-04) | 0.070 |
| Structural: 6-gram Jaccard, identifiers and literals abstracted | ≤ 0.65 | **0.629** (mig bug_tracking-0448, ood-mig-composite-02); RLS 0.598 | 0.646 (RLS) / 0.540 (mig) |
| Prompt text: 8-gram Jaccard, code removed | ≤ 0.60 | **0.489** (mig mutual_banks-0664, ood-mig-pattern-02); RLS 0.399 | 0.685 (v1 shares v1's templates) |
| OOD preserve combos as single-bug tasks (auditor + missing_with_check, service_admin + missing_grant, auditor + unscoped) | 0 | 0 | n/a |

- The thresholds are the v1 train maxima against the same references. v1 train was accepted as OOD-clean.
- v2 is at or below v1 on every RLS measure.
- Against the hard suite, v2's maxima are lexical 0.033 and structural 0.415.

The structural maxima by OOD theme (v2 → closest OOD task) are:
- RLS: preserve 0.60, fkattach 0.50, permres 0.48, usingcheck 0.47, viewleak 0.37, forceowner 0.37, upsert 0.28,
  matview 0.23, definer 0 (no SQL-function overlap).
- Migration: composite 0.63, trap 0.54, pattern 0.43, fk 0.37, notnull 0.34.

**Interpretation decisions.**
1. "Theme" in the blocklist means the domain theme and all its names. Examples: vineyard, ferry, observatory; and
   from the hard suite, kiln, turbine, desk, cheese. Vocabulary that collided was renamed (about 60 names over
   four rounds, as the hard suite grew while it was being written).
2. Bug *mechanisms* that overlap OOD themes are a deliberate exception: auditor/service_admin preservation,
   missing WITH CHECK, missing GRANT, wrong GUC. They are the core of "What v2 training needs" (items 1–2) and of
   the requested preserve requirements. They appear with disjoint names and structures, and the similarity gates
   bound how close any instance gets.
   - Read OOD gains on the `preserve` and `permres` themes with this in mind. The per-theme columns in the eval
     summary make that possible.
   - The OOD-only object mechanisms are never the bug locus in v2: views or SECURITY DEFINER functions as the
     leak, matviews, UPSERT, FK attachment, RESTRICTIVE composition, varchar-widening traps, partial or expression
     unique indexes, PK promotion of an existing index.
   - Views, invoker functions and partitions appear only as correct context. These are themes of the hard suite's
     `rls_xobj` and `mig_hard` modules.
3. **Re-check before launch** (`RUNBOOK_TRAIN_V2.md` step 1). The hard suite was not frozen when v2 was built.

## Provenance

- Everything in v2 comes from Python code and hand-written templates in this worktree.
- No Claude, Codex/astra, GLM or Grok output is in any task, reference, negative or prompt.
- The documentation sources below were used only to choose realistic pitfalls. They were checked with a web
  fetcher, and no text was copied into tasks.

## Grok

The coordinator allowed Grok Build as a teacher, provided xAI's terms permit training other models on its outputs.

**I could not verify the terms**, so per that instruction **no Grok data was produced**.
- `https://x.ai/legal/terms-of-service`, `.../terms-of-service-enterprise`, `.../acceptable-use-policy` and
  `https://x.ai/legal` all returned HTTP 403 to the fetcher.
- A curl retry with a browser user agent was denied by the session's permission policy, and was not pursued
  further.
- The pages that did load (`docs.x.ai`, `docs.x.ai/build/overview`, `docs.x.ai/build/enterprise`) contain no clause
  on output ownership, training or distillation.
- Verdict: **UNCLEAR**, so Grok is not used.

The ablation is still wired up:
- `TRAINV2_VARIANT=prog+grok`
- data version `v2+grok`
- `scripts/make_v2_grok_split.py`, which needs `data/pg_rls_migrations_v2/train_grok.jsonl` with per-row
  `provenance` and passing `checks`.

If a human confirms the terms and someone produces that file, it must first pass the same Verifier v2 and
contamination checks.

## Sources

- [S1] PostgreSQL 16, Row Security Policies: owners bypass RLS unless FORCE; superusers and BYPASSRLS roles
  always bypass; default deny without policies; permissive policies are OR-ed.
  https://www.postgresql.org/docs/16/ddl-rowsecurity.html
- [S2] PostgreSQL 16, CREATE POLICY: UPDATE needs SELECT rights when it reads the table; USING doubles as WITH
  CHECK when WITH CHECK is omitted; the default role is PUBLIC.
  https://www.postgresql.org/docs/16/sql-createpolicy.html
- [S3] PostgreSQL 16, ALTER POLICY: it changes roles, USING and WITH CHECK, but not the command (drop and
  re-create). https://www.postgresql.org/docs/16/sql-alterpolicy.html
- [S4] Supabase, Row Level Security: wrapping functions in `(SELECT ...)` runs them once as an initPlan; the
  "Danger" note on an `or auth.uid() is null` branch, which returns every row to unauthenticated requests (the
  fail-open bug). https://supabase.com/docs/guides/database/postgres/row-level-security
- [S5] PostgreSQL 16, ALTER TABLE: a volatile DEFAULT or a type change rewrites the table; NOT VALID skips the
  scan and VALIDATE CONSTRAINT takes only SHARE UPDATE EXCLUSIVE; SET NOT NULL skips its scan when a valid CHECK
  proves it. https://www.postgresql.org/docs/16/sql-altertable.html
- [S6] PostgreSQL 16, CREATE INDEX: CONCURRENTLY does not block writes, cannot run in a transaction block, and is
  not supported on partitioned tables. https://www.postgresql.org/docs/16/sql-createindex.html
