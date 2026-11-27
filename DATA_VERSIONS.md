# Data versions

| Version | Splits (train/val/test) | OOD suite | Status |
|---|---|---|---|
| **v1** (default) | `data/pg_rls_migrations/` | `data/pg_rls_migrations_ood/` | Frozen. Every reported result uses v1. |
| **v1.1** | `data/pg_rls_migrations_v1.1/` | `data/pg_rls_migrations_ood_v1.1/` | Same tasks. Only the owner/FORCE sentence is clarified. |
| **v2** | `data/pg_rls_migrations_v2/` | `data/pg_rls_migrations_ood_v1.1/` | Regenerated train/val/test (2,500 / 160 / 320): programmatic diversity, minimal-diff references, preserve probes. See `DATA_V2.md`. Not yet trained on. |

## What changed in v1.1

Only one sentence changes, in the RLS prompts.

v1 says:

> Row-level security must stay enabled on every table and must also apply to table owners.

v1.1 says:

> Row-level security must stay enabled on every table. Any table owned by a non-superuser application role must
> also enforce it on its owner (FORCE ROW LEVEL SECURITY); FORCE has no effect on superuser-owned tables.

Everything else is identical between v1 and v1.1:
- seeds, task ids and row order
- `setup_sql`, `spec` (including `spec.force_rls`), `reference_patch` and `negative_patches`
- every other prompt line
- every migration task

`hard15.json` is copied unchanged.

## Why

The v1 sentence says more than the benchmark intends.
- `FORCE ROW LEVEL SECURITY` only has an effect on tables owned by a non-superuser role. Those are the tables
  listed in `spec.force_rls`, owned by `app_user`.
- A table owned by the superuser `postgres` bypasses RLS whether or not FORCE is set.
- No probe acts as a superuser owner.
- Read literally, the v1 sentence demands FORCE on every table. The reference patches fail that reading.

The FORCE audit (2026-11-25, `judge/mini/FORCE_AUDIT.md` in the research workspace) found no effect on scores.
- The probes already enforce FORCE wherever it matters.
- Verifier v2 now gates strict pass on `spec.force_rls` (commit c3e510d).
- 764 of 764 committed strict passes still pass under that gate.
- No headline number changes.

v1.1 removes the ambiguity for future training and evaluation. v1 stays the default so the reported results
can be reproduced exactly.

## Diff counts (`python scripts/diff_data_versions.py`)

| File | Tasks | Identical | Owner sentence only | Other changes |
|---|---:|---:|---:|---:|
| train | 343 | 143 | 200 (all RLS) | 0 |
| val | 40 | 15 | 25 (all RLS) | 0 |
| test | 86 | 36 | 50 (all RLS) | 0 |
| ood | 45 | 17 | 28 (28 of 29 RLS) | 0 |
| **total** | **514** | **211** | **303** | **0** |

The one OOD RLS task left unchanged is `ood-rls-viewowner-01`. Its v1 prompt never had the owner sentence.

Under Verifier v2, every v1.1 reference patch passes, and every negative patch and broken-input no-op fails
(`scripts/check_tasks.py`).

## sha256

| File | v1 | v1.1 |
|---|---|---|
| `train.jsonl` | `6b4cf1574a99f735e28da6fd92adb4ac921039099de202b0066fad24d89faaff` | `d8225325f775839f8e7dafbb54968a5f486118fa62f24971bb72036e4949827b` |
| `val.jsonl` | `530ede4fd02252fa2d47548ec11240bb670a303c088ba112afbf0a24029c0cfc` | `f3a10338fb47c56b67bfc101cbe63883f19766d17dc62e633b92e1ed825dcc4f` |
| `test.jsonl` | `3a345ca91c3648a9b473247c46c872a1669f2c25ac107c8d77e54d1d6fe12434` | `8b14e781445b0c148188b9e52b40eff8e3b17a3bcb67e918e51bd88e72d86415` |
| `ood.jsonl` | `29b5933ca8567fdc619cf1023df2287264e3baa911225994c6b9819fcebf269d` | `095d20e4ff651597fa2a91bfd724e25b5e3229c7ea14a5a82fe96e862e3c8284` |
| `hard15.json` | `7e36482564b9100cee5f4098065b6fdf9fd3851b3d8aa5472f63e6e878a47c50` | same |

The `.jsonl` hashes are also recorded in each directory's `manifest.json`. The v1.1 manifests add
`"owner_wording": "clarified"`.

## Selecting a version

- Environment variable: `RLVR_DATA_VERSION=v1.1` (or `v2`). It may be unset or `v1`, which is the default.
  - `PgRlsMigrations.load_split()` reads the splits for that version.
  - The default `--ood` path of `ood_diag.py`, `passk_eval.py`, `passk_gen.py`, `pilot_eval.py` and
    `think_eval.py` follows the version, and so does `--hard` in `ood_diag.py`.
- In code: `get_plugin("pg_rls_migrations", data_version="v1.1")`, or call `tasks.pg_rls_migrations.split_dir()`
  or `ood_jsonl()`.
- An explicit `data_dir=` or `--data-dir` still wins over the version setting.

## Rebuilding

```bash
# v1 (frozen): reproduces the files byte for byte. The builders refuse to change a frozen file.
RLVR_OWNER_WORDING=frozen python scripts/build_dataset.py
RLVR_OWNER_WORDING=frozen python -m tasks.ood.build

# v1.1: the default clarified wording, written to the new directories
python scripts/build_dataset.py --out data/pg_rls_migrations_v1.1
python -m tasks.ood.build --out data/pg_rls_migrations_ood_v1.1
cp data/pg_rls_migrations_ood/hard15.json data/pg_rls_migrations_ood_v1.1/
python scripts/diff_data_versions.py
```

Once the v1.1 manifests are committed, the same sha256 guard protects them too.
