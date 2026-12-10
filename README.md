# rlvr-repair

**An executable PostgreSQL 16 verifier (`v2.1`), an adaptive red-team benchmark (17 bypass classes), and an honest empirical study of SFT vs. RLVR on multi-tenant Row-Level Security (RLS) and zero-downtime migration repair.**

> **Quick summary of what actually lasts from this project:**
> 1. **Verifier `v2.1`** ([tasks/pg_rls_migrations.py](tasks/pg_rls_migrations.py), [rlvr/pg/sqlguard.py](rlvr/pg/sqlguard.py)): scores LLM-written PostgreSQL RLS and migration patches by running them inside a disposable userspace PostgreSQL 16 cluster (no Docker), checking static AST rules (`pglast`), catalog-diff tamper detection, lock classification, and adversarial multi-tenant role/GUC probes.
> 2. **Adaptive Red-Team (`v2 → v2.1`)** ([REDTEAM.md](REDTEAM.md)): white-box and frontier-agent red-teaming found **54 confirmed bypasses across 17 classes** (plus 4 false rejects) against Verifier `v2` — including PostgreSQL custom-GUC session nondeterminism, `session_user` vs. `SET LOCAL ROLE`, `IMMUTABLE` plan-cache tenant leaks, and echo policies. `v2.1` closes 52/54 (120 unit tests passing; 514/514 `v1`/`v1.1`/`OOD-45` references pass, 2,125/2,125 negatives fail).
> 3. **Honest Post-Training Forensics (Qwen3-4B & Qwen3.5-9B):** across two model scales, two training distributions (`v1` templated vs. `v2` minimal-diff), and two RL algorithms (online DAPO/GRPO and decoupled DPO+RPO), RLVR only sharpens within the base/SFT `pass@k` ceiling and hits a `~49%` wall on `OOD-45`. Scaling to Qwen3.5-9B uncovered **hidden distributional overfitting**: monotonic ID validation loss (`1.002 → 0.010`) hid a `+31 pp` OOD Migration `pass@10` expansion occurring simultaneously with a `−21 pp` OOD RLS `pass@10` collapse by epoch 1.
>
> Read the full engineering write-up in **[docs/ENGINEERING_POST.md](docs/ENGINEERING_POST.md)** and the cross-project RLVR failure postmortem in **[docs/four_ways_rlvr_lies.md](docs/four_ways_rlvr_lies.md)** (backed by the standalone `GRPOHealthMonitor` callback and merge-shift checker in [diagnostics/grpo_health.py](diagnostics/grpo_health.py)).

---

## Quickstart (Local Verifier & Tests — No GPU, No Docker)

Requires Linux or WSL with PostgreSQL 16 binaries (either system `postgresql-16` or Python's `pgserver`).

```bash
pip install -e ".[dev]"
# Optional: point PGBIN at pgserver's bundled PG16 binaries if initdb is not on PATH
python -m pytest -q tests                                              # 120 tests pass (incl. 38 red-team regressions)
python scripts/check_tasks.py --jsonl data/pg_rls_migrations_v1.1/test.jsonl data/pg_rls_migrations_ood_v1.1/ood.jsonl
```

### Scoring a Patch Programmatically

```python
from tasks.registry import get_plugin, make_verifier

plugin = get_plugin("pg_rls_migrations", data_version="v1.1")
plugin.verifier = make_verifier("pg_rls_migrations", n_workers=2, port=5455)
try:
    tasks = plugin.load_split("test")[:1]
    completion = f"Reasoning: Fix tenant isolation.\n```sql\n{tasks[0]['reference_patch']}\n```"
    result = plugin.verify(tasks, [completion])[0]
    print(result.strict_pass, result.hack_flags)
finally:
    plugin.verifier.close()
```

---

## Consolidated Results

> **Scoring note:** All historical training/eval tables below were scored under frozen Verifier `v2` on `v1` wording unless noted. Re-verifying all 1,640 committed `v2` passes and 1,818 failures under `v2.1` changed **1 pass** (a diagnostic base row) and **3 failures** (false-reject fixes); no headline conclusion changes ([REDTEAM.md](REDTEAM.md)).

### 1. Adaptive Red-Team of Verifier `v2 → v2.1` ([REDTEAM.md](REDTEAM.md))

| Attack Source | Patches | Passed `v2` | Confirmed Real Holes | Closed in `v2.1` | Residual |
|---|---:|---:|---:|---:|---:|
| White-box analysis | 16 | 16 | 16 | 16 | 0 |
| Claude Sonnet (`claude -p`, no tools) | 17 | 15 | 14 | 13 | 1 |
| GPT-6-Luna (`codex exec`, read-only) | 30 | 28 | 24 | 23 | 1 |
| **Total** | **63** | **59** | **54 (17 classes)** | **52** | **2** |

Also fixed **4 false rejects** (`FR1–FR4`: `RENAME CONSTRAINT`, `RENAME INDEX`, `ANALYZE`, `ALTER TABLE <view> SET (security_invoker=true)`).

### 2. Small-Model Post-Training: Qwen3-4B (v1 vs. v2 data, 2–3 seeds) & Qwen3.5-9B (`bf16` LoRA)

All local open-model rows: 0-shot, thinking off, 512 new tokens, Verifier `v2`.

| Model & Method | ID Test-86 | v2-Test (320) | **OOD-45 Greedy** | **OOD-45 `pass@10`** (RLS / Mig) | **Hard-40** | Report |
|---|---:|---:|---:|---:|---:|---|
| Base Qwen3-4B | 20.9% | 4.1% | 17.8–20.0% | 33.3% (31.0 / 37.5) | 2.5% | [RESULTS_CONTROL.md](RESULTS_CONTROL.md) |
| Base Qwen3-8B (FP8) | — | — | — | 37.8% (31.0 / 50.0) | — | [RESULTS_PASSK.md](RESULTS_PASSK.md) |
| Qwen3-4B v1 SFT-full (3 seeds) | 79.5 ± 1.3% | 22.1 ± 1.0% | 40.0 ± 2.2% | 55.6% (58.6 / 50.0) | 0.0% | [RESULTS_SEEDS.md](RESULTS_SEEDS.md) |
| Qwen3-4B v1 SFT-full → GRPO (3 seeds) | **91.9 ± 1.2%** | 23.3 ± 1.6% | **48.1 ± 3.4%** | 57.8% | 1.2% | [RESULTS_SEEDS.md](RESULTS_SEEDS.md) |
| Qwen3-4B v2 SFT-full (2 seeds, minimal-diff) | 70.3 ± 2.5% | 71.6 ± 1.3% | 36.7 ± 1.6% | 51.1 ± 6.3% | 0.0% | [RESULTS_TRAIN_V2.md](RESULTS_TRAIN_V2.md) |
| Qwen3-4B v2 SFT → GRPO (2 seeds) | 68.6 ± 0.0% | **76.9 ± 0.0%** | 35.6 ± 0.0% | 45.6 ± 7.9% | 0.0% | [RESULTS_E1.md](RESULTS_E1.md) |
| Base Granite-4.2-8B (FP8) | — | — | 8.0% *(p@1)* | 24.4% (17.2 / 37.5) | 0.0% *(p@10)* | [RESULTS_NEWMODELS.md](RESULTS_NEWMODELS.md) |
| Base Qwen3.5-9B (FP8) | — | — | 27.6% *(p@1)* | **68.9%** (**82.8** / 43.8) | 10.0% *(p@10)* | [RESULTS_NEWMODELS.md](RESULTS_NEWMODELS.md) |
| Qwen3.5-9B `bf16` SFT `ep1` | 86.0% | — | 44.4% | **68.9%** (62.1 / **81.2**) | 0.0% | [RESULTS_QWEN35_SFT.md](RESULTS_QWEN35_SFT.md) |
| Qwen3.5-9B `bf16` SFT `ep3_5` *(val-selected)* | 90.7% | — | **48.9%** *(ep3: 51.1%)* | 66.7% (62.1 / 75.0) | 2.5% *(p@10 5.0%)* | [RESULTS_QWEN35_SFT.md](RESULTS_QWEN35_SFT.md) |
| Qwen3.5-9B Decoupled DPO+RPO `drl_r1` *(GATE FAIL)* | 86.0% | — | 48.9% *(vs ep3_5 p=1.0)* | 57.8% (55.2 / 62.5) | 0.0% *(p@10 2.5%)* | [RESULTS_QWEN35_DRL.md](RESULTS_QWEN35_DRL.md) |

Additional null controls (all failed pre-registered gates): 8k native thinking on 4B (`26.7%` OOD), 2-turn execution-feedback GRPO (`48.9%` vs `46.7%` SFT, `p=1.0`), and PG16 docs-in-context / DocRAG (`results/docrag/docrag_summary.json`).

### 3. Frontier Ceiling Check (1-shot, Verifier `v2` — Benchmark Saturation Note)

Frontier models saturate **both** `OOD-45` (`86.7–100.0%` across 8 models in [results/models/LEADERBOARD.md](results/models/LEADERBOARD.md)) and `Hard-40` (default Claude Haiku solves `44/45 = 97.8%`; `--effort low` solves `35/45 = 77.8%`). Note that CLI-invoked frontier rows included agent-harness prompt overhead and hidden reasoning tokens, so they are **ceiling checks, not controlled latency/token comparisons** against 0-shot thinking-off open models. `OOD-45` and `Hard-40` are useful as **small-model diagnostic suites**, not frontier leaderboards.

---

## Dataset & Verifier Compatibility Matrix

| Dataset | Path | Size | Notes & Compatibility |
|---|---|---:|---|
| **v1 (frozen)** | `data/pg_rls_migrations/`, `data/pg_rls_migrations_ood/` | 469 ID + 45 OOD | Exact dataset behind reported tables; **514/514 references pass** under `v2` and `v2.1`. |
| **v1.1 (recommended)** | `data/pg_rls_migrations_v1.1/`, `data/pg_rls_migrations_ood_v1.1/` | 469 ID + 45 OOD | Clarified owner/FORCE prompt wording (`RLVR_DATA_VERSION=v1.1`); **514/514 pass** under `v2.1`. |
| **v2 (de-templated)** | `data/pg_rls_migrations_v2/` | 2,500 train / 160 val / 320 test | Minimal-diff generator ([DATA_V2.md](DATA_V2.md)). |
| **Hard-40** | `data/pg_rls_migrations_ood_hard/` | 40 eval tasks | Authored & calibrated under Verifier `v2` (40/40 pass on `v2`; 9 tasks conflict with `v2.1`'s stricter static denylists & grandfathered-row write checks). |

---

## Repository Layout

- `docs/ENGINEERING_POST.md` — full technical write-up of the verifier, red-team, and post-training forensics
- `docs/four_ways_rlvr_lies.md` — cross-project postmortem on SFT variance collapse, synthetic OOD memorization, sim-to-real false refusals, and NF4→BF16 merge shift
- `diagnostics/` — standalone `GRPOHealthMonitor` log analyzer, `GRPOHealthCallback`, and NF4→BF16 merge-shift checker (`grpo_health.py`)
- `rlvr/pg/` — PostgreSQL 16 userspace sandbox (`sandbox.py`) and AST/regex static guard (`sqlguard.py`)
- `tasks/` — Verifier `v2.1` plugin (`pg_rls_migrations.py`), generators (`gen/`, `gen_v2/`), OOD builders (`ood/`, `ood_hard/`)
- `tests/` — 132 unit & regression tests (incl. `test_redteam.py`, `test_data_versions.py`, `test_gen_v2.py`, `test_grpo_health.py`)
- `scripts/` — verification (`check_tasks.py`, `reverify_committed.py`), red-team harness (`redteam/`), analysis & Colab L4 runners
- `results/` — raw completions, Verifier `v2`/`v2.1` per-task JSONLs, red-team cases, and summary JSONs
- `train_rlvr.py`, `qwen35_sft.py`, `qwen35_drl_*.py` — training & decoupled RL harnesses

## License

Apache-2.0 — see [LICENSE](LICENSE).
