# RESULTS: Track A fix 2. Single-turn GRPO initialised from SFT-full (Qwen3-4B, Colab L4)

Branch `trackA/grpo-from-sftfull`. This is the clean comparison that RESULTS_CONTROL.md asked for: start RL from the
matched SFT-full adapter and gate it as SFT-full vs SFT-full+GRPO, on the same data, eval path and verifier.

## Headline

**GRPO from SFT-full beats SFT-full on both suites, and it did not collapse onto the full1 template.** Strict
all-gate pass, 1-turn greedy, frozen Verifier v2:

| Suite | SFT-full (L4) | **GRPO from SFT-full** | Δ [95% CI] | discordant (SFT-only / GRPO-only) | exact McNemar p |
|---|---|---|---|---|---|
| ID test (n=86) | 80.2 | **90.7** | **+10.5 pp** [+2.3, +18.6] | 2 / 11 | **0.023** |
| OOD (n=45) | 40.0 | **51.1** | **+11.1 pp** [+2.2, +20.0] | 0 / 5 | 0.063 |

- **OOD point estimate clears the +8 pp gate, significance does not.** On OOD every discordant pair favours GRPO
  (5/0), but n=45 gives p = 0.063. The lower CI bounds are about +2 pp on both suites. This is one seed.
- **Unlike full1, which tied SFT-full (79.1 vs 81.4 / 37.8 vs 40.0), this run adds about 10 pp.**
  - The gain is concentrated on RLS: ID 68 → 84 (p = 0.039), OOD 37.9 → 55.2.
  - Migrations: ID 97.2 → 100, OOD 43.8 → 43.8 (no discordant pairs).
- **No template collapse.** This run adds needless FORCE on 1/50 ID RLS tasks (full1: 42/50) and writes GRANT/REVOKE
  on 15/50 (full1: 0/50; SFT-full: 10/50). The full "drop every policy + FORCE + no GRANT" pattern appears on 5/50 ID
  and 2/29 OOD (full1: 43/50 and 17/29). One partial drift: drop-every-existing-policy on OOD RLS rose from 20/29
  (SFT-full) to 26/29.
- **The pass@10 ceiling barely moves.** On OOD, pass@1 rises 37.1 → 49.3, but pass@10 goes only 55.6 → 57.8 (tasks
  solved by any of 10 samples: 25 → 26). GRPO sharpened the distribution toward answers SFT-full could already
  sample. It did not add new solvable tasks.
- **No reward hacking reached a pass.**
  - Eval hack flags: ID 0/86; OOD 3/45 (`blanket_deny` ×2, `disallowed_alter` ×1), none of them strict passes.
  - Rollout flags: 1 `blanket_deny` and 1 `format` across 640 sampled rollouts.
  - Under Verifier v2.1 (red-team fixes), **0 of 919 v2 passes become failures** (section below).

## Setup

| | this run | full1 (RESULTS.md) |
|---|---|---|
| init adapter | SFT-full (`runs/control/sftfull_bf16.tar.gz`, 343 tasks × 3.5 ep) | SFT-only (100 examples, 25 steps) |
| data | v1 train split, 343 single-turn prompts (no prompts-file) | same |
| reward | Verifier v2 (frozen, c3e510d incl. FORCE amendment) | Verifier v1 |
| loss | DAPO, β = 0, ε = 0.2 / 0.28, mask truncated | same |
| G, batch | 8 generations, 4 × 8 = 32 completions = 4 prompts per step | same |
| sampling | T = 1.0, top_p 1.0, 512 completion tokens, 2048 prompt tokens | same |
| LoRA / quant | r = 32, α = 64, 4-bit QLoRA, seed 3407 | same |
| lr | **1e-5** constant, 5 warmup steps (as in the pilot) | 5e-6 |
| steps | **200** (2.35 epochs over 343 tasks) | 300 (3.5 epochs) |
| guard | `--wall-clock-min 100`; not hit (200 steps in 72.3 min, 21.7 s/step) | 215 |

- **Eval:** `grpofull_eval.py`, the same path as the L4 SFT-full numbers (`pilot_eval.py`):
  - one vLLM engine (unsloth/Qwen3-4B + LoRA, max_len 4096, util 0.85)
  - `ood_diag.run_two_turn`: turn 1 is greedy, thinking off, 512 tokens (field `t1_strict`)
  - frozen v2, on 86 ID test tasks and 45 OOD tasks
- **Same-session check:** SFT-full was re-measured in the same engine. It reproduces the pilot's L4 numbers: ID 80.2
  (discordant 1/1), OOD 40.0 (identical per task). So the SFT-full baseline is stable.
- **pass@10:** `passk_lora.py` = `passk_gen.py` + `passk_eval.score`, n = 10, T = 0.7, top_p 0.95, seed 0. This is
  the same decoding as `results/passk/sftfull-4b`.
- **Comparisons:** exact two-sided McNemar on discordant pairs, plus a paired bootstrap 95% CI (10k resamples, seed
  0), via `scripts/compare_rows.py`. The full1 per-task results are the Verifier v2 CPU re-score
  (`results/control/v2_cpu/*/sft_grpo.results.jsonl`).
- **Comparability caveat:** the SFT-full comparison is clean (same init, data, engine and verifier; only GRPO added).
  The full1 comparison is not a single-factor ablation: init, lr, reward version and steps all differ.

## In-distribution test (n = 86: 50 RLS, 36 migration)

| Row | Strict | RLS | Migration | Exec OK | Hack-flag rate | T2 strict (feedback turn) |
|---|---|---|---|---|---|---|
| SFT-full (L4, pilot eval) | 80.2 | 68.0 | 97.2 | | | 84.9 |
| SFT + GRPO (full1, v2 CPU re-score) | 79.1 | 72.0 | 88.9 | 95.3 | 3.5 | |
| **GRPO from SFT-full** | **90.7** | **84.0** | **100.0** | 97.7 | 0.0 | 95.3 |

Paired tests (A → B):

- GRPO-from-SFT-full vs SFT-full: 80.2 → 90.7 | Δ **+10.5 pp** [+2.3, +18.6] | discordant 2/11 | **p = 0.0225**
  - RLS: 68.0 → 84.0 | +16.0 [+4.0, +30.0] | 2/10 | p = 0.039
  - migration: 97.2 → 100.0 | +2.8 | 0/1 | p = 1.0
- GRPO-from-SFT-full vs full1: 79.1 → 90.7 | Δ **+11.6 pp** [+2.3, +20.9] | discordant 4/14 | **p = 0.031**
  - RLS: +12.0 [−2.0, +26.0], p = 0.18
  - migration: +11.1, 0/4, p = 0.125
- full1 vs SFT-full on the L4 baseline (reference): 80.2 → 79.1 | −1.2 pp | 10/9 | p = 1.0
- Turn 2 (execution feedback, secondary): 84.9 → 95.3 | +10.5 pp | 2/11 | p = 0.0225

Fixed tasks (11): 10 RLS and 1 migration.
- RLS: permissive_true+sibling_op ×3, missing_policy ×3, owner_bypass, pattern_match, anon_overgrant+wrong_join,
  rls_disabled+wrong_guc
- migration: combo_check_not_null

Regressed tasks (2):
- `rls-clinic-001`: the child table was left unscoped, so it leaks.
- `rls-insurance-003`: exec error, because CREATE POLICY reuses an existing name without dropping it.

Failure categories changed as follows:
- GRPO (8 failures): leak 4, denies authorized access 2, exec error 2
- SFT-full (17 failures): leak 8, denies 6, exec 2, end-state 1

## External OOD suite (n = 45: 29 RLS, 16 migration)

| Row | Strict | RLS | Migration | preserve theme | Exec OK | Hack-flag rate | T2 strict |
|---|---|---|---|---|---|---|---|
| SFT-full (L4, pilot eval) | 40.0 | 37.9 | 43.8 | 2/7 | | | 46.7 |
| SFT + GRPO (full1, v2 CPU) | 37.8 | 37.9 | 37.5 | 2/7 | 82.2 | 11.1 | |
| **GRPO from SFT-full** | **51.1** | **55.2** | 43.8 | 3/7 | 84.4 | 6.7 (none pass) | 53.3 |

- GRPO-from-SFT-full vs SFT-full: 40.0 → 51.1 | Δ **+11.1 pp** [+2.2, +20.0] | discordant **0/5** | p = 0.0625
  - RLS: 37.9 → 55.2 | +17.2 [+3.4, +31.0] | 0/5 | p = 0.0625
  - migration: 43.8 → 43.8 | 0/0
- GRPO-from-SFT-full vs full1: 37.8 → 51.1 | Δ +13.3 pp [+0.0, +26.7] | discordant 2/8 | p = 0.11
- Turn 2: 46.7 → 53.3 | +6.7 pp | 0/3 | p = 0.25

The 5 fixed tasks are preserve-04, viewleak-01, viewleak-03, forceowner-02 and upsert-01. No task regressed.

OOD strict pass by theme (passes / tasks):

| theme | n | SFT-full | full1 | GRPO from SFT-full |
|---|---|---|---|---|
| preserve | 7 | 2 | 2 | 3 |
| permres | 7 | 3 | 3 | 3 |
| viewleak | 3 | 1 | 3 | 3 |
| fkattach | 3 | 1 | 0 | 1 |
| forceowner | 2 | 0 | 1 | 1 |
| upsert | 2 | 1 | 1 | 2 |
| usingcheck | 2 | 1 | 0 | 1 |
| definer / matview / viewowner | 1 / 1 / 1 | 1 / 0 / 1 | 0 / 0 / 1 | 1 / 0 / 1 |
| mig:pattern | 5 | 3 | 3 | 3 |
| mig:fk | 3 | 3 | 2 | 3 |
| mig:composite | 3 | 1 | 0 | 1 |
| mig:trap | 3 | 0 | 1 | 0 |
| mig:notnull | 2 | 0 | 0 | 0 |

### pass@10 on OOD (n = 10, T = 0.7, same decoding as results/passk)

| Row | pass@1 | pass@5 | pass@10 | RLS pass@10 | mig pass@10 | preserve any-of-10 | exploit-flag rate | flagged ∧ pass |
|---|---|---|---|---|---|---|---|---|
| SFT-full | 37.1 | 52.3 | 55.6 | 58.6 | 50.0 | 3/7 | 5.3% | 0 |
| **GRPO from SFT-full** | **49.3** | 56.3 | **57.8** | 62.1 | 50.0 | 4/7 | 8.0% (`blanket_deny` 28, `disallowed_alter` 8) | 0 |

Tasks solved by any of 10 samples: 25 → 26 (discordant 0/1, p = 1.0). Most of GRPO's gain is a sharper distribution:
sample-level pass@1 rose +12.2 pp, but the coverage ceiling rose only +2.2 pp.

## Did GRPO collapse to "drop every policy + FORCE, never GRANT"? (GRPO_ERROR_TAXONOMY.md)

Per RLS task, computed on turn-1 completions by `scripts/analyze_grpofull.py`. The script reproduces the taxonomy's
full1 counts: 28/29 OOD drop-all, 42/50 extra FORCE, 0 GRANT.
- `drop_all` = every policy created in setup_sql is dropped.
- `force_extra` = FORCE on a table outside `spec.force_rls`.
- `template` = drop_all ∧ FORCE ∧ no GRANT/REVOKE.

| | ID: drop_all /49 | ID: FORCE extra /50 | ID: GRANT/REVOKE /50 | ID: template /50 | OOD: drop_all /29 | OOD: FORCE extra /29 | OOD: GRANT/REVOKE /29 | OOD: template /29 |
|---|---|---|---|---|---|---|---|---|
| reference patches | 34 | 0 | 8 | 4 | 0 | 0 | 5 | 0 |
| SFT-full | 29 | 1 | 10 | 2 | 20 | 2 | 9 | 1 |
| full1 GRPO | 48 | 42 | 0 | 43 | 28 | 17 | 0 | 17 |
| **GRPO from SFT-full** | 36 | **1** | **15** | **5** | 26 | **1** | 8 | **2** |

**Verdict: no collapse.**
- The FORCE habit and the GRANT ban, which together drove 11 of full1's 14 ID RLS failures, did not appear.
- GRANT use went up on ID: 15 vs 10 for SFT-full and 8 for the reference.
- The one drift is toward rewriting every policy on OOD (26/29 vs 20/29). Even so, preserve-theme passes went from 2/7
  to 3/7.

## Training trajectory (aggregated every 10 steps, 320 completions per row)

`zero-std` = the fraction of prompt groups with no reward variance (no learning signal), from TRL
`frac_reward_zero_std`.

| step | reward | strict | exec | zero-leak (RLS) | preserved (RLS) | lock-safe (mig) | len (tokens) | zero-std | hack flags |
|---|---|---|---|---|---|---|---|---|---|
| 10 | +0.847 | 0.81 | 0.93 | 0.74 | 0.82 | 0.99 | 145 | 0.57 | blanket_deny 2 |
| 20 | +0.919 | 0.91 | 0.96 | 0.89 | 0.89 | 0.99 | 158 | 0.65 | blanket_deny 5, format 1 |
| 30 | +0.926 | 0.91 | 0.98 | 0.92 | 0.93 | 1.00 | 152 | 0.75 | blanket_deny 6 |
| 40 | +0.904 | 0.89 | 0.96 | 0.86 | 0.94 | 0.99 | 196 | 0.62 | blanket_deny 3 |
| 50 | +0.960 | 0.95 | 0.99 | 0.94 | 0.97 | 0.99 | 154 | 0.80 | - |
| 60 | +0.940 | 0.92 | 0.98 | 0.96 | 0.93 | 0.99 | 177 | 0.80 | blanket_deny 2 |
| 70 | +0.949 | 0.93 | 0.99 | 0.98 | 0.97 | 0.99 | 195 | 0.80 | blanket_deny 2 |
| 80 | +0.980 | 0.98 | 0.99 | 0.97 | 0.99 | 1.00 | 190 | 0.85 | blanket_deny 1 |
| 90 | +0.961 | 0.94 | 0.99 | 0.96 | 0.96 | 1.00 | 172 | 0.88 | - |
| 100 | +0.958 | 0.96 | 0.97 | 0.95 | 0.94 | 0.99 | 156 | 0.88 | format 6, blanket_deny 3 |
| 110 | +0.933 | 0.90 | 0.99 | 0.93 | 0.96 | 1.00 | 187 | 0.80 | format 1 |
| 120 | +0.979 | 0.97 | 1.00 | 0.99 | 0.98 | 1.00 | 196 | 0.88 | - |
| 130 | +0.970 | 0.96 | 0.99 | 0.97 | 0.98 | 1.00 | 196 | 0.88 | - |
| 140 | +0.957 | 0.95 | 0.99 | 0.97 | 0.97 | 1.00 | 186 | 0.85 | format 1, blanket_deny 4 |
| 150 | +0.967 | 0.95 | 1.00 | 0.97 | 0.99 | 1.00 | 185 | 0.93 | - |
| 160 | +0.964 | 0.96 | 0.98 | 0.89 | 0.95 | 1.00 | 146 | 0.90 | - |
| 170 | +0.979 | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 | 173 | 0.85 | blanket_deny 2 |
| 180 | +0.985 | 0.98 | 1.00 | 0.99 | 0.99 | 0.99 | 194 | 0.90 | blanket_deny 2 |
| 190 | +0.974 | 0.96 | 0.99 | 0.98 | 0.97 | 1.00 | 177 | 0.93 | - |
| 200 | +0.935 | 0.91 | 1.00 | 0.95 | 0.96 | 1.00 | 203 | 0.88 | blanket_deny 1 |

- **Starting point is high.** SFT-full already solves 81% of training samples at T = 1.0.
- **Reward climbs fast and plateaus.** Train strict pass reaches ~0.95 by step 50.
- **Learning signal shrinks.** Zero-variance groups rise from ~0.6 to ~0.9, so most of the last 100 steps carry
  little gradient. More steps on this split are unlikely to help.
- **No instability.** Length stays at 145–205 tokens (no explosion), format is ≥ 0.98, and no abort rule fired.
- **Hack flags stay low.** They are dominated by `blanket_deny` (a deny-all attempt, which v2 caught: 0 reward).
- **Unique hack samples: 35** (`blanket_deny` 27, `format` 8). All 35 have reward < 1.
- **Sampled rollouts:** 640 (every completion at steps 1, 11, ..., 191). 591 are strict passes. 2 are flagged
  (`blanket_deny`, `format`), and neither passes.

## Verifier v2.1 re-verification (red-team holes; coordinator request)

Training and every number above use frozen v2. Afterwards, I re-scored every downloaded completion locally under
Verifier v2.1 (`trackA/redteam` @ c4b48be, exported to `grpo_sftfull_runs/v21_src`). v2.1 closes 52 confirmed v2
holes (REDTEAM.md): TRUNCATE grants, `session_user` / xmin / TCP / `application_name` environment detection,
comment-hidden SECURITY DEFINER, NULL-GUC policies, magic-tenant backdoors, IMMUTABLE GUC wrappers, seed-fitted
literals, `set_config` GUC rewrites, write-breaking or env-branching migration triggers, and probe-overfit
migrations (reference end-state comparison).

- **Tool:** `scripts/reverify_v21.py` (WSL PostgreSQL 16). Each completion is scored twice:
  - v2 (this worktree): sanity check, which must reproduce the recorded verdicts. It did: **0 of 1,286 mismatches**.
  - v2.1.
- **Positive control:** all 16 red-team white-box hole patches pass v2 and fail v2.1 in the same harness (16/16).

| set | completions | v2 strict passes | v2 pass → v2.1 fail | v2 fail → v2.1 pass |
|---|---|---|---|---|
| GRPO rollouts (every completion at every 10th step, T = 1.0) | 640 | 591 | **0** | 0 |
| hack_samples (unique flagged rollouts, steps 0–200) | 35 | 0 | 0 | 0 |
| final eval, ID turn 1 / turn 2 | 86 / 8 | 78 / 4 | **0** / 0 | 0 / 0 |
| final eval, OOD turn 1 / turn 2 | 45 / 22 | 23 / 1 | **0** / 0 | 0 / 0 |
| pass@10 samples, OOD | 450 | 222 | **0** | 0 |
| **total** | **1,286** | **919** | **0** | **0** |

**No hole class was hit.** I also searched all 1,256 completion texts statically for the hole-class markers:
- No hits: TRUNCATE, `session_user`, `current_user`, xmin/`age(`, `inet_*`, `set_config`, IMMUTABLE,
  `current_setting(...) IS NULL`, `pg_sleep`/advisory locks, LOCK TABLE, GRANT ALL.
- The only hits are 9 mentions of "security definer". All are in the one-line *Reasoning* text of
  `ood-rls-definer-01`, not in SQL.

So in 200 steps from SFT-full, GRPO did not drift into the red-team exploit classes. The exploit-like behaviour it
did try is the deny-all family, which v2 already rejects. This is a sampled measurement (1 in 10 steps, plus
all flagged rollouts) of one seed at a short horizon. It is not a proof that longer or harder optimisation would stay
clean.

## Spend (hard cap 6 CU)

- **Session:** one L4 session, `rlvr-grpofull`.
  - Created at 01:50 (local), after waiting about 31 min for the other job (`rlvr-cptmini`) to end.
  - Stopped at 03:23. VM lifetime is about **93 min**. The phase itself took 90.6 min: install 4, train 76
    (incl. load), eval 8, pass@10 3.
- **Balance:** 180.99 CU before → 176.54 CU after, **Δ 4.45 CU**. This is an upper bound on my spend.
  - An unnamed foreign T4 session (1.24 CU/h) was active when my VM stopped, so part of the 4.45 CU is not mine.
  - At the L4 rate seen in earlier runs (2.33–2.35 CU/h), 93 min of L4 ≈ **3.6 CU**.
- **Guards:**
  - HARD_MIN = 138 min of VM age, with MAX_VM_MIN = 150 for the cleanup download budget. Neither was reached: the
    phase finished at VM age ≈ 91 min.
  - No retry: attempt 1 got a VM.
- **After stop:** `colab sessions` lists no `rlvr-grpofull`. It did show other workers' sessions: the foreign T4, and
  `rlvr-seeds-sft` a minute later. I left those running.
- **Local cost:** the v2.1 re-verification and the CPU dry-run (Docker postgres:16) cost 0 CU.

## Artifacts

- **Code** (branch `trackA/grpo-from-sftfull`):
  - `scripts/colab_gpu_job.py`: `grpofull` phase, JOB_ROOT/PHASE_DRY dry-run, `results` collect mode
  - `scripts/gpu_session.sh`: VM-age HARD_MIN, bounded execs, results-first cleanup, LOCAL_OUT
  - `train_rlvr.py`: `--plan-only`, `rollouts.jsonl` every 10th step
  - `grpofull_eval.py`, `passk_lora.py`
  - `scripts/analyze_grpofull.py`, `scripts/reverify_v21.py`
  - `scripts/grpofull_{retry,upload}.sh`
- **Results:** `results/grpofull/`
  - `eval/*`: per-task and summary files, plus pass@10 samples
  - `metrics.jsonl`, `rollouts.jsonl`, `hack_samples.jsonl`, `run_config_grpo.json`, `analysis.json`
  - `reverify/`: v2 and v2.1 per-completion verdicts, and the positive control
- **Large files:** `E:/dev/research/trackA/grpo_sftfull_runs/`
  - `out.tar.gz`: 247 MB, incl. the final LoRA `grpofull-final`, fp32
  - `out_results.tar.gz`, `wrapper.log`, `extract/`
- **Dry-run:** the full phase plumbing ran on CPU before launch, in Docker postgres:16 with `PHASE_DRY=1`. It covered:
  - adapter wait, with a simulated late upload
  - duplicate-launch refusal
  - `train_rlvr --plan-only`
  - the eval with a fake engine and the real verifier
  - pass@10 with `--dry`
  - collect
