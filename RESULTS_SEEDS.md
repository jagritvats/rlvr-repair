# RESULTS: Option C. SFT-full vs GRPO-from-SFT-full over 3 seeds (Qwen3-4B, Colab L4)

Branch `trackA/seeds` (worktree `E:/dev/research/trackA/seeds`, built from `main` plus a merge of
`trackA/grpo-from-sftfull`). Every headline in RESULTS_GRPO_FROM_SFTFULL.md came from one seed. Here each arm is
replicated to n = 3:

- SFT-full: seeds 0, 1, 2.
- GRPO-from-SFT-full: seeds 0, 1, 2. GRPO seed k starts from SFT seed k and uses `--seed k`.

All numbers use the same metric and data: strict all-gate pass, 1-turn greedy (`t1_strict`), frozen Verifier v2,
on the v1 ID test set (86 tasks) and OOD (45 tasks).

## Headline

| Suite | SFT-full s0 / s1 / s2 | **mean ± SD** | GRPO s0 / s1 / s2 | **mean ± SD** | Δ (mean of seed-matched deltas) |
|---|---|---|---|---|---|
| ID (n=86) | 80.2 / 77.9 / 80.2 | **79.5 ± 1.3** | 90.7 / 93.0 / 91.9 | **91.9 ± 1.2** | **+12.4 ± 2.4 pp** |
| OOD (n=45) | 40.0 / 37.8 / 42.2 | **40.0 ± 2.2** | 51.1 / 44.4 / 48.9 | **48.1 ± 3.4** | **+8.1 ± 2.6 pp** |

Counts: ID SFT 69 / 67 / 69, GRPO 78 / 80 / 79. OOD SFT 18 / 17 / 19, GRPO 23 / 20 / 22. SD is the sample SD over
the 3 seeds.

**Is the GRPO vs SFT difference larger than seed noise?**
- **ID: yes, clearly.**
  - Each seed pair is significant on its own (exact McNemar p = 0.022, 0.001, 0.006).
  - The ranges do not overlap: the worst GRPO seed (90.7) beats the best SFT seed (80.2) by 10 pp.
  - The gain is about 10× the seed SD of either arm.
  - The cluster-robust per-task tests agree (sign p < 0.001, Wilcoxon p < 0.001).
- **OOD: same direction in every seed, but not established beyond noise.**
  - All 3 seed-matched deltas are positive (+11.1, +6.7, +6.7 pp). The seed-level paired t gives p = 0.032, and the
    pooled McNemar 16/5 gives p = 0.027.
  - No single seed pair is significant (p = 0.062, 0.51, 0.45).
  - The cluster-robust tests, which count each task once, miss 0.05: Wilcoxon p = 0.058, sign p = 0.21.
  - A same-seed SFT retrain moves OOD by 6.7 pp (seed 1: 37.8 here vs 44.4 in the CPT worker's run; next
    section). That is as large as two of the three GRPO deltas.
  - The ranges touch: the worst GRPO seed (44.4) equals the best SFT run (44.4, that same rerun).
  - The honest summary is "+8 pp OOD, consistent in sign, about p ≈ 0.03–0.06 depending on the test". It is not a
    clean significant result.
- **OOD pass@10 does not move with GRPO, in any seed.**
  - pass@10 is 57.8 for GRPO s0, s1 and s2 (26/45 tasks solvable in 10 samples), against 55.6 for SFT s0.
  - pass@1 is 49.3 / 47.3 / 45.8 (mean 47.5), against 37.1 for SFT s0.
  - This replicates the single-seed finding that GRPO sharpens toward answers SFT could already sample, rather
    than adding new solvable tasks. pass@k was not measured for SFT seeds 1 and 2.

## Per-seed table, with the RLS / migration split and turn 2

Turn 2 (`t2_strict`) is pass after one round of execution feedback. It is secondary.

| run | ID all | ID RLS (50) | ID mig (36) | ID t2 | OOD all | OOD RLS (29) | OOD mig (16) | OOD t2 |
|---|---|---|---|---|---|---|---|---|
| SFT s0 (L4 SFT-full, seed 3407) | 80.2 | 34 | 35 | 73 | 40.0 | 11 | 7 | 21 |
| SFT s1 | 77.9 | 31 | 36 | 69 | 37.8 | 9 | 8 | 20 |
| SFT s2 | 80.2 | 33 | 36 | 72 | 42.2 | 10 | 9 | 21 |
| GRPO s0 (rlvr-grpofull run) | 90.7 | 42 | 36 | 82 | 51.1 | 16 | 7 | 24 |
| GRPO s1 | 93.0 | 44 | 36 | 83 | 44.4 | 12 | 8 | 21 |
| GRPO s2 | 91.9 | 43 | 36 | 82 | 48.9 | 14 | 8 | 22 |

- **The gain is RLS in every seed.**
  - ID RLS goes from 31–34/50 to 42–44/50.
  - OOD RLS goes from 9–11/29 to 12–16/29.
  - Migrations are already at the ceiling on ID and flat on OOD.
- **No hack flag reached a pass in any run.**
  - Eval turn-1 flags: GRPO ID 0 / 0 / 1 tasks, OOD 3 / 3 / 3 tasks (`blanket_deny`, one `disallowed_alter`), all
    failures.
  - Rollout samples (640 per run, every 10th step): s1 has 2 `blanket_deny`, s2 has 0.

## Seed noise: per-task flip counts

A task is "not unanimous" when it passes in some seeds and fails in others.

| arm | suite | tasks not unanimous across 3 seeds | pass-count histogram {0,1,2,3 seeds} | pairwise discordant (x-only / y-only) |
|---|---|---|---|---|
| SFT | ID | 20 / 86 | 8 / 9 / 11 / 58 | s0–s1 8/6, s0–s2 9/9, s1–s2 3/5 |
| GRPO | ID | **7 / 86** | 4 / 2 / 5 / 75 | s0–s1 1/3, s0–s2 3/4, s1–s2 2/1 |
| SFT | OOD | 14 / 45 | 21 / 4 / 10 / 10 | s0–s1 5/4, s0–s2 4/5, s1–s2 4/6 |
| GRPO | OOD | 15 / 45 | 16 / 7 / 8 / 14 | s0–s1 8/5, s0–s2 3/2, s1–s2 5/7 |

- On ID, GRPO is much more stable across seeds than SFT: 7 vs 20 unstable tasks. GRPO converges onto the same
  solved set.
- On OOD, both arms flip about a third of the tasks between seeds. The net seed-to-seed swing in an arm (up to
  ±3 tasks) is the same size as the per-seed GRPO gain (+3 to +5 tasks). This is why OOD does not clear the noise.

## Paired tests (GRPO seed k vs SFT seed k; GRPO k was initialised from SFT k)

| suite | pair | GRPO-only / SFT-only | Δ pp | exact McNemar p |
|---|---|---|---|---|
| ID | s0 | 11 / 2 | +10.5 | 0.022 |
| ID | s1 | 14 / 1 | +15.1 | 0.001 |
| ID | s2 | 11 / 1 | +11.6 | 0.006 |
| ID | **pooled** (3 × 86 pairs) | 36 / 4 | +12.4 | < 0.0001 |
| OOD | s0 | 5 / 0 | +11.1 | 0.062 |
| OOD | s1 | 6 / 3 | +6.7 | 0.51 |
| OOD | s2 | 5 / 2 | +6.7 | 0.45 |
| OOD | **pooled** (3 × 45 pairs) | 16 / 5 | +8.1 | **0.027** |

- The pooled McNemar sums discordant pairs over the three seed pairs. It treats the 3 × n pairs as independent,
  but the same task appears 3 times, so it is anti-conservative.
- **Cluster-robust alternatives** (one unit per task, using the per-task mean over 3 seeds of GRPO pass minus SFT
  pass):
  - ID: 23 tasks favour GRPO, 3 favour SFT. Sign p = 9e-5, exact Wilcoxon p = 2e-4.
  - OOD: 11 favour GRPO, 5 favour SFT. Sign p = 0.21, Wilcoxon p = 0.058.
- **Seed-level paired t** on the 3 seed-matched deltas (df = 2):
  - ID: mean +12.4 ± 2.4, t = 8.9, p = 0.012.
  - OOD: mean +8.1 ± 2.6, t = 5.5, p = 0.032.

## Determinism checks

- **Seed-1 SFT vs the CPT worker's seed-1 SFT: did NOT reproduce.**
  - The configs are identical (same commit's train_rlvr.py, same args except a wall-clock guard that neither run
    hit, both 151 steps, same package versions).
  - Yet OOD is **37.8 here vs 44.4 there**. Per task: 36/45 agree, discordant 6 (CPT-only) / 3 (here-only), and
    only 9/45 turn-1 completions are byte-identical.
  - The training losses agree to about 3 decimals at step 5 and then drift (step 150: 0.00958 vs 0.00933).
  - So QLoRA SFT on L4 (Unsloth 4-bit kernels, bf16 compute) is **not bitwise deterministic for a fixed seed**.
    Run-to-run noise at the same seed is about as large as seed-to-seed noise.
  - The paired analysis uses this branch's seed-1 adapter, because it is the one GRPO s1 was initialised from.
  - Counting the CPT rerun as a fourth SFT run, SFT OOD is 41.1 ± 2.9 (n = 4). This does not change the
    conclusions.
- **The eval engine is close to deterministic across sessions.** Each GRPO VM re-measured its own init SFT
  adapter in a fresh vLLM engine (`grpofull_eval.py`'s same-session SFT row):
  - Seed 1: ID 85/86 tasks agree (66 vs 67 passes), OOD 45/45 agree.
  - Seed 2: ID 84/86 agree (69 vs 69), OOD 45/45 agree.
  - The seed-0 run had already reproduced the L4 SFT-full per task (RESULTS_GRPO_FROM_SFTFULL.md).
  - So the eval contributes at most 1 or 2 tasks of noise on ID and none on OOD. The flips in the tables come from
    training.
- **Hardware is matched.** All six runs trained and evaluated on Colab L4, with 4-bit QLoRA and bf16 compute
  (`bf16=True`). The launcher refuses any non-L4 session (`REQUIRE_HW=L4`), so no T4 or fp16 run is in the data.
  The SFT adapters were cast fp32 → bf16 before upload (max relative error 3.7e-3, which is bf16 rounding). This is
  the same treatment the seed-0 SFT adapter got before the seed-0 GRPO run.

## What ran

- **SFT seeds 1, 2.** VM `rlvr-seeds-sft`, phase `seedsft` in `scripts/colab_gpu_job.py`.
  - Recipe: the exact `control` recipe (`train_rlvr.py --stage sft --sft-examples 343 --sft-epochs 3.5
    --sft-save-steps 43 --sft-save-limit 0`, r = 32, lr 2e-4), with `--seed 1` / `--seed 2`. 151 steps each,
    12.6 and 11.8 min.
  - Eval: `seeds_eval.py`, one engine for both adapters. This is the same path as `pilot_eval.py`, `grpofull_eval.py`
    and `cpt_eval.py`: `ood_diag.Engine` (unsloth/Qwen3-4B + LoRA r = 32, max_len 4096, util 0.85, seed 0) plus
    `run_two_turn`. Greedy, thinking off, 512 tokens.
  - Seed 0 is the existing L4 SFT-full (`results/pilot/sftfull_*_2turn.results.jsonl`, train seed 3407).
- **GRPO seeds 1, 2.** VMs `rlvr-seeds-grpo1` and `rlvr-seeds-grpo2`, run one after the other. Colab gave only one
  L4 slot, because the user's own sessions held the other.
  - Phase `grpofull`, taken unchanged from `trackA/grpo-from-sftfull` except that `GRPO_ARGS="--seed k"` is
    appended. The VM log confirms the command is identical to the seed-0 run apart from `--seed k`:
    `--max-steps 200 --grpo-lr 1e-5 --grpo-batch 4 --grpo-grad-accum 8 --num-generations 8 --wall-clock-min 100`,
    DAPO, β = 0, T = 1.0.
  - Init: SFT seed k (bf16), uploaded in 25 MB parts and reassembled with `scripts/vm_concat.py`.
  - 200 steps each. The trainer reported 72.2 and 73.3 min (seed 0: 72.3). The wall-clock guard was not hit.
  - Eval: `grpofull_eval.py` (GRPO row plus a re-measure of the init SFT) and `passk_lora.py` (OOD pass@10,
    n = 10, T = 0.7, seed 0).
  - Rollout samples (`results/seeds/grpo_s{1,2}/rollouts.jsonl`, 640 completions, every 10th step) are saved for
    the v2.1 drift re-check.
- **GRPO seed 0** is the `rlvr-grpofull` run, copied to `results/seeds/grpofull_s0_*` from `results/grpofull/`.

## Spend

The hard cap was 13 CU. `colab usage` read 180.24 at the start of this job (02:10, with `rlvr-grpofull` still
running) and 164.22 at the end (07:41, no sessions). That 16.0 CU drop includes the seed-0 GRPO VM and the user's
own T4/L4 sessions, so each of my VMs is costed separately below.

| session | host | VM window (attempt start → VM stopped) | VM-min | balance before → after (wrapper) | other sessions running | attributable CU |
|---|---|---|---|---|---|---|
| rlvr-seeds-sft | gpu-l4-s-ass1c0-2tbxltw7hbo73 | 03:24:16 → 04:03:20 | **39.1** (runner 37.0) | 176.54 → 174.37 | user T4 at 1.24/h | **≈1.36** (2.17 − 0.81 T4); rate bound 1.52 |
| rlvr-seeds-grpo1 | gpu-l4-s-ass1a1-r0tey08pl9he | 04:05:05 → 05:37:47 | **92.7** (runner 90.2) | 174.27 → 169.18 | user T4 at 1.24/h | **≈3.17** (5.09 − 1.92 T4); rate bound 3.60 |
| rlvr-seeds-grpo2 | gpu-l4-s-ass1a0-zlprab4mdmp | 06:03:05 → 07:40:35 | **97.5** (runner 91.2) | 167.95 → 164.22 | none (0 assignments before and after) | **3.73** (exact) |
| **total** | | | **229.3 VM-min** | | | **≈8.3 CU** (upper bound 8.9 at 2.33 CU/h) |

- 18 allocation attempts were refused ("precondition failed") while two other GPU sessions were up. They cost
  nothing.
- Each loop got exactly one VM and never relaunched one.
- `colab sessions` at the end: "No active sessions found on server". None of the 3 sessions I created is alive.
- `rlvr-grpofull` and the unnamed user sessions were never touched.

## Files

- `results/seeds/sftfull_s{1,2}_{id,ood}_2turn.{results.jsonl,summary.json}`: SFT seeds. `results/seeds/sft/s{1,2}/`
  holds the training metrics and configs.
- `results/seeds/grpofull_s{0,1,2}_{id,ood}_2turn.results.jsonl` and `results/seeds/grpofull_s{0,1,2}-4b.summary.json`:
  GRPO per seed.
- `results/seeds/grpo_s{1,2}/`: metrics, rollouts, hack samples, run config, and the full eval directory (including
  the init-SFT re-measure and the pass@10 generations).
- `results/seeds/analysis.json`: produced by `python scripts/analyze_seeds.py --json results/seeds/analysis.json`.
- Large artifacts (not in git) are in `E:/dev/research/trackA/seeds_runs/`: `sft_s{1,2}_bf16.tar.gz` (the SFT
  adapters) and `grpo{1,2}/out.tar.gz` (the final GRPO LoRAs).
