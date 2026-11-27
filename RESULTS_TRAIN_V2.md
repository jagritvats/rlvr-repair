# Train-v2 seed 0: what the result implies (CPU-only analysis, $0)

Scope: Qwen3-4B QLoRA, SFT-full-v2 (2,500 programmatic tasks, selected ckpt-372, val strict 65.6%) then GRPO-v2
(200 steps, DAPO, G=8, Verifier v2 reward), seed 0 only. Compared against the n=3 v1 seeds (RESULTS_SEEDS.md).
Everything uses the frozen Verifier v2, greedy decoding, thinking off, 512 tokens. All numbers come from
`scripts/` (outputs in `out/`). Extracted artifacts are in `s0/out/v2_prog_s0/`.

> **Update after seed 1 (coordinator, 2026-11-26 13:40):** seed 1 confirms seed 0 under the §6 criteria.
> SFT-v2 OOD 16/45, GRPO-v2 OOD 16/45, so GRPO−SFT = 0 (criterion: ≤ +1) and GRPO ≤ 18/45.
> Over 2 seeds: ID v2-test SFT 71.5±1.3 → GRPO 76.9±0.0 (pooled McNemar p=0.0001). OOD-45 SFT 36.7±1.6 → GRPO
> 35.6±0.0. Hard-40 0.0 for both. Seed 2 was not run (CU cap; not needed per §6). Full tables:
> train_v2 worktree `results/trainv2/` (analyze_trainv2.py).

| suite (strict %) | base | v1 SFT (n=3) | v1 GRPO (n=3) | v2 SFT s0 | v2 GRPO s0 |
|---|---|---|---|---|---|
| v2 test (320) | 4.1 | not run | not run | 70.6 | 76.9 |
| OOD-45 (v1 wording) | 17.8 | 40.0 ± 2.2 | 48.1 ± 3.4 | 37.8 | 35.6 |
| OOD-45 (v1.1 wording) | 20.0 | not run | not run | 33.3 | 33.3 |
| hard-40 | 2.5 | not run | not run | 0.0 | 0.0 |
| v1 test (86) | 18.6 | 79.5 ± 1.3 | 91.9 ± 1.2 | 72.1 | 68.6 |

## TL;DR

1. **v2 SFT ≈ v1 SFT on OOD. The regression is GRPO's.**
   - v2-SFT passes 17/45. v1-SFT's per-task rates predict 18.0, and P(X≤17) = 0.38.
   - v2-GRPO passes 16/45, against v1-GRPO 23/20/22. P(X≤16) = 0.0017.
   - GRPO−SFT on OOD is −1 task on v2, against +5/+3/+3 on v1.
2. **The shortfall is concentrated in 13/45 tasks.**
   - The 13 are 4 view tasks plus 9 diagnosis-dependent policy tasks (forceowner, upsert, usingcheck, fkattach).
   - On these 13: v1-GRPO 8.7 passes vs v2-GRPO 1.
   - On the other 32, v2 is better: SFT 16 and GRPO 15, vs 13.0 for both v1 arms.
3. **Mechanism: v1's template needs no diagnosis and transfers; v2's minimal diffs need one and don't.**
   - v1 drops and re-creates all policies of the table with canonical tenant predicates, which repairs any bug whose
     correct end state is the canonical policy.
   - v2 writes 1–2 statements for the bug it picks from a closed 23-kind vocabulary, and on OOD that pick is often
     wrong.
   - v2 output is closer to the OOD references (abstracted-SQL nearest-neighbour Jaccard 0.71 vs 0.51 for v1). So
     the failure is wrong diagnosis, not under-specification.
4. **GRPO-v2 learned over-claiming and idempotent hedging.**
   - Phantom-bug claims on RLS go 3.5% → 72% on v2-test and 3.4% → 66% on OOD.
   - In rollouts the rate climbs 0 → 10 → 24 → 47% across 50-step buckets.
   - Redundant ENABLE/FORCE/GRANT statements appear in 26% → 51% of v2-test RLS answers.
   - The CPU strip test (§5b) shows the hedges are exactly reward-neutral in-distribution and cost at most 1 OOD
     task. They are a symptom, not the main cause.
5. **Hard-40 at 0/40 is structural, not near misses.**
   - 17/40 answers execute.
   - Answers have 2–3 statements where 5–13 are needed.
   - The fix mechanisms are absent from both training sets.
6. **One seed:** the SFT claim is solid and the GRPO regression is suggestive. What seed 1 must show is in §6.

## 1. Per-task OOD diff (`scripts/q1_q2_pertask.py` → `out/q1_q2.txt`, `out/q1_pertask.json`)

**By family**

| family | v1 SFT | v1 GRPO | v2 SFT | v2 GRPO |
|---|---|---|---|---|
| RLS (29) | 10.0 | 14.0 | 8 | 7 |
| migration (16) | 8.0 | 7.7 | 9 | 9 |

**By cluster** (v1 columns are mean passes over 3 seeds)

| cluster | n | v1 SFT | v1 GRPO | v2 SFT | v2 GRPO | what v2 does wrong / right |
|---|---|---|---|---|---|---|
| views (viewleak ×3, viewowner) | 4 | 1.0 | 3.7 | 1 | 1 | Writes `ALTER TABLE <view> ENABLE RLS`, which is an exec error. v1-GRPO appends `ALTER VIEW … SET (security_invoker=true)` from the base-model prior (0 v1 training references contain it). |
| diagnosis-dependent (forceowner ×2, upsert ×2, usingcheck ×2, fkattach ×3) | 9 | 4.0 | 5.0 | 0 | 0 | Wrong bug picked. Examples: recreates the wrong policy; invents an "upsert trigger"; removes a legitimate shared-read path (preserve denied); "RLS not enabled (it is enabled)" followed by a no-op FORCE. v1 rewrites everything canonically and passes. |
| rest | 32 | 13.0 | 13.0 | 16 | 15 | v2 wins: mig notnull ×2 (v1 0/6 seed-runs), three-table migration mix, preserve-01/04, permres-03. |

**Flips**
- v1-SFT robust (≥2/3 seeds) but v2-SFT fails: 8 tasks. The reverse: 5.
- v1-GRPO robust but v2-GRPO fails: 11 tasks. The reverse: 5.
- v2 SFT→GRPO on OOD: 1 GRPO-only vs 2 SFT-only.

**Ruled out**
- *Wording:* OOD v1.1 gives 15/15.
- *Truncation:* prompt max is 1,916 tokens, under the 2,048 GRPO limit. Reference answers are ≤446 tokens. OOD
  format failures: 0.
- *Coverage:* see §3.

## 2. Failure modes (`out/q1_q2.txt`, `scripts/q2b_failclass.py` → `out/q2b.txt`)

**Primary failing gate on OOD-45** (v1 columns are seeds s0/s1/s2)

| gate | v1 SFT | v1 GRPO | base | v2 SFT | v2 GRPO |
|---|---|---|---|---|---|
| pass | 18/17/19 | 23/20/22 | 8 | 17 | 16 |
| exec | 9/4/9 | 3/2/6 | 7 | 5 | 10 |
| syntax | 3/2/3 | 3/4/4 | 18 | 4 | 1 |
| leak / overperm | 10/11/6 | 7/10/7 | 3 | 8 | 7 |
| denied (preserve) | 2/4/4 | 3/4/4 | 1 | 4 | 5 |
| blocking lock | 3/4/2 | 3/2/2 | 3 | 3 | 3 |

**OOD-RLS failure classes**

| class | v1 SFT | v1 GRPO | v2 SFT | v2 GRPO |
|---|---|---|---|---|
| exec error from a hedge / hallucinated object | 6/3/5 | 1/1/1 | 4 | 8 |
| right locus, wrong semantics | 10/13/10 | 11/13/11 | 10 | 13 |
| wrong or partial locus | 2/2/0 | 0/1/0 | 4 | 0 |

GRPO moves exec robustness in opposite directions: v1-GRPO cut exec failures (which transferred), while v2-GRPO
doubled them OOD.

**Style (RLS answers)**

| | statements per answer | characters |
|---|---|---|
| v2 models | 1.7–2.4 | 158–230 |
| v1 models | 4.7–6.3 | 520–620 |
| OOD reference | 1.76 | 207 |

**Phantom claims** (reasoning asserts a bug, then contradicts itself)

| model | OOD-RLS | v2-test RLS | hard RLS |
|---|---|---|---|
| v2-SFT | 3.4% | 3.5% | 0% |
| v2-GRPO | 65.5% | 72% | 58% |

## 3. Distribution shift (`scripts/q3_shift.py` → `out/q3.txt`, `scripts/q3b_covered_split.py` → `out/q3b.txt`)

**Lengths**

| | RLS prompt chars (median) | RLS ref statements | migration ref statements |
|---|---|---|---|
| v1 train | 2,704 | 6.16 | 3.29 |
| v2 train | 4,366 | 2.45 | 7.55 |
| OOD-45 | 2,353 | 1.76 | 5.75 |
| hard-40 | 3,760 | 5.04 | 9.29 |

**Nearest-neighbour Jaccard, OOD task → closest training task**

| | from v1 train | from v2 train |
|---|---|---|
| reference SQL (abstracted token 3-grams), RLS | 0.506 | 0.707 |
| reference SQL, migration | 0.669 | 0.750 |
| prompt prose (word 3-grams), RLS | 0.561 | 0.325 |
| prompt prose, migration | 0.678 | 0.535 |

- v2 is closer to OOD in solution space and further away in prompt space. OOD-45 is written in the v1 house style.
- Phrasing isn't the driver, though: the v1.1 control and the per-task evidence both point elsewhere.

**Mechanism coverage** (every reference mechanism appears in ≥1% of training references)
- OOD-45: v1 covers 57.8% and v2 covers 64.4%. The same 26 tasks are covered by both.
- Uncovered by both:
  - views/security_invoker (4)
  - RESTRICTIVE policies (3)
  - in-place ALTER COLUMN TYPE (3)
  - multi-subcommand ALTER (4)
  - definer function (1)
  - partial/expression index (1)
- Coverage doesn't predict passes: v1-GRPO passes 10.3/16 uncovered tasks, against 11.3/29 covered.
- Hard-40: v1 covers 52.5% and v2 55%. Missing: column privileges (7), RESTRICTIVE (4), multi-subcommand (4),
  views (5), partitions (2), sequences (1).

**A v2 design choice that likely hurts.** Views (209 tasks), helper functions (388) and partitions (177) appear only
as correct context, never as the bug. Every v2 view already has security_invoker set. Plausibly this teaches "views
are never broken".

## 4. Hard-40 (`scripts/q4_hard.py` → `out/q4.txt`)

| | base | v2 SFT | v2 GRPO |
|---|---|---|---|
| pass | 1 (xobj-05) | 0 | 0 |
| exec-clean answers | 5/40 | 17/40 | 17/40 |
| RLS exec-clean, both leak-free and preserving | 1 | 0/15 | 0/15 |
| failing checks per exec-clean answer, median | 9 | 9 | 5 |
| answers with ≤2 failing checks | 1 | 3 | 4 |
| statements per RLS answer (reference 5.0) | 8.6 | 2.4 | 2.8 |
| median SQL chars (reference 750) | 775 | 204 | 287 |
| mean reward | 0.03 | −0.01 | 0.05 |

- **Migration hard.** 0/14 answers are exec-clean apart from 2 flagged destructive. v2 excluded partitions from
  its migration family, so the models write CONCURRENTLY indexes and NOT VALID FKs on partitioned tables, which
  Postgres rejects.
- **The "near misses" are missing whole components.** multi-06 lacks a policy. The expand tasks get 2–3 statements
  where 8–13 are needed.
- **The suite is solvable.** Haiku-low passes 30/40.
- **pass@10 is unmeasured.** Expected 0–2/40.

## 5. GRPO on v2 (`scripts/q5_diagnosis.py`, `scripts/q5b_hedging.py`, `scripts/q6_stats.py`)

- **ID.** 226→246 (30 GRPO-only vs 10 SFT-only, p=0.002). v1-test goes 62→59 (p=0.45).
- **Saturation.**
  - `frac_reward_zero_std` averages 0.54 (0.44 over the first 50 steps → 0.60 over the last 50).
  - Migration rollout groups: 24/26 all-pass, so no gradient. RLS groups: 5/54 all-pass.
  - Reward slope is +0.036 per 100 steps. Training covered 0.32 epoch.
- **Hacks.**
  - No hard-hack flag reached a pass.
  - blanket_deny appears 0–28 times per 320 rollouts and is penalized.
  - Distinct SQL per group goes 6.65→5.70 of 8, so there is no template collapse.
- **Over-claiming.**
  - Claims per answer go 1.98→2.69.
  - Answers claiming more bugs than the task has: 64/200 → 139/200.
  - On v2-test, GRPO passes 76–79% of answers that over-claim, against 35% of those with an exact count.
  - Of the 29 tasks newly solved, 24 carry phantom claims and 18 carry extra hedge statements.

### 5b. CPU causal check (`scripts/strip_reverify.py`, WSL, frozen Verifier v2 snapshot)

Method:
- A reference-free stripper removes statements that are provably no-ops or invalid from setup_sql alone:
  - ENABLE/FORCE on a table that already has it, or on a view;
  - a GRANT that is already held;
  - DROP/ALTER of a policy that doesn't exist.
- Original and stripped answers were then re-verified.
- The re-verification reproduced every stored verdict (1,072/1,072).

| suite | model | answers stripped | stored passes | passes after stripping |
|---|---|---|---|---|
| v2-test | v2-GRPO | 93 | 246 | 246 (0 flips) |
| v2-test | v2-SFT | 44 | 226 | 227 |
| OOD v1 | v2-GRPO | 16 | 16 | 17 (preserve-06) |
| OOD v1 | v2-SFT | 12 | 17 | 17 |
| OOD v1.1 | v2-GRPO | 15 | 15 | 16 |
| OOD v1.1 | v2-SFT | 13 | 15 | 15 |
| v1-test | v2-GRPO | 14 | 59 | 61 |
| v1-test | v2-SFT | 4 | 62 | 62 |
| hard | v2-SFT | 10 | 0 | 0 |
| hard | v2-GRPO | 12 | 0 | 0 |

Conclusions:
- The hedges are exactly reward-neutral in-distribution. The GRPO ID gain comes from the real extra fixes that
  over-claiming brings along, not from the no-ops.
- Hedges cost OOD at most 1 task out of a 5–6 task gap.
- **The dominant cause is wrong diagnosis on unfamiliar mechanisms.**
- The no-op stripper is a free post-processing step: +1 OOD, +2 v1-test.

## 6. Is one seed enough? (`out/q6.txt`)

| comparison | reference | observed (s0) | 95% prediction interval for one new run |
|---|---|---|---|
| v2 SFT vs v1 SFT | 18/17/19 + rerun 20 (SD 1.29) | 17 | [13.9, 23.1]: indistinguishable |
| v2 GRPO vs v1 GRPO, own SD (df=2) | 23/20/22 | 16 | [14.1, 29.3]: edge |
| v2 GRPO vs v1 GRPO, pooled SD 1.39 (df=5) | 23/20/22 | 16 | [17.5, 25.8]: outside |
| GRPO−SFT delta | +5/+3/+3 | −1 | [−2.1, 9.4]: edge (z=−4.0) |
| Poisson-binomial on v1-GRPO per-task rates | mean 21.7 | 16 | P(X≤16) = 0.0017 (ignores run-level variance) |

Same-seed reruns move OOD by up to 3 tasks. The mechanism statistics, though, are systematic over hundreds of
answers.

**What seed 1 must show**
- **Confirms:** GRPO−SFT OOD delta ≤ +1 and GRPO OOD ≤ 18/45 (below every v1-GRPO seed). Exact permutation
  p = 0.10, the minimum with 2 vs 3 seeds. Also expect phantom rate > 50%.
- **Overturns:** delta ≥ +3 (p = 0.30) or GRPO OOD ≥ 21. Then seed 2 becomes the tie-breaker.
- **SFT claim** holds if v2-SFT seed 1 lands in [14, 23].

## 7. What this implies

1. **Surface diversity did not buy OOD transfer.** 7.3× the tasks, 4–15× the structural diversity and no template
   give the same OOD SFT score with a different solved set. OOD-45 measures mechanism transfer, and neither data set
   teaches the held-out mechanisms.
2. **v1's "template collapse" was partly an OOD asset.**
   - Drop-all-and-recreate is diagnosis-free, and 21/29 OOD-RLS references are policy rewrites it satisfies.
   - v2 made the template a negative for good reason: it breaks preserved objects in 97.6% of v2 RLS tasks.
   - OOD-45 has only 7 preserve tasks.
   - Part of v1's OOD score is the eval rewarding a strategy that v2-test penalizes. This is a
     measurement-validity caveat.
3. **RLVR amplifies whatever is free under the verifier.**
   - v1-GRPO learned exec-robustness, which transferred.
   - v2-GRPO learned over-claiming: no-ops are free, and extra real fixes raise ID recall. It did not improve OOD
     diagnosis.
4. **Hard-40 is out of reach for this recipe at 4B.**

## 8. Value we can extract

- **Paper section (negative result with mechanism):** "De-templating fixes in-distribution collapse but not OOD
  transfer."
  - Figure 1: per-cluster OOD bars (13 vs 32 tasks).
  - Figure 2: phantom-claim rate vs GRPO step, plus SFT vs GRPO on ID/OOD/hard.
  - Table: the strip test (§5b).
- **Reusable diagnostic, the "unpriced-behaviour audit":**
  - count self-contradicting claims;
  - count catalog no-ops;
  - re-verify with the no-ops stripped.
  It is label-free and CPU-only. Add "reward-neutral redundancy" to REWARD_HACKING_LOG.
- **OOD-45 caveat:** report the template-friendly share (21/29), and the crossed v1↔v2 transfer once E1 runs.

## 9. Next experiments (Colab L4, 2.33 CU/h; full SFT+GRPO+eval ≈ 8.4 CU ≈ 3 h)

| id | experiment | cost | expected signal | decision |
|---|---|---|---|---|
| E1 | **Eval-only probe VM.** (a) v1 s0 SFT and GRPO adapters, greedy, on v2-test (320) and hard-40. (b) pass@10 (T=0.7, n=10) for v2 SFT and GRPO s0 on OOD-45 and hard-40. Adapters are on E: (`seeds_runs`, `grpo_sftfull_runs`, `prog_s0/out.tar.gz`). | ≈1.1 h ≈ 2.6 CU | (a) completes the crossed transfer matrix. Prediction: v1 models score low on v2-test because drop-all fails preserve probes. (b) "Same coverage, different ranking" (v2 pass@10 ≈ 55%, like v1) vs "less coverage". Hard pass@10 expected 0–2/40. | **GO.** Cheapest high-value item; fits the remaining cap after seed 1. |
| E2 | **Style ablation (v2-rewrite).** Identical v2 tasks, but each reference is a complete canonical rewrite of every touched table, including preserved roles' policies, grants and ENABLE/FORCE. Programmatic, $0 to build; re-check all references in WSL (~30 min CPU). Same SFT+GRPO recipe. | 8.4 CU, 3 h | OOD ≥ 21/45 means the diagnosis-free strategy is the transferable skill. OOD ≈ 16–17 means tasks/prompts, not style, drive it. It isolates answer style from task diversity (2×2 with v1/v2). | **Conditional GO**, if seed 1 confirms. Needs the 22 CU cap raised (balance ≈ 155 CU). |
| E3 | GRPO with a no-op-statement penalty, from v2-SFT s0. | ≈1.9 h ≈ 4.5 CU | The strip test caps the OOD upside at about +1 task. Phantom rate would fall, OOD would not. | **NO-GO.** Use the free post-hoc stripper instead. |
| E4 | Mixed v1+v2 SFT→GRPO. | 8.4 CU | Likely recovers v1-level OOD, but confounded: OOD prompts match v1 style (prose Jaccard 0.56 vs 0.33), so the model can switch strategy by prompt style. | **NO-GO** for science. Only if a "best model" is needed. |
| E5 | v2 seed 2. | 8.4 CU | Tightens the noise estimate. | Only if seed 1 contradicts seed 0. |

**Free config change for any future GRPO run:** drop or down-weight migration prompts. 24/26 of their groups were
all-pass, so they carry no gradient. Keep this change out of E2 so the ablation stays clean.
