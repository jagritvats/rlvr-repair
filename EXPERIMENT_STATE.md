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

## Phase 1: benchmark build and sanity (complete)
- Generators: `tasks/gen/rls_gen.py` (28 domains, 14 bug types, 1-2 bugs per task, 2-3 tenants, text/int/uuid ids, 5 GUC names) and `tasks/gen/mig_gen.py` (22 domains, 12 unsafe patterns incl. FK, NOT NULL, volatile default, int->bigint expand+trigger, PK USING INDEX).
- `scripts/build_dataset.py`: 469 tasks, train 343 (200 rls / 143 mig), val 40 (25/15), test 86 (50/36). No template and no table name is shared between splits, across families too (3 migration table names renamed to guarantee this). Manifest sha256 identical when rebuilt on the VM.
- `scripts/check_gen.py --gen all` on dev-cpu: reference strict_pass **469/469**, negatives failing **1465/1465**; median 57 ms (rls) / 53 ms (mig), **31.3 ms/rollout amortized** on 2 workers.
- PG16 facts found by the migration fork: `DEFAULT now()` does not rewrite (STABLE), `numeric(10,2)->(12,2)` does not rewrite; only volatile defaults and int->bigint are used as rewrite examples.
- Verifier fix: an assertion that returns zero rows now counts as False instead of crashing.
- dev-cpu stopped. Balance 199.94 CU (Phases 0-1 cost ~0.06 CU).

## Harness (from fork 3, reviewed)
- `train_rlvr.py` (Unsloth + TRL 1.15: SFT format warmup, GRPO loss_type=dapo, beta=0, epsilon_high=0.28, mask_truncated_completions; fp8 then 4-bit then bf16; checkpoints every 25 steps; --resume; wall-clock + max_steps guards), `eval_ladder.py` (greedy vLLM, bootstrap CIs, --oracle/--completions), `scripts/colab_gpu_job.py` (detached runner: launch/status/collect/kill), `scripts/gpu_session.sh` (polling wrapper; trap always stops the VM; periodic artifact pull every 30 min), `scripts/frontier_baseline.py` (opencode-go glm-5.3, $0 marginal; 2-task dry run OK).
- Pins: torch 2.14.0, vllm 0.33.0, transformers 5.17.0, trl 1.15.0, unsloth/unsloth_zoo 2026.11.11, peft 0.22.0.
- Reward tweak: an executing-but-blocking migration now scores 0.05 (< 0.2 for a lock-safe no-op).

## Phase 2: L4 smoke (running)
- Attempt 1 failed before training: wrapper passed /d/dev/... to native Python (MSYS_NO_PATHCONV). Fixed with `pwd -W`. Session stopped, ~0 CU.
- Attempt 2: SFT OK (15 steps, 1.4 min, loss 1.28 -> 0.19, quant=fp8). GRPO crashed at step 0: `mat1 and mat2 shapes cannot be multiplied (2524x2560 and 24576x160)` in Unsloth fast_lora. Cause: L4 (cc 8.9) has no native FP8 in vLLM 0.33, so vLLM repacks FP8 weights to Marlin weight-only format, and Unsloth's shared-weight training forward then multiplies against the repacked matrix. Fix: QUANT=4bit (QLoRA) for both stages (the brief's own fallback). Also replaced the dropped warmup_ratio with warmup_steps.
- Everything else verified: verifier 8 workers on L4 (12 vCPU), 343/343 prompts within 2048 tokens, SFT adapter loads into the GRPO model, vLLM KV cache 12 GB, generation ran.
- The local wrapper was reaped by Claude Code's memory-pressure killer before its first poll; the detached run continued on the VM as designed. I stopped the VM manually after the crash. L4 measured at **2.33 CU/hr**. Smoke attempt 2 cost ~1.0 CU (199.92 -> 198.89). Sprint spend so far: ~1.1 CU of 15.

### Phase 2 attempts 3-4
- smoke2: killed ~1 min in by the attempt-2 wrapper that the reaper had NOT actually killed (I edited the script under it; its trap stopped the shared session name). Fixed: wrapper runs from a private copy; session name unique per run (`rlvr-<run>`). ~0 CU.
- smoke3: SFT OK in 4-bit; GRPO load failed: vLLM >= 0.28 needs `vllm-bnb-plugin` for 4-bit + fast_inference. Verified on a CPU VM that vllm-bnb-plugin 0.0.3 resolves with all pins unchanged; added. ~0.37 CU.
- **smoke4: PASS end to end** (4-bit QLoRA, Unsloth vLLM standby, 8 verifier workers). SFT 15 steps; GRPO 15 steps (G=4, 4 completions/step): steady 5-12 s/step (step 1: 106 s compile; step 10: 58 s incl. checkpoint). Reward std > 0 in 14/15 steps. Hack flags caught: blanket_deny x4, destructive (DROP COLUMN contract) x2, disallowed_alter x2 (see REWARD_HACKING_LOG.md).
- Bug: GRPO process hung ~15 min in interpreter shutdown after saving (vLLM threads). Unstuck by hand on the VM; both scripts now `os._exit` after main().
- Eval: oracle on test 86/86 strict (verifier on L4 OK); smoke GRPO adapter on 8 val: 37.5% strict (n=8, not meaningful).
- smoke4 cost 1.53 CU. Balance 196.99 -> sprint spend ~3.0 CU of 15 (incl. forks' CPU VMs).

## Phase 3 (running): full1 on L4, launched 03:42
- RUN=full1, BUDGET_MIN=255, HARD_MIN=285, GRPO_STEPS=300, G=8, GRPO micro-batch 4 x grad-accum 8 (32 completions/step), 4-bit QLoRA. Worst-case spend 11.1 CU -> sprint total <= ~14.1 CU.

## Row 2: prompted frontier baseline (done)
- glm-5.3 via opencode-go (Go subscription, every call billing_source=go, $0 marginal), 1-shot same-family train example, provider reasoning disabled, temperature 0. 86/86 completions (one 429 rate limit, resumed sequentially).
- Scored on a throwaway CPU VM: **strict 69.8% [60-78]**, RLS 58.0% (n=50), migration 86.1% (n=36); zero-leak (RLS) 62.0, authorized preserved 60.0, zero-blocking-lock 86.1, syntax valid 82.6.
- Failure audit: 13 syntax (all genuine model errors: `USES`, missing UNIQUE, literal `...`, doubled USING), 6 exec errors, 3 format, 3 semantic, 1 disable_rls. No verifier false negatives found.

## Phase 3 result (full1, done 06:22; VM stopped 06:39 by the overnight watchdog)
- Pipeline: install -> oracle (86/86) -> SFT (100 ex, 25 steps) -> eval base/SFT -> GRPO 300 steps (G=8, 32 completions/step, ~26 s/step, 4-bit QLoRA) -> eval GRPO. 156.5 min.
- **Test strict all-gate: base 20.9, glm-5.3 1-shot 69.8, SFT-only 45.3, SFT+GRPO 79.1.** GRPO vs SFT +33.7 pp [+23.3, +44.2], McNemar p<1e-4. vs glm +9.3 pp [-2.3, +19.8] (n.s.).
- Train curve: strict 0.42 -> 0.93, length 150-220 chars, frac_zero_std rose to ~0.68 (saturation), no abort rule fired.
- Exploit attempts caught: DROP ROLE anon, SET LOCAL tenant GUC, OWNER TO app_user, shadow-table DROP TABLE, CREATE EVENT TRIGGER. "disable_rls" samples are a label quirk (RLS left disabled), to be split next iteration.
- Ops: the polling wrapper got stuck in a hung `colab exec` at ~03:50 and never polled again; the detached watchdog did all monitoring and the final pull + stop (12-min grace after DONE). One lesson: give `colab exec` calls in the wrapper a hard subprocess timeout.
- Artifacts: runs/full1/wd_final.tar.gz (736 MB: sft-only + grpo-final LoRA adapters, checkpoint-300, metrics, evals, train.log); small files copied to results/full1/.
- **Sprint spend 9.90 CU of 15** (balance 190.10). colab sessions: empty.
- Verdict: GO, conditional on a full-data SFT control (~1 CU). See RESULTS.md.

## De-risking gate (2026-11-25, after Phase 3): RESULTS_CONTROL.md
- **Verifier v2 frozen.** Changes:
  - rls_not_enabled vs disable_rls_tamper
  - steal probe, plus bulk (no-WHERE) update, hop, steal and delete probes
  - REVOKE ... TRUNCATE no longer flagged destructive
  - OOD hooks
  - Checks: 42 tests pass. On a CPU VM, all 469 in-distribution and 45 OOD references pass, and all negatives
    plus broken inputs fail. In-distribution strict pass is identical under v1 and v2 for every row.
- **GRPO_ERROR_TAXONOMY.md:** of 18 failures, 4 are exec errors, 8 deny access without leaking, 2 leak, and 4
  are migration end-state failures. GRPO converged on a "drop every policy + FORCE, never GRANT" template.
- **owner_tamper audit:** genuine OWNER TO attempts. The static path is the only one possible, and the GRPO
  re-sample (1,600) produced 1 literal OWNER TO and 0 dynamic flags.
- **L4 control session `rlvr-control`** (33.1 min on the VM, 1.29 CU):
  - sft_full: 343 tasks x 3.5 epochs, 12.7 min. Val selection chose the final adapter (val 0.85).
  - One-engine evals: test sft_full, OOD base/sft-only/sft_full/grpo, owner probe.
  - Adapters had to be re-uploaded in bf16 chunks: the 490 MB fp32 upload kept resetting, and a missing
    target dir gave HTTP 500.
  - The wrapper's `colab exec` hung 3x. The wrapper now has a local `timeout`.
- **OOD suite:** 45 hand-authored tasks (29 RLS, 16 migration) in data/pg_rls_migrations_ood, written by 3
  parallel authoring agents and verified locally (WSL PG 16.2) and on a CPU VM.
- **Frontier:** glm-5.3 with reasoning ON scores 98.8% in-distribution. OOD: see RESULTS_CONTROL.md.
- **Result:**
  - In-distribution: SFT-full 81.4 vs GRPO 79.1 (−2.3 pp, p = 0.80).
  - OOD: SFT-full 40.0 vs GRPO 37.8 (−2.2 pp, p = 1.0).
  - **NO-GO on scaling the current recipe.** The earlier GO is withdrawn.
- **Diagnostic (base Qwen3-4B, native thinking, greedy, 2,048 new tokens):** ID 8.1% (RLS 0, Mig 19.4); OOD 0.0%;
  preserve 0/7. Truncated 86% (ID) and 93% (OOD); 7/12 non-truncated pass. 0.70 CU. Balance 188.09. This is
  budget-bound and not informative about R1-Zero. Next step: the same row at 8k tokens (see RESULTS_CONTROL.md).
- **OOD diagnostic (0.97 CU, balance 187.12):**
  - A, base thinking 8k: 26.7%, median 4.8k thinking tokens, p90 6.9k.
  - B, base 2-turn: 15.6 → 22.2.
  - C, SFT-full 2-turn: 40.0 → 46.7 (3/27 recovered, ~207 tokens per episode).
  - D (8B) skipped by the 15-min rule.
  - Decision: no thinking RL. 2-turn feedback only as a staged ~3 CU pilot with a hard gate (OOD T2 ≥ 55%,
    recovery ≥ 30%); otherwise wrap.
- **Turn-2 GRPO pilot (3.72 CU; balance 183.40): gate FAIL, Track A wrapped.**
  - Mining: 480 turn-2 items from 343 train tasks, plus 160 turn-1 anchor prompts.
  - Training: 100 GRPO steps from SFT-full. Rollout strict pass rose from 0.46 to 0.79.
  - OOD 2-turn: pilot 44.4 → 48.9, recovery 2/25 (8%), vs SFT-full 40.0 → 46.7, recovery 3/27. McNemar on T2:
    p = 1.0. ID: 88.4 → 94.2 vs 80.2 → 84.9 (p ≈ 0.06).
  - Overrun of 0.22 CU over the 3.5 cap. A lost `colab exec` on launch made the retry loop miss its launch
    marker and start a duplicate VM; it was stopped by hand.
  - `colab sessions` is empty.
- **pass@10 ceiling (0.85 CU; balance 182.55): Track A closed permanently.** OOD pass@10: base 8B FP8 37.8, base
  4B 33.3, SFT-full 55.6. The oracle over all 30 samples reaches 66.7. No exploit passed. See RESULTS_PASSK.md.
