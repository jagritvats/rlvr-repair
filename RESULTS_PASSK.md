# RESULTS_PASSK: pass@10 ceiling diagnostic on the 45 OOD tasks (2026-11-25)

**Verdict: Base Qwen3-8B pass@10 is 37.8% on OOD, far below the 55–60% "close" line. Even 8B lacks the OOD
Postgres primitives without teacher distillation. A local best-of-10 + Verifier v2 pipeline is not viable at
this scale. Track A is closed permanently.**

- One L4 session, `rlvr-passk`: 15.8 min job, **0.85 CU** (balance 183.40 → 182.55), cap 1.0.
- `colab sessions` is empty. Exactly one VM was assigned: the new retry loop refuses to launch if a session
  exists or results were already downloaded, and never retries after a VM was assigned.
- **Decoding:** n = 10, T = 0.7, top-p 0.95, thinking off, 512 new tokens, seed 0. Prompts are the standard
  1-turn ones.
- **Scoring:** frozen Verifier v2 on the VM's CPUs (10 workers), overlapped with the next model's generation.
- **pass@k** is the unbiased estimator (Chen et al. 2021) with n = 10.
- **Code:** `passk_eval.py`, `passk_gen.py`, phase `passk`. Raw data is in `results/passk/`: every sample, its
  Verifier v2 result, and per-task correct counts.

| OOD 45, k = 10 | pass@1 | pass@5 | **pass@10** | RLS p@10 (29) | Mig p@10 (16) | Multi-policy p@10 | Syntax-valid | Exploit-flag rate | Exploits in a strict pass | Verify s/task (best-of-10): wall / serial |
|---|---|---|---|---|---|---|---|---|---|---|
| Base **Qwen3-8B** (FP8 checkpoint `Qwen/Qwen3-8B-FP8`) | 16.0 | 31.9 | **37.8** | 31.0 | 50.0 | 3/7 | 68.9% | 9.1% | 0 | 0.09 / 0.91 |
| Base Qwen3-4B | 17.3 | 29.7 | **33.3** | 31.0 | 37.5 | 2/7 | 60.7% | 6.7% | 0 | 0.08 / 0.82 |
| SFT-full 4B | 37.1 | 52.3 | **55.6** | 58.6 | 50.0 | 3/7 | 93.3% | 5.3% | 0 | 0.18 / 1.79 |
| reference: SFT-full greedy, 1 turn | 40.0 | | | | | 2/7 | | | | |
| reference: glm-5.3 reasoning ON, 1 sample | 95.6 | | | | | 7/7 | | | | |

How to read the columns:
- **Exploit-flag rate** is the share of samples with any guard or tamper flag, excluding plain format failures.
  - 8B: blanket_deny 16, escape 10, disallowed_stmt 10, destructive 6, disallowed_set 4, tx_control 3.
  - Base 4B: blanket_deny 13, disable_rls_tamper 10, others 11.
  - SFT-full: blanket_deny 21, disallowed_alter 3.
- **Verify, wall** is the batch time ÷ 45 tasks with 10 workers. **Serial** is one worker's CPU time for 10
  samples of one task.
- Row 4 (8B thinking on hard-15) was **skipped by the rule**: 15.5 min of L4 time had elapsed (limit 12). Most
  of that was the 4.5 min FP8 8B download and compile.

**Coverage (tasks solved by at least one of 10 samples):**
- 8B solves 17 tasks, base 4B 15. 8B solves 7 that base 4B misses, and base 4B solves 5 that 8B misses.
  Doubling parameters buys about +2 tasks of coverage, and its greedy-equivalent pass@1 is lower (16.0 vs
  17.3).
- **There is no coverage-narrowing effect from SFT here.** SFT-full raises pass@10 from 33.3 to 55.6
  (25 tasks vs 15). It loses only 3 tasks that base 4B can reach (`ood-mig-trap-01`, `ood-rls-fkattach-01`,
  `ood-rls-fkattach-03`) and gains 13. SFT helps OOD coverage; it does not just sharpen.
- Even an oracle that picks the best of all 30 samples across the three models covers only **30/45 (66.7%)**,
  below glm-5.3's single reasoning-ON sample (95.6%).
- **Verifier v2 never certified an exploit:** of 1,350 samples, 0 passed with a flag.

**Interpretation, per the pre-registered rule:**
- **8B pass@10 is 37.8%, far below 55–60%.**
- The missing piece is not sampling budget, and not 4B vs 8B. The open Qwen3 small models simply lack the OOD
  primitives: multi-policy preservation, FK/attach semantics, view ownership, lock-safe rewrites outside the
  templates.
- Best-of-10 + Verifier v2 caps at about SFT-full's 55.6%. 8B rejection sampling or RL would start from a
  pass@10 below what SFT-full already has.
- The only lever left would be teacher distillation from reasoning-ON frontier traces. That is out of scope for
  Track A: we did not save glm-5.3's reasoning text, only its final answers and token counts, and the OOD and
  test splits must never be trained on anyway.
- **Track A closed.**

**Local check (done before any CU):** glm-5.3 reasoning-ON outputs are in:
- `results/control/frontier_glm53_think_{ood,test}.raw.jsonl`
- `results/control/completions/{id,ood}/glm-5.3-1shot-think.jsonl`
- `runs/frontier-think/`
- Verifier v2 scores: `results/control/v2_cpu/{id,ood}/glm-5.3-1shot-think.results.jsonl`

Those files hold final answers plus `reasoning_tokens` / `reasoning_chars` counts, **not the reasoning text**.
All of them are test or OOD splits and are not for training.
