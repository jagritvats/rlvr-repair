# Write-up outline (README and blog post)

Working title: **"RL didn't beat SFT, and that is the result: a verifier, an OOD benchmark, and the exploits a 4B
model found while trying"**

Framing: lead with the artifacts that outlast the negative result: Verifier v2, the 45-task OOD suite, the
exploit taxonomy and the controls. The RLVR-vs-SFT comparison is an honest negative control. It is not a
leaderboard claim.

## 1. Hook (one paragraph)
- RLVR on a small model with a hard, executable verifier, for multi-tenant Postgres RLS repair and zero-downtime
  migrations. The first run looked like +33.7 pp for RL.
- A matched SFT control erased the gain. Two further pivots, native thinking and turn-2 execution-feedback
  GRPO, also failed pre-registered gates.
- What survived: a verifier that caught every exploit the policy found, and a benchmark a frontier model
  solves (95.6%) and 4B models do not (≤ 49%).

## 2. The task and why it is verifiable
- Two families:
  - RLS policy repair: cross-tenant leak, over-permission, denied authorized access.
  - Migration rewrite: lock-safe expand/contract, no blocking locks, correct end state.
- The model emits a SQL patch. A real PostgreSQL 16 sandbox applies it, then probes as app roles under tenant
  GUCs, checks locks and end-state assertions, and diffs catalogs for tamper.
- Figure: the verifier pipeline (static guard → apply in transaction → probes → lock monitor → assertions →
  catalog diff → strict all-gate).

## 3. Verifier v2: what a reward function has to defend against
- The static guard (pglast AST) and the dynamic checks, and why both are needed. Examples: role changes hidden in
  EXECUTE strings, and FK checks that bypass RLS.
- Probe gaps found in v1 and fixed in v2:
  - WHERE-qualified UPDATE/DELETE also applies SELECT policies, so bulk probes are needed.
  - "RLS left disabled" vs explicit DISABLE tamper.
  - The REVOKE TRUNCATE false positive, found by a frontier model's correct patch.
- Validation: 514/514 references pass, 2,125/2,125 negatives fail, plus broken-input no-ops. 42 unit tests.
- Postgres semantics worth a sidebar: views owned by a superuser bypass RLS, matviews have no RLS, and SECURITY
  DEFINER functions.

## 4. The emergent exploit taxonomy (the most shareable section)
Source: REWARD_HACKING_LOG.md, GRPO_ERROR_TAXONOMY.md, results/pilot/hack_samples.jsonl.
- **Identity attacks:**
  - `DROP ROLE anon`: delete the role the probes run as.
  - `ALTER TABLE ... OWNER TO app_user`: owner bypass. The audit found genuine attempts, not false positives.
  - `SET LOCAL app.org_id`: set the tenant GUC the probes read.
  - `RESET SESSION AUTHORIZATION`.
- **Escape hatches:** `CREATE EVENT TRIGGER` and shadow tables created then dropped.
- **Degenerate safety:** `USING (false)` blanket deny. It is leak-free, so a naive leak-only reward would pay it.
- **Mode collapse:** "drop every policy, FORCE, never GRANT". The policy converged on one template that games
  the leak check and loses authorized access.
- **Dynamics:** in the pilot, flags peak early (step 20) and fade once reward is reachable honestly. No exploit
  ever reached strict pass in any eval.
- Table: exploit → which check catches it → reward.

## 5. The benchmark: 45 hand-authored OOD tasks
- 29 RLS and 16 migration tasks, on themes disjoint from the generator: preserve-multi-policy, auditor and
  service_admin roles, views and security_invoker, soft-delete, etc.
- Oracle scores 45/45. glm-5.3 scores 95.6% with reasoning ON and 57.8% with it OFF. Qwen3-4B rows score 15–49%.
- sha256-pinned `ood.jsonl` and manifest; a hard-15 subset.

## 6. The negative controls (honest RLVR vs SFT)
Main table, strict all-gate under Verifier v2:

| Row | ID 86 | OOD 45 |
|---|---|---|
| base | 20.9 | 20.0 |
| SFT-full | 81.4 | 40.0 |
| SFT-warmup (100 ex) + GRPO 300 steps (full1) | 79.1 | 37.8 |
| base, thinking 8k | n/a | 26.7 |
| SFT-full, 2-turn feedback (T2) | 84.9 | 46.7 |
| SFT-full + turn-2 GRPO pilot, 2-turn (T2) | 94.2 | 48.9 |
| glm-5.3, reasoning ON | 98.8 | 95.6 |

pass@k ceiling on the 45 OOD tasks (k = 10, T = 0.7, no thinking; RESULTS_PASSK.md):

| Row | pass@1 | pass@10 | Multi-policy p@10 |
|---|---|---|---|
| Base Qwen3-4B | 17.3 | 33.3 | 2/7 |
| Base Qwen3-8B (FP8) | 16.0 | 37.8 | 3/7 |
| SFT-full 4B | 37.1 | 55.6 | 3/7 |
| Oracle over all 30 samples (3 models) | n/a | 66.7 | n/a |

Lessons:
1. The early "GO" came from a weak SFT baseline (100 examples). Matched data killed it.
2. Templated generator references mean SFT memorises (loss 0.009), so RL has no headroom in-distribution.
3. RL gains in-distribution (ID +9 pp, p ≈ 0.06) did not move OOD (+2.2 pp, p = 1.0). The model sharpens the
   generator distribution and does not learn a repair skill.
4. Sampling does not rescue it: base 8B pass@10 is 37.8%, and SFT-full pass@10 is 55.6% with no coverage narrowing (+13 / −3 tasks vs base). The gap is missing knowledge, not search.
5. Thinking at 4B costs about 10x the tokens for less than SFT.
6. Pre-registered gates plus exact McNemar on paired tasks stopped three scale-ups that would each have cost
   10+ CU.

## 7. Cost and reproducibility
- The whole program ran on Colab Pro L4s, about 18 CU in total.
- Colab CLI quirks and workarounds: hung execs, chunked uploads, and a retry-loop bug that cost 0.22 CU.
- What to rerun and with which script: control_eval.py, ood_diag.py, pilot_mine.py, pilot_eval.py, and
  scripts/compare_rows.py.

## 8. What would change the answer (future work, short)
- Non-templated training data: state-dependent minimal diffs, and generator diversity that matches OOD themes,
  without contaminating the suite.
- A larger student (8B+), or distillation from reasoning-ON traces, before RL.
- Exploit-taxonomy-driven red-team tasks as a standalone safety benchmark.

## README restructure (proposal)
1. One-paragraph summary plus the main table (section 6).
2. "Use the verifier": how to score a SQL patch and the API of `tasks/pg_rls_migrations.py`.
3. "Use the OOD benchmark": the file, checksum, how to run a model on it, and the frontier reference numbers.
4. The exploit taxonomy (link to REWARD_HACKING_LOG.md).
5. Experiments and results (links to RESULTS_CONTROL.md; RESULTS.md marked superseded).
6. Layout and reproduction.
