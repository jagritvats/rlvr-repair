# Track A: novel and under-used methods for OOD Postgres repair (Qwen3-4B, QLoRA, one L4)

2026-11-26. Code and data are on branch `trackA/novel-methods` (worktree `E:/dev/research/trackA/novel_methods_wt`, based on `trackA/seeds` 8a9970c). The first test is in `FIRST_TESTS.md`. No GPU was used for any of this.

## What the evidence says the bottleneck is

1. **GRPO sharpens; it does not expand.**
   - OOD pass@10 is 55.6 for SFT-full and 57.8 for GRPO in all 3 seeds.
   - pass@1 goes from 37 to 46–49.
   - A selector that never looks at the hidden verifier can recover at most this pass@10 gap. The $0 test in row 5 below shows that.
2. **The failures are mostly about Postgres semantics, not format.** The train-v2 worker's interim classification (`train_v2_analysis/out/q2b.txt`, preliminary) puts most OOD/hard RLS failures in two classes:
   - "right locus, wrong semantics";
   - "hedge/hallucinated object" (ENABLE RLS on a view, ALTER VIEW on a matview, phantom FORCE/GRANT).
   
   Both are knowledge errors, and the facts involved sit in a few doc sections: `security_invoker`, the "Policies Applied by Command Type" table, how PERMISSIVE and RESTRICTIVE policies combine, FORCE and the owner, NOT VALID / USING INDEX. There are two more signals:
   - Mechanisms covered by train-v2 still do not transfer (q3b).
   - Train-v2 GRPO has 11/80 all-fail groups, mostly RLS (q6), so there is no gradient on exactly these tasks.
3. **Weight-based knowledge injection from raw docs did not move OOD** (CPT 37.8 vs 40.0, n=1). The literature predicts this:
   - Ovadia et al. 2023: retrieval beats unsupervised fine-tuning for knowledge injection.
   - Allen-Zhu & Li 2023: one copy of a fact is stored but cannot be extracted without augmentation.
   
   So the cheapest untested lever is to put the knowledge in the context window. That is the docs-in-context family, rows 1–4.

## Rubric

Each method gets five grades, then an overall verdict:
- **Fix** (does it address sharpening-not-expanding or the OOD gap?): 0–3
- **Novelty in this setting**: 0–3, where partial prior work is fine
- **Evidence it can work here**: 0–3
- **Cost to first signal**: 3 = ≤1.5 CU eval-only, 0 = more than 5 CU
- **Risk**: 3 = low

**Verdict:** GO means run now, GATED means run if a named earlier result passes, PARK means not now, NO-GO means drop. Every citation below was checked against arXiv/venue pages; IDs are listed under "Verified references".

## Ranked methods

| # | Idea | Closest prior work | Novelty vs. prior work here | Why it might fix sharpening / the OOD gap | CU, time to first signal | Risk | Grades (fix/nov/evid/cost/risk) | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | **Docs in context at inference, with an oracle bound.** BM25 over the PG16 docs (72 pages, 690 chunks). Prompt-query and draft-then-retrieve conditions, plus an *oracle concept query per theme* and a *random-docs* control. Also measures pass@10 with docs. | DocPrompting (Zhou+ ICLR'23); CodeRAG-Bench (Wang+ '24); Ovadia+ '23 | DocPrompting retrieves API docs for NL→code. Here docs serve **security-semantics repair**, and the oracle and random rows separate "can the 4B model use docs at all" from retriever quality and prompt length. No repair/RLS prior found. | It supplies the missing facts directly. It is the only cheap lever that can raise **pass@k** (coverage) instead of pass@1. | **≤1.48 CU** (cap), about 35 VM-min, eval only, one session | Low. Worst case it is a clean negative that kills rows 2–4 cheaply. | 3/2/2/3/3 = 13 | **GO** (ready to launch) |
| 2 | **Doc-hinted self-distillation ("Doc-STaR / Doc-hint GRPO").** For train tasks where all G rollouts fail, resample with *privileged doc hints*: chunks retrieved from the reference patch's statement vocabulary, giving doc text but never the fix. Keep verifier-passing samples and train the **no-docs** policy on them, offline (RFT/STaR rationalization) or on-policy (Guide-GRPO / SDPO-style). | STaR rationalization (Zelikman+ '22); Guide-GRPO (Nath+ '25); QuestA (Li+ ICLR'26); SDPO (Hübotter+ ICML'26); OPSD (Zhao+ ICML'26); Learning by Distilling Context (Snell+ '22); NuRL (Chen+ ICLR'26) | The prior hints are partial *solutions*, reference answers or feedback. Here the hint is **documentation**: answer-free, cannot leak, and also available at test time, so the same model can be deployed with or without docs. Not found in the literature. | It gives gradient on all-fail groups, which plain GRPO cannot. This is the direct attack on "sharpens, doesn't expand", and it is how STaR/QuestA expand pass@k. | Signal already comes from test 1 S3 (new tasks solved under docs). Pilot about 1.5 CU (sample + filter + SFT + eval) | Medium. The 4B model may not convert docs into correct fixes. Each pilot is n=1 against a seed SD of about 1.4 tasks. | 3/3/1/2/2 = 11 | **GATED** on test 1 (oracle pass@10 gains ≥ +5 tasks on OOD+hard) |
| 3 | **DocGRPO (retrieval-augmented RL, RAFT mix).** GRPO from SFT-full on prompts where 50% carry 2 hint chunks + 2 distractors, 20% carry 4 distractors and every task also appears without docs. Evaluate with deployable retrieval. | RAFT (Zhang+ COLM'24); ReCode (Wu+ AAAI'26: RL with updated API docs in the prompt); Search-R1 (Jin+ '25) | RAFT is SFT on QA with CoT. ReCode is API version migration. Here it is RL on **executable security repair** with verifier reward, so the model learns to *extract and apply* doc semantics. | Transfer through a learned *doc-reading skill* instead of memorized mechanisms, which is the thing train-v2 diversity failed to deliver. | About 3.6 CU (the grpofull recipe + docs eval). Prepared: prompts file + plan-only check. | Medium. v1 train tasks need few docs, so the signal may be weak; use v2 or all-fail tasks. | 2/2/1/1/2 = 8 | **GATED** on test 1 (`bm25`/`draft` row ≥ nodocs, and oracle gain ≥ +4) |
| 4 | **Docs as a tool + RL (learn WHEN to look up).** A 2-turn episode: the model may emit a lookup query, receives the top-k chunks, then answers. GRPO rewards the outcome and adds a small per-lookup cost. | Search-R1; R1-Searcher (Song+ '25); ReSearch (Chen+ NeurIPS'25); SEM (Sha+ '25); TRUST-SQL (Jian+ '26) | The search-RL literature covers QA and schema lookup. The literature search found **no** RL on when to consult *documentation* for SQL/code. | The model chooses its own query, closing the retriever gap the oracle row measures, and learns to look up only when uncertain. | About 4–5 CU (2-turn infra exists in ood_diag/pilot) | High: more engineering, and the earlier turn-2 GRPO pilot failed its gate. | 2/3/0/0/1 = 6 | **GATED**: only if test 1 shows oracle ≫ bm25/draft (gap ≥ 4 tasks) |
| 5 | **Execution-consensus selection (MBR-exec style).** Sample 10; keep candidates that execute, are lock-safe, keep RLS enabled and do not blanket-deny the caller's own tenant; then majority-vote on normalized SQL. | MBR-exec (Shi+ EMNLP'22); CodeT (Chen+ ICLR'23); CHASE-SQL (Pourreza+ '24); CSC-SQL (Sheng & Xu '25) | Standard for text-to-SQL; new for RLS/migration repair. Its only value here is as a free component. | It **cannot expand**, being bounded by pass@10. | **$0, DONE** on saved samples. SFT-full 37.1 → 45.0; GRPO seeds 49.3/47.3/45.8 → 51.1–52.6 (pass@10 ceiling 55.6/57.8). | None | 1/1/3/3/3 = 11 (done) | **PARTIAL GO**: use as an inference-time filter and as the label-free reward in row 6. It does not fix OOD. |
| 6 | **Label-free TTRL on the target schemas,** using the row-5 filter + vote as pseudo-reward. | TTRL (Zuo+ NeurIPS'25) | A non-oracle execution filter instead of answer majority. | Sharpens within the pass@k envelope only. | About 2 CU | Medium (it locks in wrong majorities) | 1/2/1/1/2 = 7 | **PARK** (revisit after docs raise pass@k) |
| 7 | **pass@k-objective / negative-sample RL** (pass@k advantage, or NSR) instead of the DAPO loss. | Pass@k PO (Walder & Karkhanis NeurIPS'25); Pass@k Training (Chen+ '25); Tang+ ICML'25; NSR (Zhu+ NeurIPS'25); Rewarding the Unlikely (He+ '25) | Applied to verifier-rewarded SQL repair. Combined with row 2 it becomes "pass@k RL over doc-expanded coverage". | It targets sharpening directly, but the no-docs ceiling is pass@10 ≈ 56–58 against GRPO pass@1 ≈ 47–49, so the headroom is about 4 tasks. | About 3.6 CU (one GRPO run, GRPO_ARGS) | Medium; the effect is near seed noise | 2/1/1/1/2 = 7 | **PARK** until docs raise pass@k |
| 8 | **Self-augmented knowledge CPT.** The 4B model writes paraphrases and QA of each doc section; filter by an exact-statement check; then CPT + SFT. | EntiGraph (Yang+ ICLR'25); Physics of LMs 3.1 (Allen-Zhu & Li); Active Reading (Lin+ '25); pre-instruction-tuning (Jiang+ ACL'24) | Self-generated by the 4B model (license-clean), applied to DB-security docs. | It fixes the reason raw CPT is predicted to fail (one copy per fact). | About 2 CU | High: 4B paraphrases can corrupt facts. The raw CPT had a small, noisy null. | 2/1/1/1/1 = 6 | **PARK**: only if test 1 shows docs help but in-context use is too costly or brittle |
| 9 | **Doc-grounded program-generated tasks** (doc section → generator family → PG-verified). | Absolute Zero (Zhao+ NeurIPS'25); train-v2 itself | Tasks are seeded from doc sections, not templates. | Coverage of new mechanisms, but train-v2 shows coverage alone does not transfer. | 3–5 CU + days of engineering | High | 1/1/0/0/1 = 3 | **NO-GO alone**; useful only as the task source for rows 2–3 |
| 10 | **Test-time training per task on retrieved docs** (TTT-NN). | Hardt & Sun ICLR'24; Akyürek+ ICML'25 | Docs as TTT data. | Puts knowledge in the weights at test time, but raw-doc gradient steps already failed in CPT. | About 1.5 CU | High; inference cost per task | 1/1/0/2/1 = 5 | **NO-GO** (in-context docs dominate it) |
| 11 | **Live-Postgres introspection tool** (`\d`, PG error text, no hidden probes) as a second turn. | ToRL (Li+ '25); ReTool (Feng+ '25); own 2-turn diagnostic | Non-oracle feedback only. | Fixes exec/hallucinated-object errors but not semantics. Oracle-feedback 2-turn already recovered only 3/27. | About 1 CU eval | Low | 1/1/0/2/3 = 7 | **NO-GO** (already bounded by the earlier 2-turn result) |
| 12 | **Thinking-mode distillation from own samples.** | DeepSeek-R1-style RFT; own thinking diagnostic | None | Base thinking 8k gave 26.7% OOD at a median of 4.8k tokens | Over 3 CU | High | 0/0/0/1/1 = 2 | **NO-GO** |

**Recommended order:**
1. Run test 1 (docrag, about 1.5 CU).
2. Then pick by result:
   - oracle helps and bm25/draft helps → row 3 (DocGRPO, prepared) and row 2;
   - oracle helps but bm25/draft does not → row 4 (learned lookup) or better retrieval, plus row 2 with privileged hints;
   - oracle does not help → drop rows 1–4 and 8. The remaining levers are distillation-type only, which the provider terms block.

## Verified references (arXiv IDs checked by title, author and date)

- **Retrieval, docs and knowledge injection**
  - DocPrompting 2207.05987
  - RAFT (domain RAG) 2403.10131
  - Self-RAG 2310.11511
  - CodeRAG-Bench 2406.14497
  - Ovadia+ 2312.05934
  - EntiGraph 2409.07431
  - Jiang+ 2402.12847
  - Physics of LMs 3.1: 2309.14316
  - Active Reading 2508.09494
- **Search and tool RL**
  - Search-R1 2503.09516
  - R1-Searcher 2503.05592
  - ReSearch 2503.19470
  - SEM 2505.07903
  - TRUST-SQL 2603.16448
  - ReCode 2506.20495
  - ToRL 2503.23383
  - ReTool 2504.11536
- **Self-improvement and hints**
  - STaR 2203.14465
  - ReST 2308.08998
  - ReST-EM (TMLR) 2312.06585
  - RAFT reward-ranked (TMLR) 2304.06767
  - LUFFY 2504.14945
  - Guide-GRPO 2506.13923
  - QuestA 2507.13266
  - NuRL 2509.25666
  - Scaf-GRPO 2510.19807
  - SDPO 2601.20802
  - OPSD 2601.18734
  - Privileged Information Distillation 2602.04942
  - Learning by Distilling Context 2209.15189
- **Pass@k and exploration**
  - Yue+ 2504.13837
  - Pass@k Training 2508.10751
  - Pass@K PO 2505.15201
  - Tang+ 2503.19595
  - NSR 2506.01347
  - Rewarding the Unlikely 2506.02355
  - Outcome-based Exploration 2509.06941
  - ProRL 2505.24864
  - DAPO 2503.14476
- **Selection and test time**
  - MBR-exec 2204.11454
  - CodeT 2207.10397
  - CHASE-SQL 2410.01943
  - XiYan-SQL 2411.08599
  - CSC-SQL 2505.13271
  - TTRL 2504.16084
  - TTT-NN 2305.18466
  - Akyürek+ 2411.07279 (current title: "...Test-Time Training for Few-Shot Learning")
- **SQL RL**
  - SQL-R1 2504.08600
  - Reasoning-SQL 2503.23157
  - Absolute Zero 2505.03335
