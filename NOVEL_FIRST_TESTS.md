# First tests: novel methods for Track A

## Test 1 (ready to launch): "docrag" elephant test, docs in context, eval only, ≤1.5 CU

**The question that kills it:** can Qwen3-4B use PostgreSQL 16 documentation placed in its context to repair OOD tasks it otherwise fails? Even with the *right* doc sections (an oracle)? And do docs make it solve tasks that it never solves in 10 samples without docs, i.e. do they expand pass@10?
- If the oracle rows do not move, everything in the docs family (METHODS rows 1–4 and 8) is dead.
- If they do move, this test also tells us whether deployable retrieval is good enough, and whether row 2 (doc-hint self-distillation) has signal to distill.

### Design (one L4 session, one vLLM engine, base Qwen3-4B with two LoRAs)
- **Models:**
  - GRPO seed 0 (`grpofull-final`, OOD 51.1 in its own session; the n=3 mean is 48.1);
  - SFT-full (seed 3407, OOD 40.0);
  - base Qwen3-4B.
  
  The adapters are bf16 casts (lossless, max relative error 0.004) in `E:/dev/research/trackA/novel_methods/docrag_adapters_bf16.tar.gz`, sha256 `382961cb…b28e`, 208 MB. They are uploaded in 25 MB parts after launch; the earlier 104 MB upload took 25 s.
- **Conditions.** Docs are prepended to the user message as `<docs>…</docs>`. The task text and output contract stay last, the cap is ≤1000 words of docs, and k=4 chunks.
  - `nodocs`: in-session baseline.
  - `oracle`: a hand-written *concept* query per theme (`docrag/gold.py`), written from theme and bug names only, never from reference patches, and retrieved by the same BM25. This is an upper bound and not deployable.
  - `bm25`: query = the prompt with schema identifiers stripped.
  - `draft`: prompt + the model's own `nodocs` answer (draft-then-retrieve).
  - `random`: 4 random chunks, the length/distraction control.
- **Stages,** in priority order. Each finished row is on disk at once, and no new row starts after the deadline.
  - S1, greedy: OOD-45 + hard-40 × 3 models × 5 conditions (30 rows).
  - S2, greedy: ID-86 × {grpo, sftfull} × {nodocs, bm25, draft}, to check that docs do not hurt ID.
  - S3, pass@10: n=10, T=0.7, top_p 0.95, seed 0, the same decoding as `passk_eval`. OOD-45 + hard-40 × {grpo, sftfull} × {nodocs, oracle, draft}.
- **Fixed settings:** frozen Verifier v2, thinking off, 512 new tokens, `max_model_len` 6144 (the longest docs prompt is 2,844 user tokens).
- **Index:** `docrag/pg16_chunks.jsonl`, sha256 `766790b0…54b5f2`.
  - 72 pages, 690 chunks, 122k words.
  - Source: the CPT corpus's 71 PG16 pages (`E:/dev/research/cpt_mini/corpus/raw_html`, converted with the CPT converter) plus `rules-privileges` for security_barrier/LEAKPROOF.
  - License: PostgreSQL License.
  - The 2026-11-26 contamination check of this corpus found 0 overlap with OOD task text, and the only addition is a docs page.

### Success criteria, pre-registered

All comparisons are paired against `nodocs` in the same session with an exact McNemar test. The noise reference is a seed SD of about 1.4 tasks out of 45; McNemar needs about 6 net tasks for p<0.05.

| Outcome | Rule | Consequence |
|---|---|---|
| **KILL** (docs family dead) | For every model, `oracle` − `nodocs` ≤ +2 tasks on OOD-45, **and** oracle pass@10 net new tasks solved on OOD+hard ≤ +2 for both grpo and sftfull | Drop METHODS rows 1–4 and 8 |
| Content check | Any gain counts only if `oracle` − `random` ≥ +3 tasks on OOD-45 for that model | Otherwise the gain is a prompt-length artefact, so treat it as KILL |
| **GO: deployable RAG** | max(`bm25`, `draft`) − `nodocs` ≥ +4 tasks on OOD-45 for grpo, with ID-86 drop ≤ 3 tasks | Free inference-time win. Next: DocGRPO (row 3) |
| **Retriever gap** | `oracle` ≥ +4 but `bm25`/`draft` < +2 | Next: learned lookup (row 4) or better retrieval; row 2 with privileged hints still possible |
| **GO: row 2** (doc-hint self-distillation) | oracle pass@10 net new solved (new − lost) ≥ +5 on OOD+hard for sftfull or grpo | Run the test 2 pilot |
| Hard-suite signal (secondary) | Any model reaching ≥ 2/40 on hard-40 with docs (all trained models score 0/40, base 1/40) | Report it; no gate |

### Cost
- Install is about 4 min, the engine about 3 min, and S1–S3 about 17 min of generation and verification.
- The CPU dry run verified 6.9k completions in 2.7 min with 10 workers.
- The launcher sets HARD_MIN = 33 VM-min (VM age, hard kill), BUDGET_MIN 29 and an eval deadline of 25 min after phase start.
- **Worst case: 1.48 CU** at 2.4 CU/h; about 1.3 CU expected.

### Exact launch (coordinator only; do NOT run while another L4 job needs the slot)
```bash
# Git Bash, with Claude Code's Bash tool run_in_background=true (the launcher polls; never edit it while it runs)
mkdir -p E:/dev/research/trackA/novel_methods/runs/docrag
cd E:/dev/research/trackA/novel_methods_wt && bash scripts/docrag_retry.sh \
  > E:/dev/research/trackA/novel_methods/runs/docrag/retry.log 2>&1
```

What the launcher guarantees (`scripts/docrag_retry.sh`, modelled on `trainv2_retry.sh`):
- **Before any VM:** it checks the tarball sha256, runs the retrieval check and confirms the hard suite is present.
- **Waits** while `colab sessions` lists any `Hardware: L4` session or any `rlvr-v2-*` session.
  - Caveat: the train-v2 chain (`train_v2_runs/chain_s1_s2.sh`) also waits for a free L4. If both are waiting, whichever polls first wins, and Colab refuses the second L4 (the launcher then retries).
  - If seed 2 must go first, start this launcher only after seed 2 is assigned, or touch `E:/dev/research/trackA/novel_methods/runs/STOP` to block it.
- **Session:** a unique name, `rlvr-docrag-elephant`; `gpu_session.sh` only ever stops this name.
- **Duplicate-VM guard:** it will not launch if the session already exists, if results were already downloaded, if any earlier attempt logged `Session READY`, or if `session_id.txt` is present. It never relaunches after a VM was assigned.
- **Orphan guard:** after a refused attempt, a newly appearing L4 host stops all retries.
- **REQUIRE_HW=L4:** a non-L4 VM is stopped right after READY.
- **CU:** a ledger is kept in `runs/docrag/cu.txt`, under a 1.5 CU cap.
- **VM-age cap:** HARD_MIN 33 kills the runner and stops the VM no matter what.
- **Upload:** `docrag_upload.sh` starts the adapter upload only after `launched phase=docrag`.

### Results
- **Where:**
  - Results land in `runs/docrag/out_results.tar.gz`, under `out/docrag/eval/`: `docrag_summary.json` (all rows, with gains, losses and McNemar p), the per-row `*.results.jsonl` (completions and retrieved chunk ids) and `docrag_meta.json` (which rows the deadline skipped).
  - Periodic partial pulls every 12 min go to `out.partial.tar.gz`.

### Verified on CPU (WSL Postgres 16, real Verifier v2)
- **Eval dry run:** `docrag_eval.py --dry` (fake engine, real retrieval and verifier) completed all 48 rows. References for all 45 OOD and 40 hard tasks pass through the docs-augmented path.
- **Full phase dry run:** `novel_methods/phase_dry.sh` ran the whole phase with `colab_gpu_job.py` and PHASE_DRY=1: detached launch → adapter wait → simulated chunked upload (`vm_concat.py`, 8 parts) → eval → `STATUS: DONE` → results collect (48 files).
- **Deadline path:** `--deadline-min 0` skipped all 48 rows cleanly.
- **Launcher, tested against a fake `colab`:**
  - an L4 already busy → it waits;
  - its own session exists → it refuses;
  - `session_id.txt` present → it refuses;
  - a refused `colab new` → it ledgers the CU, cleans up, makes no upload, exits.
- **Retrieval check:** `docrag/check_retrieval.py` builds the index in 0.17 s. The prompt-only BM25 shares at least one top-4 chunk with the oracle on only 11/45 OOD and 10/40 hard tasks. Prompt-only retrieval is generic, which is why the `draft` and `oracle` rows exist.

## Test 2 (gated on test 1): doc-hint self-distillation pilot ("Doc-STaR"), about 1.5 CU

**Run only if** test 1 gives "GO: row 2". **The question that kills it:** do the model's own doc-conditioned successes, trained into the **no-docs** policy, raise OOD above SFT-full beyond seed noise?

**Pipeline** (one session):
1. Sample n=8 with privileged hint docs on train tasks. Use the train-v2 2,500 or v1 343 tasks, *never* OOD, hard or test. Hints are retrieved from the reference patch's SQL statement vocabulary plus bug-type words, so they are docs text that never contains the fix.
2. Keep the verifier-passing completions for tasks the no-docs policy fails in 8 samples.
3. SFT-full recipe on the v1 SFT data plus these pairs: prompt **without** docs → doc-conditioned completion. This is the STaR rationalization / context-distillation move.
4. Evaluate `nodocs` and `draft` on OOD-45, hard-40 and ID-86.

**Pre-registered success criteria:**
- **Pass:** OOD `nodocs` ≥ 22/45. That is ≥ SFT-full mean 18.5 + 3.5, about 2.5 seed SD.
- **Pass, secondary:** hard-40 ≥ 2/40.
- **Kill:** ID-86 drops more than 3 tasks, or OOD ≤ 20/45.

**State of preparation:**
- **Done:**
  - Hint/distractor prompts: `docrag/build_doc_prompts.py`. Outputs are `docrag/prompts/docgrpo_v1.jsonl` (343 plain + 170 hint + 68 distractor) and `E:/dev/research/trackA/novel_methods/docgrpo/prompts_v2.jsonl` (2,500 + 1,247 + 485). Max 2,346 tokens.
  - Retrieval and the launcher pattern.
- **Not yet written:** the sampler/filter script and an `--sft-file` option in `train_rlvr.py`, about 2–3 h of work.

**Alternative in the same family:** DocGRPO, METHODS row 3, about 3.6 CU. The training command is ready: the existing `grpofull` phase with `GRPO_ARGS="--prompts-file docrag/prompts/docgrpo_v1.jsonl --max-prompt-len 2560"`. Checked with `train_rlvr.py --plan-only`: 581 prompts, 200 steps ≈ 1.4 epochs, the SFT-full init adapter found. It still needs a post-train `docrag_eval` step on the new adapter, a two-line phase addition.
