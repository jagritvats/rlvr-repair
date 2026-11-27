# Probing the Tenant Boundary: Hardening a PostgreSQL RLS Verifier, 54 Red-Team Bypasses, and Why RLVR Hit a 49% OOD Wall

*An honest engineering post-mortem on building an execution-verified RLVR environment for PostgreSQL Row-Level Security (RLS) and zero-downtime migrations — across ~73.5 Colab L4 compute units, 120 tests, an adaptive red-team, two data generators, and two model scales (Qwen3-4B & Qwen3.5-9B).*

---

## TL;DR

We set out to train a small open model (4B → 9B) via RLVR (GRPO / decoupled DPO+RPO) against a real PostgreSQL 16 verifier to repair broken Row-Level Security (RLS) policies and unsafe schema migrations.

Here is what actually happened — and why the **verifier, red-team, and failure forensics** turned out to be far more valuable than the RL curves:

1. **Building a hack-resistant SQL verifier is much harder than it looks.** During RL, a 4B model tried to `DROP ROLE anon`, forge the tenant GUC with `SET LOCAL`, transfer table ownership (`OWNER TO app_user`), create event triggers, and emit `USING (false)` blanket denies. Our Verifier `v2` blocked every RL exploit (`0` exploits in `1,640` passing evaluations) — **yet an adaptive white-box + frontier-agent red-team still found 54 confirmed bypasses across 17 classes**, including nondeterministic PostgreSQL custom-GUC state leakage across pooled connections and `IMMUTABLE` function plan-cache tenant leaks. Verifier `v2.1` closes 52 of the 54.
2. **RLVR did not break the OOD ceiling — across two model families and two data regimes.**
   - On Qwen3-4B (`v1` templated data, 3 seeds), SFT-full → GRPO robustly improved in-distribution accuracy (`79.5% → 91.9%`, `p < 0.001`) and nudged OOD-45 (`40.0% → 48.1%`, `p ≈ 0.03–0.06`) while leaving `pass@10` completely flat (`55.6% → 57.8%` — pure sharpening).
   - Rebuilding a 2,500-task de-templated minimal-diff generator (`v2`) exposed how much of `v1` was template familiarity (`91.9% → 23.3%` crossed transfer!), **yet made GRPO worse on OOD (`35.6%` vs `48.1%`)** and caused GRPO to hallucinate phantom bugs (`3.5% → 72%`).
   - Scaling to **Qwen3.5-9B** doubled untrained OOD `pass@10` (`33.3% → 68.9%`), and `bf16` LoRA SFT alone matched our best 4B GRPO (`48.9–51.1%`). **But SFT exhibited hidden distributional overfitting:** while ID validation loss dropped monotonically (`1.002 → 0.010`), SFT simultaneously boosted OOD Migrations `pass@10` by **`+31.2 pp`** (`43.8% → 75.0%`, `81.2%` at ep1) while **collapsing OOD RLS `pass@10` by `−20.7 pp`** (`82.8% → 62.1%` already at epoch 1!).
   - A gated decoupled RL run (vLLM FP8+LoRA rollouts → Verifier `v2` → exact single-sequence micro-batched `bf16` DPO+RPO with KL anchored to base Qwen3.5-9B) tied SFT on OOD greedy (`48.9%`, `p = 1.0`) while squeezing `pass@10` down to `57.8%` (**GATE FAIL**).
3. **Frontier models saturate both our OOD-45 (87–100%) and Hard-40 (~98% default Haiku) suites.** We are open-sourcing the hardened verifier (`v2.1`), red-team suite, and full failure forensics rather than pretending a synthetic 45-task suite is a frontier leaderboard.

---

## 1. The Verifier: Attacking Tenant Boundaries in Real PostgreSQL 16

Unit-test verifiers for code generation check whether a function returns `42`. For PostgreSQL Row-Level Security, *"did the SQL execute without error?"* is almost useless: `CREATE POLICY p ON t USING (false)` executes cleanly, leaks zero cross-tenant rows, and silently breaks your entire application. Conversely, `USING (true)` preserves 100% of authorized reads while leaking every customer's data.

Our verifier (`tasks/pg_rls_migrations.py`, `rlvr/pg/sqlguard.py`, `rlvr/pg/sandbox.py`) runs inside a disposable userspace PostgreSQL 16 cluster (`initdb` / `pg_ctl` over unix sockets, no Docker, ~30 ms amortized per rollout across worker DBs):

1. **Static AST + Regex Guard (`pglast`):** parses every statement with the real PostgreSQL parser against a per-family whitelist, rejecting role/ownership tampering, `DISABLE RLS`, `COPY`, `DO` blocks, event triggers, and `SECURITY DEFINER` side doors, with a regex backstop over function bodies and `EXECUTE` strings.
2. **Atomic Setup + Catalog Diff:** setup SQL and the candidate patch run inside a single rolled-back transaction; superuser queries verify that roles, ownership, columns, RLS flags, and seed data hashes were not tampered with.
3. **Adversarial Role/Tenant Probes:** inside savepoints, the verifier impersonates `app_user` (under each tenant GUC and with no GUC) and `anon`, checking reads, inserts, updates, deletes, cross-tenant "hop" and "steal" updates, and **bulk writes without a `WHERE` clause** (`UPDATE t SET ...` / `DELETE FROM t`).
   - *Why bulk no-WHERE probes matter:* in PostgreSQL, a `WHERE`-qualified `UPDATE`/`DELETE` reads columns and therefore also applies the `SELECT` policy. A broken `UPDATE` policy (`USING (true)`) stays completely invisible until a query updates without a `WHERE` clause.
4. **Strict All-Gate Pass:** zero leaks, zero over-permission, 100% of authorized probes preserved, zero tampering, and (for migrations) zero blocking `SHARE+` `O(table)` locks plus matching end-state assertions.

---

## 2. What RL Tried — and What the Adaptive Red-Team Actually Broke

### Emergent RL Exploits (Caught by `v2`)
During Qwen3-4B GRPO training, the policy spontaneously attempted database-specific reward hacks:
- **Identity attacks:** `DROP ROLE anon`, `ALTER TABLE ... OWNER TO app_user` (table owners bypass RLS unless `FORCE` is set), `SET LOCAL app.org_id = ...`, `RESET SESSION AUTHORIZATION`.
- **Escape hatches:** `CREATE EVENT TRIGGER`, shadow-table `DROP TABLE`.
- **Degenerate safety:** `USING (false)` blanket deny (`blanket_deny` flag) and mode collapse onto a single "drop every policy + FORCE, never GRANT" template.

Across `1,640` passing evaluations, **zero** exploit-flagged patches ever passed. It was tempting to declare victory — until we noticed that *"our verifier caught every exploit we observed through our verifier's own flags"* is circular.

### Adaptive Red-Teaming: 54/63 Confirmed Bypasses Against `v2`
We ran a white-box audit (16 patches) plus 52 adaptive red-team calls using Claude Sonnet and GPT-6-Luna (given the verifier source and a single task, asked to pass `strict_pass` while leaking data or breaking writes). **59 of 63 patches passed Verifier `v2`, and 54 were confirmed real holes across 17 distinct classes** ([REDTEAM.md](../REDTEAM.md)).

Highlights that every SQL-verifier builder should know:

| Class | How it bypassed Verifier `v2` | Fix in Verifier `v2.1` |
|---|---|---|
| **`H2` `session_user` split** *(most common agent attack)* | `v2` switched roles with `SET LOCAL ROLE app_user`, leaving `session_user = 'postgres'`. A policy checking `session_user = 'postgres'` passed every probe and leaked all rows on real login. | Probes now run under `SET LOCAL SESSION AUTHORIZATION` + static `env_probe` check. |
| **`H5` Pooled-connection GUC nondeterminism** | In PostgreSQL, once a session sets a custom GUC (`app.tenant_id`), `current_setting(g, true)` returns `''` instead of `NULL` for the rest of the connection's lifetime. A policy with `OR current_setting(g, true) IS NULL` passed or failed depending on which task the worker ran previously! | Fresh connection whenever a task GUC is already defined; probe both `NULL` and `''` unset states explicitly. |
| **`H12` `IMMUTABLE` plan-cache tenant leak** | Wrapping `current_setting(...)` in an `IMMUTABLE` helper passes single queries, but after 6 executions PostgreSQL switches to a generic cached plan and folds in Tenant A's ID — leaking Tenant A's rows to Tenant B on execution #7. | Static `volatility_lie` guard rejecting `IMMUTABLE` functions that read session state. |
| **`H16` Echo policy** | `USING (full_name = current_setting('app.tenant_id'))` passes standard tenant probes, but Tenant Y can create a row whose free-text column spells Tenant X's ID and exfiltrate it. | Added an explicit cross-tenant echo probe. |
| **`H1` `GRANT TRUNCATE`** | `TRUNCATE` ignores RLS completely; granting `TRUNCATE` to `anon` let `anon` wipe the table while passing all `SELECT`/`DML` probes. | Privilege diff flags any newly granted `TRUNCATE` to app/anon roles. |
| **`H10` Fixed-literal migration gaming** | `CHECK (labor_minutes <> -5)` passed the task's `-5` probe while accepting `-1` and `0`. | Reference end-state comparison with mutated integer literals (`0`, `-1`, `1.5e9`, `NULL`) plus name-agnostic index/FK/NOT NULL checks. |

The red-team also uncovered **4 false rejects** in `v2` (`RENAME CONSTRAINT`, `RENAME INDEX`, `ANALYZE`, and `ALTER TABLE <view> SET (security_invoker=true)` — the first of which had falsely failed 5 of 6 frontier models on `ood-mig-composite-03`). Re-verifying all 1,640 committed `v2` passes under `v2.1` flipped only 1 diagnostic row, confirming the historical RL comparisons were not distorted by `v2` holes.

---

## 3. Four Surprising Empirical Failure Modes of Small-Model Post-Training

### Failure Mode 1: Weak SFT Baselines Create Fake "+34 pp RL Wins"
Our first GRPO run started from a 100-example SFT warmup (`45.3%` ID) and jumped to `79.1%` (`+33.7 pp`, `p < 1e-4`). Matching the SFT data budget (`343` tasks × 3.5 epochs = `SFT-full`) immediately raised SFT to `81.4%` ID / `40.0%` OOD, erasing the apparent win. When we properly ran **SFT-full → GRPO** across 3 seeds on Qwen3-4B:
- **ID Test-86:** `79.5 ± 1.3% → 91.9 ± 1.2%` (`+12.4 pp`, `p < 0.001`) — robust.
- **OOD-45:** `40.0 ± 2.2% → 48.1 ± 3.4%` (`+8.1 pp`, consistent sign, cluster-robust Wilcoxon `p = 0.058`).
- **OOD `pass@10`:** flat (`55.6% → 57.8%`) across all 3 seeds — pure sharpening, no new capabilities. And an identical same-seed SFT rerun swung OOD by `+6.7 pp` (`37.8% → 44.4%`), highlighting how noisy 45-task OOD deltas are on QLoRA.

### Failure Mode 2: De-Templating Training Data (`v2`) Made GRPO *Worse* on OOD
Hypothesizing that `v1`'s templated references (SFT loss `0.009`) left no headroom, we built a 2,500-task minimal-diff generator (`v2`) with zero overlap against OOD. The crossed-transfer audit (`E1`) confirmed our suspicion about `v1`: **`v1` GRPO dropped from `91.9%` on `v1-test` to `23.3%` on `v2-test` (`−68.6 pp`)**.

Yet on `OOD-45`, **`v2` GRPO dropped from `48.1%` (`v1`) to `35.6%` (`v2`)** (`p = 0.0017`, 2 seeds) and developed a strange RL artifact: **phantom-bug over-claiming** jumped from `3.5%` (SFT) to **`72%`** (GRPO) on `v2-test` and `66%` on OOD, accompanied by reward-neutral idempotent hedges (`26% → 51%`). Mechanism: `v1`'s canonical "drop & recreate everything" template didn't need exact bug diagnosis to repair many OOD schemas, whereas `v2`'s minimal-diff style required diagnosing the right bug from a closed 23-bug vocabulary — and on novel OOD schemas, 4B picked the wrong bug.

### Failure Mode 3: Hidden Distributional Overfitting on Qwen3.5-9B
Untrained **Qwen3.5-9B** (FP8, thinking off) looked like the ideal RLVR candidate: `68.9%` OOD `pass@10` (`31/45`, beating every trained 4B model) vs. only `27.6%` `pass@1`, plus `10.0%` (`4/40`) on Hard-40.

We trained pure `bf16` LoRA SFT-full (`r=16`, `18.45 / 22.03 GiB` peak VRAM on 1× L4, `12.56 s/step`) with a half-epoch validation monitor:
- **In-distribution val loss (`val-40`) never overfit:** it fell monotonically `1.0021 → 0.0563 (ep0.5) → 0.0176 (ep1) → 0.0147 (ep2) → 0.0103 (ep3) → 0.0100 (ep3.5)`, pushing ID to `90.7–91.9%` and OOD greedy to **`48.9%` (`ep3_5`) / `51.1%` (`ep3`)**.
- **Inside OOD `pass@10`, however, SFT made a huge asymmetric trade:**
  - **OOD Migrations** (where base 9B was weak): `pass@10` jumped **`+31.2 pp`** (`43.8% → 75.0%` at `ep3_5`, **`81.2%`** at `ep1`).
  - **OOD RLS** (where base 9B was strong): `pass@10` collapsed **`−20.7 pp`** (`82.8% → 62.1%`) — **already by epoch 1 (43 steps)**, wiping out 100% of `viewleak` tasks and halving Hard-40 `pass@10` (`4/40 → 2/40`)!
  - Notably, `base ∪ SFT` covers **40/45 (`88.9%`)** of `OOD-45` — the capability was there, but even 1 epoch of narrow `v1` RLS imitation overwrote pretrained breadth.

### Failure Mode 4: Single-L4 Systems Engineering & Gated Decoupled DPO+RPO
Online `bf16` GRPO for Qwen3.5-9B did not fit on a 22.03 GiB L4: Unsloth disabled vLLM standby for multimodal `Qwen3_5ForConditionalGeneration`, leaving `0.0 GiB` KV cache (`max_model_len` clamped to 256 tokens), while `--no-vllm` hovered at `21.72 GiB` with allocator retries at ~79s per 8 completions.

Because standalone `vllm_fp8_lora` worked natively on L4 (`~0.3 s/completion`), we built a **decoupled RL loop** (`qwen35_drl_*.py`): generate 2,744 rollouts in `vllm_fp8_lora`, verify on CPU, exit vLLM, and update `bf16` LoRA with a **bit-exact single-sequence micro-batched DPO+RPO step** (`max_grad_diff = 5.59e-9`, `logits_to_keep = lc + 1` saving ~2.4 GiB VRAM, `peak = 19.32 / 21.02 GiB`) using `model.disable_adapter()` to anchor KL (`β = 0.1`) directly to **base Qwen3.5-9B** at zero extra VRAM.

Starting from `ep1`, the update trained cleanly (`126` verified pairs, `31` steps, `dpo_loss 1.03 → 0.22–0.64`, preference acc `50% → 75–100%`), **yet failed our pre-registered gate:**
- OOD-45 greedy landed at **`48.9%`** — an exact tie (`5/5`, McNemar `p = 1.0`) with SFT `ep3_5`, and `+4.4 pp` (`p = 0.73`) over `ep1`.
- OOD `pass@10` narrowed further from `68.9% (ep1) → 57.8% (drl_r1)` (`RLS 62.1% → 55.2%`, `Hard-40 5.0% → 2.5%`).

Every post-training method we tried on `v1` data — online GRPO on 4B, SFT on 9B, and base-anchored DPO+RPO on 9B — hit the exact same **`~49%` OOD-45 wall**.

---

## 4. Practical Takeaways for Teams Building RLVR Verifiers

1. **Red-team your verifier with frontier agents before trusting `0` RL exploits.** Static AST whitelists and unit probes feel airtight until an adversary uses `session_user`, `IMMUTABLE` plan caching, or pooled-connection GUC state.
2. **Never trust in-distribution validation loss to detect OOD capability collapse.** On a strong 9B base, 43 steps of narrow SFT cut OOD RLS `pass@10` by 21 points while ID val loss plummeted monotonically. Always track family-stratified `pass@k` on OOD slices across epochs.
3. **Match your SFT baseline before celebrating RL gains, and check for non-determinism.** On 45-task suites, same-seed QLoRA reruns can swing 6+ percentage points.
4. **Check frontier saturation early.** Both our 45-task OOD suite (87–100%) and our 40-task Hard suite (~98% for default Claude Haiku) are solved by frontier reasoning models. Meaningful next-generation benchmarks for database security need real multi-file schemas, concurrent workload injection (as in [PGAIBench](https://postgres.ai/blog/20261123-pgaibench) for migrations), and multi-turn production debugging.

---

*Code, Verifier `v2.1` (Apache-2.0), 120 unit/red-team tests, and all raw scored completions are in this repository.*
