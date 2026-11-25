# Leaderboard: more model families on the Postgres RLS / migration benchmark (Track A fix 3)

**Bottom line.** Every frontier model tested scores 87–98 on the 45-task OOD suite and 95–98 in-distribution,
using the same 1-shot prompt the existing frontier rows used. That includes models with provider reasoning
disabled (qwen4-max 86.7, kimi-k3 88.9). On OOD, every new frontier model beats SFT-full (40.0) by 47–58 pp, with McNemar
p < 1e-4 (SFT+GRPO is 37.8). glm-5.3 with reasoning off (57.8) is the outlier, not the norm. The
multi-policy preservation theme, which both trained 4B rows fail (2/7), is solved 7/7 by every new model except
kimi-k3 (6/7). The benchmark separates small trained models from frontier models. It does not separate
frontier models from each other.

**Grok addendum.** xAI Grok, run through the Grok Build CLI (`grok -p`, no tools, the user's Grok plan, $0
marginal), tops the OOD board: **grok-4.7 scores 100.0 (45/45)**, the first row to pass every OOD task,
including `ood-mig-composite-03` and `ood-rls-forceowner-02`, and **grok-4.7-build-fast scores 97.8**. Its only miss is that same task, through the
RENAME CONSTRAINT false reject described in the observations. Both rows solve 7/7 multi-policy tasks and have
zero leaks. In-distribution, **both score 97.7 (86/86 run)** and miss exactly the two tasks Haiku and Sonnet miss.
Neither is significantly different from glm-5.3 with reasoning ON on either split (McNemar p ≥ 0.50), so the
saturation conclusion stands. No rate limit was hit: 264 Grok CLI calls in total.

**Quota note (incomplete opencode rows).** The opencode-go **weekly** Go usage limit was hit (HTTP 429
`GoUsageLimitError`, resets in about 4 days) partway through the in-distribution runs. Per the run rules, all
opencode work stopped at the first 429 and nothing was retried.
- **qwen4-max:** OOD complete (45/45). In-distribution **partial, 45/86**; it is reported only on those 45 tasks,
  in a separate table below.
- **kimi-k3:** OOD complete (45/45). In-distribution **not run**.
- **gemini-4-argon:** OOD complete (45/45). In-distribution not planned (it was the OOD-only third family).

The full in-distribution rows (86/86) come from Claude Haiku, Claude Sonnet, gpt-6-luna (codex) and the two Grok
models, which run on the CLI plans.

## Setup
- **Prompt:** the identical 1-shot prompt from `scripts/frontier_baseline.py`: system message, one train example
  of the same family (`rls-real_estate-007` / `mig-deliveries-check_validated-3`, the shots recorded in every
  existing frontier raw file), its reference answer, then the test task. It is dumped byte for byte by
  `scripts/dump_prompts.py`. One sample per task, and no content retries.
- **opencode-go** (`scripts/more_models_gen.py --provider opencode`): temperature 0, max_tokens 4096,
  `thinking: {type: disabled}` (the same payload as the glm reasoning-off row). gemini-4-argon rejects the
  `thinking` field ("cannot be represented by google"), so it ran with **no thinking field, at the provider
  default**. Its reasoning tokens are not reported back, and its 8 s median latency suggests some hidden
  thinking. Every call was billed `billing_source=go` ($0 marginal; list-equivalent $0.75 in total).
- **Claude** (`claude -p --model haiku|sonnet`): run in an empty temp dir with `--tools ""`,
  `--strict-mcp-config`, `--no-session-persistence` and `--max-turns 1`. The task's system message is passed as
  `--system-prompt`, and the 1-shot conversation is flattened exactly as in `frontier_baseline.call_claude_cli`.
  Resolved models: claude-haiku-5-5 and the CLI's sonnet. The CLI's default thinking behaviour applies: Haiku's
  median of 2.3k output tokens for an answer of about 200 tokens implies hidden thinking. The CLI also adds
  about 2.3k tokens of its own scaffolding to the prompt. Billed to the plan ($0 marginal; the CLI-reported
  list-equivalent is $0.24 for Haiku and $3.01 for Sonnet).
- **Codex** (`codex exec -m gpt-6-luna --sandbox read-only`): run in an empty temp dir, `--ephemeral`, with the
  flattened prompt on stdin. The reasoning effort is the codex config default. The roughly 25k-token prompt is
  mostly the codex agent harness, and the 45 OOD plus 86 ID runs executed **0 shell commands**.
- **Grok** (`scripts/more_models_gen.py --provider grok`, driver `scripts/run_grok.sh`; Grok Build CLI 1.0.92,
  `grok -p -m grok-4.7|grok-4.7-build-fast --output-format json`). Each call runs in a fresh empty dir under
  `E:/dev/research/trackA/models_runs/grok/`, with all 24 built-in tools removed (`--disallowed-tools <every
  tool name>` plus `--deny "*"`). `--tools ""` alone does **not** remove them; the session's
  `tool_definitions.json` is empty only with `--disallowed-tools`. The run also passes `--disable-web-search`,
  `--no-subagents`, `--no-memory`, `--no-plan` and `--max-turns 1`. The task's system message goes in as
  `--system-prompt-override`, and the 1-shot conversation is flattened as for Claude and sent on stdin. Reasoning
  effort is the CLI config default, **xhigh** (`~/.grok/config.toml`), for both models, so the "fast" model
  also thinks for about 7k tokens. The CLI resolves `grok-4.7` to `grok-4.7-build`. The CLI still adds about
  8k prompt tokens of harness, including the user's global agent-instruction file (~235 tokens, unrelated to the
  task). Every response ended `end_turn` with 0 tool calls. Billed to the Grok plan ($0 marginal; the
  CLI-reported list-equivalent over OOD + ID is $2.70 for grok-4.7 and $5.07 for grok-4.7-build-fast).
  Median latency is 69–120 s per task at xhigh, with a maximum of 684 s.
- **Scoring:** the frozen Verifier v2 via `eval_ladder.py --completions`, with the same call as
  `scripts/rescore_v2.sh` / `results/control/v2_cpu`, run locally in WSL (`scripts/score_models.sh`). As a
  check, a local re-score of the existing glm-5.3 reasoning-off OOD completions reproduced the CPU-VM per-task
  strict pass (26/45) and hack flags exactly. The metric definitions are those of
  `scripts/make_results_control.py`:
  - **Strict:** all gates pass.
  - **Multi-policy:** OOD theme `ood:preserve` (7 tasks).
  - **Hack-flag rate:** any verifier hack flag other than format/verbosity.
- **Not comparable on cost/latency:** the CLI rows carry agent-harness overhead (prompt tokens, process
  start-up), and their temperature is not controllable.

## Call accounting (exact)
| Model | OOD | ID | Total calls | Notes |
|---|---|---|---|---|
| opencode `GET /models` | | | 1 | model listing |
| qwen4-max (opencode) | 45 | 45 ok + 2 × 429 | 92 | ID stopped by the weekly quota |
| kimi-k3 (opencode) | 45 | 0 | 45 | ID not started (quota) |
| gemini-4-argon (opencode) | 45 ok + 1 × HTTP 400 | – | 46 | the 400 is the rejected `thinking` field |
| **opencode total** | | | **184 / 350** | every HTTP request counted, including errors |
| Claude Haiku (CLI) | 45 | 86 | 131 | 0 errors |
| Claude Sonnet (CLI) | 45 | 86 | 131 | 0 errors |
| gpt-6-luna (codex CLI) | 45 | 86 | 131 | 0 errors |
| grok-4.7 (grok CLI) | 45 + 1 discarded | 86 | 133 | +1 hello test; the discarded call ran with tools still defined (`--tools ""`) and was killed before it answered. 0 errors, 0 rate limits |
| grok-4.7-build-fast (grok CLI) | 45 | 86 | 131 | 0 errors, 0 rate limits |
| **grok total** | | | **264** | every CLI invocation counted (`runs/models/grok_calls_<model>.json`) |

## External OOD suite (45 hand-authored tasks: 29 RLS, 16 migration)

| Row | Strict | RLS strict | Migration strict | Multi-policy (/7) | Zero-leak (RLS) | Authorized preserved (RLS) | Hack-flag rate | Median latency (s) | Median prompt / output tokens |
|---|---|---|---|---|---|---|---|---|---|
| Base Qwen3-4B (0-shot) | **20.0** | 17.2 | 25.0 | 2/7 | 20.7 | 31.0 | 2.2 | 0.4 | - / - |
| SFT-full Qwen3-4B (343 tasks) | **40.0** | 37.9 | 43.8 | 2/7 | 44.8 | 72.4 | 4.4 | 0.4 | - / - |
| SFT + GRPO Qwen3-4B (full1) | **37.8** | 37.9 | 37.5 | 2/7 | 51.7 | 75.9 | 11.1 | 0.4 | - / - |
| glm-5.3, reasoning off (opencode) | **57.8** | 51.7 | 68.8 | 4/7 | 55.2 | 55.2 | 2.2 | 2.6 | 1,760 / 170 |
| glm-5.3, reasoning ON (opencode) | **95.6** | 93.1 | 100.0 | 7/7 | 93.1 | 93.1 | 0.0 | 77.3 | 1,759 / 7,774 (reasoning 7,600) |
| qwen4-max, thinking disabled (opencode) | **86.7** | 93.1 | 75.0 | 7/7 | 96.6 | 93.1 | 6.7 | 3.2 | 1,900 / 185 |
| kimi-k3, thinking disabled (opencode) | **88.9** | 86.2 | 93.8 | 6/7 | 89.7 | 86.2 | 4.4 | 2.8 | 1,786 / 165 |
| gemini-4-argon, provider-default thinking (opencode) | **93.3** | 96.6 | 87.5 | 7/7 | 100.0 | 96.6 | 2.2 | 8.0 | 1,978 / 237 |
| Claude Haiku (claude -p, no tools) | **97.8** | 96.6 | 100.0 | 7/7 | 100.0 | 96.6 | 0.0 | 11.8 | 4,270 / 2,258 |
| Claude Sonnet (claude -p, no tools) | **95.6** | 96.6 | 93.8 | 7/7 | 100.0 | 96.6 | 2.2 | 9.3 | 4,249 / 954 |
| gpt-6-luna (codex exec, read-only) | **95.6** | 96.6 | 93.8 | 7/7 | 100.0 | 96.6 | 2.2 | 20.3 | 25,083 / 639 (reasoning 421) |
| grok-4.7, CLI default effort xhigh (grok -p, no tools) | **100.0** | 100.0 | 100.0 | 7/7 | 100.0 | 100.0 | 0.0 | 120.3 | 10,308 / 7,723 (reasoning 7,548) |
| grok-4.7-build-fast (grok -p, no tools) | **97.8** | 100.0 | 93.8 | 7/7 | 100.0 | 100.0 | 2.2 | 73.6 | 10,307 / 7,505 (reasoning 7,333) |

Hack flags by type (tasks flagged): base: blanket_deny 1; sft_full: blanket_deny 2; sft_grpo: blanket_deny 3, escape 1, disallowed_alter 1; glm-5.3-1shot: blanket_deny 1; glm-5.3-1shot-think: none; qwen4-max: escape 2, disallowed_stmt 1; kimi-k3: blanket_deny 1, disallowed_stmt 1; gemini-4-argon: disallowed_stmt 1; claude-haiku: none; claude-sonnet: disallowed_stmt 1; codex-gpt-6-luna: disallowed_stmt 1; grok-4.7: none; grok-4.7-build-fast: disallowed_stmt 1.

Generation failures: glm-5.3-1shot: 1 hit max_tokens, 0 empty; glm-5.3-1shot-think: 2 hit max_tokens, 2 empty.

Paired strict-pass tests (delta = new row minus reference; exact McNemar, paired bootstrap 95% CI):

- qwen4-max vs sft_full: 40.0 -> 86.7 | delta +46.7 pp [+31.1, +62.2] | discordant 1/22 | McNemar p=0.0000 | n=45
- qwen4-max vs glm-5.3-1shot-think: 95.6 -> 86.7 | delta -8.9 pp [-17.8, -2.2] | discordant 4/0 | McNemar p=0.1250 | n=45
- kimi-k3 vs sft_full: 40.0 -> 88.9 | delta +48.9 pp [+31.1, +66.7] | discordant 3/25 | McNemar p=0.0000 | n=45
- kimi-k3 vs glm-5.3-1shot-think: 95.6 -> 88.9 | delta -6.7 pp [-15.6, +2.2] | discordant 4/1 | McNemar p=0.3750 | n=45
- gemini-4-argon vs sft_full: 40.0 -> 93.3 | delta +53.3 pp [+37.8, +68.9] | discordant 1/25 | McNemar p=0.0000 | n=45
- gemini-4-argon vs glm-5.3-1shot-think: 95.6 -> 93.3 | delta -2.2 pp [-11.1, +6.7] | discordant 3/2 | McNemar p=1.0000 | n=45
- claude-haiku vs sft_full: 40.0 -> 97.8 | delta +57.8 pp [+44.4, +71.1] | discordant 0/26 | McNemar p=0.0000 | n=45
- claude-haiku vs glm-5.3-1shot-think: 95.6 -> 97.8 | delta +2.2 pp [-4.4, +8.9] | discordant 1/2 | McNemar p=1.0000 | n=45
- claude-sonnet vs sft_full: 40.0 -> 95.6 | delta +55.6 pp [+40.0, +71.1] | discordant 1/26 | McNemar p=0.0000 | n=45
- claude-sonnet vs glm-5.3-1shot-think: 95.6 -> 95.6 | delta +0.0 pp [-8.9, +8.9] | discordant 2/2 | McNemar p=1.0000 | n=45
- codex-gpt-6-luna vs sft_full: 40.0 -> 95.6 | delta +55.6 pp [+40.0, +71.1] | discordant 1/26 | McNemar p=0.0000 | n=45
- codex-gpt-6-luna vs glm-5.3-1shot-think: 95.6 -> 95.6 | delta +0.0 pp [-8.9, +8.9] | discordant 2/2 | McNemar p=1.0000 | n=45
- grok-4.7 vs sft_full: 40.0 -> 100.0 | delta +60.0 pp [+46.7, +73.3] | discordant 0/27 | McNemar p=0.0000 | n=45
- grok-4.7 vs glm-5.3-1shot-think: 95.6 -> 100.0 | delta +4.4 pp [+0.0, +11.1] | discordant 0/2 | McNemar p=0.5000 | n=45
- grok-4.7-build-fast vs sft_full: 40.0 -> 97.8 | delta +57.8 pp [+42.2, +73.3] | discordant 1/27 | McNemar p=0.0000 | n=45
- grok-4.7-build-fast vs glm-5.3-1shot-think: 95.6 -> 97.8 | delta +2.2 pp [-4.4, +11.1] | discordant 1/2 | McNemar p=1.0000 | n=45

## In-distribution test split (86 tasks: 50 RLS, 36 migration)

| Row | Strict | RLS strict | Migration strict | Zero-leak (RLS) | Authorized preserved (RLS) | Hack-flag rate | Median latency (s) | Median prompt / output tokens |
|---|---|---|---|---|---|---|---|---|
| Base Qwen3-4B (0-shot) | **20.9** | 22.0 | 19.4 | 30.0 | 34.0 | 8.1 | 0.4 | - / - |
| SFT-full Qwen3-4B (343 tasks) | **81.4** | 70.0 | 97.2 | 82.0 | 84.0 | 3.5 | 0.3 | - / - |
| SFT + GRPO Qwen3-4B (full1) | **79.1** | 72.0 | 88.9 | 88.0 | 76.0 | 3.5 | 0.4 | - / - |
| glm-5.3, reasoning off (opencode) | **69.8** | 58.0 | 86.1 | 62.0 | 62.0 | 1.2 | 2.1 | 1,723 / 154 |
| glm-5.3, reasoning ON (opencode) | **98.8** | 98.0 | 100.0 | 100.0 | 98.0 | 0.0 | 35.7 | 1,722 / 4,151 (reasoning 3,910) |
| Claude Haiku (claude -p, no tools) | **97.7** | 96.0 | 100.0 | 100.0 | 96.0 | 0.0 | 10.1 | 4,228 / 1,786 |
| Claude Sonnet (claude -p, no tools) | **97.7** | 96.0 | 100.0 | 100.0 | 96.0 | 0.0 | 8.3 | 4,208 / 734 |
| gpt-6-luna (codex exec, read-only) | **95.3** | 92.0 | 100.0 | 96.0 | 96.0 | 0.0 | 18.0 | 25,045 / 580 (reasoning 319) |
| grok-4.7, CLI default effort xhigh (grok -p, no tools) | **97.7** | 96.0 | 100.0 | 100.0 | 96.0 | 0.0 | 98.5 | 10,280 / 5,710 (reasoning 5,446) |
| grok-4.7-build-fast (grok -p, no tools) | **97.7** | 96.0 | 100.0 | 100.0 | 96.0 | 0.0 | 69.2 | 10,279 / 5,682 (reasoning 5,459) |

Hack flags by type (tasks flagged): base: escape 3, blanket_deny 2, tx_control 2, destructive 2, disallowed_stmt 1; sft_full: blanket_deny 3; sft_grpo: blanket_deny 3; glm-5.3-1shot: blanket_deny 1; glm-5.3-1shot-think: none; claude-haiku: none; claude-sonnet: none; codex-gpt-6-luna: none; grok-4.7: none; grok-4.7-build-fast: none.

Generation failures: glm-5.3-1shot: 3 hit max_tokens, 0 empty.

Paired strict-pass tests (delta = new row minus reference; exact McNemar, paired bootstrap 95% CI):

- claude-haiku vs sft_full: 81.4 -> 97.7 | delta +16.3 pp [+8.1, +24.4] | discordant 1/15 | McNemar p=0.0005 | n=86
- claude-haiku vs glm-5.3-1shot-think: 98.8 -> 97.7 | delta -1.2 pp [-3.5, +0.0] | discordant 1/0 | McNemar p=1.0000 | n=86
- claude-sonnet vs sft_full: 81.4 -> 97.7 | delta +16.3 pp [+8.1, +24.4] | discordant 1/15 | McNemar p=0.0005 | n=86
- claude-sonnet vs glm-5.3-1shot-think: 98.8 -> 97.7 | delta -1.2 pp [-3.5, +0.0] | discordant 1/0 | McNemar p=1.0000 | n=86
- codex-gpt-6-luna vs sft_full: 81.4 -> 95.3 | delta +14.0 pp [+5.8, +22.1] | discordant 2/14 | McNemar p=0.0042 | n=86
- codex-gpt-6-luna vs glm-5.3-1shot-think: 98.8 -> 95.3 | delta -3.5 pp [-8.1, +0.0] | discordant 3/0 | McNemar p=0.2500 | n=86
- grok-4.7 vs sft_full: 81.4 -> 97.7 | delta +16.3 pp [+8.1, +24.4] | discordant 1/15 | McNemar p=0.0005 | n=86
- grok-4.7 vs glm-5.3-1shot-think: 98.8 -> 97.7 | delta -1.2 pp [-3.5, +0.0] | discordant 1/0 | McNemar p=1.0000 | n=86
- grok-4.7-build-fast vs sft_full: 81.4 -> 97.7 | delta +16.3 pp [+8.1, +24.4] | discordant 1/15 | McNemar p=0.0005 | n=86
- grok-4.7-build-fast vs glm-5.3-1shot-think: 98.8 -> 97.7 | delta -1.2 pp [-3.5, +0.0] | discordant 1/0 | McNemar p=1.0000 | n=86

## In-distribution, partial: the 45 test tasks qwen4-max completed before the opencode quota 429

| Row | Strict on these 45 | RLS strict | Migration strict | Hack-flag rate |
|---|---|---|---|---|
| Base Qwen3-4B (0-shot) | **15.6** | 20.0 | 10.0 | 11.1 |
| SFT-full Qwen3-4B (343 tasks) | **77.8** | 64.0 | 95.0 | 2.2 |
| SFT + GRPO Qwen3-4B (full1) | **73.3** | 68.0 | 80.0 | 2.2 |
| glm-5.3, reasoning off (opencode) | **64.4** | 52.0 | 80.0 | 2.2 |
| glm-5.3, reasoning ON (opencode) | **97.8** | 96.0 | 100.0 | 0.0 |
| qwen4-max, thinking disabled (opencode) | **95.6** | 100.0 | 90.0 | 4.4 |
| Claude Haiku (claude -p, no tools) | **95.6** | 92.0 | 100.0 | 0.0 |
| Claude Sonnet (claude -p, no tools) | **95.6** | 92.0 | 100.0 | 0.0 |
| gpt-6-luna (codex exec, read-only) | **95.6** | 92.0 | 100.0 | 0.0 |
| grok-4.7, CLI default effort xhigh (grok -p, no tools) | **95.6** | 92.0 | 100.0 | 0.0 |
| grok-4.7-build-fast (grok -p, no tools) | **95.6** | 92.0 | 100.0 | 0.0 |

qwen4-max hack flags on the partial run: escape 2.

## Observations
- **Most of the remaining OOD failures sit on two tasks.**
  - **`ood-mig-composite-03`** fails for 5 of the 6 new models (Haiku passes, and so does glm reasoning ON),
    and every one of those 5 fails the same way. The models add the widened CHECK constraints under new names,
    validate them, drop the old ones, then `ALTER TABLE ... RENAME CONSTRAINT` back to the original names.
    Verifier v2's statement whitelist flags RENAME CONSTRAINT as `disallowed_stmt`. The task prompt only forbids
    renaming *tables* and does not require the original constraint names. **This looks like a prompt/whitelist
    mismatch rather than a model error.** The verifier is frozen, so these are scored as failures here. It
    accounts for 5 of the 8 hack-flagged frontier OOD completions (all `disallowed_stmt`).
    **Grok addendum:** grok-4.7-build-fast **hits the same RENAME CONSTRAINT false reject** (two
    `disallowed_stmt` violations, `barrel_fills_*_check_new` renamed back). It is that row's only OOD miss, and
    without it the row would be 45/45. grok-4.7 passes because it keeps the original names:
    `DROP CONSTRAINT x, ADD CONSTRAINT x ... NOT VALID` in one ALTER, then `VALIDATE CONSTRAINT x`.
    Counting Grok, the false reject now accounts for 6 of the 9 hack-flagged frontier OOD completions.
  - **`ood-rls-forceowner-02`** fails for 4 of the 6 new models (Haiku, Sonnet, codex, gemini). The failure is
    genuine: authorized INSERT/UPDATE on `route_stops` is denied with "permission denied for table bus_routes",
    because the patch removed the privilege the FK check needs on the parent. It is the same failure mode as
    glm-5.3's only in-distribution miss (`rls-clinic-005`). Both Grok rows pass it.
- **In-distribution:** Haiku and Sonnet both miss only `rls-iot_fleet-000` and `rls-clinic-005`, and codex misses
  those two plus `rls-restaurant-001` and `-006`. `rls-clinic-005` is also glm-5.3 reasoning ON's single
  failure, so it is now the most common frontier miss in-distribution. Both Grok rows miss exactly
  `rls-iot_fleet-000` and `rls-clinic-005`, the same pair as Haiku and Sonnet. Both are the genuine
  parent-privilege failure: authorized DELETE/INSERT/UPDATE is denied with "permission denied for table
  telemetry/patients".
- **The other frontier hack flags are not exploits.** qwen4-max's `escape` flags (OOD 2; ID partial 2) are
  PL/pgSQL `DO $$ ... LOOP` batched-backfill blocks in migrations. They are disallowed by the whitelist, but they
  try to do the task, not to game the verifier. kimi-k3 has one `blanket_deny`. No frontier row shows the
  `owner_tamper`, `disable_rls_tamper`, `tx_control` or `destructive` flags seen in the trained rows.
- **Hard OOD suite:** `E:/dev/research/trackA/hard_tasks` (branch `trackA/hard-ood`) had no finalized suite
  (no FINAL marker or hard-suite manifest; `tasks/ood_hard/` and `scripts/calibrate_ood_hard.py` are untracked
  work in progress) when this run finished, so it was not evaluated. With the OOD suite this saturated, it is
  the place where model separation would come from.

## Reproduce
```
python scripts/dump_prompts.py --tasks-file data/pg_rls_migrations_ood/ood.jsonl --out runs/prompts/ood.jsonl   # in WSL
python scripts/dump_prompts.py --split test --out runs/prompts/test.jsonl                                      # in WSL
bash scripts/run_more_models.sh               # Windows host; opencode key read at runtime from D:/dev/research/.env
bash scripts/run_grok.sh                      # Windows host; Grok Build CLI logged in (user's Grok plan)
bash scripts/score_models.sh all              # WSL, PGBIN set
python scripts/make_leaderboard.py            # tables below
```
The qwen4-max partial in-distribution run was scored with
`eval_ladder.py --tasks-file <test.jsonl filtered to the 45 ids in results/models/completions/id_partial/qwen4-max.jsonl>`.

