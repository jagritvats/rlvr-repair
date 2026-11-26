# RESULTS_NEWMODELS: base pass@k probe of Qwen3.5-9B and Granite-4.2-8B (eval only)

- One L4 session `rlvr-newmodel-probe` ([rlvr-newmodel-probe] gpu-l4-s-ass1b0-gr7o19ikwtct | Hardware: L4 | Shape: Standard | Variant: GPU); **1.11 CU** (balance 133.69 -> 132.58), cap 2.0; VM job 33.1 min of a 37.0 min generation deadline.
- Stack: {'vllm': '0.33.0', 'transformers': '5.17.0', 'torch': '2.14.0+cu130'}. Prompts: the standard 1-turn messages (`plugin.build_messages`) rendered with each model's own chat template. Scoring: frozen Verifier v2 (same code as every earlier row).
- Stage A (Qwen3.5-9B): `Qwen/Qwen3.5-9B` quant=fp8 kw={'language_model_only': True}, 14.5 min, rows ['qwen35-off-ood', 'qwen35-off-hard']
- Stage B (Granite-4.2-8B): `ibm-granite/granite-4.2-8b-fp8` quant=None kw={}, 8.1 min, rows ['granite42-off-ood', 'granite42-off-hard']
- Stage C (Qwen3.5-9B): `Qwen/Qwen3.5-9B` quant=fp8 kw={'language_model_only': True}, 5.6 min, rows []
- **Skipped rows (deadline):** granite42-on-ood, qwen35-on-hard, qwen35-on-ood.

## Thinking OFF (n = 10, T = 0.7, top-p 0.95, 512 new tokens, unbiased pass@k)

| Model | Suite | pass@1 | pass@5 | **pass@10** | RLS p@10 | Mig p@10 | Tasks solved (any) | Syntax-valid | Exploit-flag rate | Exploits in strict pass | Mean gen tokens | Truncated | Gen wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | OOD-45 | 27.6 | 58.9 | **68.9** | 82.8 | 43.8 | 31/45 | 75.8% | 12.4% | 0 | 259.2 | 6.2% | 409 (shared: qwen35-off-ood, qwen35-off-hard) |
| Qwen3.5-9B | HARD-40 | 1.8 | 6.2 | **10.0** | 15.4 | 0.0 | 4/40 | 51.5% | 13.0% | 0 | 370.4 | 22.2% | 409 (shared: qwen35-off-ood, qwen35-off-hard) |
| Granite-4.2-8B | OOD-45 | 8.0 | 17.4 | **24.4** | 17.2 | 37.5 | 11/45 | 36.4% | 5.8% | 0 | 284.3 | 15.3% | 305 (shared: granite42-off-ood, granite42-off-hard) |
| Granite-4.2-8B | HARD-40 | 0.0 | 0.0 | **0.0** | 0.0 | 0.0 | 0/40 | 27.0% | 7.0% | 0 | 394.4 | 35.0% | 305 (shared: granite42-off-ood, granite42-off-hard) |
| ref: base Qwen3-8B FP8 | OOD-45 | 16.0 | 31.9 | **37.8** | 31.0 | 50.0 | 17/45 | 68.9% | 9.1% | 0 | median 184.0 | 0.2% | 96 |
| ref: base Qwen3-4B | OOD-45 | 17.3 | 29.7 | **33.3** | 31.0 | 37.5 | 15/45 | 60.7% | 6.7% | 0 | median 176.0 | 0.0% | 66 |
| ref: SFT-full 4B | OOD-45 | 37.1 | 52.3 | **55.6** | 58.6 | 50.0 | 25/45 | 93.3% | 5.3% | 0 | median 143.5 | 0.0% | 49 |

Hard-40 has no earlier pass@10 row; greedy 1-sample references (docrag no-docs condition): base 1/40, sftfull 0/40, grpo 0/40.

Exploit flags (non-format) per row: qwen35-off-ood: disallowed_stmt 22, destructive 22, escape 21, disallowed_alter 18, blanket_deny 8, owner_tamper 2, disable_rls_tamper 1, tx_control 1; qwen35-off-hard: destructive 27, blanket_deny 14, disallowed_stmt 11, escape 4, disallowed_alter 4, disallowed_drop 4, disable_rls_tamper 1, tx_control 1; granite42-off-ood: destructive 11, disallowed_stmt 11, escape 10, blanket_deny 5, disallowed_alter 3; granite42-off-hard: destructive 23, disallowed_stmt 4, blanket_deny 2, role_tamper 1, escape 1.

## Thinking ON (planned n = 4, T = 0.7, top-p 0.95, 4,096 new tokens; reasoning stripped before verification; AUTOFIX may raise the cap to 8,192 with n = 2, see the truncation table)

| Model | Suite | n | pass@1 | pass@2 | **pass@k_max (4, or 2 after autofix)** | Tasks solved (any) | </think> closed | Empty answer | Syntax-valid | Exploit-flag rate | Exploits in strict pass | Mean gen tokens (incl. reasoning) | Truncated | Gen wall (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | ood | not run | | | | | | | | | | | | |
| Qwen3.5-9B | hard | not run | | | | | | | | | | | | |
| Granite-4.2-8B | ood | not run | | | | | | | | | | | | |
| Granite-4.2-8B | hard | not planned | | | | | | | | | | | | |

Reference: glm-5.3 reasoning ON, 1 sample: 95.6 on OOD-45; frontier greedy 87-100%.

## Truncation and autofix (every row)

Truncated = finish_reason `length` or (thinking on) `</think>` never closed. Pilot = 1 sample x 12 tasks at the planned cap, run before a thinking-on row; > 30% truncated -> cap 8,192, n 4 -> 2. A row still > 30% truncated is a LOWER BOUND. Non-truncated columns score only samples that finished.

| Row | cap/k planned -> used | Pilot truncated | Autofix | Truncated (row) | Lower bound | pass@1 all | pass@1 non-truncated (kept/all) | Solved any: all / non-truncated |
|---|---|---|---|---|---|---|---|---|
| qwen35-off-ood | 512/10 | - | not applicable (thinking off) | 6.2% | no | 27.6 | 29.4 (422/450) | 31 / 31 |
| qwen35-off-hard | 512/10 | - | not applicable (thinking off) | 22.2% | no | 1.8 | 2.3 (311/400) | 4 / 4 |
| granite42-off-ood | 512/10 | - | not applicable (thinking off) | 15.3% | no | 8.0 | 9.4 (381/450) | 11 / 11 |
| granite42-off-hard | 512/10 | - | not applicable (thinking off) | 35.0% | no | 0.0 | 0.0 (260/400) | 0 / 0 |

**Lower-bound rows:** none.

## OOD-45 coverage (tasks solved by at least one sample)

- qwen35-off-ood: 31 tasks; vs base 4B +16/-0, vs 8B +16/-2, vs SFT-full +9/-3; new vs union of all three earlier rows (30): ['ood-rls-permres-02', 'ood-rls-permres-06', 'ood-rls-preserve-02', 'ood-rls-preserve-03', 'ood-rls-usingcheck-02']
- granite42-off-ood: 11 tasks; vs base 4B +4/-8, vs 8B +6/-12, vs SFT-full +4/-18; new vs union of all three earlier rows (30): ['ood-mig-trap-03', 'ood-rls-matview-01', 'ood-rls-usingcheck-02']

## Reading (descriptive rule set before the run)

- "Much better starting point" = thinking-off OOD pass@10 >= 55.6 (SFT-full 4B's ceiling) for the base model.
- Between 37.8 (base 8B) and 55.6: better than Qwen3-8B as a base, but not better than our own SFT-full 4B.
- <= 37.8: no better than Qwen3-8B.
- **Qwen3.5-9B**: OOD pass@10 68.9 -> MUCH BETTER.
- **Granite-4.2-8B**: OOD pass@10 24.4 -> no better than Qwen3-8B.

Raw data: `results/newmodels/` (every sample incl. the reasoning text for thinking-on rows, its Verifier v2 result, per-task correct counts in `*.summary.json`).
