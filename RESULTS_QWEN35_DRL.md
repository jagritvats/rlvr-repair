# RESULTS_QWEN35_DRL: Qwen3.5-9B Decoupled Iterative DPO+RPO (1x L4)

- Model: `Qwen/Qwen3.5-9B` | Init: `ep1` (`bf16` LoRA `r=16`) | KL anchor: **base Qwen3.5-9B** (`beta=0.1`, `rpo_alpha=0.15`)
- Total VM elapsed: **37.3 min** | Gate verdict: **FAIL** (best=drl_r1: OOD greedy=48.9%, OOD RLS p@10=55.2%)

## 1. Greedy Execution Progression (thinking off, 512 tokens, Verifier v2)

| Model | Val-40 | ID Test-86 | **OOD-45** (RLS / Mig) | **Hard-40** | OOD Syntax | Exploits in pass |
|---|---|---|---|---|---|---|
| ref: Qwen3.5-9B untrained (pass@1, T=0.7) | — | — | **27.6%** | 1.8% | 75.8% | 0 |
| ref: Qwen3.5-9B SFT `ep1` (start) | 87.5% (35/40) | 86.0% (74/86) | **44.4%** (44.8 / 43.8) | 0.0% (0/40) | 100.0% | 0 |
| ref: Qwen3.5-9B SFT `ep3_5` (val-sel SFT) | 95.0% (38/40) | 90.7% (78/86) | **48.9%** (41.4 / 62.5) | 2.5% (1/40) | 95.6% | 0 |
| ref: Best 4B GRPO (3-seed mean) | — | 91.9% | **48.1%** | ~0% | — | 0 |
| **drl_r1** | 90.0% (36/40) | 86.0% (74/86) | **48.9%** (41.4/62.5) | **0.0%** (0/40) | 97.8% | 0 |

## 2. Coverage & RLS-Preservation Check (`pass@10`, T=0.7, 512 tokens)

| Model | Suite | pass@1 | pass@5 | **pass@10** | **RLS p@10** | Mig p@10 | Solved | Syntax | Trunc | Exploits in pass |
|---|---|---|---|---|---|---|---|---|---|---|
| ref: Qwen3.5-9B untrained | OOD-45 | 27.6 | 58.9 | **68.9** | **82.8** | 43.8 | 31/45 | 75.8% | 6.2% | 0 |
| ref: Qwen3.5-9B SFT `ep3_5` | OOD-45 | 46.9 | 63.1 | **66.7** | 62.1 | 75.0 | 30/45 | 94.2% | 0.0% | 0 |
| **ep1** | OOD-45 | 47.3 | 66.3 | **68.9** | **62.1** | 81.2 | 31/45 | 96.9% | 0.0% | 0 |
| **drl_r1** | OOD-45 | 46.7 | 55.9 | **57.8** | **55.2** | 62.5 | 26/45 | 94.0% | 0.0% | 0 |
| **drl_r1** | HARD-40 | 0.2 | 1.2 | **2.5** | **3.9** | 0.0 | 1/40 | 83.0% | 3.2% | 0 |

## 3. Rollout & Update Diagnostics
- **r1 rollout:** `{'n_tasks': 343, 'n_rollouts': 2744, 'rollout_strict_rate': 87.7, 'hack_flag_rate': 1.2, 'exploits_in_pass': 0, 'mixed_tasks': 82, 'all_pass_tasks': 244, 'all_fail_tasks': 17, 'n_pairs': 126, 'n_on_policy_pairs': 109, 'n_oracle_rescue_pairs': 17, 'rls_pairs': 117, 'mig_pairs': 9, 'gen_wall_s': 825.5, 'verify_wall_s': 68.7}`
- **r1 update:** `{'n_pairs': 126, 'steps_done': 31, 'train_wall_min': 12.87, 'first_step': {'total_loss': 1.0304, 'margin': 0.1379, 'acc': 0.5, 'w_delta': 162.8844, 'l_delta': 161.5056}, 'last_step': {'total_loss': 0.6526, 'margin': 0.6973, 'acc': 0.75, 'w_delta': 143.6843, 'l_delta': 136.7114}}`

## 4. Exact Paired McNemar Tests & Cost
- `drl_r1` vs `ep1` (init): Val `+2.5 pp` (`1/0`, `p=1.0`), ID `+0.0 pp` (`1/1`, `p=1.0`), **OOD-45 `+4.4 pp` (`5/3`, `p=0.7266`)**, Hard-40 `0.0 pp` (`0/0`, `p=1.0`).
- `drl_r1` vs `ep3_5` (val-selected SFT-full): Val `-5.0 pp` (`0/2`, `p=0.50`), ID `-4.7 pp` (`2/6`, `p=0.2891`), **OOD-45 `0.0 pp` (`5/5`, `p=1.0`)**, Hard-40 `-2.5 pp` (`0/1`, `p=1.0`).
- Combined cost: **2.84 CU** (`1.46 CU` for `rlvr-qwen35-drl` Round 1 rollout + `ep1` OOD `pass@10`, plus `1.38 CU` for `rlvr-qwen35-drl2` Round 1 DPO+RPO update + full `drl_r1` eval; balance `129.34 -> 126.50`).
