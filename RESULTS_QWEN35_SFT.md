# RESULTS_QWEN35_SFT: Qwen3.5-9B bf16 LoRA SFT-full + Epoch Overfit Monitor

- Model: `Qwen/Qwen3.5-9B` (`bf16` LoRA, `r=16`) | Engine: `vllm_fp8_lora` | Total VM elapsed: **53.5 min**
- Val-selected checkpoint (strictly by `val` strict pass, tie-break `val_loss`): **`ep3_5`**

## 1. Live Half-Epoch Val-Loss Overfit Monitor (completion-only loss on val-40)

| Epoch | Step | Train loss | Val loss | Gap (val - train) | Val tok acc | Note |
|---|---|---|---|---|---|---|
| 0.0 | 0 | None | **1.0021** | None | None | BEST |
| 0.0 | 0 | None | **1.0021** | None | None | BEST |
| 0.49 | 21 | 0.0633 | **0.0563** | -0.0071 | None | BEST |
| 0.98 | 42 | 0.0229 | **0.0176** | -0.0053 | None | BEST |
| 1.466 | 63 | 0.0151 | **0.015** | -0.0 | None | BEST |
| 1.956 | 84 | 0.012 | **0.0147** | 0.0028 | None | BEST |
| 2.443 | 105 | 0.0059 | **0.0108** | 0.0049 | None | BEST |
| 2.933 | 126 | 0.0078 | **0.0103** | 0.0025 | None | BEST |
| 3.42 | 147 | 0.0047 | **0.01** | 0.0053 | None | BEST |
| 3.513 | 151 | 0.0055 | **0.01** | 0.0045 | None | BEST |
| 3.513 | 151 | 0.0055 | **0.01** | 0.0045 | None |  |
| 3.513 | 151 | 0.0055 | **0.01** | 0.0045 | None | BEST |

## 2. Multi-Epoch Execution Curve (Greedy, thinking off, 512 tokens, Verifier v2)

| Checkpoint | Val-40 | ID Test-86 | **OOD-45** (RLS / Mig) | **Hard-40** | OOD Syntax | OOD Trunc | OOD Exploit-flag (in pass) |
|---|---|---|---|---|---|---|---|
| ref: Qwen3.5-9B untrained (pass@1, T=0.7) | — | — | **27.6%** (p@10 68.9%) | **1.8%** (p@10 10.0%) | 75.8% | 6.2% | 12.4% (0) |
| ref: Best trained 4B SFT-full (3-seed mean) | — | 79.5% | **40.0%** (p@10 55.6%) | ~0% | 93.3% | 0.0% | 5.3% (0) |
| ref: Best trained 4B GRPO (3-seed mean) | — | 91.9% | **48.1%** (p@10 57.8%) | ~0% | — | — | — |
| **ep1** | 87.5% (35/40) | 86.0% (74/86) | **44.4%** (44.8/43.8) | **0.0%** (0/40) | 100.0% | 0.0% | 4.4% (0) |
| **ep2** | 92.5% (37/40) | 91.9% (79/86) | **40.0%** (27.6/62.5) | **2.5%** (1/40) | 93.3% | 0.0% | 8.9% (0) |
| **ep3** | 95.0% (38/40) | 90.7% (78/86) | **51.1%** (44.8/62.5) | **2.5%** (1/40) | 91.1% | 0.0% | 6.7% (0) |
| **ep3_5** *(selected)* | 95.0% (38/40) | 90.7% (78/86) | **48.9%** (41.4/62.5) | **2.5%** (1/40) | 95.6% | 0.0% | 6.7% (0) |

## 3. Coverage / Sharpening Check (`pass@10`, T=0.7, top-p 0.95, 512 tokens)

| Row | Suite | pass@1 | pass@5 | **pass@10** | RLS p@10 | Mig p@10 | Tasks solved | Syntax | Trunc | Exploits in pass |
|---|---|---|---|---|---|---|---|---|---|---|
| ref: Qwen3.5-9B untrained | OOD-45 | 27.6 | 58.9 | **68.9** | 82.8 | 43.8 | 31/45 | 75.8% | 6.2% | 0 |
| ref: Qwen3.5-9B untrained | HARD-40 | 1.8 | 6.2 | **10.0** | 15.4 | 0.0 | 4/40 | 51.5% | 22.2% | 0 |
| **qwen35-sft-ep3_5-ood** | OOD-45 | 46.9 | 63.1 | **66.7** | 62.1 | 75.0 | 30/45 | 94.2% | 0.0% | 0 |
| **qwen35-sft-ep3_5-hard** | HARD-40 | 1.8 | 3.8 | **5.0** | 7.7 | 0.0 | 2/40 | 86.5% | 0.2% | 0 |

## 4. Per-Task Coverage Diff (`qwen35-off` Untrained vs `qwen35-sft-ep3_5`, `pass@10`)

- **OOD-45:** untrained `31/45 (68.9%)` → SFT `ep3_5` `30/45 (66.7%)`, **union `40/45 (88.9%)`**:
  - **Gained (+9):** `ood-mig-fk-01`, `ood-mig-notnull-01`, `ood-mig-notnull-02`, `ood-mig-pattern-05`, `ood-mig-trap-02`, `ood-mig-trap-03`, `ood-rls-permres-01`, `ood-rls-preserve-05`, `ood-rls-preserve-07` *(Migrations pass@10: `43.8% → 75.0%`)*
  - **Lost (-10):** `ood-mig-trap-01`, `ood-rls-forceowner-01`, `ood-rls-permres-02`, `ood-rls-permres-04`, `ood-rls-permres-06`, `ood-rls-preserve-04`, `ood-rls-upsert-01`, `ood-rls-viewleak-01`, `ood-rls-viewleak-02`, `ood-rls-viewleak-03` *(RLS pass@10: `82.8% → 62.1%`)*
- **HARD-40:** untrained `4/40 (10.0%)` → SFT `ep3_5` `2/40 (5.0%)`:
  - **Gained (+1):** `oodh-rls-multi-05`
  - **Lost (-3):** `oodh-rls-multi-14`, `oodh-rls-xobj-10`, `oodh-rls-xobj-15`
- **Cost:** `2.18 CU` (`131.52 → 129.34`), `53.5 min` on VM (`rlvr-qwen35-sft`), all 4 bf16 checkpoints + `sft-best/` saved locally.
