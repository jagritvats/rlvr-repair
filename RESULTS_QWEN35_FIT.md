# RESULTS_QWEN35_FIT: Qwen3.5-9B L4 (22.03 GiB) Training Fit & Speed Probe

- Session: `rlvr-qwen35-fit` (`gpu-l4-s-ass1a1-1czqu8qhouqrr`, Hardware: L4, 22.034 GiB usable VRAM, 12 vCPU)
- Cost: **0.86 CU** (balance `132.38 -> 131.52`, cap `1.0 CU`); VM phase elapsed `18.0 min` (4.3 min apt/pip + concurrent weight prefetch, 13.7 min GPU probing).
- Stack: `torch 2.14.0+cu130`, `vllm 0.33.0`, `transformers 5.17.0`, `trl 1.15.0`, `unsloth 2026.11.11`, `peft 0.22.0`.
- Model: `Qwen/Qwen3.5-9B` (`Qwen3_5ForConditionalGeneration`, 9.41B total params incl. 0.456B vision tower, `Qwen3VLProcessor`, loaded via `FastLanguageModel.from_pretrained`).
- Train split (`pg_rls_migrations`, n=343) under Qwen3.5 tokenizer: median 801 tokens, p95 1,337, max total 1,848 (max prompt 1,476, max completion 449) — 100% fit within `max_seq_len=2560`.

## Sub-probe results

| Sub-probe | Stage | Quant | vLLM | Outcome | Peak Alloc / Res (GiB) | Speed | Extrapolated Full Run | Key finding |
|---|---|---|---|---|---|---|---|---|
| `sft_bf16` | SFT | bf16 | False | **PASS** | **18.24 / 18.45** of 22.03 (+3.59 GiB free) | Step 1: 98.3s; **steady 12.56 s/step** (`1x8=8`) | **SFT-full (150 st): ~34.4 min / ~1.34 CU** | Cleanly fits worst-case longest train tasks; loss `0.517 -> 0.317`, acc `91.1% -> 93.5%`; adapter 116.4 MB reloads cleanly into GRPO. |
| `grpo_bf16_novllm` | GRPO | bf16 | False | **TIGHT / SLOW** (2/3 steps done before 300s cap) | **20.29 / 21.72** of 22.03 (+0.31 GiB free) | Step 1: 133.1s; **step 2: 78.6s** (8 comp/step) | **200 st x 32 comp: ~17.5 hrs / ~40.7 CU** (16 comp/st x 100 st: ~4.4 hrs / ~10 CU) | Runs with real PG16 verifier (`reward_std=0.37/0.14`, `frac_zero_std=0`), but triggers CUDA allocator OOM retries every step and falls back to reference PyTorch `causal_conv1d`. |
| `grpo_bf16_vllm` | GRPO | bf16 | True | **NO-GO (VRAM)** | Weights alone 17.68 GiB -> **0.0 GiB KV cache** | Killed at 264s during CUDA graph capture | — | Unsloth disabled vLLM standby (multimodal warning) and clamped `max_model_len` to **256 tokens** (cannot hold our 600–1,476 token prompts). |
| `grpo_fp8_vllm` | GRPO | fp8 | True | **SKIPPED** (deadline) | — | — | — | Needs ~0.4 CU follow-up if we want online GRPO on 1x L4. |

## Model inspection
- Language linear leaf names: `['down_proj', 'gate_proj', 'in_proj_a', 'in_proj_b', 'in_proj_qkv', 'in_proj_z', 'k_proj', 'o_proj', 'out_proj', 'q_proj', 'up_proj', 'v_proj']`.
- Standard `LORA_TARGETS` (`q/k/v/o/gate/up/down_proj`) attached 29.1M trainable params (`r=16`, 0.31% of 9.44B) across the 8 full-attention + 32 MLP layers; the 24 Gated DeltaNet layers expose `in_proj_qkv, in_proj_z, in_proj_b, in_proj_a, out_proj`.

## Practical takeaway for campaign planning
1. **SFT-full in pure bf16 LoRA is ready right now on 1x L4:** ~34 min / **~1.34 CU** (+ ~10 min eval -> **~1.8 CU** total), 3.6 GiB VRAM headroom, zero quantization compromises.
2. **Online bf16 GRPO on 1x L4 is NOT practical:** with vLLM it has 0 GB KV cache (`max_model_len=256`); without vLLM it is pinned at 21.72/22.03 GiB with allocator retries and ~79s per 8 completions.
3. **Viable paths for RL after SFT-full on 1x L4:**
   - **Test FP8 online GRPO** (`load_in_fp8=True` + vLLM; weights drop to ~10.3 GiB leaving ~11.7 GiB free — ~0.4 CU quick check), **OR**
   - **Decoupled / batched-rollout RL (iterative ReST / rejection-sampling SFT, or offline-rollout GRPO/DPO):** generate rollouts in vLLM FP8 (already proven at ~0.48s/completion with 120k KV tokens in `RESULTS_NEWMODELS.md`), verify on CPU with Verifier v2, exit vLLM, then run bf16 LoRA update (proven at 12.56s/step, 18.45 GiB peak).

Raw logs & JSON: `results/qwen35_fit/`.
