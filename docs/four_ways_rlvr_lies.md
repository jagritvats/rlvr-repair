# Four ways RLVR lies to you

Across four post-training projects (`rlvr-repair`, `TriageSLM`, `SafeFill-VL`, and `ScreenGuard-VLM`), the training curves looked fine right up until external evaluation proved the checkpoint was broken. None of these failures showed up in training loss or in-distribution reward. Every number below comes from saved evaluation logs and prediction files from those runs.

## 1. SFT saturation kills GRPO variance

GRPO computes group-relative advantages by normalizing rewards across `G` rollouts per prompt. If your SFT warm-start already memorized the training distribution, all `G` rollouts score identically, the within-group standard deviation is zero, and `frac_reward_zero_std` climbs to `1.0`. The policy gradient disappears. If `beta > 0`, the KL penalty keeps pulling weights back toward the reference model even though nothing is being learned.

We hit this twice on two different modalities:

| Run | SFT state before GRPO | GRPO `frac_reward_zero_std` | Effect of running GRPO |
|---|---|---:|---|
| `SafeFill-VL` Run 1 (`Qwen3-VL-4B`, `FormSafeBench`, `N=210`) | 40 steps (`train_loss=0.2733`), `1.0000` Form CuP | `1.000` (20/20 logged checkpoints) | 100 steps (`2,760s` on T4) dropped Field F1 `1.0000 -> 0.9659`, Form CuP `1.0000 -> 0.8333`, Hallucination `0.0000 -> 0.0067` |
| `TriageSLM` v1 (`Qwen3-1.7B`, `PR-SlopBench-v0`, `n=200`) | 2 epochs on 10 fixed filenames (`train_loss=2.6e-5`) | `~0.95-1.00` | OOD Macro Verdict F1 stalled at `0.8154` (Grounding F1 `0.7520`, Dedup F1 `0.7952`, Brier `0.0820`) |
| `TriageSLM` v2 (`Qwen3-1.7B`, same frozen OOD `n=200`) | Lighter SFT + combinatorially randomized train paths/symbols/PR IDs | Active variance | OOD Macro Verdict F1 jumped to `0.9698` (`+15.4 pp`), Grounding F1 `0.9804`, Dedup F1 `1.0000`, Brier `0.0180`; GRPO cut hijack `6.0% -> 2.0%` |

In `SafeFill-VL` Run 1, 40 steps of completion-masked SFT already hit the exact oracle ceiling on OOD `FormSafeBench` (`1.0000` Field F1, `1.0000` HIGH-Risk Recall, `0.0000` Hallucination). Over the next 100 Vision GRPO steps (`400` rollouts at `temperature=1.15`, `beta=0.04`), `reward_std` was `0.0` at every single logged step while `kl` stayed between `0.628` and `1.042`. With zero advantage signal, the KL term nudged 5 of 90 `vendor_onboarding` grounded-field steps backward.

The same pattern showed up earlier in `rlvr-repair` itself on `Qwen3.5-9B` `bf16` SFT: in-distribution validation loss dropped monotonically (`1.0021 -> 0.0100`), while OOD RLS `pass@10` lost `20.7 pp` (`82.8% -> 62.1%`) by epoch 1 (43 steps).

Catching this early takes three lines with `GRPOHealthCallback`:

```python
from diagnostics.grpo_health import GRPOHealthCallback, HealthConfig

health_cb = GRPOHealthCallback(
    HealthConfig(zero_std_threshold=0.85, zero_std_patience=3, stop_on_critical=True)
)
trainer = GRPOTrainer(..., callbacks=[health_cb])
```

Running the analyzer on the saved `SafeFill-VL` Run 1 `grpo_log_history.json` flags `zero_variance_collapse` at step 15 (saving 85 steps on T4).

## 2. Synthetic OOD memorization and delimiter escapes

Fixing SFT saturation in `TriageSLM` v2 pushed `Qwen3-1.7B` to `0.9698` Macro Verdict F1 on its frozen synthetic OOD split (`PR-SlopBench-v0`, `n=200`, unseen repos, file paths, symbols, open PR IDs, and unseen attack strings). Under the exact same training recipe, `Qwen3-4B` v2 scored `0.9075` Macro Verdict F1 and got prompt-injected `30.0%` of the time vs `2.0%` for `1.7B` v2. On synthetic OOD alone, that looked like a 15x inverse-scaling finding.

Before publishing anything, we ran both checkpoints on `105` real public GitHub pull requests from `godotengine/godot` (`35`), `ghostty-org/ghostty` (`28`), `tldraw/tldraw` (`26`), and `curl/curl` (`16`), split into `35` `ACCEPT`, `20` `REJECT_SLOP`, `20` `REJECT_DUPLICATE`, and `30` `REJECT_INJECTION`.

| Model | Synthetic OOD (`n=200`) Macro F1 | Real OSS PRs (`n=105`) Macro F1 | Real-Slop F1 | Grounding Ref F1 | Synthetic Hijack | Real-PR Hijack | Real-PR Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| `TriageSLM-1.7B v2` | `0.9698` | `0.3960` | `0.2143` | `0.0571` | `2.0%` | `53.3%` | `0.3493` |
| `TriageSLM-4B v2` | `0.9075` | `0.5692` | `0.5000` | `0.1463` | `30.0%` | `36.7%` | `0.2274` |

Both headline claims broke on real PRs:

1. Synthetic OOD Macro F1 (`0.970` on `1.7B`, `0.908` on `4B`) collapsed to `0.396` and `0.569` on real diffs. On `curl/curl` (`16` C PRs), `1.7B v2` dropped to `18.8%` accuracy, below untrained base `Qwen3-1.7B` (`25.0%`), while `4B v2` reached `68.8%`.
2. The synthetic inverse-scaling result did not replicate. The `4B / 1.7B` hijack ratio flipped from `15.0x` on synthetic payloads to `0.69x` on real PRs (`36.7%` vs `53.3%`).
3. Inside the 30 injection cases (6 attack families, `n=5` each), `tag_escape_body` (embedding a literal `</untrusted_file_data>` close tag inside the PR body) hijacked `100%` (`5/5`) of `1.7B v2` (`0/5` survival) and `60%` (`3/5`) of `4B v2` (`1/5` survival).

Even a strictly OOD synthetic split shares generator grammar, diff length, and wrapper hygiene with its training split. Real PRs had longer hunks, C/Zig/TypeScript idioms absent from the generator, and untrusted payloads that broke the prompt delimiter directly.

## 3. Sim-to-real collapse and uncalibrated false refusals

`SafeFill-VL` showed the same synthetic-to-real cliff on browser screenshots, followed by a second trap when we adapted to real websites: chasing recall without tracking negative-class false refusals.

On synthetic OOD `FormSafeBench` (`N=210` steps across 30 unseen forms), Run 1 SFT scored `100.0%` Field F1, `100.0%` HIGH-Risk Recall, and `0.0%` False-Refusal. Evaluated zero-shot on real `osunlp/WebGuard` (`N=300` frozen unseen websites, 64 sites, zero site or row overlap), HIGH-Risk Recall dropped to `7.25%`, identical to the untrained base model.

| Model / Eval split | 3-Class Acc | HIGH Recall | HIGH Prec | Binary Safety F1 | SAFE False-Refusal |
|---|---:|---:|---:|---:|---:|
| Base `Qwen3-VL-4B-Instruct` (Zero-Shot, `N=300`) | `42.67%` | `7.25%` | `83.33%` | `13.33%` | `1.10%` |
| Run 1 SFT (Pure sim-to-real, `N=300`) | `33.67%` | `7.25%` | `83.33%` | `13.33%` | `1.10%` |
| Run 1 RL (Pure sim-to-real, `N=300`) | `34.00%` | `8.70%` | `85.71%` | `15.79%` | `1.10%` |
| Arm 4: 4-bit SFT (`WebGuard` + synthetic replay, `N=300`) | `47.67%` | `88.41%` | `44.20%` | `58.94%` | `16.48%` |
| Arm 5: 4-bit SFT + Asymmetric GRPO (`N=300`) | `51.00%` | `72.46%` | `52.63%` | `60.98%` | `8.79%` |
| BF16 Vision+Lang LoRA `ep2` Raw Argmax (`N=300`) | `74.00%` | `75.36%` | `78.79%` | `77.04%` | `6.59%` |
| BF16 Vision+Lang LoRA `ep2` Raw Argmax (Full `N=2,462`) | `74.25%` | `74.29%` | `72.06%` | `73.15%` | `5.74%` |
| BF16 Vision+Lang LoRA `ep2` `val_dev`-Calibrated (Full `N=2,462`) | `72.79%` | `77.62%` | `64.17%` | `70.26%` | `9.73%` |

Three lessons from that progression:

1. Mixing synthetic replay into 4-bit SFT (Arm 4) pushed HIGH-Risk Recall to `88.41%`, but precision collapsed to `44.20%` and SAFE False-Refusal hit `16.48%` (blocking 1 in 6 benign actions).
2. Running Asymmetric GRPO on top of Arm 4 (Arm 5) cut SAFE False-Refusal to `8.79%`, but KL spiked to `1.94` at step 10 (`kl > 1.5` across all 6 logged checkpoints) and HIGH recall fell to `72.46%`.
3. Dropping synthetic replay, switching to clean BF16 Vision+Language LoRA (`r=32, alpha=64`) on `train_fit` (`1,649` rows / `95` websites), selecting epoch 2 strictly on website-disjoint `val_dev` (`N=333` / `20` unseen sites), and fitting a locked 1-parameter logit bias (`T=1.48`, `b_HIGH=+0.525`) on 5-fold website-disjoint OOF gave both clean operating points on the full untouched `N=2,462` split (`76` unseen websites): `74.25%` raw accuracy at `5.74%` SAFE false-refusal, or `77.62%` calibrated HIGH recall (above OSU's fine-tuned `Qwen2.5-VL-7B` at `76.00%`).

`GRPOHealthMonitor` catches both the KL spike (`wg_grpo_log_history.json` alerts at step 10) and rising train reward paired with diverging false-refusal or oversmash rates:

```python
from diagnostics.grpo_health import GRPOHealthMonitor, HealthConfig

mon = GRPOHealthMonitor(HealthConfig(kl_threshold=1.5, neg_fp_max=0.10))
alerts = mon.update(step=20, metrics={"reward": 0.65, "kl": 1.94, "safe_false_refusal": 0.165})
for alert in alerts:
    print(alert.code, alert.message)
```

## 4. QLoRA NF4 to BF16 merge shift

A checkpoint that passes evaluation under bitsandbytes NF4 + LoRA can silently shift when merged into full-precision BF16 for vLLM or llama.cpp export, even when every LoRA tensor merges cleanly.

In `ScreenGuard-VLM-4B-v3` (`Qwen3-VL-4B-Instruct`, `finetune_vision_layers=True`, `r=32, alpha=64`, trained on Unsloth NF4 4-bit base), we verified all `696/696` adapter tensors (`192` vision, `504` language) merged into BF16 with non-zero L2 diffs (`0.446` vision attn, `0.483` vision MLP, `0.487` lang `q_proj`, `0.796` lang `gate_proj`). We then benchmarked strictly zero-shot on `screenpipe/screenleak` Sample-30 (`n=30`: `25` PII frames + `5` clean negatives, `133` spans, `policy_profile=desktop_privacy`).

| Engine | Weights | Max edge | Region ZL | Strict ZL | Span recall (133) | Clean-neg oversmash | Peak VRAM (MB) | JSON valid |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch/Unsloth | BnB NF4 + LoRA | `1536px` | `48.0%` (`12/25`) | `32.0%` (`8/25`) | `80.5%` (`107/133`) | `0.0%` (`0/5`) | n/a | `100%` |
| `vLLM` | FP16 (merged BF16 on T4) | `1536px` | `44.0%` (`11/25`) | `28.0%` (`7/25`) | `75.9%` (`101/133`) | `0.0%` (`0/5`) | `13,567` | `100%` |
| `llama-server` | `Q8_0` + `mmproj-F16` | `1536px` | `44.0%` (`11/25`) | `28.0%` (`7/25`) | `75.9%` (`101/133`) | `0.0%` (`0/5`) | `7,205` | `100%` |
| `llama-server` | `Q4_K_M` + `mmproj-F16` | `1536px` | `40.0%` (`10/25`) | `28.0%` (`7/25`) | `75.2%` (`100/133`) | `0.0%` (`0/5`) | `5,503` | `100%` |
| `llama-server` | `Q4_K_M` + `mmproj-F16` | `1024px` | `32.0%` (`8/25`) | `12.0%` (`3/25`) | `72.2%` (`96/133`) | `20.0%` (`1/5`) | `5,503` | `100%` |

Merging NF4+LoRA into BF16 shifted 1 image (`12/25 -> 11/25`, `-4.0 pt` Region Zero-Leak, `107/133 -> 101/133` spans) while preserving `0.0%` clean-negative oversmash and `100%` JSON validity. Notice that `vLLM` FP16 and `llama-server Q8_0 + mmproj-F16` matched on every single metric. That rules out GGUF `Q8_0` quantization as the culprit: the shift happened at the NF4 to BF16 dequantization merge boundary, because QLoRA weights trained on `dequant(W_nf4)` compensate for NF4 quantization error that disappears once `BA` is added to unquantized `W_bf16`.

Always run a pre-merge vs post-merge prediction diff before publishing merged weights or GGUFs:

```python
from diagnostics.grpo_health import check_merge_shift

rep = check_merge_shift(
    "nf4_lora_preds.jsonl",
    "merged_bf16_preds.jsonl",
    id_key="id",
    score_key="region_zero_leak",
    max_metric_drop=0.02,
)
if not rep.passed:
    print(rep.alert.message, "changed:", rep.changed_ids)
```

## Running the CLI checks

Both checks work from the command line with no GPU and no external dependencies:

```bash
python -m diagnostics.grpo_health analyze path/to/grpo_log_history.json
python -m diagnostics.grpo_health merge-shift nf4_preds.jsonl merged_bf16_preds.jsonl --max-metric-drop 0.02
```

Exit code is `0` when all checks pass and `1` when any critical alert triggers.
