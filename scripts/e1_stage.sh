#!/usr/bin/env bash
# E1 adapter staging (local, CPU): gather the 10 LoRAs, cast fp32 -> bf16 (scripts/lora_bf16.py), and pack ONE
# tarball per adapter (<name>/adapter_model.safetensors + adapter_config.json) so the VM can start a row as soon as
# its adapter has arrived (scripts/e1_upload.sh). Writes $STAGE/manifest.tsv (name, source, sha256 of the bf16
# safetensors, tarball bytes, tarball sha256).
#   bash scripts/e1_stage.sh
# Sources (read-only; nothing in another worktree is modified):
#   v1_sft_s0  grpo_sftfull_runs/sftfull_bf16.tar.gz (the L4 SFT-full seed 0, init of GRPO s0; already bf16)
#   v1_sft_s{1,2}  seeds_runs/sft/extract/out/seedsft/s{1,2}/sft-full (already bf16)
#   v1_grpo_s0 grpo_sftfull_runs/extract/out/grpofull/grpofull-final (fp32)
#   v1_grpo_s{1,2} seeds_runs/grpo{1,2}/extract/out/grpofull/grpofull-final (fp32)
#   v2_sft_s{0,1}  train_v2_runs/prog_s{0,1}/out.tar.gz : out/v2_prog_s*/sft-full-v2-selected (the evaluated sft_full_v2)
#   v2_grpo_s{0,1} train_v2_runs/prog_s{0,1}/out.tar.gz : out/v2_prog_s*/grpo-v2-final
set -euo pipefail
export PYTHONIOENCODING=utf-8
WT="$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))"
TA=E:/dev/research/trackA
STAGE="${STAGE:-$TA/e1/stage}"
mkdir -p "$STAGE/raw" "$STAGE/adapters" "$STAGE/tars"
log() { echo "$(date '+%T') $*"; }

put() {  # put NAME SRC_DIR  -> $STAGE/adapters/NAME/{adapter_model.safetensors,adapter_config.json}
  local n="$1" src="$2"
  [ -f "$STAGE/adapters/$n/.ok" ] && { log "$n: staged already"; return; }
  rm -rf "$STAGE/adapters/$n"; mkdir -p "$STAGE/adapters/$n"
  cp "$src/adapter_model.safetensors" "$src/adapter_config.json" "$STAGE/adapters/$n/"
  echo "$src" > "$STAGE/adapters/$n/SOURCE"
  python "$WT/scripts/lora_bf16.py" "$STAGE/adapters/$n" | tee "$STAGE/adapters/$n/bf16.json"
  touch "$STAGE/adapters/$n/.ok"
}

# v1 SFT seed 0 (bf16 tarball used as the GRPO-s0 init)
if [ ! -f "$STAGE/raw/v1_sft_s0/adapters/sft-full/adapter_model.safetensors" ]; then
  mkdir -p "$STAGE/raw/v1_sft_s0"; tar --force-local -xzf "$TA/grpo_sftfull_runs/sftfull_bf16.tar.gz" -C "$STAGE/raw/v1_sft_s0"
fi
put v1_sft_s0 "$STAGE/raw/v1_sft_s0/adapters/sft-full"
put v1_sft_s1 "$TA/seeds_runs/sft/extract/out/seedsft/s1/sft-full"
put v1_sft_s2 "$TA/seeds_runs/sft/extract/out/seedsft/s2/sft-full"
put v1_grpo_s0 "$TA/grpo_sftfull_runs/extract/out/grpofull/grpofull-final"
put v1_grpo_s1 "$TA/seeds_runs/grpo1/extract/out/grpofull/grpofull-final"
put v1_grpo_s2 "$TA/seeds_runs/grpo2/extract/out/grpofull/grpofull-final"
for s in 0 1; do
  r="$STAGE/raw/v2_s$s"
  if [ ! -f "$r/out/v2_prog_s$s/grpo-v2-final/adapter_model.safetensors" ]; then
    mkdir -p "$r"
    log "extracting v2 seed $s adapters from out.tar.gz (only the 2 adapters)"
    tar --force-local -xzf "$TA/train_v2_runs/prog_s$s/out.tar.gz" -C "$r" \
      "out/v2_prog_s$s/sft-full-v2-selected/adapter_model.safetensors" "out/v2_prog_s$s/sft-full-v2-selected/adapter_config.json" \
      "out/v2_prog_s$s/grpo-v2-final/adapter_model.safetensors" "out/v2_prog_s$s/grpo-v2-final/adapter_config.json"
  fi
  put "v2_sft_s$s" "$r/out/v2_prog_s$s/sft-full-v2-selected"
  put "v2_grpo_s$s" "$r/out/v2_prog_s$s/grpo-v2-final"
done

# identity check: v1_sft_s0 must equal the SFT-full adapter the docrag VM used (same seed-0 adapter)
DR="$TA/novel_methods/docrag_adapters_bf16.tar.gz"
if [ -f "$DR" ] && [ ! -f "$STAGE/raw/docrag/adapters/sft-full/adapter_model.safetensors" ]; then
  mkdir -p "$STAGE/raw/docrag"; tar --force-local -xzf "$DR" -C "$STAGE/raw/docrag"
fi

: > "$STAGE/manifest.tsv.tmp"
for n in v1_grpo_s0 v1_sft_s0 v1_sft_s1 v1_grpo_s1 v1_sft_s2 v1_grpo_s2 v2_sft_s0 v2_grpo_s0 v2_sft_s1 v2_grpo_s1; do
  sh=$(sha256sum "$STAGE/adapters/$n/adapter_model.safetensors" | cut -d' ' -f1)
  if [ ! -f "$STAGE/tars/$n.tar.gz" ]; then
    tar --force-local -czf "$STAGE/tars/$n.tar.gz.tmp" -C "$STAGE/adapters" "$n/adapter_model.safetensors" "$n/adapter_config.json"
    mv "$STAGE/tars/$n.tar.gz.tmp" "$STAGE/tars/$n.tar.gz"
  fi
  printf "%s\t%s\t%s\t%s\t%s\n" "$n" "$(cat "$STAGE/adapters/$n/SOURCE")" "$sh" "$(stat -c %s "$STAGE/tars/$n.tar.gz")" \
    "$(sha256sum "$STAGE/tars/$n.tar.gz" | cut -d' ' -f1)" >> "$STAGE/manifest.tsv.tmp"
done
mv "$STAGE/manifest.tsv.tmp" "$STAGE/manifest.tsv"
for x in sft-full:v1_sft_s0 grpo-s0:v1_grpo_s0; do
  f="$STAGE/raw/docrag/adapters/${x%%:*}/adapter_model.safetensors"
  [ -f "$f" ] && echo "docrag ${x%%:*} vs ${x##*:}: $(sha256sum "$f" | cut -c1-16) / $(sha256sum "$STAGE/adapters/${x##*:}/adapter_model.safetensors" | cut -c1-16)"
done
cat "$STAGE/manifest.tsv"
log "E1_STAGE_DONE"
