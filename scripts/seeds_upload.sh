#!/usr/bin/env bash
# Upload one seed's SFT-full adapter (bf16 tarball with adapters/sft-full/) in 25 MB parts once the grpofull phase
# is launched on $SESSION, then reassemble + extract on the VM (scripts/vm_concat.py -> /content/adapters/sft-full).
# Exits if the launcher finishes without launching. Modelled on scripts/grpofull_upload.sh.
#   SESSION=rlvr-seeds-grpo1 R=E:/dev/research/trackA/seeds_runs/grpo1 TARBALL=E:/.../sft_s1_bf16.tar.gz \
#     bash scripts/seeds_upload.sh
set -u
WT="$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))"
: "${SESSION:?}" "${R:?}" "${TARBALL:?}"
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8
P="$R/parts"
rm -rf "$P"; mkdir -p "$P"
split -b 25M -d "$TARBALL" "$P/spart_"
BYTES=$(stat -c %s "$TARBALL")
echo "$(date +%T) $(ls "$P" | wc -l) parts, $BYTES bytes; waiting for launch"
until grep -aq "launched phase=grpofull" "$R/wrapper.log" 2>/dev/null; do
  [ -f "$R/retry.finished" ] && { echo "launcher finished without a launch; no upload"; exit 1; }
  sleep 10
done
echo "$(date +%T) launch seen; uploading parts"
for f in "$P"/spart_*; do
  for t in 1 2 3; do timeout 300 colab upload -s "$SESSION" "$f" "/content/$(basename "$f")" && break; echo "retry $f"; done
done
timeout 300 colab exec -s "$SESSION" -f "$WT/scripts/vm_concat.py" --timeout 240 --env PARTS_PREFIX=/content/spart_ \
  --env DEST=/content/sftfull.tar.gz --env EXPECT_BYTES=$BYTES --env EXTRACT_TO=/content/adapters
echo "$(date +%T) UPLOAD_SCRIPT_DONE"
