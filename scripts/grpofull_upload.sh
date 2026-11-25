#!/usr/bin/env bash
# Upload the SFT-full adapter (bf16, 104 MB) in 25 MB parts once the grpofull phase is launched, then
# reassemble + extract on the VM (scripts/vm_concat.py -> /content/adapters/sft-full). Exits if the
# launcher finishes without launching. Modelled on runs/passk/upload.sh.
set -u
WT="$(cd "$(dirname "$0")/.." && pwd -W 2>/dev/null || pwd)"
R="${R:-E:/dev/research/trackA/grpo_sftfull_runs}"   # Windows-style: native colab.exe cannot read /e/...
SESSION=rlvr-grpofull
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8
until grep -aq "launched phase=grpofull" "$R/wrapper.log" 2>/dev/null; do
  [ -f "$R/retry.finished" ] && { echo "launcher finished without a launch; no upload"; exit 1; }
  sleep 10
done
echo "$(date +%T) launch seen; uploading parts"
for f in "$R"/parts/spart_*; do
  for t in 1 2 3; do timeout 300 colab upload -s $SESSION "$f" "/content/$(basename "$f")" && break; echo "retry $f"; done
done
timeout 300 colab exec -s $SESSION -f "$WT/scripts/vm_concat.py" --timeout 240 --env PARTS_PREFIX=/content/spart_ \
  --env DEST=/content/sftfull.tar.gz --env EXPECT_BYTES=103856622 --env EXTRACT_TO=/content/adapters
echo "$(date +%T) UPLOAD_SCRIPT_DONE"
