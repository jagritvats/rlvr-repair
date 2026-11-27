#!/usr/bin/env bash
# Upload the Qwen3.5-9B ep1 bf16 adapter tarball (~58 MB) in 25 MB parts once qwen35_drl launches on $SESSION.
set -u
WT="$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))"
: "${SESSION:?}" "${R:?}" "${TARBALL:?}"
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8
P="$R/parts"
rm -rf "$P"; mkdir -p "$P"
split -b 25M -d "$TARBALL" "$P/ep1part_"
BYTES=$(stat -c %s "$TARBALL")
echo "$(date +%T) $(ls "$P" | wc -l) parts, $BYTES bytes; waiting for launch"
until grep -aq "launched phase=qwen35_drl" "$R/wrapper.log" 2>/dev/null; do
  [ -f "$R/retry.finished" ] && { echo "launcher finished without a launch; no upload"; exit 1; }
  sleep 8
done
echo "$(date +%T) launch seen; uploading parts"
for f in "$P"/ep1part_*; do
  for t in 1 2 3; do timeout 300 colab upload -s "$SESSION" "$f" "/content/$(basename "$f")" && break; echo "retry $f"; done
done
timeout 300 colab exec -s "$SESSION" -f "$WT/scripts/vm_concat.py" --timeout 240 --env PARTS_PREFIX=/content/ep1part_ \
  --env DEST=/content/ep1_adapter.tar.gz --env EXPECT_BYTES=$BYTES --env EXTRACT_TO=/content/adapters
echo "$(date +%T) UPLOAD_SCRIPT_DONE"
