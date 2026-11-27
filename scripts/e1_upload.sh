#!/usr/bin/env bash
# E1 adapter upload: the 10 per-adapter bf16 tarballs from scripts/e1_stage.sh, in priority order (manifest order),
# each split into 25 MB parts, uploaded to /content/e1p_<name>_NNN once "launched phase=e1_eval" is in the wrapper
# log, then reassembled + extracted on the VM by scripts/vm_concat.py into /content/adapters/<name> (atomic rename;
# e1_eval.py starts that adapter's rows as soon as the directory appears). Exits without uploading if the launcher
# finishes first. Modelled on scripts/docrag_upload.sh.
#   SESSION=rlvr-e1-eval R=E:/dev/research/trackA/e1/run STAGE=E:/dev/research/trackA/e1/stage bash scripts/e1_upload.sh
# Dry run (no Colab): DRY_ROOT=/tmp/x simulates the VM side locally (parts copied to $DRY_ROOT, same vm_concat.py).
set -u
WT="$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))"
: "${R:?}" "${STAGE:?}"
DRY_ROOT="${DRY_ROOT:-}"
[ -z "$DRY_ROOT" ] && : "${SESSION:?}"
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8
P="$R/parts"
rm -rf "$P"; mkdir -p "$P"
NAMES=(); BYTES=()
while IFS=$'\t' read -r name src sha bytes tsha; do
  [ -z "$name" ] && continue
  f="$STAGE/tars/$name.tar.gz"
  [ "$(stat -c %s "$f")" = "$bytes" ] || { echo "size mismatch $f"; exit 1; }
  mkdir -p "$P/$name"; split -b 25M -d -a 3 "$f" "$P/$name/e1p_${name}_"
  NAMES+=("$name"); BYTES+=("$bytes")
done < "$STAGE/manifest.tsv"
echo "$(date +%T) ${#NAMES[@]} adapters, $(find "$P" -type f | wc -l) parts, $(cat "$STAGE"/tars/*.tar.gz | wc -c) bytes; waiting for launch"
if [ -z "$DRY_ROOT" ]; then
  until grep -aq "launched phase=e1_eval" "$R/wrapper.log" 2>/dev/null; do
    [ -f "$R/retry.finished" ] && { echo "launcher finished without a launch; no upload"; exit 1; }
    sleep 10
  done
  echo "$(date +%T) launch seen; uploading parts"
fi
for i in "${!NAMES[@]}"; do
  name="${NAMES[$i]}"; bytes="${BYTES[$i]}"
  [ -f "$R/retry.finished" ] && { echo "launcher finished; stopping uploads before $name"; exit 1; }
  ok=""
  for attempt in 1 2; do
    if [ -n "$DRY_ROOT" ]; then
      cp "$P/$name"/e1p_* "$DRY_ROOT/"
      outp="$(PARTS_PREFIX="$DRY_ROOT/e1p_${name}_" DEST="$DRY_ROOT/e1_$name.tar.gz" EXPECT_BYTES=$bytes \
        EXTRACT_TO="$DRY_ROOT/adapters/$name" python "$WT/scripts/vm_concat.py" 2>&1)"
    else
      for f in "$P/$name"/e1p_*; do
        for t in 1 2 3; do timeout 300 colab upload -s "$SESSION" "$f" "/content/$(basename "$f")" >/dev/null && break
          echo "retry $f ($t)"; done
      done
      outp="$(timeout 300 colab exec -s "$SESSION" -f "$WT/scripts/vm_concat.py" --timeout 240 \
        --env PARTS_PREFIX=/content/e1p_${name}_ --env DEST=/content/e1_$name.tar.gz --env EXPECT_BYTES=$bytes \
        --env EXTRACT_TO=/content/adapters/$name 2>&1)"
    fi
    echo "$outp" | grep -E "parts=|CONCAT|EXTRACT" | tr '\n' ' '; echo
    if echo "$outp" | grep -q "EXTRACT_OK"; then ok=1; break; fi
    echo "$(date +%T) $name: reassembly failed (attempt $attempt)"
  done
  [ -n "$ok" ] && echo "$(date +%T) UPLOADED $name ($bytes bytes, $(ls "$P/$name" | wc -l) parts)" \
    || echo "$(date +%T) FAILED $name (e1_eval will skip its rows)"
done
echo "$(date +%T) UPLOAD_SCRIPT_DONE"
