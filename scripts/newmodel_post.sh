#!/usr/bin/env bash
# Post-step for the new-model probe (local, no VM): extract the downloaded results, copy the raw eval files into
# results/newmodels/, write RESULTS_NEWMODELS.md in the worktree and copy it to E:/dev/research/trackA/newmodels/.
# Called by scripts/newmodel_retry.sh after the attempt that got a VM; safe to re-run by hand:
#   bash scripts/newmodel_post.sh
# It never commits (the coordinator reviews and commits on trackA/new-models).
set -eu
export PYTHONIOENCODING=utf-8
WT="$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))"
RUNS="${RUNS:-E:/dev/research/trackA/newmodels/runs}"
R="$RUNS/newmodel"
DEST="${DEST:-E:/dev/research/trackA/newmodels}"
cd "$WT"
TB=""
for t in "$R/out.tar.gz" "$R/out_results.tar.gz" "$R/out.partial.tar.gz"; do [ -f "$t" ] && { TB="$t"; break; }; done
[ -n "$TB" ] || { echo "no tarball in $R"; exit 1; }
rm -rf "$R/extract"; mkdir -p "$R/extract"
tar --force-local -xzf "$TB" -C "$R/extract"
EV="$R/extract/out/newmodel/eval"
echo "extracted $TB -> $R/extract"
grep -aE "stage|SKIPPED|watchdog|scored|NEWMODEL DONE|PHASE DONE|\[gen\] (loaded|versions|pass)|prefetch" \
  "$R/extract/out/newmodel/train.log" | tail -40 || true
cat "$R/extract/out/newmodel/prefetch.log" 2>/dev/null | tail -5 || true
[ -f "$EV/newmodels_all.json" ] || { echo "no newmodels_all.json (run did not finish); partial files:"; ls "$EV" 2>/dev/null; exit 1; }
mkdir -p results/newmodels
cp "$EV"/*.json "$EV"/*.jsonl results/newmodels/ 2>/dev/null || true
cp "$R/extract/out/newmodel/train.log" results/newmodels/train.log
python analyze_newmodels.py --eval "$EV" --cu "$R/cu.txt" --session "$R/session_id.txt" --out RESULTS_NEWMODELS.md
mkdir -p "$DEST"
cp RESULTS_NEWMODELS.md "$DEST/RESULTS_NEWMODELS.md"
echo "wrote $WT/RESULTS_NEWMODELS.md and $DEST/RESULTS_NEWMODELS.md"
