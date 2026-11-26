#!/usr/bin/env bash
# E1 post-step (unattended; scripts/e1_retry.sh calls it on exit once a results tarball exists):
#   1. extract the newest results tarball (out.tar.gz > out_results.tar.gz > out.partial.tar.gz) with tar --force-local
#   2. copy the per-task results + e1_summary.json into <worktree>/results/e1/
#   3. write RESULTS_E1.md (scripts/e1_report.py) in the worktree and copy it to E:/dev/research/trackA/e1/
# Nothing is committed; review, then commit on trackA/e1.
#   bash scripts/e1_post.sh            (safe to re-run)
set -euo pipefail
export PYTHONIOENCODING=utf-8
WT="$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))"
RUNS="${RUNS:-E:/dev/research/trackA/e1}"
R="$RUNS/run"
X="$R/extract"
tb=""
for f in out.tar.gz out_results.tar.gz out.partial.tar.gz; do [ -f "$R/$f" ] && { tb="$R/$f"; break; }; done
[ -z "$tb" ] && { echo "no results tarball in $R"; exit 1; }
echo "$(date '+%F %T') extracting $tb"
rm -rf "$X"; mkdir -p "$X"
tar --force-local -xzf "$tb" -C "$X"
E="$X/out/e1_eval/eval"
[ -f "$E/e1_summary.json" ] || { echo "no e1_summary.json in $tb (eval never wrote a row)"; ls -R "$X" | head -40; exit 1; }
mkdir -p "$WT/results/e1"
cp "$E"/e1_summary.json "$WT/results/e1/"
cp "$E"/*.results.jsonl "$E"/*.summary.json "$WT/results/e1/" 2>/dev/null || true
cp "$X/out/e1_eval/train.log" "$WT/results/e1/train.log" 2>/dev/null || true
for f in cu.txt session_id.txt upload.log; do [ -f "$R/$f" ] && cp "$R/$f" "$WT/results/e1/run_$f"; done
python "$WT/scripts/e1_report.py" --eval-dir "$E" --run-dir "$R" --out "$WT/RESULTS_E1.md" --json "$WT/results/e1/e1_report.json"
cp "$WT/RESULTS_E1.md" "$RUNS/RESULTS_E1.md"
echo "$(date '+%F %T') E1_POST_DONE: $WT/RESULTS_E1.md and $RUNS/RESULTS_E1.md (from $(basename "$tb"))"
