#!/usr/bin/env bash
# Option C launcher (modelled on runs/passk/retry.sh + scripts/grpofull_retry.sh): ONE uniquely named L4 session.
#   SESSION=rlvr-seeds-sft PHASE=seedsft RUN=seedsft R=E:/dev/research/trackA/seeds_runs/sft \
#     BUDGET_MIN=55 HARD_MIN=55 bash scripts/seeds_retry.sh
# Guards (checked before EVERY attempt): abort if THIS session name already exists, if THIS run's results
# tarball is already downloaded, or if any earlier attempt logged "Session READY"; never retry after a VM was
# assigned. Other sessions (e.g. rlvr-grpofull, owned by another worker) are never touched: gpu_session.sh only
# ever stops $SESSION. If Colab refuses a concurrent GPU (TooManyAssignments / unavailable), wait and retry.
set -u
WT="$(cd "$(dirname "$0")/.." && pwd)"
: "${SESSION:?}" "${PHASE:?}" "${RUN:?}" "${R:?}" "${BUDGET_MIN:?}" "${HARD_MIN:?}"
TRIES="${TRIES:-40}"; WAIT_SEC="${WAIT_SEC:-180}"
cd "$WT"
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8
mkdir -p "$R"
rm -f "$R/retry.finished"
trap 'touch "$R/retry.finished"' EXIT

for i in $(seq 1 "$TRIES"); do
  s="$(timeout 60 colab sessions 2>&1)"; rc=$?
  if [ $rc -ne 0 ]; then echo "$(date +%T) colab sessions failed (rc=$rc); waiting"; sleep 60; continue; fi
  if echo "$s" | grep -q "\[$SESSION\]"; then echo "$(date +%T) $SESSION already exists; NOT launching"; exit 1; fi
  if [ -f "$R/out_results.tar.gz" ] || [ -f "$R/out.tar.gz" ]; then echo "results already downloaded; NOT launching"; exit 0; fi
  if ls "$R"/wrapper*.log >/dev/null 2>&1 && grep -aq "Session READY" "$R"/wrapper*.log; then
    echo "an earlier attempt already got a VM; NOT launching"; exit 1; fi
  [ -f "$R/wrapper.log" ] && mv "$R/wrapper.log" "$R/wrapper.fail$i.log"
  echo "$(date +%T) attempt $i start; sessions: $(echo "$s" | tr '\n' ' ' | cut -c1-160)"
  LOCAL_OUT="$R" RUN="$RUN" SESSION="$SESSION" BUDGET_MIN="$BUDGET_MIN" HARD_MIN="$HARD_MIN" POLL_SEC="${POLL_SEC:-90}" \
    PULL_MIN="${PULL_MIN:-25}" EXEC_TIMEOUT=300 bash scripts/gpu_session.sh "$PHASE" > "$R/wrapper.log" 2>&1
  if grep -aq "Session READY" "$R/wrapper.log"; then echo "$(date +%T) attempt $i got a VM; wrapper finished; never relaunching"; exit 0; fi
  echo "$(date +%T) attempt $i: no L4: $(grep -aiE 'error|unavail|toomany|quota' "$R/wrapper.log" | head -3 | tr '\n' ' ' | cut -c1-300)"
  sleep "$WAIT_SEC"
done
echo "no L4 after $TRIES attempts"
