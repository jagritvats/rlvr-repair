#!/usr/bin/env bash
# Option C launcher (modelled on runs/passk/retry.sh + scripts/grpofull_retry.sh): ONE uniquely named L4 session.
#   SESSION=rlvr-seeds-sft PHASE=seedsft RUN=seedsft R=E:/dev/research/trackA/seeds_runs/sft \
#     BUDGET_MIN=55 HARD_MIN=55 bash scripts/seeds_retry.sh
# Guards (checked before EVERY attempt): abort if THIS session name already exists, if THIS run's results
# tarball is already downloaded, or if any earlier attempt logged "Session READY"; never retry after a VM was
# assigned. Other sessions (e.g. rlvr-grpofull, owned by another worker) are never touched: gpu_session.sh only
# ever stops $SESSION. If Colab refuses a concurrent GPU (TooManyAssignments / unavailable), wait and retry.
set -u
if [ -z "${SEEDS_RETRY_COPY:-}" ]; then   # run from a private copy: editing this file can never corrupt a live loop
  export SEEDS_RETRY_WT="$(cd "$(dirname "$0")/.." && pwd)"
  _c="$(mktemp "${TMPDIR:-/tmp}/seeds_retry.XXXXXX.sh")"; cp "$0" "$_c"
  SEEDS_RETRY_COPY=1 exec bash "$_c" "$@"
fi
WT="$SEEDS_RETRY_WT"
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
  if [ -s "$R/session_id.txt" ]; then   # a VM was recorded as ours earlier: never create another one
    echo "$(date +%T) $R/session_id.txt exists ($(cat "$R/session_id.txt")); NOT launching"; exit 1; fi
  [ -f "$R/wrapper.log" ] && mv "$R/wrapper.log" "$R/wrapper.fail$i.log"
  before="$(echo "$s" | grep -oE 'gpu-[a-z0-9-]+' | sort)"
  echo "$(date +%T) attempt $i start; sessions: $(echo "$s" | tr '\n' ' ' | cut -c1-200)"
  LOCAL_OUT="$R" RUN="$RUN" SESSION="$SESSION" BUDGET_MIN="$BUDGET_MIN" HARD_MIN="$HARD_MIN" POLL_SEC="${POLL_SEC:-90}" \
    PULL_MIN="${PULL_MIN:-25}" EXEC_TIMEOUT=300 REQUIRE_HW=L4 bash scripts/gpu_session.sh "$PHASE" > "$R/wrapper.log" 2>&1
  if grep -aq "Session READY" "$R/wrapper.log"; then echo "$(date +%T) attempt $i got a VM; wrapper finished; never relaunching"; exit 0; fi
  # orphan guard: a refused attempt must not leave a new (possibly unnamed) VM behind. If any host id appeared
  # that was not there before this attempt, stop retrying (it might be ours) and leave it for a human to check.
  # (only L4 hosts count: we only ever request an L4, and the user's own T4 sessions come and go)
  after="$(timeout 60 colab sessions 2>&1 | grep -oE 'gpu-[a-z0-9-]+' | sort)"
  new="$(comm -13 <(echo "$before") <(echo "$after") | grep -- '-l4-' | tr '\n' ' ')"
  if [ -n "${new// /}" ]; then echo "$(date +%T) new session host(s) appeared during a refused attempt: $new; NOT retrying"; exit 1; fi
  echo "$(date +%T) attempt $i: no L4: $(grep -aiE 'error|unavail|toomany|quota' "$R/wrapper.log" | head -3 | tr '\n' ' ' | cut -c1-300)"
  sleep "$WAIT_SEC"
done
echo "no L4 after $TRIES attempts"
