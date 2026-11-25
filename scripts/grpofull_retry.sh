#!/usr/bin/env bash
# Track A fix 2 launcher (modelled on runs/passk/retry.sh): one L4 session `rlvr-grpofull`, duplicate-VM guarded.
#   bash scripts/grpofull_retry.sh            (from the worktree; artifacts go to $R)
# Guards: wait (poll every 3 min) until NO other Colab session exists; abort if rlvr-grpofull already exists
# or results are already downloaded; never retry after "Session READY". gpu_session.sh's HARD_MIN is the
# local backstop (VM stopped after at most ~HARD_MIN + setup/cleanup minutes).
set -u
WT="$(cd "$(dirname "$0")/.." && pwd)"
R="${R:-E:/dev/research/trackA/grpo_sftfull_runs}"   # Windows-style: native colab.exe cannot read /e/...
SESSION=rlvr-grpofull
cd "$WT"
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8
mkdir -p "$R"
rm -f "$R/retry.finished"
finish() { touch "$R/retry.finished"; }
trap finish EXIT

wait_free() {   # returns once `colab sessions` succeeds and lists no session at all
  while true; do
    s="$(timeout 60 colab sessions 2>&1)"; rc=$?
    if echo "$s" | grep -q "\[$SESSION\]"; then echo "$(date +%T) $SESSION already exists; NOT launching"; return 2; fi
    if [ $rc -eq 0 ] && echo "$s" | grep -q "No active sessions"; then echo "$(date +%T) colab is free"; return 0; fi
    echo "$(date +%T) waiting: $(echo "$s" | tr '\n' ' ' | cut -c1-200)"
    sleep 180
  done
}

for i in 1 2 3 4 5 6; do
  wait_free || exit 1
  if [ -f "$R/out.tar.gz" ]; then echo "results already downloaded; NOT launching"; exit 0; fi
  [ -f "$R/wrapper.log" ] && mv "$R/wrapper.log" "$R/wrapper.fail$i.log"
  LOCAL_OUT="$R" RUN=grpofull SESSION=$SESSION BUDGET_MIN=125 HARD_MIN=138 POLL_SEC=120 PULL_MIN=30 \
    EXEC_TIMEOUT=300 bash scripts/gpu_session.sh grpofull > "$R/wrapper.log" 2>&1
  if grep -aq "Session READY" "$R/wrapper.log"; then echo "attempt $i got a VM; wrapper finished; never relaunching"; exit 0; fi
  echo "attempt $i: no L4 at $(date +%T)"
  sleep 60
done
