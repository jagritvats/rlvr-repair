#!/usr/bin/env bash
# Guarded launcher for the new-model base pass@k probe (eval only, ONE L4 VM, cap 2.0 CU). Modelled on
# scripts/docrag_retry.sh (trackA/novel-methods). Detached use:
#   nohup bash scripts/newmodel_retry.sh > E:/dev/research/trackA/newmodels/runs/newmodel_retry.log 2>&1 &
# Session name: rlvr-newmodel-probe (unique; gpu_session.sh only ever stops THIS session).
# Guards (any failure: no launch):
#   * preconditions, polled every PRE_POLL_SEC: `colab sessions` lists NO L4 session at all (the account has one
#     L4 slot; other campaigns use it) and no rlvr-v2-* session; $RUNS/STOP absent
#   * duplicate-VM guard: never launch if $SESSION exists, if results were already downloaded, if any earlier attempt
#     logged "Session READY", or if session_id.txt records a VM of ours; never relaunch after a VM was assigned
#   * hardware: REQUIRE_HW=L4 (gpu_session.sh stops a non-L4 VM right after READY; never retried)
#   * orphan guard: a refused attempt after which a new L4 host appears stops retrying (left for a human)
#   * CU cap: ledger in $R/cu.txt; HARD_MIN = min(MAX_HARD_MIN, floor((CU_CAP - spent) / CU_RATE * 60) - SLACK_MIN)
#   * VM-age cap: gpu_session.sh HARD_MIN kills the runner and stops the VM no matter what (VM age from `colab new`)
# After the attempt that got a VM: scripts/newmodel_post.sh (extract, analyze, RESULTS_NEWMODELS.md); no commit.
set -u
if [ -z "${NEWMODEL_RETRY_COPY:-}" ]; then   # run from a private copy: editing this file can never corrupt a live loop
  export NEWMODEL_RETRY_WT="$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))"
  _c="$(mktemp "${TMPDIR:-/tmp}/newmodel_retry.XXXXXX.sh")"; cp "$0" "$_c"
  NEWMODEL_RETRY_COPY=1 exec bash "$_c" "$@"
fi
WT="$NEWMODEL_RETRY_WT"
RUNS="${RUNS:-E:/dev/research/trackA/newmodels/runs}"      # Windows-style: native colab.exe cannot read /e/...
R="$RUNS/newmodel"
SESSION="${SESSION:-rlvr-newmodel-probe}"
CU_CAP="${CU_CAP:-2.0}"
CU_RATE="${CU_RATE:-2.4}"            # planning value (measured 2.33 CU/h on an L4, 2026-11-26)
SLACK_MIN="${SLACK_MIN:-4}"          # VM minutes beyond HARD_MIN: poll latency + small collect + stop
MAX_HARD_MIN="${MAX_HARD_MIN:-45}"
MIN_HARD_MIN="${MIN_HARD_MIN:-40}"
PRE_POLL_SEC="${PRE_POLL_SEC:-300}"
TRIES="${TRIES:-20}"; WAIT_SEC="${WAIT_SEC:-180}"
cd "$WT"
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8
mkdir -p "$R"
log() { echo "$(date '+%F %T') $*"; }
log "newmodel_retry: worktree $WT, runs $R, session $SESSION, cap $CU_CAP CU"

# local integrity checks before any VM: suites present, think-strip unit logic importable, jobs plan parses
python -c "
import json
for p in ('data/pg_rls_migrations_ood/ood.jsonl', 'data/pg_rls_migrations_ood_hard/ood_hard.jsonl'):
    n = sum(1 for l in open(p, encoding='utf-8') if l.strip()); print(p, n)
from think_strip import split_reasoning
assert split_reasoning('r</think>\n\nA', True) == ('r', 'A', True)
assert split_reasoning('never', True)[1] == ''
" || { log "local checks failed; NOT launching"; exit 1; }

sessions() { timeout 60 colab sessions 2>&1; }
balance() { timeout 60 colab usage 2>&1 | sed -n 's/.*Current balance: *\([0-9.]*\).*/\1/p' | head -1; }
spent() {
  if [ -f "$R/cu.txt.tmp" ]; then echo INCOMPLETE; return; fi
  cat "$R/cu.txt" 2>/dev/null | awk '$1=="attempt"{ if ($6=="" || $6=="UNKNOWN") bad=1; else s+=$4-$6 }
    END{ if (bad) print "INCOMPLETE"; else printf "%.2f\n", s+0 }'
}
guards() {
  if echo "$1" | grep -q "\[$SESSION\]"; then log "$SESSION already exists; NOT launching"; exit 1; fi
  if [ -f "$R/out_results.tar.gz" ] || [ -f "$R/out.tar.gz" ]; then log "results already downloaded; NOT launching"; exit 0; fi
  if ls "$R"/wrapper*.log >/dev/null 2>&1 && grep -aq "Session READY" "$R"/wrapper*.log; then
    log "an earlier attempt already got a VM; NOT launching"; exit 1; fi
  if [ -s "$R/session_id.txt" ]; then log "$R/session_id.txt exists ($(cat "$R/session_id.txt")); NOT launching"; exit 1; fi
  if [ -f "$RUNS/STOP" ]; then log "$RUNS/STOP exists; NOT launching"; exit 1; fi
}

for i in $(seq 1 "$TRIES"); do
  while true; do
    s="$(sessions)"; rc=$?
    guards "$s"
    why=""
    [ $rc -ne 0 ] && why="colab sessions failed (rc=$rc)"
    [ -z "$why" ] && echo "$s" | grep -q "Hardware: L4" && why="an L4 session is listed: $(echo "$s" | grep 'Hardware: L4' | cut -c1-80)"
    [ -z "$why" ] && echo "$s" | grep -qE '\[rlvr-v2-[A-Za-z0-9_.-]*\]' && why="a train-v2 session is listed"
    [ -z "$why" ] && break
    log "$why; sleeping ${PRE_POLL_SEC}s"
    sleep "$PRE_POLL_SEC"
  done
  sp="$(spent)"
  [ "$sp" = "INCOMPLETE" ] && { log "an earlier attempt has no 'after' balance in the ledger; NOT launching"; exit 1; }
  read -r HARD BUDGET <<<"$(python -c "
import math; cap, sp, rate, slack, mx = $CU_CAP, $sp, $CU_RATE, $SLACK_MIN, $MAX_HARD_MIN
h = min(mx, math.floor((cap - sp) / rate * 60) - slack); print(h, h - 4)")"
  log "CU: cap $CU_CAP, spent $sp -> HARD_MIN $HARD BUDGET_MIN $BUDGET (worst case $(python -c "print(round($sp + ($HARD + $SLACK_MIN) / 60 * $CU_RATE, 2))") CU)"
  if [ "$HARD" -lt "$MIN_HARD_MIN" ]; then log "CU cap: HARD_MIN $HARD < $MIN_HARD_MIN; NOT launching"; exit 1; fi
  [ -f "$R/wrapper.log" ] && mv "$R/wrapper.log" "$R/wrapper.fail$i.log"
  before_hosts="$(echo "$s" | grep -oE 'gpu-[a-z0-9-]+' | sort)"
  b0="$(balance)"
  [ -z "$b0" ] && { log "could not read the CU balance; retrying"; sleep 60; continue; }
  echo "attempt $i before $b0 after" > "$R/cu.txt.tmp"
  log "attempt $i start (balance $b0)"
  # generation deadline counts from phase start (~1.5-2 min after `colab new`); 4 min left for score/collect/stop
  NEWMODEL_DEADLINE_MIN="$((BUDGET - 4))" LOCAL_OUT="$R" RUN="newmodel" SESSION="$SESSION" \
    BUDGET_MIN="$BUDGET" HARD_MIN="$HARD" MAX_VM_MIN="$((HARD + 4))" POLL_SEC=90 REQUIRE_HW=L4 \
    PULL_MIN=12 EXEC_TIMEOUT=300 bash scripts/gpu_session.sh newmodel_passk > "$R/wrapper.log" 2>&1
  wrc=$?
  b1="$(balance)"; for _ in 1 2 3; do [ -n "$b1" ] && break; sleep 30; b1="$(balance)"; done
  rm -f "$R/cu.txt.tmp"
  echo "attempt $i before $b0 after ${b1:-UNKNOWN} at $(date '+%F %T') wrapper_rc $wrc" >> "$R/cu.txt"
  log "attempt $i wrapper rc=$wrc; balance $b0 -> ${b1:-UNKNOWN}"
  [ -z "$b1" ] && { log "could not read the balance after the attempt; stopping"; exit 1; }
  if grep -aq "Session READY" "$R/wrapper.log"; then
    log "attempt $i got a VM; finished; never relaunching"
    log "sessions now: $(sessions | tr '\n' ' ' | cut -c1-300)"
    bash scripts/newmodel_post.sh && log "post-step done" || log "post-step FAILED (rc=$?)"
    exit 0
  fi
  after_hosts="$(sessions | grep -oE 'gpu-[a-z0-9-]+' | sort)"
  new="$(comm -13 <(echo "$before_hosts") <(echo "$after_hosts") | grep -- '-l4-' | tr '\n' ' ')"
  if [ -n "${new// /}" ]; then log "new L4 host(s) appeared during a refused attempt: $new; NOT retrying"; exit 1; fi
  log "attempt $i: no L4: $(grep -aiE 'error|unavail|toomany|quota|refused' "$R/wrapper.log" | head -3 | tr '\n' ' ' | cut -c1-300)"
  sleep "$WAIT_SEC"
done
log "no L4 after $TRIES attempts"
exit 1
