#!/usr/bin/env bash
# Guarded launcher for E1 (eval only, ONE Colab L4 VM, cap 3.5 CU). Modelled on scripts/docrag_retry.sh.
#   nohup bash scripts/e1_retry.sh > E:/dev/research/trackA/e1/retry.log 2>&1 &
# Session name: rlvr-e1-eval (unique; gpu_session.sh only ever stops THIS session).
# ORDERING GATE, polled every PRE_POLL_SEC before ANY `colab new` (and again before every allocation retry):
#   * $GO (E:/dev/research/trackA/e1/GO) exists. The coordinator creates it once the new-model probe has finished;
#     this script never creates it.
#   * `colab sessions` succeeds and lists NO L4 session at all, and no [rlvr-newmodel-probe] session of any hardware
#   * $RUNS/STOP absent
# Duplicate-VM guards (any failure: no launch, ever):
#   * $SESSION already listed; results already downloaded; any earlier attempt logged "Session READY";
#     $R/session_id.txt non-empty. Never relaunch after a VM was assigned.
#   * hardware: REQUIRE_HW=L4 (gpu_session.sh stops a non-L4 VM right after READY; never retried)
#   * orphan guard: a refused attempt after which a new L4 host appears stops retrying (left for a human)
#   * CU cap: ledger $R/cu.txt (balance before/after each attempt);
#     HARD_MIN = min(MAX_HARD_MIN, floor((CU_CAP - spent) / CU_RATE * 60) - SLACK_MIN); in-VM deadline below it
#   * VM-age cap: gpu_session.sh HARD_MIN kills the runner and stops the VM no matter what (VM age from `colab new`)
# The adapter upload (scripts/e1_upload.sh) runs in the background and starts only after "launched phase=e1_eval".
# After the VM attempt, scripts/e1_post.sh extracts the results and writes RESULTS_E1.md (unattended).
set -u
if [ -z "${E1_RETRY_COPY:-}" ]; then   # run from a private copy: editing this file can never corrupt a live loop
  export E1_RETRY_WT="$(cd "$(dirname "$0")/.." && pwd)"
  _c="$(mktemp "${TMPDIR:-/tmp}/e1_retry.XXXXXX.sh")"; cp "$0" "$_c"
  E1_RETRY_COPY=1 exec bash "$_c" "$@"
fi
WT="$E1_RETRY_WT"
RUNS="${RUNS:-E:/dev/research/trackA/e1}"      # Windows-style: native colab.exe cannot read /e/...
R="$RUNS/run"
STAGE="${STAGE:-$RUNS/stage}"
GO="${GO:-$RUNS/GO}"
SESSION="${SESSION:-rlvr-e1-eval}"
PROBE_SESSION="${PROBE_SESSION:-rlvr-newmodel-probe}"
CU_CAP="${CU_CAP:-3.5}"
CU_RATE="${CU_RATE:-2.4}"            # planning value (measured 2.33 CU/h on an L4, 2026-11-26)
SLACK_MIN="${SLACK_MIN:-4}"          # VM minutes beyond HARD_MIN: poll latency + small collect + stop
MAX_HARD_MIN="${MAX_HARD_MIN:-80}"
MIN_HARD_MIN="${MIN_HARD_MIN:-50}"   # expected need ~45 VM-min (install+engine 9, R1-R4 ~30, upload overlaps)
PRE_POLL_SEC="${PRE_POLL_SEC:-300}"
PRE_MAX_HOURS="${PRE_MAX_HOURS:-36}" # give up waiting for the gate after this long (no launch)
TRIES="${TRIES:-20}"; WAIT_SEC="${WAIT_SEC:-180}"
cd "$WT"
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8
mkdir -p "$R"
rm -f "$R/retry.finished"
UPLOAD_PID=""
post() { [ -f "$R/out_results.tar.gz" ] || [ -f "$R/out.tar.gz" ] && bash "$WT/scripts/e1_post.sh" > "$RUNS/post.log" 2>&1; }
trap 'touch "$R/retry.finished"; [ -n "$UPLOAD_PID" ] && wait "$UPLOAD_PID" 2>/dev/null; post' EXIT
log() { echo "$(date '+%F %T') $*"; }

# local integrity checks before any VM: staged adapter tarballs vs manifest, suites load, phase code present
[ -s "$STAGE/manifest.tsv" ] || { log "no $STAGE/manifest.tsv (run scripts/e1_stage.sh); NOT launching"; exit 1; }
[ "$(wc -l < "$STAGE/manifest.tsv")" -eq 10 ] || { log "manifest does not list 10 adapters; NOT launching"; exit 1; }
while IFS=$'\t' read -r name src sha bytes tsha; do
  [ "$(sha256sum "$STAGE/tars/$name.tar.gz" | cut -d' ' -f1)" = "$tsha" ] || { log "$name tarball sha256 mismatch; NOT launching"; exit 1; }
done < "$STAGE/manifest.tsv"
python -c "
import json
for p, n in [('data/pg_rls_migrations_ood_hard/ood_hard.jsonl', 40), ('data/pg_rls_migrations_v2/test.jsonl', 320),
             ('data/pg_rls_migrations_ood/ood.jsonl', 45)]:
    assert len([json.loads(l) for l in open(p, encoding='utf-8') if l.strip()]) == n, p
" || { log "suite check failed; NOT launching"; exit 1; }
grep -q 'phase == "e1_eval"' scripts/colab_gpu_job.py || { log "e1_eval phase missing; NOT launching"; exit 1; }
log "local checks ok (10 adapters, suites 40/320/45); gate: GO=$GO and no L4 session"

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

T_GATE0=$(date +%s)
for i in $(seq 1 "$TRIES"); do
  while true; do
    s="$(sessions)"; rc=$?
    guards "$s"
    why=""
    [ ! -f "$GO" ] && why="waiting for $GO (new-model probe not finished)"
    [ -z "$why" ] && [ $rc -ne 0 ] && why="colab sessions failed (rc=$rc)"
    [ -z "$why" ] && echo "$s" | grep -q "Hardware: L4" && why="an L4 session is listed: $(echo "$s" | grep 'Hardware: L4' | cut -c1-90)"
    [ -z "$why" ] && echo "$s" | grep -q "\[$PROBE_SESSION\]" && why="$PROBE_SESSION is still listed"
    [ -z "$why" ] && break
    if [ $(( $(date +%s) - T_GATE0 )) -gt $(( PRE_MAX_HOURS * 3600 )) ]; then
      log "gate not open after $PRE_MAX_HOURS h ($why); NOT launching"; exit 1; fi
    log "$why; sleeping ${PRE_POLL_SEC}s"
    sleep "$PRE_POLL_SEC"
  done
  log "gate open: GO present, no L4 session listed"
  sp="$(spent)"
  [ "$sp" = "INCOMPLETE" ] && { log "an earlier attempt has no 'after' balance in the ledger; NOT launching"; exit 1; }
  read -r HARD BUDGET <<<"$(python -c "
import math; cap, sp, rate, slack, mx = $CU_CAP, $sp, $CU_RATE, $SLACK_MIN, $MAX_HARD_MIN
h = min(mx, math.floor((cap - sp) / rate * 60) - slack); print(h, h - 4)")"
  DEADLINE=$((HARD - 12))   # in-VM: no new eval step after this (min from phase start; phase starts ~2 min after colab new)
  log "CU: cap $CU_CAP, spent $sp -> HARD_MIN $HARD BUDGET_MIN $BUDGET E1_DEADLINE_MIN $DEADLINE (worst case $(python -c "print(round($sp + ($HARD + $SLACK_MIN) / 60 * $CU_RATE, 2))") CU)"
  if [ "$HARD" -lt "$MIN_HARD_MIN" ]; then log "CU cap: HARD_MIN $HARD < $MIN_HARD_MIN; NOT launching"; exit 1; fi
  [ -f "$R/wrapper.log" ] && mv "$R/wrapper.log" "$R/wrapper.fail$i.log"
  before_hosts="$(echo "$s" | grep -oE 'gpu-[a-z0-9-]+' | sort)"
  b0="$(balance)"
  [ -z "$b0" ] && { log "could not read the CU balance; retrying"; sleep 60; continue; }
  echo "attempt $i before $b0 after" > "$R/cu.txt.tmp"
  log "attempt $i start (balance $b0)"
  SESSION="$SESSION" R="$R" STAGE="$STAGE" bash scripts/e1_upload.sh > "$R/upload.log" 2>&1 &
  UPLOAD_PID=$!
  E1_DEADLINE_MIN="$DEADLINE" E1_ADAPTER_WAIT_MIN=30 LOCAL_OUT="$R" RUN="e1_eval" SESSION="$SESSION" \
    BUDGET_MIN="$BUDGET" HARD_MIN="$HARD" MAX_VM_MIN="$((HARD + 4))" POLL_SEC=90 REQUIRE_HW=L4 \
    PULL_MIN=15 EXEC_TIMEOUT=300 bash scripts/gpu_session.sh e1_eval > "$R/wrapper.log" 2>&1
  wrc=$?
  touch "$R/retry.finished"            # lets a still-waiting upload watcher exit
  wait "$UPLOAD_PID" 2>/dev/null; UPLOAD_PID=""; rm -f "$R/retry.finished"
  b1="$(balance)"; for _ in 1 2 3; do [ -n "$b1" ] && break; sleep 30; b1="$(balance)"; done
  rm -f "$R/cu.txt.tmp"
  echo "attempt $i before $b0 after ${b1:-UNKNOWN} at $(date '+%F %T') wrapper_rc $wrc" >> "$R/cu.txt"
  log "attempt $i wrapper rc=$wrc; balance $b0 -> ${b1:-UNKNOWN}"
  [ -z "$b1" ] && { log "could not read the balance after the attempt; stopping"; exit 1; }
  if grep -aq "Session READY" "$R/wrapper.log"; then log "attempt $i got a VM; finished; never relaunching"; exit 0; fi
  after_hosts="$(sessions | grep -oE 'gpu-[a-z0-9-]+' | sort)"
  new="$(comm -13 <(echo "$before_hosts") <(echo "$after_hosts") | grep -- '-l4-' | tr '\n' ' ')"
  if [ -n "${new// /}" ]; then log "new L4 host(s) appeared during a refused attempt: $new; NOT retrying"; exit 1; fi
  log "attempt $i: no L4: $(grep -aiE 'error|unavail|toomany|quota|refused' "$R/wrapper.log" | head -3 | tr '\n' ' ' | cut -c1-300)"
  sleep "$WAIT_SEC"
done
log "no L4 after $TRIES attempts"
exit 1
