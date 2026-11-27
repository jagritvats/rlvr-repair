#!/usr/bin/env bash
# Data v2 retraining launcher for ONE run = (variant, seed) (RUNBOOK_TRAIN_V2.md). Modelled on runs/passk/retry.sh,
# scripts/grpofull_retry.sh and the seeds worker's scripts/seeds_retry.sh.
#   bash scripts/trainv2_retry.sh <variant> <seed>       variant: prog | prog+grok   seed: 0 | 1 | 2
# One L4 VM per run, session name rlvr-v2-<variant>-s<seed> (variant "prog+grok" is written "prog_grok"). The run does
# SFT-full-v2 (train seed 3407+seed) -> gate -> GRPO from THAT run's selected SFT adapter (seed-matched) -> evals.
#
# The account gets ONE L4 at a time, shared with other workers, so runs are strictly sequential (no lanes).
# Guards / stop rules (any failure: no launch, exit 1):
#   * preconditions (polled every PRE_POLL_SEC): WAIT_FILE exists (default: the seeds worker's RESULTS_SEEDS.md) and
#     `colab sessions` lists no BLOCK_RE session (rlvr-grpofull, rlvr-seeds-*) and no other L4 session
#   * per-session duplicate guard: never launch if rlvr-v2-<variant>-s<seed> already exists, if its results are
#     already downloaded, if any earlier attempt logged "Session READY", or if session_id.txt records a VM of ours
#   * hardware: REQUIRE_HW=L4 (gpu_session.sh stops a non-L4 VM, after READY, so it is never retried)
#   * orphan guard: a refused attempt after which a new L4 host appears stops retrying (left for a human)
#   * CU cap: every attempt's balance before/after is ledgered in $R/cu.txt; spent = sum over all runs of the
#     campaign ($RUNS/*/cu.txt). HARD_MIN (VM age kill) is shrunk so that spent + (HARD_MIN + SLACK_MIN)/60 * CU_RATE
#     <= CU_CAP, BUDGET_MIN = min(225, HARD_MIN - 15) (in-VM caps shrink to fit); no launch if HARD_MIN < MIN_HARD_MIN
#   * VM age: gpu_session.sh HARD_MIN kills and stops the VM no matter what; cleanup stops only $SESSION
set -u
if [ -z "${TRAINV2_RETRY_COPY:-}" ]; then   # run from a private copy: editing this file can never corrupt a live loop
  export TRAINV2_RETRY_WT="$(cd "$(dirname "$0")/.." && pwd)"
  _c="$(mktemp "${TMPDIR:-/tmp}/trainv2_retry.XXXXXX.sh")"; cp "$0" "$_c"
  TRAINV2_RETRY_COPY=1 exec bash "$_c" "$@"
fi
VARIANT="${1:?usage: trainv2_retry.sh prog|prog+grok SEED}"
SEED="${2:?usage: trainv2_retry.sh prog|prog+grok SEED}"
case "$VARIANT" in prog|prog+grok) ;; *) echo "variant must be prog or prog+grok"; exit 1;; esac
case "$SEED" in 0|1|2) ;; *) echo "seed must be 0, 1 or 2"; exit 1;; esac
WT="$TRAINV2_RETRY_WT"
TAG="$(echo "$VARIANT" | tr '+' '_')"
RUNS="${RUNS:-E:/dev/research/trackA/train_v2_runs}"       # Windows-style: native colab.exe cannot read /e/...
R="$RUNS/${TAG}_s$SEED"
SESSION="rlvr-v2-$TAG-s$SEED"
CU_CAP="${CU_CAP:-22}"
CU_RATE="${CU_RATE:-2.4}"            # CU per hour of one L4 (measured 2.33/h on 2026-11-26), planning value
SLACK_MIN="${SLACK_MIN:-20}"         # VM minutes beyond HARD_MIN: poll latency + collect + downloads + stop
MAX_HARD_MIN="${MAX_HARD_MIN:-240}"
MIN_HARD_MIN="${MIN_HARD_MIN:-150}"
WAIT_FILE="${WAIT_FILE:-E:/dev/research/trackA/seeds/RESULTS_SEEDS.md}"
BLOCK_RE="${BLOCK_RE:-\[(rlvr-grpofull|rlvr-seeds-[A-Za-z0-9_.-]*)\]}"
PRE_POLL_SEC="${PRE_POLL_SEC:-300}"
TRIES="${TRIES:-40}"; WAIT_SEC="${WAIT_SEC:-180}"
cd "$WT"
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8
mkdir -p "$R"
rm -f "$R/retry.finished"
trap 'touch "$R/retry.finished"' EXIT
log() { echo "$(date '+%F %T') $*"; }

if [ "$VARIANT" = "prog+grok" ] && [ ! -f data/pg_rls_migrations_v2/train_grok.jsonl ]; then
  echo "prog+grok needs data/pg_rls_migrations_v2/train_grok.jsonl (not produced; see DATA_V2.md)"; exit 1
fi
# data integrity tests need psycopg (WSL rlvr-venv; the Windows interpreters lack it)
WT_WSL="/mnt/$(echo "${WT:1:1}" | tr 'A-Z' 'a-z')${WT:2}"
wsl bash "$WT_WSL/scripts/wsl_data_tests.sh" > "$R/data_tests.log" 2>&1 \
  || { log "data v2 integrity tests failed (see $R/data_tests.log); NOT launching"; exit 1; }
log "data v2 integrity tests: $(tail -1 "$R/data_tests.log")"

sessions() { timeout 60 colab sessions 2>&1; }
balance() { timeout 60 colab usage 2>&1 | sed -n 's/.*Current balance: *\([0-9.]*\).*/\1/p' | head -1; }
spent() {   # CU spent by this campaign so far: sum of (before - after) over every ledgered attempt
  # line: "attempt <i> before <b0> after <b1> ..."; a leftover cu.txt.tmp is an attempt that died without 'after'
  if ls "$RUNS"/*/cu.txt.tmp >/dev/null 2>&1; then echo INCOMPLETE; return; fi
  cat "$RUNS"/*/cu.txt 2>/dev/null | awk '$1=="attempt"{ if ($6=="" || $6=="UNKNOWN") bad=1; else s+=$4-$6 }
    END{ if (bad) print "INCOMPLETE"; else printf "%.2f\n", s+0 }'
}

guards() {   # $1 = sessions output; exit on any duplicate-VM condition
  if echo "$1" | grep -q "\[$SESSION\]"; then log "$SESSION already exists; NOT launching"; exit 1; fi
  if [ -f "$R/out_results.tar.gz" ] || [ -f "$R/out.tar.gz" ]; then log "results already downloaded; NOT launching"; exit 0; fi
  if ls "$R"/wrapper*.log >/dev/null 2>&1 && grep -aq "Session READY" "$R"/wrapper*.log; then
    log "an earlier attempt already got a VM; NOT launching"; exit 1; fi
  if [ -s "$R/session_id.txt" ]; then log "$R/session_id.txt exists ($(cat "$R/session_id.txt")); NOT launching"; exit 1; fi
  if [ -f "$RUNS/STOP" ]; then log "$RUNS/STOP exists; NOT launching"; exit 1; fi
}

for i in $(seq 1 "$TRIES"); do
  # preconditions: the queue ahead of us (seeds worker finished, grpofull/seeds VMs gone, no other L4 in use)
  while true; do
    s="$(sessions)"; rc=$?
    guards "$s"
    why=""
    [ $rc -ne 0 ] && why="colab sessions failed (rc=$rc)"
    [ -z "$why" ] && [ ! -f "$WAIT_FILE" ] && why="waiting for $WAIT_FILE"
    [ -z "$why" ] && echo "$s" | grep -qE "$BLOCK_RE" && why="blocking session listed: $(echo "$s" | grep -oE "$BLOCK_RE" | tr '\n' ' ')"
    [ -z "$why" ] && echo "$s" | grep -q "Hardware: L4" && why="another L4 session is listed: $(echo "$s" | grep 'Hardware: L4' | cut -c1-80)"
    [ -z "$why" ] && break
    log "$why; sleeping ${PRE_POLL_SEC}s"
    sleep "$PRE_POLL_SEC"
  done
  # CU cap: shrink the VM-age limit so even the worst case stays under the cap
  sp="$(spent)"
  [ "$sp" = "INCOMPLETE" ] && { log "an earlier attempt has no 'after' balance in the ledger; NOT launching"; exit 1; }
  read -r HARD BUDGET <<<"$(python -c "
import math; cap, sp, rate, slack, mx = $CU_CAP, $sp, $CU_RATE, $SLACK_MIN, $MAX_HARD_MIN
h = min(mx, math.floor((cap - sp) / rate * 60) - slack); print(h, min(225, h - 15))")"
  log "CU: cap $CU_CAP, spent $sp, rate $CU_RATE/h -> HARD_MIN $HARD BUDGET_MIN $BUDGET (worst case $(python -c "print(round($sp + ($HARD + $SLACK_MIN) / 60 * $CU_RATE, 2))") CU)"
  if [ "$HARD" -lt "$MIN_HARD_MIN" ]; then log "CU cap: HARD_MIN $HARD < $MIN_HARD_MIN; NOT launching (campaign stops)"; exit 1; fi
  [ -f "$R/wrapper.log" ] && mv "$R/wrapper.log" "$R/wrapper.fail$i.log"
  before_hosts="$(echo "$s" | grep -oE 'gpu-[a-z0-9-]+' | sort)"
  b0="$(balance)"
  [ -z "$b0" ] && { log "could not read the CU balance; retrying"; sleep 60; continue; }
  echo "attempt $i before $b0 after" >> "$R/cu.txt.tmp"   # completed below; moved into cu.txt only when 'after' is known
  log "attempt $i start (balance $b0); sessions: $(echo "$s" | tr '\n' ' ' | cut -c1-200)"
  TRAINV2_VARIANT="$VARIANT" TRAINV2_SEED="$SEED" LOCAL_OUT="$R" RUN="v2_${TAG}_s$SEED" SESSION="$SESSION" \
    BUDGET_MIN="$BUDGET" HARD_MIN="$HARD" MAX_VM_MIN="$((HARD + 10))" POLL_SEC=120 REQUIRE_HW=L4 \
    PULL_MIN=30 EXEC_TIMEOUT=300 bash scripts/gpu_session.sh trainv2 > "$R/wrapper.log" 2>&1
  wrc=$?
  b1="$(balance)"; for _ in 1 2 3; do [ -n "$b1" ] && break; sleep 30; b1="$(balance)"; done
  rm -f "$R/cu.txt.tmp"
  echo "attempt $i before $b0 after ${b1:-UNKNOWN} at $(date '+%F %T') wrapper_rc $wrc" >> "$R/cu.txt"
  echo -e "$(date '+%F %T')\t$SESSION\tattempt $i\tbefore $b0\tafter ${b1:-UNKNOWN}" >> "$RUNS/cu_ledger.tsv"
  log "attempt $i wrapper rc=$wrc; balance $b0 -> ${b1:-UNKNOWN}"
  [ -z "$b1" ] && { log "could not read the balance after the attempt; stopping"; exit 1; }
  if grep -aq "Session READY" "$R/wrapper.log"; then log "attempt $i got a VM; wrapper finished; never relaunching"; exit 0; fi
  after_hosts="$(sessions | grep -oE 'gpu-[a-z0-9-]+' | sort)"
  new="$(comm -13 <(echo "$before_hosts") <(echo "$after_hosts") | grep -- '-l4-' | tr '\n' ' ')"
  if [ -n "${new// /}" ]; then log "new L4 host(s) appeared during a refused attempt: $new; NOT retrying"; exit 1; fi
  log "attempt $i: no L4: $(grep -aiE 'error|unavail|toomany|quota|refused' "$R/wrapper.log" | head -3 | tr '\n' ' ' | cut -c1-300)"
  sleep "$WAIT_SEC"
done
log "no L4 after $TRIES attempts"
exit 1
