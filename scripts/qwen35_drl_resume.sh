#!/usr/bin/env bash
# Resume Qwen3.5-9B Gated Decoupled Iterative DPO+RPO from pre-mined r1/pairs.jsonl (126 pairs) + ep1 adapter.
# Fixes logits_to_keep VRAM bug (~2.4 GiB saved) + bf16 autocast. Cap 2.1 CU (total w/ r1 rollout <= 3.56 CU).
set -u
if [ -z "${Q35DRL2_RETRY_COPY:-}" ]; then
  export Q35DRL2_RETRY_WT="$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))"
  _c="$(mktemp "${TMPDIR:-/tmp}/q35drl2_retry.XXXXXX.sh")"; cp "$0" "$_c"
  Q35DRL2_RETRY_COPY=1 exec bash "$_c" "$@"
fi
WT="$Q35DRL2_RETRY_WT"
RUNS="${RUNS:-E:/dev/research/trackA/newmodels/runs}"
R="$RUNS/qwen35_drl2"
SESSION="${SESSION:-rlvr-qwen35-drl2}"
EP1_DIR="${EP1_DIR:-E:/dev/research/trackA/newmodels/runs/qwen35_sft/extracted/out/qwen35_sft/ckpts/ep1}"
R1_PRE="${R1_PRE:-E:/dev/research/trackA/newmodels/runs/qwen35_drl/extracted/out/qwen35_drl/r1}"
TARBALL="${TARBALL:-$R/ep1_and_r1pairs.tar.gz}"
CU_CAP="${CU_CAP:-2.1}"
CU_RATE="${CU_RATE:-2.4}"
SLACK_MIN="${SLACK_MIN:-4}"
MAX_HARD_MIN="${MAX_HARD_MIN:-52}"
MIN_HARD_MIN="${MIN_HARD_MIN:-44}"
PRE_POLL_SEC="${PRE_POLL_SEC:-180}"
TRIES="${TRIES:-10}"; WAIT_SEC="${WAIT_SEC:-120}"
cd "$WT"
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8
mkdir -p "$R"
rm -f "$R/retry.finished"
log() { echo "$(date '+%F %T') $*"; }
log "qwen35_drl_resume: worktree $WT, runs $R, session $SESSION, cap $CU_CAP CU"

python -m py_compile qwen35_drl_rollout.py qwen35_drl_update.py qwen35_drl_driver.py scripts/colab_gpu_job.py || { log "syntax check failed"; exit 1; }
[ -f "$EP1_DIR/adapter_model.safetensors" ] || { log "missing ep1 adapter"; exit 1; }
[ -f "$R1_PRE/pairs.jsonl" ] || { log "missing pre-mined r1/pairs.jsonl"; exit 1; }

# Pack ep1 adapter + pre-mined r1 pairs & rollout_summary (~46 MB total)
python -c "
import os, tarfile
ep1, r1, dst = r'$EP1_DIR', r'$R1_PRE', r'$TARBALL'
with tarfile.open(dst, 'w:gz') as t:
    for fn in ('adapter_model.safetensors', 'adapter_config.json'):
        t.add(os.path.join(ep1, fn), arcname='ep1/' + fn)
    for fn in ('pairs.jsonl', 'rollout_summary.json'):
        t.add(os.path.join(r1, fn), arcname='r1_pre/' + fn)
print('packed', dst, round(os.path.getsize(dst)/1e6, 2), 'MB')
" || { log "failed to pack tarball"; exit 1; }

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
    [ -z "$why" ] && break
    log "$why; sleeping ${PRE_POLL_SEC}s"
    sleep "$PRE_POLL_SEC"
  done
  sp="$(spent)"
  [ "$sp" = "INCOMPLETE" ] && { log "incomplete ledger; NOT launching"; exit 1; }
  read -r HARD BUDGET <<<"$(python -c "
import math; cap, sp, rate, slack, mx = $CU_CAP, $sp, $CU_RATE, $SLACK_MIN, $MAX_HARD_MIN
h = min(mx, math.floor((cap - sp) / rate * 60) - slack); print(h, h - 3)")"
  log "CU: cap $CU_CAP, spent $sp -> HARD_MIN $HARD BUDGET_MIN $BUDGET (worst case $(python -c "print(round($sp + ($HARD + $SLACK_MIN) / 60 * $CU_RATE, 2))") CU)"
  if [ "$HARD" -lt "$MIN_HARD_MIN" ]; then log "CU cap: HARD_MIN $HARD < $MIN_HARD_MIN; NOT launching"; exit 1; fi
  [ -f "$R/wrapper.log" ] && mv "$R/wrapper.log" "$R/wrapper.fail$i.log"
  before_hosts="$(echo "$s" | grep -oE 'gpu-[a-z0-9-]+' | sort)"
  b0="$(balance)"
  [ -z "$b0" ] && { log "could not read CU balance; retrying"; sleep 60; continue; }
  echo "attempt $i before $b0 after" > "$R/cu.txt.tmp"
  log "attempt $i start (balance $b0)"

  SESSION="$SESSION" R="$R" TARBALL="$TARBALL" bash scripts/qwen35_drl_upload.sh > "$R/upload.log" 2>&1 &
  UP_PID=$!

  QWEN35DRL_DEADLINE_MIN="$((BUDGET - 3))" LOCAL_OUT="$R" RUN="qwen35_drl2" SESSION="$SESSION" \
    BUDGET_MIN="$BUDGET" HARD_MIN="$HARD" MAX_VM_MIN="$((HARD + 10))" POLL_SEC=90 REQUIRE_HW=L4 \
    PULL_MIN=15 EXEC_TIMEOUT=300 bash scripts/gpu_session.sh qwen35_drl > "$R/wrapper.log" 2>&1
  wrc=$?
  touch "$R/retry.finished"
  kill "$UP_PID" 2>/dev/null || true
  wait "$UP_PID" 2>/dev/null || true

  b1="$(balance)"; for _ in 1 2 3; do [ -n "$b1" ] && break; sleep 30; b1="$(balance)"; done
  rm -f "$R/cu.txt.tmp"
  echo "attempt $i before $b0 after ${b1:-UNKNOWN} at $(date '+%F %T') wrapper_rc $wrc" >> "$R/cu.txt"
  log "attempt $i wrapper rc=$wrc; balance $b0 -> ${b1:-UNKNOWN}"
  [ -z "$b1" ] && { log "could not read balance after attempt; stopping"; exit 1; }
  if grep -aq "Session READY" "$R/wrapper.log"; then
    log "attempt $i got a VM; finished; never relaunching"
    log "sessions now: $(sessions | tr '\n' ' ' | cut -c1-300)"
    exit 0
  fi
  rm -f "$R/retry.finished"
  after_hosts="$(sessions | grep -oE 'gpu-[a-z0-9-]+' | sort)"
  new="$(comm -13 <(echo "$before_hosts") <(echo "$after_hosts") | grep -- '-l4-' | tr '\n' ' ')"
  if [ -n "${new// /}" ]; then log "new L4 host(s) appeared during refused attempt: $new; NOT retrying"; exit 1; fi
  log "attempt $i: no L4: $(grep -aiE 'error|unavail|toomany|quota|refused' "$R/wrapper.log" | head -3 | tr '\n' ' ' | cut -c1-300)"
  sleep "$WAIT_SEC"
done
touch "$R/retry.finished"
log "no L4 after $TRIES attempts"
exit 1
