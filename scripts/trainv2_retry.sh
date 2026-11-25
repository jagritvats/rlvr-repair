#!/usr/bin/env bash
# Data v2 retraining launcher for ONE run = (variant, seed) (RUNBOOK_TRAIN_V2.md). Modelled on runs/passk/retry.sh and
# scripts/grpofull_retry.sh.
#   bash scripts/trainv2_retry.sh <variant> <seed>       variant: prog | prog+grok   seed: 0 | 1 | 2
# One L4 VM per run, session name rlvr-v2-<variant>-s<seed> (variant "prog+grok" is written "prog_grok"). The run does
# SFT-full-v2 (train seed 3407+seed) -> gate -> GRPO from THAT run's selected SFT adapter (seed-matched) -> evals.
#
# Guards / stop rules (any failure: no launch, exit 1):
#   * per-session duplicate guard: never launch if rlvr-v2-<variant>-s<seed> already exists or its results are
#     already downloaded; never relaunch after a VM was obtained ("Session READY")
#   * parallelism: at most MAX_PARALLEL (default 2) Colab sessions at once; a local lock (mkdir) serialises the
#     "count sessions -> colab new -> Session READY" window across launchers, so two lanes cannot both create a VM
#   * CU cap: the first launch records the starting balance in $RUNS/cu_ledger.txt; a run is launched only if
#     (start - balance) + RUN_CU_MAX * (in-flight rlvr-v2 sessions + 1) <= CU_CAP (default 40, RUN_CU_MAX 7.5)
#   * VM age: gpu_session.sh HARD_MIN (default 240 min) kills and stops the VM no matter what
set -u
VARIANT="${1:?usage: trainv2_retry.sh prog|prog+grok SEED}"
SEED="${2:?usage: trainv2_retry.sh prog|prog+grok SEED}"
case "$VARIANT" in prog|prog+grok) ;; *) echo "variant must be prog or prog+grok"; exit 1;; esac
case "$SEED" in 0|1|2) ;; *) echo "seed must be 0, 1 or 2"; exit 1;; esac
WT="$(cd "$(dirname "$0")/.." && pwd)"
TAG="$(echo "$VARIANT" | tr '+' '_')"
RUNS="${RUNS:-E:/dev/research/trackA/train_v2_runs}"       # Windows-style: native colab.exe cannot read /e/...
R="$RUNS/${TAG}_s$SEED"
SESSION="rlvr-v2-$TAG-s$SEED"
MAX_PARALLEL="${MAX_PARALLEL:-2}"
CU_CAP="${CU_CAP:-40}"
RUN_CU_MAX="${RUN_CU_MAX:-7.5}"
LOCK="$RUNS/.launch.lock"
cd "$WT"
export MSYS_NO_PATHCONV=1 PYTHONIOENCODING=utf-8
mkdir -p "$R"
rm -f "$R/retry.finished"
finish() { [ "$(cat "$LOCK/owner" 2>/dev/null)" = "$SESSION" ] && rm -rf "$LOCK"; touch "$R/retry.finished"; }
trap finish EXIT

if [ "$VARIANT" = "prog+grok" ] && [ ! -f data/pg_rls_migrations_v2/train_grok.jsonl ]; then
  echo "prog+grok needs data/pg_rls_migrations_v2/train_grok.jsonl (not produced; see DATA_V2.md)"; exit 1
fi
python -m pytest -q tests/test_gen_v2.py -k "manifest or deterministic or select_v2" >/dev/null 2>&1 \
  || { echo "data v2 integrity tests failed; NOT launching"; exit 1; }

acquire_lock() {   # mkdir is atomic; a lock older than 30 min is stale (its holder died)
  while ! mkdir "$LOCK" 2>/dev/null; do
    if [ -n "$(find "$LOCK" -maxdepth 0 -mmin +30 2>/dev/null)" ]; then echo "removing stale lock"; rm -rf "$LOCK"; continue; fi
    sleep 20
  done
  echo "$SESSION" > "$LOCK/owner"
}
release_lock() { [ "$(cat "$LOCK/owner" 2>/dev/null)" = "$SESSION" ] && rm -rf "$LOCK"; }

sessions() { timeout 60 colab sessions 2>&1; }
n_active() { echo "$1" | grep -o '\[[A-Za-z0-9_.-]*\]' | sort -u | wc -l; }
n_v2() { echo "$1" | grep -o '\[rlvr-v2-[A-Za-z0-9_.-]*\]' | sort -u | wc -l; }

cu_ok() {   # $1 = number of in-flight rlvr-v2 sessions
  local bal start
  bal="$(timeout 60 colab usage 2>&1 | sed -n 's/.*Current balance: *\([0-9.]*\).*/\1/p' | head -1)"
  [ -z "$bal" ] && { echo "could not read the CU balance"; return 1; }
  [ -f "$RUNS/cu_ledger.txt" ] || echo "$bal" > "$RUNS/cu_ledger.txt"
  start="$(head -1 "$RUNS/cu_ledger.txt")"
  python - "$start" "$bal" "$1" "$RUN_CU_MAX" "$CU_CAP" <<'EOF'
import sys
start, bal, inflight, run_max, cap = map(float, sys.argv[1:])
need = (start - bal) + run_max * (inflight + 1)
print(f"CU: start {start:.2f}, balance {bal:.2f}, spent {start - bal:.2f}, in flight {int(inflight)}, "
      f"projected {need:.2f} / cap {cap:.0f}")
sys.exit(0 if need <= cap else 1)
EOF
}

for i in 1 2 3 4 5 6; do
  if [ -f "$R/out.tar.gz" ] || [ -f "$R/out_results.tar.gz" ]; then echo "results already downloaded; NOT launching"; exit 0; fi
  acquire_lock
  while true; do
    s="$(sessions)"; rc=$?
    if echo "$s" | grep -q "\[$SESSION\]"; then echo "$(date +%T) $SESSION already exists; NOT launching"; exit 1; fi
    if [ $rc -eq 0 ] && { echo "$s" | grep -q "No active sessions" || [ "$(n_active "$s")" -lt "$MAX_PARALLEL" ]; }; then
      break
    fi
    echo "$(date +%T) waiting for a free slot ($(n_active "$s") active): $(echo "$s" | tr '\n' ' ' | cut -c1-160)"
    release_lock; sleep 180; acquire_lock
  done
  inflight=$(echo "$s" | grep -q "No active sessions" && echo 0 || n_v2 "$s")
  cu_ok "$inflight" || { echo "CU cap reached; NOT launching"; exit 1; }
  [ -f "$R/wrapper.log" ] && mv "$R/wrapper.log" "$R/wrapper.fail$i.log"
  TRAINV2_VARIANT="$VARIANT" TRAINV2_SEED="$SEED" LOCAL_OUT="$R" RUN="v2_${TAG}_s$SEED" SESSION="$SESSION" \
    BUDGET_MIN="${BUDGET_MIN:-225}" HARD_MIN="${HARD_MIN:-240}" MAX_VM_MIN="${MAX_VM_MIN:-255}" POLL_SEC=120 \
    PULL_MIN=30 EXEC_TIMEOUT=300 bash scripts/gpu_session.sh trainv2 > "$R/wrapper.log" 2>&1 &
  wpid=$!
  # hold the lock until this VM exists (or the wrapper gave up), so another lane counts it
  for _ in $(seq 1 120); do
    grep -aq "Session READY" "$R/wrapper.log" 2>/dev/null && break
    kill -0 "$wpid" 2>/dev/null || break
    sleep 5
  done
  release_lock
  wait "$wpid"
  if grep -aq "Session READY" "$R/wrapper.log"; then echo "attempt $i got a VM; wrapper finished; never relaunching"; exit 0; fi
  echo "attempt $i: no L4 at $(date +%T)"
  sleep 60
done
