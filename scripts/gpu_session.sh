#!/usr/bin/env bash
# Local (Windows Git Bash) wrapper for one GPU phase on a persistent Colab L4 session.
#
#   scripts/gpu_session.sh smoke            # Phase 2: 15-step SFT + 15-step GRPO + tiny eval
#   scripts/gpu_session.sh full             # Phase 3: SFT -> eval base/sft -> GRPO -> eval
#   POLL_SEC=300 BUDGET_MIN=330 GRPO_STEPS=400 scripts/gpu_session.sh full
#
# The phase runs DETACHED on the VM; this script only polls with short `colab exec`
# calls, so a sleeping laptop / dropped stream does not kill training. If this
# script itself dies, re-run it with ATTACH=1 to resume polling the same session.
# The trap ALWAYS stops the session (and so the CU meter) on exit, error or Ctrl-C,
# after downloading /content/out.tar.gz.
set -euo pipefail
export MSYS_NO_PATHCONV=1 PYTHONUTF8=1 PYTHONIOENCODING=utf-8

# bash reads scripts incrementally: editing this file while an old instance runs corrupts that
# instance (it happened: a stale wrapper hit garbage, exited, and its trap stopped a newer run's VM).
# So always execute from a private copy.
if [ -z "${GPU_SESSION_COPY:-}" ]; then
  export GPU_SESSION_ROOT="$(cd "$(dirname "$0")/.." && (pwd -W 2>/dev/null || pwd))"
  _copy="$(mktemp "${TMPDIR:-/tmp}/gpu_session.XXXXXX.sh")"
  cp "$0" "$_copy"
  GPU_SESSION_COPY=1 exec bash "$_copy" "$@"
fi

PHASE="${1:?usage: gpu_session.sh smoke|full}"
RUN="${RUN:-$PHASE}"
SESSION="${SESSION:-rlvr-$RUN}"     # unique per run: a stale wrapper can never stop another run's VM
POLL_SEC="${POLL_SEC:-120}"
BUDGET_MIN="${BUDGET_MIN:-$([ "$PHASE" = smoke ] && echo 60 || echo 330)}"
HARD_MIN="${HARD_MIN:-$((BUDGET_MIN + 30))}"     # local backstop: stop the VM no matter what
# Windows-style path (D:/dev/...): with MSYS_NO_PATHCONV=1 native python/colab cannot read /d/dev/...
ROOT="$GPU_SESSION_ROOT"
LOCAL_OUT="$ROOT/runs/$RUN"
JOB="$ROOT/scripts/colab_gpu_job.py"
mkdir -p "$LOCAL_OUT"

job() {  # job ACTION [extra --env ...]   (retries: colab exec sometimes dies with "Connection was lost")
  local action="$1"; shift
  local i
  for i in 1 2 3; do
    # local timeout: after a "Connection was lost" the CLI can hang forever (seen 3x)
    if timeout "${EXEC_TIMEOUT:-420}" colab exec -s "$SESSION" -f "$JOB" --timeout 600 --env "JOB_ACTION=$action" --env "JOB_PHASE=$PHASE" \
        --env "RUN=$RUN" --env "BUDGET_MIN=$BUDGET_MIN" --env "GRPO_STEPS=${GRPO_STEPS:-400}" \
        --env "MODEL=${MODEL:-unsloth/Qwen3-4B}" --env "QUANT=${QUANT:-4bit}" --env "GRPO_ARGS=${GRPO_ARGS:-}"         --env "ADAPTERS_BYTES=${ADAPTERS_BYTES:-0}" "$@"; then
      return 0
    fi
    echo "[gpu_session] colab exec $action failed (attempt $i); retrying in 15s" >&2
    sleep 15
  done
  return 1
}

cleanup() {
  local rc=$?
  echo "[gpu_session] cleanup (rc=$rc): collecting + downloading artifacts, then stopping $SESSION"
  job collect --env COLLECT=light >/dev/null 2>&1 || true
  colab download -s "$SESSION" /content/out.tar.gz "$LOCAL_OUT/out.tar.gz" || echo "[gpu_session] download failed"
  colab stop -s "$SESSION" || true
  colab sessions || true
  colab usage || true
  exit $rc
}

echo "[gpu_session] usage before:"; colab usage
trap cleanup EXIT INT TERM          # armed before `colab new` so a half-created VM is still stopped
if [ "${ATTACH:-0}" != 1 ]; then
  colab new -s "$SESSION" --gpu L4
fi

if [ "${ATTACH:-0}" != 1 ]; then
  python "$ROOT/scripts/make_bundle.py" "$LOCAL_OUT/bundle.tar.gz"
  colab upload -s "$SESSION" "$LOCAL_OUT/bundle.tar.gz" /content/bundle.tar.gz
  job launch
  # optional large upload AFTER launch, so it overlaps with install/training (e.g. control phase adapters)
  if [ -n "${EXTRA_UPLOAD:-}" ]; then
    colab upload -s "$SESSION" "${EXTRA_UPLOAD%%::*}" "${EXTRA_UPLOAD##*::}" || echo "[gpu_session] EXTRA_UPLOAD failed"
  fi
fi

t0=$(date +%s)
last_pull=$t0
PULL_MIN="${PULL_MIN:-30}"          # periodic artifact download so a reclaimed VM loses <= PULL_MIN of results
while true; do
  sleep "$POLL_SEC"
  elapsed=$(( ($(date +%s) - t0) / 60 ))
  if [ $(( ($(date +%s) - last_pull) / 60 )) -ge "$PULL_MIN" ]; then
    if job collect --env COLLECT=light >/dev/null 2>&1 && \
       colab download -s "$SESSION" /content/out.tar.gz "$LOCAL_OUT/out.partial.tar.gz" >/dev/null 2>&1; then
      echo "[gpu_session] periodic pull ok -> $LOCAL_OUT/out.partial.tar.gz"
    else
      echo "[gpu_session] periodic pull failed (continuing)"
    fi
    last_pull=$(date +%s)
  fi
  st="$(job status 2>&1 || true)"
  echo "----- [gpu_session] ${elapsed} min -----"
  echo "$st" | tail -40
  echo "$st" > "$LOCAL_OUT/last_status.txt"
  if echo "$st" | grep -qE "STATUS: (DONE|.*FAILED)"; then
    echo "[gpu_session] phase finished: $(echo "$st" | grep STATUS:)"; break
  fi
  if echo "$st" | grep -q "alive=False" && ! echo "$st" | grep -q "STATUS: DONE"; then
    echo "[gpu_session] runner not alive and not DONE; stopping"; break
  fi
  if [ "$elapsed" -ge "$HARD_MIN" ]; then
    echo "[gpu_session] local hard limit ${HARD_MIN} min reached; killing runner"; job kill || true; break
  fi
done
# cleanup trap downloads + stops
