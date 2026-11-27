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
LOCAL_OUT="${LOCAL_OUT:-$ROOT/runs/$RUN}"   # override to keep large artifacts outside the repo
JOB="$ROOT/scripts/colab_gpu_job.py"
mkdir -p "$LOCAL_OUT"
# forward every DOCRAG_* / NEWMODEL_* / QWEN35* knob to the VM job
DR_ENV=()
while IFS='=' read -r k v; do [ -n "$k" ] && DR_ENV+=(--env "$k=$v"); done < <(env | grep -E '^(DOCRAG|NEWMODEL|QWEN35FIT|QWEN35SFT|QWEN35DRL)_' || true)

job() {  # job ACTION [extra --env ...]   (retries: colab exec sometimes dies with "Connection was lost")
  local action="$1"; shift
  local i
  for i in 1 2 3; do
    # local timeout: after a "Connection was lost" the CLI can hang forever (seen 3x)
    if timeout "${EXEC_TIMEOUT:-420}" colab exec -s "$SESSION" -f "$JOB" --timeout 600 --env "JOB_ACTION=$action" --env "JOB_PHASE=$PHASE" \
        --env "RUN=$RUN" --env "BUDGET_MIN=$BUDGET_MIN" --env "GRPO_STEPS=${GRPO_STEPS:-400}" \
        --env "MODEL=${MODEL:-unsloth/Qwen3-4B}" --env "QUANT=${QUANT:-4bit}" --env "GRPO_ARGS=${GRPO_ARGS:-}"         --env "ADAPTERS_BYTES=${ADAPTERS_BYTES:-0}" ${DR_ENV[@]+"${DR_ENV[@]}"} "$@"; then
      return 0
    fi
    echo "[gpu_session] colab exec $action failed (attempt $i); retrying in 15s" >&2
    sleep 15
  done
  return 1
}

job1() {  # single attempt, short local timeout (cleanup: retries would burn VM time)
  timeout "${2:-240}" colab exec -s "$SESSION" -f "$JOB" --timeout 300 --env "JOB_ACTION=$1" --env "RUN=$RUN" \
    --env "COLLECT=${COLLECT_MODE:-light}"
}
VM_T0=""
MAX_VM_MIN="${MAX_VM_MIN:-150}"     # cleanup skips the large (adapter) download when the VM is near this age
vm_left() { if [ -z "$VM_T0" ]; then echo 999; else echo $(( MAX_VM_MIN - ($(date +%s) - VM_T0) / 60 )); fi; }

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  echo "[gpu_session] cleanup (rc=$rc): collecting + downloading artifacts, then stopping $SESSION (vm_left=$(vm_left) min)"
  # 1) small results-only tarball first (no weights), so results survive a failed large download
  COLLECT_MODE=results job1 collect >/dev/null 2>&1 || echo "[gpu_session] results collect failed"
  for t in 1 2; do
    timeout 240 colab download -s "$SESSION" /content/out_results.tar.gz "$LOCAL_OUT/out_results.tar.gz" && break
    echo "[gpu_session] results download failed ($t)"
  done
  # 2) full light tarball (includes the final LoRA), only while the VM-age budget allows it
  if [ "$(vm_left)" -ge 10 ]; then
    COLLECT_MODE=light job1 collect >/dev/null 2>&1 || echo "[gpu_session] light collect failed"
    for t in 1 2; do
      if [ "$(vm_left)" -lt 6 ]; then echo "[gpu_session] VM-age budget exhausted; skipping full download"; break; fi
      if timeout 420 colab download -s "$SESSION" /content/out.tar.gz "$LOCAL_OUT/out.tar.gz.part"; then
        mv "$LOCAL_OUT/out.tar.gz.part" "$LOCAL_OUT/out.tar.gz"; break
      fi
      echo "[gpu_session] full download failed ($t)"
    done
  else
    echo "[gpu_session] VM-age budget low ($(vm_left) min); skipping the full download"
  fi
  for t in 1 2 3; do timeout 120 colab stop -s "$SESSION" && break; echo "[gpu_session] stop failed ($t)"; sleep 10; done
  timeout 60 colab sessions || true
  timeout 60 colab usage || true
  exit $rc
}

echo "[gpu_session] usage before:"; timeout 60 colab usage || true
trap cleanup EXIT INT TERM          # armed before `colab new` so a half-created VM is still stopped
if [ "${ATTACH:-0}" != 1 ]; then
  colab new -s "$SESSION" --gpu L4
  VM_T0=$(date +%s)
  # record which VM is ours (name -> host id) and refuse anything that is not the required GPU (hardware match)
  timeout 60 colab sessions 2>&1 | grep "\[$SESSION\]" > "$LOCAL_OUT/session_id.txt" || true
  echo "[gpu_session] own session: $(cat "$LOCAL_OUT/session_id.txt")"
  if [ -n "${REQUIRE_HW:-}" ] && ! grep -q "Hardware: $REQUIRE_HW" "$LOCAL_OUT/session_id.txt"; then
    echo "[gpu_session] session is not $REQUIRE_HW; stopping it"; exit 3
  fi
fi

if [ "${ATTACH:-0}" != 1 ]; then
  python "$ROOT/scripts/make_bundle.py" "$LOCAL_OUT/bundle.tar.gz"
  timeout 300 colab upload -s "$SESSION" "$LOCAL_OUT/bundle.tar.gz" /content/bundle.tar.gz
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
    if COLLECT_MODE=results job1 collect 180 >/dev/null 2>&1 && \
       timeout 240 colab download -s "$SESSION" /content/out_results.tar.gz "$LOCAL_OUT/out.partial.tar.gz" >/dev/null 2>&1; then
      echo "[gpu_session] periodic pull ok -> $LOCAL_OUT/out.partial.tar.gz"
    else
      echo "[gpu_session] periodic pull failed (continuing)"
    fi
    last_pull=$(date +%s)
  fi
  st="$(job1 status 180 2>&1 || true)"   # single bounded attempt: a hung exec must not delay the HARD_MIN check
  echo "----- [gpu_session] ${elapsed} min -----"
  echo "$st" | tail -40
  echo "$st" > "$LOCAL_OUT/last_status.txt"
  if echo "$st" | grep -qE "STATUS: (DONE|.*FAILED)"; then
    echo "[gpu_session] phase finished: $(echo "$st" | grep STATUS:)"; break
  fi
  if echo "$st" | grep -q "alive=False" && ! echo "$st" | grep -q "STATUS: DONE"; then
    echo "[gpu_session] runner not alive and not DONE; stopping"; break
  fi
  vm_age=$(( ($(date +%s) - ${VM_T0:-$t0}) / 60 ))   # HARD_MIN counts VM age (from `colab new`), not time since launch
  if [ "$vm_age" -ge "$HARD_MIN" ]; then
    echo "[gpu_session] local hard limit ${HARD_MIN} min of VM age reached; killing runner"; job1 kill 120 || true; break
  fi
done
# cleanup trap downloads + stops
