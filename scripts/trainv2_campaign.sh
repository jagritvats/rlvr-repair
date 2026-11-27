#!/usr/bin/env bash
# Run the train-v2 campaign on up to two Colab VMs in parallel (RUNBOOK_TRAIN_V2.md): two lanes, each running its
# (variant, seed) list sequentially through scripts/trainv2_retry.sh, which enforces the per-session guard, the
# 2-session limit, the launch lock and the ~40 CU overall cap.
#   bash scripts/trainv2_campaign.sh                 # programmatic only: seeds 0,1,2
#   VARIANTS="prog prog+grok" bash scripts/trainv2_campaign.sh   # both variants (prog+grok only if train_grok exists)
set -u
WT="$(cd "$(dirname "$0")/.." && pwd)"
RUNS="${RUNS:-E:/dev/research/trackA/train_v2_runs}"
VARIANTS="${VARIANTS:-prog}"
cd "$WT"
mkdir -p "$RUNS"
runs=()
for v in $VARIANTS; do for s in 0 1 2; do runs+=("$v:$s"); done; done
lane_a=(); lane_b=()
for i in "${!runs[@]}"; do if [ $((i % 2)) -eq 0 ]; then lane_a+=("${runs[$i]}"); else lane_b+=("${runs[$i]}"); fi; done
lane() {
  local name="$1"; shift
  for r in "$@"; do
    echo "$(date +%T) [$name] start ${r%%:*} seed ${r##*:}"
    bash scripts/trainv2_retry.sh "${r%%:*}" "${r##*:}" || echo "$(date +%T) [$name] ${r} did not complete (see its retry log)"
  done
}
lane A "${lane_a[@]}" > "$RUNS/lane_A.log" 2>&1 &
sleep 300   # stagger: the launch lock already serialises VM creation, this just keeps the logs readable
[ ${#lane_b[@]} -gt 0 ] && lane B "${lane_b[@]}" > "$RUNS/lane_B.log" 2>&1 &
wait
echo "campaign finished: $(ls "$RUNS")"
