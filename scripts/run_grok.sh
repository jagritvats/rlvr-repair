#!/usr/bin/env bash
# Track A fix 3 addendum: xAI Grok via the Grok Build CLI (`grok -p`, user's Grok plan, $0 marginal).
# Two lanes in parallel (grok-4.7, grok-4.7-build-fast): OOD-45 then ID-86. A rate-limit / quota error
# (generator exit code 2) stops that lane and, via a sentinel file, the other lane before its next file.
cd "$(dirname "$0")/.."
G="python scripts/more_models_gen.py --provider grok"
STOPF=runs/models/grok_STOP
mkdir -p runs/models/logs
rm -f "$STOPF"
lane() {
  m=$1
  for split in ood:ood test:id; do
    [ -e "$STOPF" ] && { echo "sentinel: stopping $m"; return; }
    $G --model "$m" --prompts runs/prompts/${split%%:*}.jsonl --out results/models/completions/${split##*:}/$m.jsonl
    [ $? -eq 2 ] && { touch "$STOPF"; return; }
  done
}
lane grok-4.7 >> runs/models/logs/grok-4.7.log 2>&1 &
lane grok-4.7-build-fast >> runs/models/logs/grok-4.7-build-fast.log 2>&1 &
wait
echo ALL_GROK_LANES_DONE
