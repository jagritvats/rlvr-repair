#!/usr/bin/env bash
# Track A fix 3 generation driver (Windows host, Git Bash). Three independent lanes run in parallel.
cd "$(dirname "$0")/.."
ENV=D:/dev/research/.env
G="python scripts/more_models_gen.py"
mkdir -p runs/models/logs
lane_opencode() {
  for m in qwen4-max kimi-k3; do
    $G --provider opencode --model $m --prompts runs/prompts/ood.jsonl --out results/models/completions/ood/$m.jsonl --env-file $ENV || [ $? -ne 2 ] || return
  done
  $G --provider opencode --model gemini-4-argon --omit-thinking-field --prompts runs/prompts/ood.jsonl --out results/models/completions/ood/gemini-4-argon.jsonl --env-file $ENV || [ $? -ne 2 ] || return
  for m in qwen4-max kimi-k3; do
    $G --provider opencode --model $m --prompts runs/prompts/test.jsonl --out results/models/completions/id/$m.jsonl --env-file $ENV || [ $? -ne 2 ] || return
  done
}
lane_claude() {
  for m in haiku sonnet; do
    $G --provider claude --model $m --prompts runs/prompts/ood.jsonl --out results/models/completions/ood/claude-$m.jsonl
  done
  for m in sonnet haiku; do
    $G --provider claude --model $m --prompts runs/prompts/test.jsonl --out results/models/completions/id/claude-$m.jsonl
  done
}
lane_codex() {
  $G --provider codex --model gpt-6-luna --prompts runs/prompts/ood.jsonl --out results/models/completions/ood/codex-gpt-6-luna.jsonl
  $G --provider codex --model gpt-6-luna --prompts runs/prompts/test.jsonl --out results/models/completions/id/codex-gpt-6-luna.jsonl
}
lane_opencode > runs/models/logs/opencode.log 2>&1 &
lane_claude > runs/models/logs/claude.log 2>&1 &
lane_codex > runs/models/logs/codex.log 2>&1 &
wait
echo ALL_LANES_DONE
