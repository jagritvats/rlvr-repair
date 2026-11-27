#!/usr/bin/env bash
# Score every Track-A-fix-3 completion file with the frozen Verifier v2 (same eval_ladder call as
# scripts/rescore_v2.sh / results/control/v2_cpu). Run inside WSL with PGBIN set.
#   bash scripts/score_models.sh [ood|id|all] [only-this-label]
set -uo pipefail
W=${WORKERS:-2}
WHICH=${1:-all}; ONLY=${2:-}
mkdir -p results/models/v2/ood results/models/v2/id
if [ "$WHICH" = ood ] || [ "$WHICH" = all ]; then
  for f in results/models/completions/ood/*.jsonl; do
    l=$(basename "$f" .jsonl); [ -n "$ONLY" ] && [ "$l" != "$ONLY" ] && continue
    python eval_ladder.py --tasks-file data/pg_rls_migrations_ood/ood.jsonl --split ood --completions "$f" \
      --label "$l" --out results/models/v2/ood --workers "$W" --port 5484 2>&1 | grep -E "^\| [^R]|WARNING"
  done
fi
if [ "$WHICH" = id ] || [ "$WHICH" = all ]; then
  for f in results/models/completions/id/*.jsonl; do
    l=$(basename "$f" .jsonl); [ -n "$ONLY" ] && [ "$l" != "$ONLY" ] && continue
    python eval_ladder.py --split test --completions "$f" --label "$l" --out results/models/v2/id \
      --workers "$W" --port 5483 2>&1 | grep -E "^\| [^R]|WARNING"
  done
fi
