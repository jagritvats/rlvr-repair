#!/usr/bin/env bash
# Official Verifier v2 pass on a CPU VM (run inside /content/work via scripts/remote_bootstrap.py RUN_CMD).
# 1) unit tests  2) every in-distribution + OOD task: reference passes, negatives + broken input fail
# 3) re-score every row's saved completions with the same verifier -> /content/v2/{id,ood}/
set -uo pipefail
W=${WORKERS:-2}
mkdir -p /content/v2/id /content/v2/ood
python -m pytest -q tests 2>&1 | tail -3
python scripts/check_tasks.py --jsonl data/pg_rls_migrations/train.jsonl data/pg_rls_migrations/val.jsonl \
  data/pg_rls_migrations/test.jsonl --workers "$W" --port 5481 2>&1 | tail -4
python scripts/check_tasks.py --jsonl data/pg_rls_migrations_ood/ood.jsonl --workers "$W" --port 5482 2>&1 | tail -40
for f in results/control/completions/id/*.jsonl; do
  python eval_ladder.py --split test --completions "$f" --label "$(basename "$f" .jsonl)" --out /content/v2/id \
    --workers "$W" --port 5483 2>&1 | grep -E "^\| [^R]"
done
for f in results/control/completions/ood/*.jsonl; do
  python eval_ladder.py --tasks-file data/pg_rls_migrations_ood/ood.jsonl --split ood --completions "$f" \
    --label "$(basename "$f" .jsonl)" --out /content/v2/ood --workers "$W" --port 5484 2>&1 | grep -E "^\| [^R]"
done
python eval_ladder.py --split test --oracle --label oracle --out /content/v2/id --workers "$W" --port 5483 2>&1 | grep -E "^\| [^R]"
python eval_ladder.py --tasks-file data/pg_rls_migrations_ood/ood.jsonl --split ood --oracle --label oracle \
  --out /content/v2/ood --workers "$W" --port 5484 2>&1 | grep -E "^\| [^R]"
tar -czf /content/v2.tar.gz -C /content v2
echo "RESCORE_DONE $(ls /content/v2/id /content/v2/ood | wc -l) files"
