"""Dump the exact 1-shot frontier prompts (same construction as scripts/frontier_baseline.py) to JSONL,
so providers that run outside the Python env (claude / codex CLIs, plain-stdlib opencode client) see
byte-identical messages.

  python scripts/dump_prompts.py --split test --out runs/prompts/test.jsonl
  python scripts/dump_prompts.py --tasks-file data/pg_rls_migrations_ood/ood.jsonl --out runs/prompts/ood.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from frontier_baseline import one_shot_messages  # noqa: E402
from tasks.registry import get_plugin  # noqa: E402

# the shots every existing frontier row used (recorded in results/control/frontier_glm53_*.raw.jsonl)
SHOT_IDS = {"rls-real_estate-007", "mig-deliveries-check_validated-3"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="pg_rls_migrations")
    ap.add_argument("--split", default="test")
    ap.add_argument("--tasks-file", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    plugin = get_plugin(a.task)
    if a.tasks_file:
        tasks = [json.loads(l) for l in open(a.tasks_file, encoding="utf-8") if l.strip()]
    else:
        tasks = plugin.load_split(a.split)
    shots = {}
    for t in plugin.load_split("train"):
        if t["id"] in SHOT_IDS and t["family"] not in shots:
            shots[t["family"]] = t
    assert {s["id"] for s in shots.values()} == SHOT_IDS, shots.keys()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps({"id": t["id"], "family": t["family"],
                                "shot_ids": {k: v["id"] for k, v in shots.items()},
                                "messages": one_shot_messages(plugin, t, shots)}) + "\n")
    print(f"wrote {len(tasks)} prompts to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
