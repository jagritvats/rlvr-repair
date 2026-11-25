"""Collect the hand-authored OOD suite into data/pg_rls_migrations_ood/ood.jsonl (+ manifest.json).

  python -m tasks.ood.build
The tasks are hand-written in tasks/ood/{rls_a,rls_b,mig}.py; nothing here is generated.
"""
from __future__ import annotations

import collections
import hashlib
import importlib
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "data", "pg_rls_migrations_ood")
MODULES = ("tasks.ood.rls_a", "tasks.ood.rls_b", "tasks.ood.mig")


def main() -> None:
    tasks = []
    for m in MODULES:
        tasks += importlib.import_module(m).TASKS
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for t in tasks:
        t["split"] = "ood"
    os.makedirs(OUT, exist_ok=True)
    body = "".join(json.dumps(t, sort_keys=True) + "\n" for t in tasks)
    with open(os.path.join(OUT, "ood.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(body)
    man = {"n": len(tasks), "sha256": hashlib.sha256(body.encode()).hexdigest(),
           "by_family": dict(collections.Counter(t["family"] for t in tasks)),
           "by_template": dict(collections.Counter(t["template_id"] for t in tasks)),
           "modules": list(MODULES)}
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=2, sort_keys=True)
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
