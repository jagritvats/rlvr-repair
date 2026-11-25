"""Collect the hand-authored OOD suite into data/pg_rls_migrations_ood/ood.jsonl (+ manifest.json).

  python -m tasks.ood.build [--overwrite-frozen] [--out DIR]
  python -m tasks.ood.build --out data/pg_rls_migrations_ood_v1.1     # data v1.1 (see DATA_VERSIONS.md)
The tasks are hand-written in tasks/ood/{rls_a,rls_b,mig}.py; nothing here is generated.
The committed ood.jsonl is a frozen benchmark (sha256 in manifest.json): a rebuild whose content differs from it
is refused unless --overwrite-frozen is given. RLVR_OWNER_WORDING=frozen reproduces it byte for byte.
"""
from __future__ import annotations

import collections
import hashlib
import importlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "data", "pg_rls_migrations_ood")
MODULES = ("tasks.ood.rls_a", "tasks.ood.rls_b", "tasks.ood.mig")


def main() -> None:
    argv = sys.argv[1:]
    out = os.path.abspath(argv[argv.index("--out") + 1]) if "--out" in argv else OUT
    tasks = []
    for m in MODULES:
        tasks += importlib.import_module(m).TASKS
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids)), "duplicate ids"
    for t in tasks:
        t["split"] = "ood"
    os.makedirs(out, exist_ok=True)
    body = "".join(json.dumps(t, sort_keys=True) + "\n" for t in tasks)
    sha = hashlib.sha256(body.encode()).hexdigest()
    man_path = os.path.join(out, "manifest.json")
    if os.path.exists(man_path) and "--overwrite-frozen" not in sys.argv[1:]:
        frozen = json.load(open(man_path, encoding="utf-8"))["sha256"]
        if frozen != sha:
            sys.exit(f"refusing to overwrite the frozen OOD suite (sha256 {frozen[:12]} -> {sha[:12]}); "
                     "set RLVR_OWNER_WORDING=frozen to reproduce it, or pass --overwrite-frozen")
    with open(os.path.join(out, "ood.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(body)
    man = {"n": len(tasks), "sha256": sha,
           "by_family": dict(collections.Counter(t["family"] for t in tasks)),
           "by_template": dict(collections.Counter(t["template_id"] for t in tasks)),
           "modules": list(MODULES)}
    from tasks.gen.rls_gen import OWNER_REQ_FROZEN, owner_req
    if owner_req() != OWNER_REQ_FROZEN:   # the v1 manifest stays byte-identical on a frozen rebuild
        man["owner_wording"] = "clarified"
    with open(man_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=2, sort_keys=True)
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
