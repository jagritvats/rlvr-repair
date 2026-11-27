"""Check that data v1.1 differs from v1 only in the owner/FORCE sentence (see DATA_VERSIONS.md).

  python scripts/diff_data_versions.py

For every file pair (train/val/test splits, OOD suite) it checks: same task ids in the same order, every
field other than `prompt` byte-identical (as parsed JSON), and each prompt either identical or equal to the
v1 prompt with exactly one OWNER_REQ_FROZEN replaced by OWNER_REQ_CLARIFIED. Exit code 1 on any other change.
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tasks.gen.rls_gen import OWNER_REQ_CLARIFIED, OWNER_REQ_FROZEN  # noqa: E402

PAIRS = [(f"data/pg_rls_migrations/{s}.jsonl", f"data/pg_rls_migrations_v1.1/{s}.jsonl") for s in ("train", "val", "test")]
PAIRS.append(("data/pg_rls_migrations_ood/ood.jsonl", "data/pg_rls_migrations_ood_v1.1/ood.jsonl"))


def load(p: str) -> list[dict]:
    with open(os.path.join(ROOT, p), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def main() -> int:
    problems: list[str] = []
    tot = {"tasks": 0, "identical": 0, "owner_sentence_only": 0, "other": 0}
    print(f"{'file':44} {'tasks':>6} {'identical':>9} {'owner-only':>10} {'other':>6}  (rls changed / rls total)")
    for a, b in PAIRS:
        va, vb = load(a), load(b)
        c = {"tasks": len(va), "identical": 0, "owner_sentence_only": 0, "other": 0}
        rls_changed = rls_total = 0
        if [t["id"] for t in va] != [t["id"] for t in vb]:
            problems.append(f"{b}: task ids or order differ from {a}")
        for ta, tb in zip(va, vb):
            rls_total += ta["family"] == "rls"
            other = sorted(k for k in set(ta) | set(tb) if k != "prompt" and ta.get(k) != tb.get(k))
            if ta["prompt"] == tb["prompt"] and not other:
                c["identical"] += 1
            elif (not other and ta["prompt"].count(OWNER_REQ_FROZEN) == 1
                  and ta["prompt"].replace(OWNER_REQ_FROZEN, OWNER_REQ_CLARIFIED) == tb["prompt"]):
                c["owner_sentence_only"] += 1
                rls_changed += ta["family"] == "rls"
                if ta["family"] != "rls":
                    problems.append(f"{ta['id']}: non-RLS task changed")
            else:
                c["other"] += 1
                problems.append(f"{ta['id']}: unexpected change (fields {other}, prompt "
                                f"{'same' if ta['prompt'] == tb['prompt'] else 'differs'})")
        for k in tot:
            tot[k] += c[k]
        print(f"{b:44} {c['tasks']:>6} {c['identical']:>9} {c['owner_sentence_only']:>10} {c['other']:>6}"
              f"  ({rls_changed}/{rls_total})")
    print(f"{'TOTAL':44} {tot['tasks']:>6} {tot['identical']:>9} {tot['owner_sentence_only']:>10} {tot['other']:>6}")
    if problems:
        print(f"\n{len(problems)} PROBLEMS:")
        for p in problems[:50]:
            print(" -", p)
        return 1
    print("OK: v1.1 differs from v1 only in the owner sentence")
    return 0


if __name__ == "__main__":
    sys.exit(main())
