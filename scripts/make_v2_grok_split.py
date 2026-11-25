"""Ablation split for the trainv2 phase (TRAINV2_VARIANT=prog+grok): data/pg_rls_migrations_v2_grok/ =
v2 train + data/pg_rls_migrations_v2/train_grok.jsonl, with v2 val/test unchanged.

train_grok.jsonl does NOT exist: xAI's terms could not be verified (DATA_V2.md, "Grok"), so no Grok-written task was
produced. This script refuses to run without it, and refuses rows without provenance or with a failed check, so the
variant cannot start by accident. Each row must carry provenance {"source": "grok", "model": ..., "call_id": ...}
and "checks": {"verifier_v2": "pass", "contamination": "pass"}.
"""
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "pg_rls_migrations_v2")
DST = os.path.join(ROOT, "data", "pg_rls_migrations_v2_grok")


def main() -> int:
    grok = os.path.join(SRC, "train_grok.jsonl")
    if not os.path.exists(grok):
        print(f"{grok} not found: the prog+grok variant needs a validated Grok split (see DATA_V2.md)")
        return 2
    rows = [json.loads(l) for l in open(grok, encoding="utf-8") if l.strip()]
    bad = [r.get("id") for r in rows if (r.get("provenance") or {}).get("source") != "grok"
           or (r.get("checks") or {}).get("verifier_v2") != "pass" or (r.get("checks") or {}).get("contamination") != "pass"]
    if bad:
        print(f"{len(bad)} grok rows lack provenance or passing checks, e.g. {bad[:5]}")
        return 3
    os.makedirs(DST, exist_ok=True)
    with open(os.path.join(DST, "train.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(open(os.path.join(SRC, "train.jsonl"), encoding="utf-8").read())
        f.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    for s in ("val.jsonl", "test.jsonl"):
        shutil.copy(os.path.join(SRC, s), os.path.join(DST, s))
    print(f"wrote {DST}: v2 train + {len(rows)} grok rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
