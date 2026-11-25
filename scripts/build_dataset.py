"""Build data/pg_rls_migrations/{train,val,test}.jsonl from both generators (deterministic).

Checks: unique ids, no template shared across splits, no table name shared across splits
(across families too). Writes manifest.json with counts and sha256 per file.
The committed splits are frozen: a rebuild whose content differs from manifest.json is refused unless
--overwrite-frozen is given. RLVR_OWNER_WORDING=frozen reproduces them byte for byte (tasks/gen/rls_gen.py).
"""
import argparse
import collections
import hashlib
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tasks.gen import mig_gen, rls_gen  # noqa: E402

OUT = os.path.join(ROOT, "data", "pg_rls_migrations")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite-frozen", action="store_true",
                    help="allow replacing committed splits whose sha256 would change (they are frozen)")
    a = ap.parse_args()
    tasks = rls_gen.generate(a.seed) + mig_gen.generate(a.seed)
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids)), "duplicate ids"
    tpl, tabs = collections.defaultdict(set), collections.defaultdict(set)
    for t in tasks:
        tpl[t["split"]].add(t["template_id"])
        tabs[t["split"]] |= {m.lower() for m in re.findall(r"CREATE TABLE\s+(\w+)", t["setup_sql"], re.I)}
    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        assert not tpl[s1] & tpl[s2], (s1, s2, tpl[s1] & tpl[s2])
        assert not tabs[s1] & tabs[s2], (s1, s2, tabs[s1] & tabs[s2])
    os.makedirs(OUT, exist_ok=True)
    bodies = {}
    for split in ("train", "val", "test"):
        rows = sorted((t for t in tasks if t["split"] == split), key=lambda t: t["id"])
        random.Random(f"{a.seed}-{split}").shuffle(rows)
        bodies[split] = (rows, "".join(json.dumps(t, ensure_ascii=False, sort_keys=True) + "\n" for t in rows))
    man_path = os.path.join(OUT, "manifest.json")
    if os.path.exists(man_path) and not a.overwrite_frozen:
        frozen = json.load(open(man_path, encoding="utf-8"))["splits"]
        changed = [s for s, (_, body) in bodies.items()
                   if frozen.get(s, {}).get("sha256") != hashlib.sha256(body.encode("utf-8")).hexdigest()]
        if changed:
            sys.exit(f"refusing to overwrite frozen splits {changed} (sha256 differs from manifest.json); "
                     "set RLVR_OWNER_WORDING=frozen to reproduce them, or pass --overwrite-frozen")
    manifest = {"seed": a.seed, "splits": {}}
    for split in ("train", "val", "test"):
        rows, body = bodies[split]
        path = os.path.join(OUT, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(body)
        fam = collections.Counter(t["family"] for t in rows)
        manifest["splits"][split] = {
            "n": len(rows), "by_family": dict(fam),
            "templates": sorted(tpl[split]),
            "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
        }
        print(f"{split}: {len(rows)} {dict(fam)}")
    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
