"""Build data/pg_rls_migrations_v2/{train,val,test}.jsonl (data v2, DATA_V2.md). Deterministic for a seed.

  python scripts/build_dataset_v2.py [--seed 0] [--overwrite-frozen] [--hard-dir E:/dev/research/trackA/hard_tasks]

Checks (any failure exits 1 and writes nothing):
  * unique ids; no theme and no table name shared across splits
  * contamination guard (tasks/gen_v2/contamination.py) against OOD v1 / v1.1 (45), hard15, the hard OOD suite and
    the v1 val/test names: blocked names / theme words, OOD preserve mechanism combos, lexical / structural / prompt
    similarity gates
Writes manifest.json (counts, sha256 per file, generator source sha256) and contamination_report.json.
Execution checks (reference passes, negatives fail) are separate: scripts/check_tasks.py --jsonl ... under Verifier v2.
Once committed, the splits are frozen: a rebuild whose content differs from manifest.json is refused unless
--overwrite-frozen is given.
"""
from __future__ import annotations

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

from tasks.gen_v2 import contamination as C  # noqa: E402
from tasks.gen_v2 import mig_v2, rls_v2  # noqa: E402

OUT = os.path.join(ROOT, "data", "pg_rls_migrations_v2")
GEN_FILES = ["tasks/gen_v2/vocab.py", "tasks/gen_v2/phrasing.py", "tasks/gen_v2/rls_v2.py", "tasks/gen_v2/mig_v2.py",
             "tasks/gen_v2/contamination.py", "scripts/build_dataset_v2.py"]
CREATE_TABLE = re.compile(r"CREATE TABLE\s+(?:[\w]+\.)?(\w+)", re.I)


def sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--hard-dir", default=None, help="hard OOD suite worktree (default RLVR_HARD_DIR or E:/...)")
    ap.add_argument("--overwrite-frozen", action="store_true")
    ap.add_argument("--small", action="store_true", help="tiny build for tests (not the committed data)")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    rt = {"train": 40, "val": 8, "test": 8} if a.small else None
    mt = {"train": 30, "val": 6, "test": 6} if a.small else None
    tasks = rls_v2.generate(a.seed, rt) + mig_v2.generate(a.seed, mt)
    problems: list[str] = []
    ids = [t["id"] for t in tasks]
    dup = [k for k, v in collections.Counter(ids).items() if v > 1]
    if dup:
        problems.append(f"duplicate ids {dup[:5]}")
    tpl, tabs = collections.defaultdict(set), collections.defaultdict(set)
    for t in tasks:
        tpl[t["split"]].add(t["template_id"])
        tabs[t["split"]] |= {m.lower() for m in CREATE_TABLE.findall(t["setup_sql"])}
    for s1, s2 in (("train", "val"), ("train", "test"), ("val", "test")):
        if tpl[s1] & tpl[s2]:
            problems.append(f"theme overlap {s1}/{s2}: {sorted(tpl[s1] & tpl[s2])[:5]}")
        if tabs[s1] & tabs[s2]:
            problems.append(f"table-name overlap {s1}/{s2}: {sorted(tabs[s1] & tabs[s2])[:5]}")
    refs = C.load_references(a.hard_dir)
    print("contamination references:", refs["n"], "|", "; ".join(refs["notes"]), flush=True)
    res = C.check(tasks, refs, combos_blocked=rls_v2.BLOCKED_SINGLE)
    problems += res["problems"]
    sim = res["similarity"]
    print("max similarity:", json.dumps(sim["max"]), flush=True)
    if problems:
        print(f"\nBUILD FAILED: {len(problems)} problems")
        for p in problems[:60]:
            print(" -", p)
        return 1

    # per reference task: the closest v2 task (for the report)
    by_ref = collections.defaultdict(lambda: {"lex": 0.0, "struct": 0.0, "prompt": 0.0})
    for r in sim["per_task"]:
        for k in ("lex", "struct", "prompt"):
            ref = r[f"{k}_ref"]
            if ref and r[k] > by_ref[ref][k]:
                by_ref[ref][k] = r[k]
    by_fam = {}
    for fam in ("rls", "migration"):
        rows = [r for r, t in zip(sim["per_task"], tasks) if t["family"] == fam]
        by_fam[fam] = {k: max((r[k] for r in rows), default=0.0) for k in ("lex", "struct", "prompt")}
    hard_ids = sorted(t["id"] for s, t in refs["sim_refs"] if s == "hard")
    report = {"thresholds": {"lex": C.LEX_MAX, "struct": C.STRUCT_MAX, "prompt": C.PROMPT_MAX},
              "max": sim["max"], "max_by_family": by_fam, "references": refs["n"], "notes": refs["notes"],
              "hard_dir": refs["hard_dir"], "hard_task_ids_sha256": hashlib.sha256("\n".join(hard_ids).encode()).hexdigest(),
              "hard_task_ids": hard_ids, "blocked_name_count": len(refs["names"]),
              "blocked_theme_words": sorted(refs["theme_words"]),
              "closest_v2_per_reference": dict(sorted(by_ref.items())), "problems": 0}

    bodies = {}
    for split in ("train", "val", "test"):
        rows = sorted((t for t in tasks if t["split"] == split), key=lambda t: t["id"])
        random.Random(f"v2-{a.seed}-{split}").shuffle(rows)
        bodies[split] = (rows, "".join(json.dumps(t, ensure_ascii=False, sort_keys=True) + "\n" for t in rows))
    man_path = os.path.join(out, "manifest.json")
    if os.path.exists(man_path) and not a.overwrite_frozen and not a.small:
        frozen = json.load(open(man_path, encoding="utf-8"))["splits"]
        changed = [s for s, (_, body) in bodies.items()
                   if frozen.get(s, {}).get("sha256") != hashlib.sha256(body.encode("utf-8")).hexdigest()]
        if changed:
            print(f"refusing to overwrite frozen v2 splits {changed}; pass --overwrite-frozen")
            return 1
    os.makedirs(out, exist_ok=True)
    manifest = {"version": "v2", "seed": a.seed, "owner_wording": "clarified", "verifier": "v2",
                "generator_sha256": {f: sha(os.path.join(ROOT, f)) for f in GEN_FILES},
                "grok_split": "not produced (xAI terms could not be verified; see DATA_V2.md)", "splits": {}}
    for split in ("train", "val", "test"):
        rows, body = bodies[split]
        path = os.path.join(out, f"{split}.jsonl")
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(body)
        manifest["splits"][split] = {
            "n": len(rows), "by_family": dict(collections.Counter(t["family"] for t in rows)),
            "n_bugs": dict(collections.Counter(len(t["bugs"]) for t in rows)),
            "themes": sorted({t["template_id"] for t in rows}),
            "drop_all_negative": sum(1 for t in rows if t["meta"].get("drop_all_negative")),
            "sha256": sha(path)}
        print(f"{split}: {len(rows)} {manifest['splits'][split]['by_family']}")
    with open(man_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    with open(os.path.join(out, "contamination_report.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, sort_keys=True)
        f.write("\n")
    print("BUILD OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
