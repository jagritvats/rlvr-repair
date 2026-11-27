"""Collect the hand-authored HARD OOD suite into data/pg_rls_migrations_ood_hard/ood_hard.jsonl (+ manifest.json).

  python -m tasks.ood_hard.build [--final] [--overwrite-frozen]

The tasks are hand-written in tasks/ood_hard/{rls_multi,rls_xobj,mig_hard}.py; nothing is generated. They were
authored as three parallel themes, mirroring the original 45-task suite:
  rls_multi  multi-policy and preserve RLS (role-scoped restrictive guards, column privileges, sharing tables ...)
  rls_xobj   cross-object RLS (partitions, triggers, sequences, invoker functions, updatable views, FK actions)
  mig_hard   hard zero-downtime migrations (partitioned tables, multi-step expand/contract, large-table
             constraints, concurrent-index edge cases)
RLS prompts use the CLARIFIED owner/FORCE wording (tasks.gen.rls_gen.owner_req(), non-frozen mode); the builder
refuses to run with RLVR_OWNER_WORDING=frozen.

Difficulty calibration: scripts/calibrate_ood_hard.py (claude -p haiku --effort low on every task = primary;
codex gpt-6-luna on a stratified subset; opencode-go/glm-5.3 was unavailable, weekly limit exhausted). Its ledger
(calibration_calls.jsonl) and calibration.json are summarised into the manifest; per-task meta records sources (real
PostgreSQL docs / threads the pattern is grounded in), the red-team runs (gpt-6.2-astra) and the calibrators. EXCLUDED
lists tasks that were authored and validated but dropped after calibration, with the reason. --final marks the manifest status FINAL; a FINAL suite is frozen: a rebuild whose
content differs is refused unless --overwrite-frozen is given.
"""
from __future__ import annotations

import collections
import hashlib
import importlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "data", "pg_rls_migrations_ood_hard")
MODULES = ("tasks.ood_hard.rls_multi", "tasks.ood_hard.rls_xobj", "tasks.ood_hard.mig_hard")

# task id -> reason (dropped after calibration; still authored and validated in its module)
_ALL_SOLVED = ("trivial for the frontier: strict-passed by every calibrator that ran it (claude haiku --effort low "
               "and gpt-6-luna; the gpt-6.2-astra red-team solve also passed where run)")
EXCLUDED: dict[str, str] = {
    "oodh-rls-multi-01": _ALL_SOLVED,
    "oodh-rls-multi-10": _ALL_SOLVED,
    "oodh-rls-xobj-01": _ALL_SOLVED,
    "oodh-rls-xobj-04": _ALL_SOLVED,
    "oodh-mig-expand-02": _ALL_SOLVED,
}


def main() -> None:
    if os.environ.get("RLVR_OWNER_WORDING", "clarified") != "clarified":
        sys.exit("the hard OOD suite uses the clarified owner wording; unset RLVR_OWNER_WORDING")
    args = sys.argv[1:]
    tasks, authored = [], 0
    ledger_p = os.path.join(OUT, "calibration_calls.jsonl")
    calibrated: dict[str, set] = collections.defaultdict(set)
    if os.path.exists(ledger_p):
        for line in open(ledger_p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                calibrated[r["id"]].add(r["calibrator_desc"])
    for m in MODULES:
        mod = importlib.import_module(m)
        meta = getattr(mod, "META", {})
        authored += len(mod.TASKS)
        for t in mod.TASKS:
            if t["id"] in EXCLUDED:
                continue
            mt = meta.get(t["id"], {})
            t["meta"] = {"eval_only": True, "module": m.rsplit(".", 1)[1],
                         "sources": list(mt.get("sources", [])), "pattern": mt.get("pattern", ""),
                         "redteam": list(mt.get("redteam", [])),
                         "calibrated_by": sorted(calibrated.get(t["id"], ()))}
            tasks.append(t)
    ids = [t["id"] for t in tasks]
    assert len(ids) == len(set(ids)), "duplicate ids"
    unknown = set(EXCLUDED) - {t["id"] for m in MODULES for t in importlib.import_module(m).TASKS}
    assert not unknown, f"EXCLUDED names unknown ids {sorted(unknown)}"
    for t in tasks:
        t["split"] = "ood_hard"
        assert len(t.get("negative_patches", [])) >= 2, f"{t['id']}: needs >= 2 explicit negatives"
    os.makedirs(OUT, exist_ok=True)
    body = "".join(json.dumps(t, sort_keys=True) + "\n" for t in tasks)
    sha = hashlib.sha256(body.encode()).hexdigest()
    man_path = os.path.join(OUT, "manifest.json")
    if os.path.exists(man_path) and "--overwrite-frozen" not in args:
        old = json.load(open(man_path, encoding="utf-8"))
        if old.get("status") == "FINAL" and old["sha256"] != sha:
            sys.exit(f"refusing to overwrite the FINAL hard OOD suite (sha256 {old['sha256'][:12]} -> {sha[:12]}); "
                     "pass --overwrite-frozen")
    with open(os.path.join(OUT, "ood_hard.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        f.write(body)
    man = {"n": len(tasks), "n_authored": authored, "sha256": sha, "file": "ood_hard.jsonl",
           "status": "FINAL" if "--final" in args else "DRAFT",
           "owner_wording": "clarified",
           "by_family": dict(collections.Counter(t["family"] for t in tasks)),
           "by_module": {m.rsplit(".", 1)[1]: sum(1 for t in importlib.import_module(m).TASKS
                                                  if t["id"] not in EXCLUDED) for m in MODULES},
           "by_template": dict(collections.Counter(t["template_id"] for t in tasks)),
           "excluded": EXCLUDED, "modules": list(MODULES),
           "builder": "python -m tasks.ood_hard.build --final",
           "check": "python scripts/check_tasks.py --jsonl data/pg_rls_migrations_ood_hard/ood_hard.jsonl"}
    cal_path = os.path.join(OUT, "calibration.json")
    if os.path.exists(cal_path):
        cal = json.load(open(cal_path, encoding="utf-8"))
        kept = {i: cal["per_task"][i] for i in ids if i in cal.get("per_task", {})}
        man["calibration"] = {k: cal[k] for k in ("model", "mode", "calls", "spend_note") if k in cal}
        for cname, cd in cal.get("calibrators", {}).items():
            pt = {i: p for i, p in cd["per_task"].items() if i in ids and i not in cd.get("stale", [])}
            if not pt:
                continue
            man["calibration"][f"{cname}_final_suite_pass"] = f"{sum(pt.values())}/{len(pt)}"
            man["calibration"][f"{cname}_desc"] = cd["desc"]
        allp = cal.get("per_task", {})
        man["calibration"]["primary_pass_all_authored_before_drops"] = f"{sum(allp.values())}/{len(allp)}"
        for cname, cd in cal.get("calibrators", {}).items():
            pt = {i: p for i, p in cd["per_task"].items() if i not in cd.get("stale", [])}
            if pt:
                man["calibration"][f"{cname}_pass_all_authored_before_drops"] = f"{sum(pt.values())}/{len(pt)}"
        man["calibration"]["note"] = ("final-suite rates are computed on the same samples used to choose the drops "
                                      "(optimistic for difficulty); the before-drops rates are the unselected estimate")
        if kept:
            npass = sum(bool(v) for v in kept.values())
            man["calibration"]["final_suite_pass"] = f"{npass}/{len(kept)}"
            for fam in ("rls", "migration"):
                fk = [i for i in kept if next(t for t in tasks if t["id"] == i)["family"] == fam]
                man["calibration"][f"final_suite_pass_{fam}"] = f"{sum(bool(kept[i]) for i in fk)}/{len(fk)}"
    with open(man_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(man, f, indent=2, sort_keys=True)
        f.write("\n")
    print(json.dumps({k: v for k, v in man.items() if k != "by_template"}, indent=2))


if __name__ == "__main__":
    main()
