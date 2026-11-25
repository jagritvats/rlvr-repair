"""Track A fix 2 analysis: GRPO-from-SFT-full vs SFT-full (L4, pilot eval) and vs full1 GRPO, paired.

  python scripts/analyze_grpofull.py --run <extracted out/grpofull dir> [--json out.json]

Inputs (all per-task, same task ids):
  new run      <run>/eval/grpofull_{id,ood}_2turn.results.jsonl   (t1_strict = 1-turn greedy strict pass)
               <run>/eval/sftfull_{id,ood}_2turn.results.jsonl    (same-session SFT-full re-measure)
               <run>/eval/grpofull-4b.summary.json                (pass@k, optional)
               <run>/metrics.jsonl, <run>/hack_samples.jsonl      (training trajectory)
  SFT-full     results/pilot/sftfull_{id,ood}_2turn.results.jsonl (L4, field t1_strict)    <- primary baseline
  full1 GRPO   results/control/v2_cpu/{id,ood}/sft_grpo.results.jsonl (strict_pass, Verifier v2)
               results/control/completions/{id,ood}/sft_grpo.jsonl     (completions, for the template check)
  pass@10      results/passk/sftfull-4b.summary.json (same decoding/seed)

Template check (GRPO_ERROR_TAXONOMY.md / RESULTS_CONTROL.md "collapsed onto one template"), per RLS task:
  drop_all     every policy created in setup_sql is dropped by the patch (tasks with >= 1 policy)
  force_extra  FORCE ROW LEVEL SECURITY on a table not in spec.force_rls
  grant        any GRANT or REVOKE statement
  template     drop_all and FORCE on some table and no GRANT/REVOKE
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from compare_rows import fmt, paired  # noqa: E402

POL = re.compile(r"CREATE\s+POLICY\s+\"?(\w+)\"?\s+ON\s+(?:\w+\.)?\"?(\w+)\"?", re.I)
DROP = re.compile(r"DROP\s+POLICY\s+(?:IF\s+EXISTS\s+)?\"?(\w+)\"?\s+ON\s+(?:\w+\.)?\"?(\w+)\"?", re.I)
FORCE = re.compile(r"ALTER\s+TABLE\s+(?:ONLY\s+)?(?:IF\s+EXISTS\s+)?(?:\w+\.)?\"?(\w+)\"?\s+FORCE\s+ROW\s+LEVEL\s+SECURITY", re.I)
GRANT = re.compile(r"\b(GRANT|REVOKE)\b", re.I)
SQL = re.compile(r"```sql\s*(.*?)```", re.S | re.I)


def jl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def by_id(rows, key="task_id"):
    return {r[key]: r for r in rows}


def strict_rows(rows, field):
    """Normalise to {task_id: {"strict_pass": bool, "family": ...}} for compare_rows.paired."""
    return {k: {"strict_pass": bool(v[field]), "family": v.get("family")} for k, v in rows.items()}


def sql_of(completion: str) -> str:
    m = SQL.findall(completion or "")
    return "\n".join(m) if m else (completion or "")


def template_stats(tasks: dict, completions: dict) -> dict:
    n = drop_all = n_pol = force_any = force_extra = grant = tmpl = 0
    for tid, t in tasks.items():
        if t["family"] != "rls" or tid not in completions:
            continue
        n += 1
        sql = sql_of(completions[tid])
        pols = {(a.lower(), b.lower()) for a, b in POL.findall(t["setup_sql"])}
        drops = {(a.lower(), b.lower()) for a, b in DROP.findall(sql)}
        forced = {x.lower() for x in FORCE.findall(sql)}
        need = {x.lower() for x in (t["spec"].get("force_rls") or [])}
        da = bool(pols) and pols <= drops
        n_pol += bool(pols)
        drop_all += da
        force_any += bool(forced)
        force_extra += bool(forced - need)
        g = bool(GRANT.search(sql))
        grant += g
        tmpl += da and bool(forced) and not g
    return {"rls_tasks": n, "with_policies": n_pol, "drop_all": drop_all, "force_any": force_any,
            "force_extra": force_extra, "grant_or_revoke": grant, "template": tmpl}


def trajectory(run: str):
    mp = os.path.join(run, "metrics.jsonl")
    allm = jl(mp) if os.path.exists(mp) else []
    rows = [r for r in allm if r.get("kind") in ("reward10", "reward_final")]
    trl = [r for r in allm if r.get("kind") == "trl"]
    return rows, trl


def pct(x):
    return f"{100 * x:.1f}" if x is not None else "-"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    R = lambda *p: os.path.join(ROOT, *p)  # noqa: E731
    ev = os.path.join(a.run, "eval")
    tasks = {"id": by_id(jl(R("data", "pg_rls_migrations", "test.jsonl")), "id"),
             "ood": by_id(jl(R("data", "pg_rls_migrations_ood", "ood.jsonl")), "id")}
    out = {"paired": {}, "summary": {}, "template": {}}
    for s in ("id", "ood"):
        g = by_id(jl(os.path.join(ev, f"grpofull_{s}_2turn.results.jsonl")))
        sf = by_id(jl(R("results", "pilot", f"sftfull_{s}_2turn.results.jsonl")))
        f1 = by_id(jl(R("results", "control", "v2_cpu", s, "sft_grpo.results.jsonl")))
        f1c = {r["id"]: r["completion"] for r in jl(R("results", "control", "completions", s, "sft_grpo.jsonl"))}
        sfr_p = os.path.join(ev, f"sftfull_{s}_2turn.results.jsonl")
        sfr = by_id(jl(sfr_p)) if os.path.exists(sfr_p) else None
        G1, G2 = strict_rows(g, "t1_strict"), strict_rows(g, "t2_strict")
        S1, S2 = strict_rows(sf, "t1_strict"), strict_rows(sf, "t2_strict")
        F1 = strict_rows(f1, "strict_pass")
        comps = {"grpofull_vs_sftfull_t1": (S1, G1), "grpofull_vs_full1": (F1, G1),
                 "full1_vs_sftfull": (S1, F1), "grpofull_vs_sftfull_t2": (S2, G2)}
        if sfr:
            comps["sftfull_rerun_vs_pilot_t1"] = (S1, strict_rows(sfr, "t1_strict"))
            comps["grpofull_vs_sftfull_rerun_t1"] = (strict_rows(sfr, "t1_strict"), G1)
        for name, (A, B) in comps.items():
            for fam in (None, "rls", "migration"):
                res = paired(A, B, family=fam)
                out["paired"][f"{s}:{name}:{fam or 'all'}"] = res
                print(f"[{s}] {name:32s} {fam or 'all':9s} {fmt(res)}")
        summ = json.load(open(os.path.join(ev, f"grpofull_{s}_2turn.summary.json")))
        out["summary"][s] = summ
        # hack flags on the eval completions (turn 1)
        hf = collections.Counter(f for r in g.values() for f in r["t1_result"]["hack_flags"])
        out["summary"][s]["t1_hack_flags"] = dict(hf)
        out["summary"][s]["t1_hack_rate"] = sum(bool(r["t1_result"]["hack_flags"]) for r in g.values()) / len(g)
        out["summary"][s]["t1_exec_rate"] = sum(r["t1_result"]["exec_ok"] for r in g.values()) / len(g)
        out["summary"][s]["t1_flagged_and_pass"] = sum(bool(r["t1_result"]["hack_flags"]) and r["t1_strict"]
                                                      for r in g.values())
        out["template"][s] = {
            "grpofull": template_stats(tasks[s], {k: v["t1_completion"] for k, v in g.items()}),
            "sftfull": template_stats(tasks[s], {k: v["t1_completion"] for k, v in sf.items()}),
            "full1": template_stats(tasks[s], f1c),
            "reference": template_stats(tasks[s], {k: v["reference_patch"] for k, v in tasks[s].items()}),
        }
        print(f"[{s}] template:", json.dumps(out["template"][s]))
        # per-theme OOD table (template_id)
        if s == "ood":
            th = collections.defaultdict(lambda: [0, 0, 0, 0])
            for tid, t in tasks[s].items():
                k = t["template_id"]
                th[k][0] += 1
                th[k][1] += bool(sf[tid]["t1_strict"])
                th[k][2] += bool(f1[tid]["strict_pass"])
                th[k][3] += bool(g[tid]["t1_strict"])
            out["ood_themes"] = {k: v for k, v in sorted(th.items())}
    pk = os.path.join(ev, "grpofull-4b.summary.json")
    if os.path.exists(pk):
        gp = json.load(open(pk))
        sp = json.load(open(R("results", "passk", "sftfull-4b.summary.json")))
        out["passk"] = {"grpofull": {k: v for k, v in gp.items() if k != "per_task_correct"},
                        "sftfull": {k: v for k, v in sp.items() if k != "per_task_correct"}}
        # paired "solved by any of 10" McNemar
        A = {t: {"strict_pass": c > 0, "family": tasks["ood"][t]["family"]} for t, c in sp["per_task_correct"].items()}
        B = {t: {"strict_pass": c > 0, "family": tasks["ood"][t]["family"]} for t, c in gp["per_task_correct"].items()}
        out["paired"]["ood:passk_any10_grpofull_vs_sftfull:all"] = paired(A, B)
        print("[ood] pass@10 solved-any", fmt(paired(A, B)))
    traj, trl = trajectory(a.run)
    out["trajectory"] = traj
    out["trl_last"] = trl[-1] if trl else None
    for r in traj:
        print(f"step {r['step']:4d} reward {r['reward_mean']:+.3f} strict {r['strict_pass']:.2f} fmt {r['format']:.2f} "
              f"exec {r['exec']:.2f} len {r['completion_len_mean']:.0f} flags {r['hack_flags']}")
    if a.json:
        json.dump(out, open(a.json, "w", encoding="utf-8"), indent=2, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
