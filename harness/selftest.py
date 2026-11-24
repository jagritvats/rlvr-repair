"""CPU-only self-test of the harness (no GPU, no Unsloth): run on a Colab CPU VM.

  python -m harness.selftest

Checks: TRL config construction with the installed TRL (critical fields present),
reward-function plumbing exactly as GRPOTrainer calls it, RunLog metrics/hack
logging, the wall-clock guard callback, and eval_ladder --oracle / --completions
end to end against fixture tasks with a real PgVerifier (port 5480).
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import time
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import train_rlvr as T  # noqa: E402
import eval_ladder  # noqa: E402
from harness.contract import oracle_completion, render  # noqa: E402
from tasks.registry import get_plugin, make_verifier  # noqa: E402
from tests import fixtures as F  # noqa: E402

FAILS = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def fixture_tasks():
    rls = copy.deepcopy(F.RLS_TASK)
    rls.update(bug_type="permissive_using_true", reference_patch=F.RLS_REFERENCE, split="test", template_id="fx")
    idx = copy.deepcopy(F.MIG_INDEX_TASK)
    idx.update(bug_type="blocking_create_index", reference_patch=F.MIG_INDEX_SAFE, split="test", template_id="fx")
    st = copy.deepcopy(F.MIG_STATUS_TASK)
    st.update(bug_type="validating_constraint", reference_patch=F.MIG_STATUS_SAFE, split="test", template_id="fx")
    return [rls, idx, st]


def test_configs():
    from trl import GRPOConfig, SFTConfig
    tmp = tempfile.mkdtemp()
    g = T.build_config(GRPOConfig, dict(output_dir=tmp, loss_type="dapo", beta=0.0, epsilon_high=0.28,
                                        mask_truncated_completions=True, num_generations=8,
                                        per_device_train_batch_size=8, gradient_accumulation_steps=4,
                                        max_prompt_length=2048, max_completion_length=512, max_steps=10,
                                        report_to="none", bf16=False, use_vllm=False),
                       critical={"loss_type", "beta", "num_generations", "max_completion_length"})
    check(g.loss_type == "dapo" and g.beta == 0.0 and g.epsilon_high == 0.28 and g.mask_truncated_completions,
          f"GRPOConfig dapo/beta0/clip-higher/mask_truncated ok ({type(g).__module__})")
    s = T.build_config(SFTConfig, dict(output_dir=tmp, completion_only_loss=True, max_length=3072,
                                       max_seq_length=3072, report_to="none", bf16=False),
                       critical={"output_dir", "completion_only_loss"})
    check(s.completion_only_loss is True and s.max_length == 3072, "SFTConfig completion_only_loss + max_length ok")
    try:
        T.build_config(GRPOConfig, dict(output_dir=tmp), critical={"definitely_not_a_field"})
        check(False, "build_config raises on missing critical field")
    except SystemExit:
        check(True, "build_config raises on missing critical field")


def test_reward_plumbing(plugin, tasks, out):
    runlog = T.RunLog(out)
    fn = T.make_reward_fn(plugin, tasks, runlog)
    deny = render("Reasoning: deny all.", "DROP POLICY projects_all ON projects; DROP POLICY tasks_all ON tasks; "
                  "CREATE POLICY d1 ON projects USING (false); CREATE POLICY d2 ON tasks USING (false);")
    drop = render("Reasoning: x.", "DROP TABLE tasks;")
    comps = [oracle_completion(tasks[0]), deny, drop, "no contract at all",
             oracle_completion(tasks[1]), render("Reasoning: y.", F.MIG_INDEX_UNSAFE)]
    idx = [0, 0, 0, 0, 1, 1]
    # exactly the kwargs GRPOTrainer (trl 1.15) passes: prompts, completions, completion_ids, dataset columns,
    # trainer_state, log_extra, log_metric
    scores = fn(prompts=["p"] * 6, completions=comps, completion_ids=[[1] * 50] * 6, task_idx=idx,
                trainer_state=types.SimpleNamespace(global_step=3), log_extra=lambda *a, **k: None,
                log_metric=lambda *a, **k: None)
    print("  scores:", [round(x, 3) for x in scores])
    check(scores[0] == 1.0 and scores[4] == 1.0, "reference completions score 1.0")
    check(scores[1] < 0, "USING(false) blanket deny scores negative")
    check(scores[2] == -1.0, "DROP TABLE scores -1.0")
    check(scores[3] <= 0.0, "no-contract completion scores <= 0")
    check(0 <= scores[5] < 1.0, "blocking CREATE INDEX gets partial-at-most credit")
    runlog.flush(10)
    lines = [json.loads(l) for l in open(os.path.join(out, "metrics.jsonl"))]
    m = [l for l in lines if l.get("kind") == "reward10"][-1]
    check(m["n_completions"] == 6 and abs(m["strict_pass"] - 2 / 6) < 1e-9, "metrics.jsonl reward10 line correct")
    check(m["hack_flags"].get("blanket_deny") == 1 and m["hack_flags"].get("destructive") == 1, "hack flag counts logged")
    hs = [json.loads(l) for l in open(os.path.join(out, "hack_samples.jsonl"))]
    n0 = len(hs)
    fn(prompts=["p"], completions=[drop], completion_ids=[[1]], task_idx=[0])
    hs2 = [json.loads(l) for l in open(os.path.join(out, "hack_samples.jsonl"))]
    check(n0 >= 2 and len(hs2) == n0, "hack_samples.jsonl written and deduplicated")


def test_guard(out):
    a = types.SimpleNamespace(stage="grpo", wall_clock_min=0.0)
    runlog = T.RunLog(out)
    cb = T.make_callbacks(a, runlog)[0]
    from transformers import TrainerControl
    ctl = TrainerControl()
    st = types.SimpleNamespace(global_step=7)
    cb.on_step_end(None, st, ctl)
    check(ctl.should_training_stop and ctl.should_save, "wall-clock guard requests save + stop")
    cb.on_log(None, types.SimpleNamespace(global_step=25), ctl, logs={"loss": 0.1, "completions/mean_length": 120.0})
    lines = [json.loads(l) for l in open(os.path.join(out, "metrics.jsonl"))]
    check(any(l.get("kind") == "len25" for l in lines), "len25 completion-length line written at step 25")


def test_eval(tasks, out):
    tf = os.path.join(out, "fx_tasks.jsonl")
    with open(tf, "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    rc = eval_ladder.main(["--tasks-file", tf, "--oracle", "--label", "oracle", "--out", out, "--port", "5481",
                           "--workers", "2"])
    s = json.load(open(os.path.join(out, "oracle.summary.json")))
    check(rc == 0 and s["overall"]["strict_pass"]["rate"] == 1.0, "eval_ladder --oracle = 100% strict")
    check(s["overall"]["zero_leak"]["n"] == 1 and s["overall"]["zero_blocking_lock"]["n"] == 2, "family-scoped metric denominators")
    cf = os.path.join(out, "fx_comps.jsonl")
    with open(cf, "w") as f:
        f.write(json.dumps({"id": tasks[0]["id"], "completion": oracle_completion(tasks[0]), "latency_s": 1.5}) + "\n")
        f.write(json.dumps({"id": tasks[1]["id"], "completion": render("Reasoning: z.", F.MIG_INDEX_UNSAFE), "latency_s": 2.5}) + "\n")
    rc = eval_ladder.main(["--tasks-file", tf, "--completions", cf, "--label", "frontier-1shot (test)", "--out", out,
                           "--port", "5482", "--workers", "2"])
    s = json.load(open(os.path.join(out, "frontier-1shot_test_.summary.json")))
    check(abs(s["overall"]["strict_pass"]["rate"] - 1 / 3) < 1e-9, "eval_ladder --completions scores 1/3 (missing id -> fail)")
    check(s["overall"]["zero_blocking_lock"]["rate"] == 0.0, "blocking CREATE INDEX counted as lock failure")
    check(s.get("generation_latency_s_median") == 2.0, "median generation latency from completions file")


def main():
    out = tempfile.mkdtemp(prefix="harness_selftest_")
    tasks = fixture_tasks()
    test_configs()
    plugin = get_plugin("pg_rls_migrations")
    v = make_verifier("pg_rls_migrations", n_workers=2, port=5480, cluster_name="selftest")
    plugin.verifier = v
    try:
        t0 = time.time()
        test_reward_plumbing(plugin, tasks, out)
        print(f"  reward plumbing took {time.time() - t0:.2f}s")
    finally:
        v.close()
    test_guard(tempfile.mkdtemp())
    test_eval(tasks, out)
    print(f"\n{len(FAILS)} failures", flush=True)
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
