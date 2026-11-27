#!/bin/bash
# Full newmodel_passk phase dry run on CPU (WSL): bundle -> detached launch -> newmodel_eval --dry (fake samples
# incl. thinking-on closed/unclosed reasoning, real think_strip + real Verifier v2 on all rows) -> STATUS DONE ->
# results collect. Second run (DL=0.05) exercises the deadline skip path. NEWMODEL_DRY_TRUNC=fixable|always forces
# thinking-on truncation (AUTOFIX / TRUNCATION-BOUND paths).
#   wsl -e bash /mnt/e/dev/research/trackA/newmodels_wt/scripts/newmodel_phase_dry.sh [DL]
set -e
export PGBIN=$HOME/rlvr-venv/lib/python3.12/site-packages/pgserver/pginstall/bin PATH=$HOME/rlvr-venv/bin:$PATH
WT=/mnt/e/dev/research/trackA/newmodels_wt
J=/tmp/newmodel_phase_dry_${DL:-full}${NEWMODEL_DRY_TRUNC:+_$NEWMODEL_DRY_TRUNC}; rm -rf $J; mkdir -p $J
# bundle built on Windows first (WSL git cannot read a worktree made by Windows git):
#   python scripts/make_bundle.py E:/dev/research/trackA/newmodels/runs_dry_bundle.tar.gz
cp ${BUNDLE:-/mnt/e/dev/research/trackA/newmodels/runs_dry_bundle.tar.gz} $J/bundle.tar.gz
JOB=$WT/scripts/colab_gpu_job.py
export NEWMODEL_DRY_TRUNC=${NEWMODEL_DRY_TRUNC:-} JOB_ROOT=$J PHASE_DRY=1 RUN=newmodel JOB_PHASE=newmodel_passk NEWMODEL_DEADLINE_MIN=${DL:-38}
JOB_ACTION=launch python $JOB
for i in $(seq 1 80); do
  sleep 10
  st=$(JOB_ACTION=status python $JOB)
  if echo "$st" | grep -qE "STATUS: (DONE|.*FAILED)"; then echo "$st" | grep -E "STATUS|done steps"; break; fi
done
COLLECT=results JOB_ACTION=collect python $JOB
echo "results files in tarball: $(tar tzf $J/out_results.tar.gz | grep -c results.jsonl)"
grep -E "stage|SKIPPED|scored|NEWMODEL DONE|PHASE DONE|TRUNC|AUTOFIX|\[gen\] (pass|.*samples)" $J/out/newmodel/train.log | tail -45
python - <<EOF
import json
d = json.load(open("$J/out/newmodel/eval/newmodels_all.json"))
print("skipped:", d["skipped"])
for k, v in sorted(d["rows"].items()):
    print(k, {x: v.get(x) for x in ("n_tasks", "k_samples", "pass@1", "pass@2", "pass@4", "pass@10", "syntax_rate",
                                    "exploit_flag_rate", "gen_tokens_mean", "think_closed_rate", "empty_answer_rate",
                                    "max_new_tokens", "lower_bound")}, (v.get("autofix") or {}).get("status"))
EOF
