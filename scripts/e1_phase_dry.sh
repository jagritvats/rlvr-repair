#!/bin/bash
# Full e1_eval phase dry run on CPU (WSL): detached launch from the real bundle -> simulated chunked upload of the 10
# staged adapter tarballs (same split + scripts/vm_concat.py as the VM path) -> e1_eval --dry (fake generations,
# real Verifier v2 on hard-40 / v2-test-320 / OOD-45) -> STATUS DONE -> results collect.
# The bundle is built on the Windows side first (git in WSL cannot read this worktree's .git file):
#   python scripts/make_bundle.py E:/dev/research/trackA/e1/dry/bundle.tar.gz
#   wsl -e bash /mnt/e/dev/research/trackA/e1_wt/scripts/e1_phase_dry.sh
set -e
export PGBIN=$HOME/rlvr-venv/lib/python3.12/site-packages/pgserver/pginstall/bin PATH=$HOME/rlvr-venv/bin:$PATH
WTL=/mnt/e/dev/research/trackA/e1_wt
J=/tmp/e1_phase_dry; rm -rf $J; mkdir -p $J
cp /mnt/e/dev/research/trackA/e1/dry/bundle.tar.gz $J/bundle.tar.gz
JOB=$WTL/scripts/colab_gpu_job.py
export JOB_ROOT=$J PHASE_DRY=1 RUN=e1_eval JOB_PHASE=e1_eval E1_DEADLINE_MIN=${DL:-60} E1_ADAPTER_WAIT_MIN=${AW:-10}
JOB_ACTION=launch python $JOB
sleep 20
JOB_ACTION=status python $JOB | grep -E "alive|waiting|STATUS" | head -3
mkdir -p $J/up
R=$J/up STAGE=/mnt/e/dev/research/trackA/e1/stage DRY_ROOT=$J bash $WTL/scripts/e1_upload.sh
ls $J/adapters
for i in $(seq 1 240); do
  sleep 15
  st=$(JOB_ACTION=status python $JOB)
  if echo "$st" | grep -qE "STATUS: (DONE|.*FAILED)"; then echo "$st" | grep -E "STATUS|done steps"; break; fi
done
COLLECT=results JOB_ACTION=collect python $JOB
mkdir -p /mnt/e/dev/research/trackA/e1/dry
cp $J/out_results.tar.gz /mnt/e/dev/research/trackA/e1/dry/out_results.tar.gz
tar tzf $J/out_results.tar.gz | grep -c "results.jsonl"
grep -E "suites|engine ready|waiting for adapters|^\[ *[0-9]+s\] (g|k) |SKIP|E1 EVAL DONE|PHASE DONE|skipped" $J/out/e1_eval/train.log | tail -40
python - <<'EOF'
import json
s = json.load(open("/tmp/e1_phase_dry/out/e1_eval/eval/e1_summary.json"))
print("done", s["done"], "rows", len(s["rows"]), "skipped", s["skipped"])
print("adapters", {k: v["sha256"][:12] for k, v in s["adapters"].items()})
for k, v in s["rows"].items():
    print(k, v.get("row"), v.get("strict", v.get("pass@10")), v.get("fail_gates"))
EOF
