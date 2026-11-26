#!/bin/bash
# Full docrag phase dry run on CPU (WSL): detached launch -> adapter wait -> simulated chunked upload ->
# docrag_eval --dry (real retrieval + real Verifier v2) -> STATUS DONE -> results collect.
set -e
export PGBIN=$HOME/rlvr-venv/lib/python3.12/site-packages/pgserver/pginstall/bin PATH=$HOME/rlvr-venv/bin:$PATH
J=/tmp/docrag_phase_dry; rm -rf $J; mkdir -p $J
cp /mnt/e/dev/research/trackA/novel_methods/runs_dry_bundle.tar.gz $J/bundle.tar.gz
JOB=/mnt/e/dev/research/trackA/novel_methods_wt/scripts/colab_gpu_job.py
export JOB_ROOT=$J PHASE_DRY=1 RUN=docrag JOB_PHASE=docrag DOCRAG_DEADLINE_MIN=${DL:-25} DOCRAG_STAGES=${ST:-1,2,3}
JOB_ACTION=launch python $JOB
sleep 25
JOB_ACTION=status python $JOB | grep -E "alive|waiting|STATUS" | head -3
F=/mnt/e/dev/research/trackA/novel_methods/docrag_adapters_bf16.tar.gz
mkdir -p $J/parts; split -b 25M -d $F $J/parts/spart_
PARTS_PREFIX=$J/parts/spart_ DEST=$J/docrag_adapters.tar.gz EXPECT_BYTES=$(stat -c %s $F) EXTRACT_TO=$J/adapters \
  python /mnt/e/dev/research/trackA/novel_methods_wt/scripts/vm_concat.py
for i in $(seq 1 80); do
  sleep 15
  st=$(JOB_ACTION=status python $JOB)
  if echo "$st" | grep -qE "STATUS: (DONE|.*FAILED)"; then echo "$st" | grep -E "STATUS|done steps"; break; fi
done
COLLECT=results JOB_ACTION=collect python $JOB
tar tzf $J/out_results.tar.gz | grep -c results.jsonl
grep -E "found|docrag_eval|DOCRAG EVAL DONE|PHASE DONE|skipped" $J/out/docrag/train.log | tail -8
cat $J/out/docrag/eval/docrag_meta.json
