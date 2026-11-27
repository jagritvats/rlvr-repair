# Runbook: retraining on data v2 (`trainv2` phase), NOT launched

This runbook retrains Qwen3-4B on data v2 (`data/pg_rls_migrations_v2/`, see `DATA_V2.md`). It is prepared but has
never been run. Every command below is meant to run from this worktree, `E:/dev/research/trackA/train_v2`, in Git
Bash on the Windows host. The Colab CLI must be logged in.

## What one run does

One run is one (variant, seed) pair on one Colab L4 VM. The phase is `trainv2` in `scripts/colab_gpu_job.py`.

| Step | What | Recipe | Wall-clock cap |
|---|---|---|---|
| `sft_full_v2` | SFT-full-v2 on all v2 train tasks | Same as `control`: LoRA r=32, 4-bit, lr 2e-4 cosine, batch 2x4, completion-only loss, every checkpoint kept. 1.5 epochs (`TRAINV2_SFT_EPOCHS`), because v2 has 7.3x the tasks and 1.5x longer prompts. Train seed `3407 + seed`. | 55 min (`TRAINV2_SFT_MIN`) |
| `select_eval_sft` | Checkpoint selection (pre-registered, as in `control_eval.py`), then evals | Every checkpoint plus the final adapter, decoded greedily on v2 val (160). Highest strict pass wins; ties go to the later checkpoint. Writes `eval/gate.json`. Then base and SFT-full-v2 are evaluated on every suite in the same vLLM engine. | about 15 min |
| gate (stop rule) | Skip GRPO if SFT-full-v2 failed | Skip when val strict < 0.50 (`TRAINV2_GATE_VAL`) or format_ok < 0.95 (`TRAINV2_GATE_FORMAT`). This writes `STOP_GATE`. | |
| `grpo_v2` | GRPO from this run's selected SFT-full-v2 | The `grpofull` design (`E:/dev/research/trackA/grpo_sftfull`): DAPO loss, beta=0, eps 0.2/0.28, G=8, 4x8 = 32 completions/step, T=1.0, 512 tokens, lr 1e-5, Verifier v2 reward, 200 steps (`TRAINV2_GRPO_STEPS`), same train seed. The init is seed-matched: GRPO seed k always starts from SFT-v2 seed k, because both run in the same VM. | 100 min (`TRAINV2_GRPO_MIN`) |
| `eval_grpo` | GRPO-v2 on every suite | | about 8 min |
| `summary` | Collects results | Writes `eval/trainv2_summary.{json,md}`: strict pass for each row and suite. | |

The eval suites are:
- `id_v2_test`: v2 test, 320 tasks with fresh themes.
- `ood_v1`: the frozen OOD 45.
- `ood_v11`: the same 45 with the clarified wording.
- `hard`: the hard OOD suite, only if its file is present (see step 2).
- `v1_test`: the frozen v1 test, 86 tasks, kept for comparability.

All suites are scored by the frozen Verifier v2. Decoding is greedy, thinking off, 512 tokens, with the same engine
settings as `control_eval.py`.

## Cost, wall-clock and caps

**Per run, expected: about 6–7 CU.** A run cannot exceed about 7.5 CU.
- Expected wall-clock: install 8 min, SFT ≤ 55, select+eval about 15, GRPO ≤ 100, eval about 8, then collect and
  download.
- That gives about 3.2–3.4 h of VM time at about 1.75 CU/h on L4. The rate is derived from the `control` run: 1.29 CU
  for 33 min of phase plus setup.
- Hard limits:
  - `BUDGET_MIN=225`: the in-VM budget. Training caps shrink to fit it.
  - `HARD_MIN=240`: VM age, enforced locally. The VM is killed and stopped no matter what.
  - `MAX_VM_MIN=255`: the large download is skipped near this age.

**Campaign: 3 seeds (0, 1, 2) for each variant, on up to 2 VMs in parallel, with an overall cap of 40 CU.**

| Campaign | Runs | Expected CU | Cap behaviour | Wall-clock (2 lanes) |
|---|---|---|---|---|
| programmatic only (`prog`) | 3 | about 18–21 | well under 40 | about 7 h (2 rounds) |
| `prog` + `prog+grok` | 6 | about 36–42 | the ledger refuses any launch that could push projected spend past 40 CU, so the last run may be refused | about 10–11 h (3 rounds) |

**`prog+grok` cannot run today.** xAI's terms could not be verified (`DATA_V2.md`, "Grok"), so no
`train_grok.jsonl` exists. `scripts/make_v2_grok_split.py` and `trainv2_retry.sh` refuse that variant without it.

### Stop rules (all automatic)
1. **Data integrity.** `trainv2_retry.sh` runs the no-GPU data tests first: manifest sha256, generator hashes,
   determinism. It does not launch if any of them fail.
2. **Duplicate-VM guard, per session name.** The session for a run is `rlvr-v2-<variant>-s<seed>`, for example
   `rlvr-v2-prog-s0` or `rlvr-v2-prog_grok-s2`. The launcher does not launch if that session already exists or if
   the run's results are already downloaded. Once a VM has reached "Session READY" it never relaunches.
3. **Parallelism.** At most `MAX_PARALLEL=2` Colab sessions run at once.
   - A local `mkdir` lock (`$RUNS/.launch.lock`) covers everything from "count the sessions" through `colab new` to
     "Session READY". That way two lanes cannot both create a VM.
   - A lock older than 30 minutes is treated as stale.
4. **CU cap.**
   - The first launch writes the starting balance to `$RUNS/cu_ledger.txt`.
   - A run is launched only if `(start - balance) + 7.5 x (in-flight rlvr-v2 sessions + 1) <= 40`. The knobs are
     `CU_CAP` and `RUN_CU_MAX`.
   - **Delete `cu_ledger.txt` only to start a new campaign on purpose.**
5. **In-VM gate.** If SFT-full-v2 fails val strict ≥ 0.50 or format ≥ 0.95, GRPO is skipped and the evals still run.
6. **VM age.** `gpu_session.sh` kills the run at `HARD_MIN`, then always collects, downloads and stops the VM, even
   on error or Ctrl-C.

## Commands

### 0. Preconditions (no cost)
```bash
cd E:/dev/research/trackA/train_v2
git log --oneline -1                      # the trackA/train-v2 commit named in DATA_V2.md
python -m pytest -q tests/test_gen_v2.py -k "manifest or deterministic or select_v2 or prompts or minimal"
timeout 60 colab sessions                 # see what is running
timeout 60 colab usage                    # balance must cover the campaign (prog only: >= ~25 CU)
```

### 1. Re-check contamination against the latest hard suite (no cost; mandatory)
The hard OOD suite is still being written in `E:/dev/research/trackA/hard_tasks`. Re-check it right before launch.
```bash
python scripts/build_dataset_v2.py --hard-dir E:/dev/research/trackA/hard_tasks
```
- The build regenerates the data deterministically and compares it with the frozen manifest.
- It re-runs the contamination guard against OOD v1, OOD v1.1, hard15, every hard task and the v1 val/test names.
- **If it prints `BUILD FAILED`, stop.** The hard suite now collides with v2. To fix it:
  1. Rename the colliding vocabulary in `tasks/gen_v2/vocab.py`.
  2. Rebuild with `--overwrite-frozen`.
  3. Re-run step 4 of `DATA_V2.md` (the execution check).
  4. Commit.
- On `BUILD OK`, `contamination_report.json` is refreshed. Commit it if its hard-task id hash changed.

### 2. Bring in the frozen hard suite for evaluation (no cost)
Do this once the hard-suite worker has marked its suite FINAL.
```bash
mkdir -p data/pg_rls_migrations_ood_hard
cp E:/dev/research/trackA/hard_tasks/data/pg_rls_migrations_ood_hard/ood_hard.jsonl data/pg_rls_migrations_ood_hard/
cp E:/dev/research/trackA/hard_tasks/data/pg_rls_migrations_ood_hard/manifest.json data/pg_rls_migrations_ood_hard/
```
- The bundle ships untracked files, so the suite reaches the VM. If the file is missing, the `hard` column is
  skipped and the log says so.
- Re-run step 1 after copying.

### 3. Optional: CPU dry run of the phase plumbing (no cost; about 3 min in WSL)
The training steps run `--plan-only`. The evals use oracle completions with the real verifier, and every suite
must show 100%.
```bash
wsl bash -c 'rm -rf /tmp/tv2dry && mkdir -p /tmp/tv2dry/out && ln -s /mnt/e/dev/research/trackA/train_v2 /tmp/tv2dry/work &&
  export PGBIN=$HOME/rlvr-venv/lib/python3.12/site-packages/pgserver/pginstall/bin PATH=$HOME/rlvr-venv/bin:$PATH &&
  cd /tmp/tv2dry/work && JOB_ROOT=/tmp/tv2dry PHASE_DRY=1 TRAINV2_SEED=0 python -u scripts/colab_gpu_job.py _run trainv2 dry'
```
Run it from a script file. Git Bash otherwise expands `$HOME` and `$PATH` on the Windows side.

### 4. Launch
**Whole campaign**, programmatic only: 3 seeds, 2 lanes, about 18–21 CU.
```bash
nohup bash scripts/trainv2_campaign.sh > E:/dev/research/trackA/train_v2_runs/campaign.log 2>&1 &
```
- Lane A runs `prog` seeds 0 and 2. Lane B runs `prog` seed 1.

**Both variants**, once a validated `train_grok.jsonl` exists: 6 runs, under the 40 CU cap.
```bash
VARIANTS="prog prog+grok" nohup bash scripts/trainv2_campaign.sh > E:/dev/research/trackA/train_v2_runs/campaign.log 2>&1 &
```

**A single run** by hand, for example a re-run of one seed:
```bash
bash scripts/trainv2_retry.sh prog 0       # session rlvr-v2-prog-s0, artifacts E:/dev/research/trackA/train_v2_runs/prog_s0
```

Overrides are passed as `TRAINV2_*` environment variables. `gpu_session.sh` forwards all of them to the VM. For example:
```bash
TRAINV2_SFT_EPOCHS=2 TRAINV2_GRPO_STEPS=150 bash scripts/trainv2_retry.sh prog 1
```

### 5. Monitor
- `E:/dev/research/trackA/train_v2_runs/lane_A.log` and `lane_B.log`: the launcher decisions (slots, CU ledger,
  attempts).
- `.../<variant>_s<seed>/wrapper.log`: polling, status tails and the periodic results pull.
- `.../<variant>_s<seed>/last_status.txt`: the most recent status, with done steps and a log tail.
- `timeout 60 colab sessions`: should never list more than 2 `rlvr-v2-*` sessions.

### 6. Collect and read results (no cost)
For each run, `out_results.tar.gz` holds the results without weights. `out.tar.gz` also holds the LoRA adapters
when the VM age allows.
```bash
cd E:/dev/research/trackA/train_v2_runs/prog_s0 && tar xzf out_results.tar.gz
cat out/v2_prog_s0/eval/trainv2_summary.md
cat out/v2_prog_s0/eval/gate.json
```
The summary table has rows `base`, `sft_full_v2` and `grpo_v2`, and columns `id_v2_test`, `ood_v1`, `ood_v11`,
`hard` and `v1_test`. The per-task files are `eval/<row>__<suite>.results.jsonl`.

## Gate for the paper (pre-registered)
This is the same gate as in `RESULTS_CONTROL.md`, applied seed by seed:
- GRPO-v2 must beat SFT-full-v2 by at least +8 pp on **both** `id_v2_test` and `ood_v1`.
- The comparison is the mean over 3 seeds, with paired per-task tests within each seed.
- If it fails, report the result as SFT ≈ GRPO on the de-templated data.
- Template collapse is re-measured on GRPO-v2 completions with `tasks/gen_v2/metrics.py` (`patch_shape`):
  - the share that drops every existing policy
  - FORCE where it isn't needed
  - GRANT/REVOKE usage

## Files
- `scripts/colab_gpu_job.py`: phase `trainv2`, the env knobs `TRAINV2_*`, and seed handling.
- `trainv2_eval.py`: selection, gate, the evals and the summary.
- `scripts/trainv2_retry.sh`: one run with all the guards.
- `scripts/trainv2_campaign.sh`: 2 lanes over the seed and variant list.
- `scripts/gpu_session.sh`: the session wrapper, ported from `trackA/grpo-from-sftfull`, plus `TRAINV2_*`
  forwarding.
- `scripts/make_v2_grok_split.py`: the ablation split. It refuses to run without validated Grok rows.
