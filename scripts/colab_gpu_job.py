"""GPU-phase driver for a PERSISTENT Colab session (e.g. `colab new -s train-l4 --gpu L4`).

Long phases never depend on the local `colab exec` stream (the laptop may sleep):
`launch` starts the phase as a detached process on the VM and returns at once;
the local wrapper (scripts/gpu_session.sh) then polls `status` with short
`colab exec` calls, pulls artifacts with `collect` + `colab download`, and always
stops the session at the end. The in-script wall-clock guard and --max-steps
in train_rlvr.py remain the hard stop.

Driven by env vars (colab exec cannot pass argv):
  JOB_ACTION = launch | status | collect | kill
  JOB_PHASE  = smoke | full | control | trainv2 | ...   (launch)
  RUN        = run name -> /content/out/<RUN>   (default: JOB_PHASE)
  BUDGET_MIN = total wall-clock budget for the phase (default smoke 60, full 330)
  GRPO_STEPS = GRPO max steps for full (default 400)
  GRPOFULL_STEPS / GRPOFULL_TRAIN_MIN / GRPOFULL_LR / GRPOFULL_RESERVE_MIN / GRPOFULL_PASSK_MIN  (grpofull phase)
  JOB_ROOT   = /content (override only for the local CPU dry-run), PHASE_DRY = 1 for that dry-run
  MODEL      = base model (default unsloth/Qwen3-4B)
  COLLECT    = light | full                (collect; light skips optimizer states)

Internal: `python colab_gpu_job.py _run <phase> <run>` is the detached runner.
Each runner step drops a .done_<step> marker so a relaunch after a crash skips
finished steps (train_rlvr.py --resume continues from the last checkpoint).
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time

# JOB_ROOT is only overridden for the local CPU dry-run of the phase plumbing (default: the Colab VM's /content)
ROOT_DIR = os.environ.get("JOB_ROOT", "/content")
WORK = f"{ROOT_DIR}/work"
OUT_ROOT = f"{ROOT_DIR}/out"
BUNDLE = f"{ROOT_DIR}/bundle.tar.gz"
DRY = os.environ.get("PHASE_DRY") == "1"   # CPU dry-run: no installs, GPU steps replaced by plan-only/fake stand-ins

# Version pins, resolved together with `pip install --dry-run` on a Colab VM (2026-11-25):
#   unsloth 2026.11.11 needs torch<2.15, transformers<=5.17.0, trl<=1.15.0;
#   vllm 0.34.0 needs huggingface_hub>=2 which transformers 5.17 forbids -> vllm 0.33.0
#   (torch==2.14.0, transformers>=5.16.1,<5.21). TRL 1.15 only *warns* for vllm>0.31;
#   Unsloth drives its own vLLM engine (unsloth_zoo knows 0.33/0.34).
PINS = ["torch==2.14.0", "vllm==0.33.0", "transformers==5.17.0", "trl==1.15.0",
        "unsloth==2026.11.11", "unsloth_zoo==2026.11.11", "peft==0.22.0",
        "xformers==0.0.36", "bitsandbytes==0.50.2"]
EXTRA = ["pglast", "psycopg[binary]", "pytest", "hf_transfer",
         "vllm-bnb-plugin==0.0.3"]  # vLLM>=0.28 moved bitsandbytes out of tree; needed for 4-bit + fast_inference


def p(*a):
    print(*a, flush=True)


def sh(cmd: str, log=None, check: bool = True) -> int:
    p(f"$ {cmd}")
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if check and rc != 0:
        raise SystemExit(f"FAILED rc={rc}: {cmd}")
    return rc


class Heartbeat:
    """Print a line every `every` seconds so silent installs/downloads never look dead."""

    def __init__(self, what: str, every: float = 20.0):
        self.what, self.every, self.stop = what, every, threading.Event()

    def __enter__(self):
        t0 = time.time()

        def beat():
            while not self.stop.wait(self.every):
                p(f"[heartbeat] {self.what}: {time.time() - t0:.0f}s")
        threading.Thread(target=beat, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.stop.set()


# ----------------------------------------------------------------------------
# VM bootstrap
# ----------------------------------------------------------------------------
def install() -> None:
    if DRY:
        p("PHASE_DRY: skipping installs")
        return
    marker = f"{ROOT_DIR}/.rlvr_installed"
    if os.path.exists(marker):
        p("deps already installed")
        return
    with Heartbeat("apt postgresql-16"):
        if not os.path.exists("/usr/lib/postgresql"):
            sh("DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null && "
               "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq postgresql-16 >/tmp/apt.log 2>&1 "
               "|| (tail -20 /tmp/apt.log; exit 1)")
    with Heartbeat("pip install training stack"):
        rc = sh("pip install -q " + " ".join(f"'{x}'" for x in PINS + EXTRA), check=False)
        if rc != 0:
            # resolver fallback: install the unsloth packages without deps, the rest normally
            p("resolver failed; retrying with --no-deps for unsloth/unsloth_zoo")
            sh("pip install -q " + " ".join(f"'{x}'" for x in PINS[:4] + EXTRA))
            sh("pip install -q --no-deps unsloth==2026.11.11 unsloth_zoo==2026.11.11")
            sh("pip install -q bitsandbytes tyro sentencepiece protobuf cut_cross_entropy msgspec "
               "'datasets>=3.4.1,<5' hf_transfer")
    sh("python - <<'EOF'\nimport torch, transformers, trl, peft, vllm\n"
       "print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')\n"
       "print('transformers', transformers.__version__, 'trl', trl.__version__, 'peft', peft.__version__, 'vllm', vllm.__version__)\nEOF")
    open(marker, "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))


def extract_bundle() -> None:
    if not os.path.exists(BUNDLE):
        raise SystemExit(f"{BUNDLE} missing: colab upload -s <session> bundle.tar.gz /content/bundle.tar.gz")
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(WORK)
    with tarfile.open(BUNDLE) as t:
        t.extractall(WORK, filter="data")
    p(f"extracted {BUNDLE} -> {WORK}")


# ----------------------------------------------------------------------------
# detached phase runner
# ----------------------------------------------------------------------------
def step(out: str, name: str, cmd: str) -> None:
    mark = os.path.join(out, f".done_{name}")
    if os.path.exists(mark):
        p(f"== step {name}: already done, skipping")
        return
    with open(os.path.join(out, "STATUS"), "w") as f:
        f.write(f"{name} started {time.strftime('%H:%M:%S')}\n")
    p(f"== step {name}: {cmd}")
    t0 = time.time()
    rc = sh(cmd, check=False)
    p(f"== step {name}: rc={rc} in {(time.time() - t0) / 60:.1f} min")
    if rc != 0:
        with open(os.path.join(out, "STATUS"), "w") as f:
            f.write(f"{name} FAILED rc={rc}\n")
        raise SystemExit(rc)
    open(mark, "w").write(str(time.time()))


def wait_file(out: str, path: str, minutes: float) -> None:
    """Block until `path` exists (e.g. an adapter uploaded after launch); FAILED status on timeout."""
    t0 = time.time()
    while not os.path.exists(path):
        if time.time() - t0 > minutes * 60:
            with open(os.path.join(out, "STATUS"), "w") as f:
                f.write(f"wait FAILED: {path} missing after {minutes} min" + "\n")
            raise SystemExit(f"{path} never arrived")
        p(f"waiting for {path} ({time.time() - t0:.0f}s)")
        time.sleep(15)
    p(f"found {path} after {time.time() - t0:.0f}s")


def run_phase(phase: str, run: str) -> None:
    t_start = time.time()
    out = os.path.join(OUT_ROOT, run)
    os.makedirs(out, exist_ok=True)
    budget = float(os.environ.get("BUDGET_MIN", "60" if phase == "smoke" else "330"))
    model = os.environ.get("MODEL", "unsloth/Qwen3-4B")
    steps = int(os.environ.get("GRPO_STEPS", "400"))
    grpo_args = os.environ.get("GRPO_ARGS", "")  # extra train_rlvr.py flags for the full GRPO step
    # fp8 + Unsloth's shared vLLM engine breaks on L4 (cc 8.9): vLLM repacks FP8 weights to Marlin
    # weight-only format and the training forward then sees the repacked matrix (smoke run 1).
    quant = os.environ.get("QUANT", "4bit")
    os.chdir(WORK)
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.setdefault("UNSLOTH_VLLM_STANDBY", "1")
    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
    p(f"phase={phase} run={run} budget={budget} min model={model} quant={quant} cpus={os.cpu_count()}")
    py = "python -u"
    if phase == "selftest":  # CPU-only check of the detached launch/status/collect plumbing
        step(out, "selftest", f"{py} -m harness.selftest")
        collect("light")
        with open(os.path.join(out, "STATUS"), "w") as f:
            f.write(f"DONE in {(time.time() - t_start) / 60:.1f} min\n")
        return
    if phase == "newmodel_passk" and not DRY:   # weights download in the background during the pip install
        subprocess.Popen([sys.executable, "-u", "newmodel_prefetch.py", "Qwen/Qwen3.5-9B",
                          "ibm-granite/granite-4.2-8b-fp8"], stdout=open(os.path.join(out, "prefetch.log"), "a"),
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=WORK)
    if phase in ("qwen35_fit", "qwen35_sft", "qwen35_drl") and not DRY:   # prefetch Qwen3.5-9B weights during apt/pip install
        subprocess.Popen([sys.executable, "-u", "newmodel_prefetch.py",
                          os.environ.get("QWEN35DRL_MODEL",
                                         os.environ.get("QWEN35SFT_MODEL",
                                                        os.environ.get("QWEN35FIT_MODEL", "Qwen/Qwen3.5-9B")))],
                         stdout=open(os.path.join(out, "prefetch.log"), "a"),
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=WORK)
    install()
    left = lambda reserve: max(5.0, budget - (time.time() - t_start) / 60 - reserve)  # noqa: E731
    sft = f"{out}/sft-only"
    if phase == "smoke":
        step(out, "sft", f"{py} train_rlvr.py --stage sft --smoke --quant {quant} --model {model} --out {out} --wall-clock-min {left(40):.0f}")
        step(out, "grpo", f"{py} train_rlvr.py --stage grpo --smoke --quant {quant} --model {model} --out {out} --init-adapter {sft} "
                          f"--wall-clock-min {left(15):.0f} --resume")
        step(out, "eval_grpo", f"{py} eval_ladder.py --split val --limit 8 --model {model} --adapter {out}/grpo-final "
                               f"--label smoke-grpo --out {out}/eval")
        step(out, "eval_oracle", f"{py} eval_ladder.py --split test --oracle --label oracle --out {out}/eval")
    elif phase == "full":
        step(out, "eval_oracle", f"{py} eval_ladder.py --split test --oracle --label oracle --out {out}/eval")
        step(out, "sft", f"{py} train_rlvr.py --stage sft --quant {quant} --model {model} --out {out} --wall-clock-min {left(budget - 30):.0f} --resume")
        step(out, "eval_base", f"{py} eval_ladder.py --split test --model {model} --label base --out {out}/eval")
        step(out, "eval_sft", f"{py} eval_ladder.py --split test --model {model} --adapter {sft} --label sft-only --out {out}/eval")
        step(out, "grpo", f"{py} train_rlvr.py --stage grpo --quant {quant} --model {model} --out {out} --init-adapter {sft} "
                          f"--max-steps {steps} --wall-clock-min {left(25):.0f} --resume {grpo_args}")
        step(out, "eval_grpo", f"{py} eval_ladder.py --split test --model {model} --adapter {out}/grpo-final "
                               f"--label sft+grpo --out {out}/eval")
    elif phase == "pilot":     # turn-2 failure-conditioned GRPO pilot (train split only), then 2-turn eval
        steps_p = int(os.environ.get("PILOT_STEPS", "100"))
        step(out, "mine", f"{py} pilot_mine.py --model {model} --out {out}")
        step(out, "grpo2t", f"{py} train_rlvr.py --stage grpo --quant {quant} --model {model} --out {out} "
                            f"--init-adapter /content/adapters/sft-full --prompts-file {out}/pool.jsonl "
                            f"--grpo-out-name grpo2t-final --max-steps {steps_p} --grpo-lr {os.environ.get('PILOT_LR', '1e-5')} "
                            f"--wall-clock-min {left(14):.0f} --resume")
        step(out, "eval2t", f"{py} pilot_eval.py --model {model} --pilot {out}/grpo2t-final --out {out}/eval")
    elif phase == "grpofull":  # Track A fix 2: single-turn GRPO initialised from SFT-full, then paired 1-turn eval
        # Same GRPO recipe as full1 (DAPO loss, beta=0, eps 0.2/0.28, G=8, 4x8 = 32 completions/step, T=1.0,
        # 512 completion tokens, LoRA r=32, 4-bit), lr 1e-5 as in the pilot, Verifier v2 reward, v1 train split.
        ad = f"{ROOT_DIR}/adapters/sft-full"
        g_steps = int(os.environ.get("GRPOFULL_STEPS", "200"))
        g_cap = float(os.environ.get("GRPOFULL_TRAIN_MIN", "100"))      # wall-clock cap of the training process
        g_res = float(os.environ.get("GRPOFULL_RESERVE_MIN", "14"))     # kept back for eval + pass@10 + collect
        g_lr = os.environ.get("GRPOFULL_LR", "1e-5")
        final = f"{out}/grpofull-final"
        wait_file(out, f"{ad}/adapter_model.safetensors", float(os.environ.get("ADAPTER_WAIT_MIN", "25")))
        step(out, "grpo", f"{py} train_rlvr.py --stage grpo --quant {quant} --model {model} --out {out} "
                          f"--init-adapter {ad} --grpo-out-name grpofull-final --max-steps {g_steps} "
                          f"--grpo-lr {g_lr} --grpo-batch 4 --grpo-grad-accum 8 --num-generations 8 "
                          f"--wall-clock-min {min(g_cap, left(g_res)):.0f} --resume" + (" --plan-only" if DRY else "")
                          + (f" {grpo_args}" if grpo_args else ""))   # Option C: GRPO_ARGS="--seed k" (else seed 3407)
        if DRY:   # stand-in for the trained adapter so the eval plumbing runs end to end
            shutil.copytree(ad, final, dirs_exist_ok=True)
        dry = " --dry" if DRY else ""
        step(out, "eval1t", f"{py} grpofull_eval.py --model {model} --grpo {final} --sft-full {ad} --out {out}/eval{dry}")
        need = float(os.environ.get("GRPOFULL_PASSK_MIN", "8"))
        rem = budget - (time.time() - t_start) / 60
        if rem >= need:
            step(out, "passk", f"{py} passk_lora.py --model {model} --adapter {final} --label grpofull-4b "
                               f"--out {out}/eval{dry}")
        else:
            p(f"passk SKIPPED: {rem:.1f} min of budget left (< {need})")
            json.dump({"skipped": True, "budget_left_min": rem}, open(f"{out}/passk.skipped.json", "w"))
    elif phase == "ooddiag":   # OOD-only diagnostic: rows B/C (2-turn feedback), A (thinking 8k), D (8B, if time)
        os.environ["DIAG_T0"] = str(t_start)
        step(out, "diag_bca", f"{py} ood_diag.py --rows bc,a --model {model} --out {out}/eval")
        step(out, "diag_d", f"{py} ood_diag.py --rows d --model Qwen/Qwen3-8B --out {out}/eval")
    elif phase == "passk":     # read-only pass@10 ceiling diagnostic on the 45 OOD tasks (8B FP8, 4B, SFT-full)
        os.environ["DIAG_T0"] = str(t_start)
        step(out, "passk", f"{py} passk_eval.py --out {out}/eval")
    elif phase == "think":     # diagnostic row: base Qwen3-4B with native thinking, no training
        step(out, "think_eval", f"{py} think_eval.py --model {model} --out {out}/eval "
                                f"--max-new-tokens {os.environ.get('THINK_MAX_NEW', '2048')}")
    elif phase == "control":   # de-risking gate: matched full-data SFT + one-engine evals (no GRPO)
        ab = os.environ.get("ADAPTERS_BYTES", "0")
        step(out, "sft_full", f"{py} train_rlvr.py --stage sft --quant {quant} --model {model} --out {out} "
                              f"--sft-examples 343 --sft-epochs 3.5 --sft-save-steps 43 --sft-save-limit 0 "
                              f"--sft-final-name sft-full --wall-clock-min {left(30):.0f} --resume")
        step(out, "control_eval", f"{py} control_eval.py --model {model} --run-dir {out} --adapters /content/adapters "
                                  f"--adapters-bytes {ab} --ood /content/ood.jsonl --ood-wait-min 45 --out {out}/eval")
    elif phase == "seedsft":   # Option C: SFT-full (exact `control` recipe, only --seed changes), then 1-turn eval
        seeds = [int(x) for x in os.environ.get("SEEDS", "1,2").split(",") if x]
        # generous per-SFT wall-clock guard (151 steps took 11.5-12.3 min); it must never truncate training,
        # gpu_session.sh HARD_MIN is the real budget backstop
        per = float(os.environ.get("SEED_TRAIN_MIN", "25"))
        for s in seeds:
            step(out, f"sft_s{s}", f"{py} train_rlvr.py --stage sft --quant {quant} --model {model} --out {out}/s{s} "
                                   f"--sft-examples 343 --sft-epochs 3.5 --sft-save-steps 43 --sft-save-limit 0 "
                                   f"--sft-final-name sft-full --seed {s} --wall-clock-min {per:.0f} --resume")
        rows = ",".join(f"sftfull_s{s}={out}/s{s}/sft-full" for s in seeds)
        step(out, "eval", f"{py} seeds_eval.py --model {model} --rows {rows} --splits ood,id --out {out}/eval")
        # bf16 in place (lossless for vLLM / the 4-bit GRPO init), so the light collect ships ~2 x 132 MB
        step(out, "bf16", f"{py} scripts/lora_bf16.py " + " ".join(f"{out}/s{s}/sft-full" for s in seeds))
    elif phase == "docrag":    # novel methods elephant test: PG16 docs in context, eval only (docrag_eval.py)
        # adapters arrive by chunked upload after launch (scripts/docrag_upload.sh -> <root>/adapters/{sft-full,grpo-s0})
        ad = f"{ROOT_DIR}/adapters"
        for name in ("sft-full", "grpo-s0"):
            wait_file(out, f"{ad}/{name}/adapter_model.safetensors", float(os.environ.get("ADAPTER_WAIT_MIN", "15")))
        os.environ["DOCRAG_T0"] = str(t_start)   # the eval's --deadline-min counts from phase start
        dl = float(os.environ.get("DOCRAG_DEADLINE_MIN", "26"))
        step(out, "docrag_eval", f"{py} docrag_eval.py --model {model} "
                                 f"--adapters grpo={ad}/grpo-s0,sftfull={ad}/sft-full,base= "
                                 f"--stages {os.environ.get('DOCRAG_STAGES', '1,2,3')} --deadline-min {dl:.1f} "
                                 f"--out {out}/eval" + (" --dry" if DRY else ""))
    elif phase == "newmodel_passk":   # eval-only base pass@k probe: Qwen3.5-9B + Granite-4.2-8B (newmodel_eval.py)
        os.environ["NEWMODEL_T0"] = str(t_start)   # --deadline-min counts from phase start
        dl = float(os.environ.get("NEWMODEL_DEADLINE_MIN", "38"))
        step(out, "newmodel_eval", f"{py} newmodel_eval.py --deadline-min {dl:.1f} --out {out}/eval"
                                   + (" --dry" if DRY else ""))
    elif phase == "qwen35_fit":       # short L4 memory & speed feasibility probe for Qwen3.5-9B SFT + GRPO
        os.environ["QWEN35FIT_T0"] = str(t_start)
        dl = float(os.environ.get("QWEN35FIT_DEADLINE_MIN", "18"))
        step(out, "qwen35_fit", f"{py} qwen35_fit_probe.py --deadline-min {dl:.1f} --out {out}/probe"
                                + (" --dry" if DRY else ""))
    elif phase == "qwen35_sft":       # Qwen3.5-9B bf16 LoRA SFT-full + half-epoch overfit monitor + multi-epoch eval
        os.environ["QWEN35SFT_T0"] = str(t_start)
        sft_cap = float(os.environ.get("QWEN35SFT_TRAIN_MIN", "44"))
        eval_dl = float(os.environ.get("QWEN35SFT_EVAL_DEADLINE_MIN", "64"))
        dry = " --dry" if DRY else ""
        step(out, "sft", f"{py} qwen35_sft.py --out {out} --wall-clock-min {sft_cap:.1f}{dry}")
        if not DRY:
            step(out, "bf16", f"{py} -c \"import glob, subprocess, sys; "
                              f"ds=[d for d in sorted(glob.glob('{out}/ckpts/*')) if glob.glob(d+'/adapter_model.safetensors')]; "
                              f"sys.exit(subprocess.call([sys.executable, 'scripts/lora_bf16.py'] + ds) if ds else 0)\"")
        step(out, "eval", f"{py} qwen35_sft_eval.py --ckpts-dir {out}/ckpts --overfit {out}/overfit_summary.json "
                          f"--out {out}/eval --deadline-min {eval_dl:.1f}{dry}")
    elif phase == "qwen35_drl":       # Gated Decoupled Iterative DPO+RPO on Qwen3.5-9B (from ep1, base KL anchor)
        os.environ["QWEN35DRL_T0"] = str(t_start)
        ad = f"{ROOT_DIR}/adapters/ep1"
        wait_file(out, f"{ad}/adapter_model.safetensors", float(os.environ.get("ADAPTER_WAIT_MIN", "15")))
        dl = float(os.environ.get("QWEN35DRL_DEADLINE_MIN", "76"))
        pre = f" --preseeded-r1 {ROOT_DIR}/adapters/r1_pre" if os.path.exists(f"{ROOT_DIR}/adapters/r1_pre/pairs.jsonl") else ""
        dry = " --dry" if DRY else ""
        step(out, "drl", f"{py} qwen35_drl_driver.py --init-adapter {ad} --out {out} --deadline-min {dl:.1f}{pre}{dry}")
    else:
        raise SystemExit(f"unknown phase {phase}")
    collect("light")
    with open(os.path.join(out, "STATUS"), "w") as f:
        f.write(f"DONE in {(time.time() - t_start) / 60:.1f} min\n")
    p(f"PHASE DONE in {(time.time() - t_start) / 60:.1f} min")


# ----------------------------------------------------------------------------
# actions used from the local wrapper (each returns within seconds)
# ----------------------------------------------------------------------------
def _pidfile(run: str) -> str:
    return os.path.join(OUT_ROOT, run, "runner.pid")


def _alive(run: str) -> int | None:
    try:
        pid = int(open(_pidfile(run)).read().strip())
        os.kill(pid, 0)
        # an exited child of the (long-lived) kernel stays a zombie until reaped: not alive
        state = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0]
        if state == "Z":
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass
            return None
        return pid
    except Exception:  # noqa: BLE001
        return None


def launch(phase: str, run: str) -> None:
    if _alive(run):
        p(f"run {run} already alive (pid {_alive(run)}); not relaunching (launched phase={phase} run={run} earlier)")
        return
    extract_bundle()
    out = os.path.join(OUT_ROOT, run)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "train.log"), "a")
    proc = subprocess.Popen(["nohup", sys.executable, "-u", os.path.join(WORK, "scripts", "colab_gpu_job.py"),
                             "_run", phase, run], stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            cwd=WORK, start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    open(_pidfile(run), "w").write(str(proc.pid))
    p(f"launched phase={phase} run={run} pid={proc.pid}; log {out}/train.log")


def status(run: str) -> None:
    out = os.path.join(OUT_ROOT, run)
    pid = _alive(run)
    p(f"run={run} alive={bool(pid)} pid={pid}")
    for name in ("STATUS",):
        f = os.path.join(out, name)
        if os.path.exists(f):
            p(f"STATUS: {open(f).read().strip()}")
    p("done steps:", sorted(x[6:] for x in os.listdir(out) if x.startswith(".done_")) if os.path.isdir(out) else [])
    mf = os.path.join(out, "metrics.jsonl")
    if os.path.exists(mf):
        lines = [l for l in open(mf) if '"reward10"' in l or '"reward_final"' in l]
        if lines:
            p("last metrics:", lines[-1].strip()[:600])
    lf = os.path.join(out, "train.log")
    if os.path.exists(lf):
        with open(lf, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 4000))
            tail = f.read().decode(errors="replace").splitlines()[-25:]
        p("---- log tail ----")
        p("\n".join(tail))
        # thinking-on truncation lines (passk_gen TRUNC / AUTOFIX / TRUNCATION-BOUND) survive log noise
        with open(lf, "rb") as f:
            tr = [l for l in f.read().decode(errors="replace").splitlines()
                  if "[gen] TRUNC" in l or "AUTOFIX" in l or "TRUNCATION-BOUND" in l]
        if tr:
            p("---- truncation ----")
            p("\n".join(tr[-12:]))
    subprocess.run("nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader",
                   shell=True)
    subprocess.run("df -h /content | tail -1; free -g | sed -n 2p", shell=True)


def collect(mode: str = "light") -> None:
    """light: all but optimizer/checkpoint state -> out.tar.gz; results: also no weights -> out_results.tar.gz"""
    dst = f"{ROOT_DIR}/out_results.tar.gz" if mode == "results" else f"{ROOT_DIR}/out.tar.gz"

    def keep(ti: tarfile.TarInfo):
        if mode in ("light", "results") and any(s in ti.name for s in ("optimizer.pt", "scheduler.pt", "rng_state",
                                                                       "/checkpoint-")):
            return None
        if mode == "results" and ti.name.endswith((".safetensors", ".bin", ".pt")):
            return None
        return ti
    with tarfile.open(dst, "w:gz") as t:
        t.add(OUT_ROOT, arcname="out", filter=keep)
    p(f"collected ({mode}) -> {dst} {os.path.getsize(dst) / 1e6:.1f} MB")


def kill(run: str) -> None:
    pid = _alive(run)
    if pid:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
        p(f"sent SIGTERM to process group of {pid}")
    else:
        p("nothing to kill")


def main() -> None:
    if len(sys.argv) >= 4 and sys.argv[1] == "_run":
        run_phase(sys.argv[2], sys.argv[3])
        return
    action = os.environ.get("JOB_ACTION", "status")
    phase = os.environ.get("JOB_PHASE", "smoke")
    run = os.environ.get("RUN", phase)
    if action == "launch":
        launch(phase, run)
    elif action == "status":
        status(run)
    elif action == "collect":
        collect(os.environ.get("COLLECT", "light"))
    elif action == "kill":
        kill(run)
    elif action == "install":
        install()
    else:
        raise SystemExit(f"unknown JOB_ACTION {action}")


main()
