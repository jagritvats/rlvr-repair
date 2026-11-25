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
  TRAINV2_VARIANT (prog | prog+grok) / TRAINV2_SEED (0|1|2) / TRAINV2_SFT_EPOCHS / TRAINV2_SFT_MIN / TRAINV2_GRPO_STEPS / TRAINV2_GRPO_MIN /
  TRAINV2_GRPO_LR / TRAINV2_RESERVE_MIN / TRAINV2_SFT_RESERVE / TRAINV2_GATE_VAL / TRAINV2_GATE_FORMAT   (trainv2 phase, RUNBOOK_TRAIN_V2.md)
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
    p(f"phase={phase} run={run} budget={budget} min model={model} quant={quant} cpus={os.cpu_count()}")
    py = "python -u"
    if phase == "selftest":  # CPU-only check of the detached launch/status/collect plumbing
        step(out, "selftest", f"{py} -m harness.selftest")
        collect("light")
        with open(os.path.join(out, "STATUS"), "w") as f:
            f.write(f"DONE in {(time.time() - t_start) / 60:.1f} min\n")
        return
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
    elif phase == "trainv2":   # data v2 retraining, RUNBOOK_TRAIN_V2.md: SFT-full-v2 -> gate -> GRPO -> evals
        # SFT: the `control` recipe (LoRA r=32, 4-bit, lr 2e-4 cosine, batch 2x4, completion-only loss, every
        # checkpoint kept, pre-registered val selection) on all v2 train tasks for TRAINV2_SFT_EPOCHS (default 1.5:
        # v2 has 7.3x the tasks and 1.5x longer prompts). GRPO: the grpofull design (from the selected SFT-full-v2
        # adapter; DAPO, beta=0, eps 0.2/0.28, G=8, 4x8 = 32 completions/step, T=1.0, 512 tokens, lr 1e-5,
        # Verifier v2 reward) on the v2 train split.
        variant = os.environ.get("TRAINV2_VARIANT", "prog")          # prog | prog+grok (ablation, needs train_grok)
        # seed k (0, 1, 2): train_rlvr --seed 3407+k for SFT and GRPO (k=0 is the control recipe's seed); GRPO always
        # starts from THIS run's selected SFT-full-v2 adapter, so GRPO seed k is initialised from SFT-v2 seed k
        tseed = 3407 + int(os.environ.get("TRAINV2_SEED", "0"))
        dv = {"prog": "v2", "prog+grok": "v2+grok"}[variant]
        os.environ["RLVR_DATA_VERSION"] = dv
        dry = " --dry" if DRY else ""
        plan = " --plan-only" if DRY else ""
        if variant == "prog+grok":
            step(out, "grok_split", f"{py} scripts/make_v2_grok_split.py")
        ddir = {"v2": "pg_rls_migrations_v2", "v2+grok": "pg_rls_migrations_v2_grok"}[dv]
        n_train = sum(1 for line in open(os.path.join(WORK, "data", ddir, "train.jsonl")) if line.strip())
        epochs = float(os.environ.get("TRAINV2_SFT_EPOCHS", "1.5"))
        save = max(20, int(n_train * epochs / 8 / 5))                 # ~5 checkpoints + final
        sft_cap = float(os.environ.get("TRAINV2_SFT_MIN", "55"))
        step(out, "sft_full_v2", f"{py} train_rlvr.py --stage sft --quant {quant} --model {model} --out {out} "
                                 f"--sft-examples {n_train} --sft-epochs {epochs} --sft-save-steps {save} "
                                 f"--sft-save-limit 0 --sft-final-name sft-full-v2 --seed {tseed} "
                                 f"--wall-clock-min {min(sft_cap, left(float(os.environ.get('TRAINV2_SFT_RESERVE', '130')))):.0f} --resume" + plan)
        if DRY:   # stand-in adapter so the selection / eval plumbing runs end to end
            os.makedirs(f"{out}/sft-full-v2", exist_ok=True)
            open(f"{out}/sft-full-v2/adapter_model.safetensors", "a").close()
        step(out, "select_eval_sft", f"{py} trainv2_eval.py --stage select --model {model} --run-dir {out} "
                                     f"--out {out}/eval --data-version {dv}{dry}")
        gate = json.load(open(f"{out}/eval/gate.json"))
        if not gate["pass"]:
            p(f"STOP RULE: SFT-full-v2 gate failed ({gate}); GRPO skipped")
            open(f"{out}/STOP_GATE", "w").write(json.dumps(gate))
        else:
            g_steps = int(os.environ.get("TRAINV2_GRPO_STEPS", "200"))
            g_cap = float(os.environ.get("TRAINV2_GRPO_MIN", "100"))
            g_res = float(os.environ.get("TRAINV2_RESERVE_MIN", "18"))
            g_lr = os.environ.get("TRAINV2_GRPO_LR", "1e-5")
            final = f"{out}/grpo-v2-final"
            step(out, "grpo_v2", f"{py} train_rlvr.py --stage grpo --quant {quant} --model {model} --out {out} "
                                 f"--init-adapter {gate['selected']} --grpo-out-name grpo-v2-final --max-steps {g_steps} "
                                 f"--grpo-lr {g_lr} --grpo-batch 4 --grpo-grad-accum 8 --num-generations 8 --seed {tseed} "
                                 f"--wall-clock-min {min(g_cap, left(g_res)):.0f} --resume" + plan)
            if DRY:
                shutil.copytree(gate["selected"], final, dirs_exist_ok=True)
            step(out, "eval_grpo", f"{py} trainv2_eval.py --stage eval --model {model} --adapter {final} "
                                   f"--label grpo_v2 --out {out}/eval --data-version {dv}{dry}")
        step(out, "summary", f"{py} trainv2_eval.py --stage summary --out {out}/eval --data-version {dv}")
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
