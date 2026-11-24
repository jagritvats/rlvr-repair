"""Run on the training VM via `colab exec -f scripts/vm_probe.py` (stateless, read-only except tar).

Env: RUN (default full1), PROBE_ACTION = probe | tar | kill
  probe: print one line `PROBE_JSON:{...}` with status, liveness, per-step GRPO stats, reward10 lines
  tar:   write /content/wd_<TAR_KIND>.tar.gz with logs, metrics, evals, final adapters and ONLY the
         latest GRPO checkpoint (no optimizer/scheduler/rng states)
  kill:  SIGKILL the runner process group and any trainer/eval processes
"""
import glob
import json
import os
import signal
import subprocess
import tarfile

RUN = os.environ.get("RUN", "full1")
OUT = f"/content/out/{RUN}"
ACTION = os.environ.get("PROBE_ACTION", "probe")


def alive() -> bool:
    try:
        pid = int(open(f"{OUT}/runner.pid").read().strip())
        os.kill(pid, 0)
        state = open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except Exception:
        return False


def latest_ckpt():
    cks = sorted(glob.glob(f"{OUT}/grpo/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[-1]))
    return cks[-1] if cks else None


if ACTION == "probe":
    rec = {"status": open(f"{OUT}/STATUS").read().strip() if os.path.exists(f"{OUT}/STATUS") else None,
           "alive": alive(),
           "done": sorted(x[6:] for x in os.listdir(OUT) if x.startswith(".done_")) if os.path.isdir(OUT) else [],
           "evals": sorted(os.path.basename(p) for p in glob.glob(f"{OUT}/eval/*.summary.json")),
           "ckpt": os.path.basename(latest_ckpt() or ""), "trl": [], "r10": []}
    mf = f"{OUT}/metrics.jsonl"
    if os.path.exists(mf):
        for line in open(mf):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("kind") == "trl" and "reward" in r:
                rec["trl"].append([r.get("step"), r.get("reward"), r.get("reward_std"), r.get("frac_reward_zero_std"),
                                   r.get("completions/mean_length"), r.get("completions/clipped_ratio")])
            elif r.get("kind") in ("reward10", "reward_final"):
                rec["r10"].append({k: r.get(k) for k in ("step", "reward_mean", "strict_pass", "format", "exec",
                                                         "zero_leak", "preserved_frac", "lock_safe", "hack_flags",
                                                         "completion_len_mean")})
    gpu = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader", shell=True,
                         capture_output=True, text=True).stdout.strip()
    rec["gpu_mem"] = gpu
    print("PROBE_JSON:" + json.dumps(rec), flush=True)

elif ACTION == "tar":
    kind = os.environ.get("TAR_KIND", "final")
    dst = f"/content/wd_{kind}.tar.gz"
    keep_ck = latest_ckpt()

    def flt(ti):
        n = ti.name
        if any(s in n for s in ("optimizer.pt", "scheduler.pt", "rng_state")):
            return None
        if "/checkpoint-" in n:
            if "/grpo/checkpoint-" in n and keep_ck and os.path.basename(keep_ck) in n:
                return ti
            return None
        return ti
    with tarfile.open(dst, "w:gz") as t:
        t.add(OUT, arcname=f"out/{RUN}", filter=flt)
    print(f"TAR_OK {dst} {os.path.getsize(dst) / 1e6:.1f} MB ckpt={keep_ck}", flush=True)

elif ACTION == "kill":
    try:
        pid = int(open(f"{OUT}/runner.pid").read().strip())
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except Exception as e:
        print("killpg:", e)
    subprocess.run("pkill -9 -f train_rlvr.py; pkill -9 -f eval_ladder.py; true", shell=True)
    with open(f"{OUT}/STATUS", "w") as f:
        f.write("ABORTED by overnight watchdog\n")
    print("KILL_OK", flush=True)
