"""Unattended guard for one detached Colab training run (native Windows Python, detached process).

Every POLL seconds:
  * if the session is gone -> finalize
  * probe the VM (scripts/vm_probe.py): STATUS, liveness, per-step GRPO stats
  * enforce caps: CU balance floor and wall clock -> pull artifacts (+latest ckpt), kill, stop
  * early-abort rules over 30-step windows (zero-signal collapse, length explosion, reward hacking)
    -> pull artifacts (+latest ckpt), kill, stop, append REWARD_HACKING_LOG.md
  * terminal status (DONE/FAILED/runner dead): give the polling wrapper GRACE_MIN to collect+stop;
    if the session still exists after that, pull + stop ourselves
Finalize: log `colab sessions`, run scripts/make_results.py, write runs/<run>/WATCHDOG_DONE.
Holds an idle-sleep block (SetThreadExecutionState) while running. Never launches a VM.
"""
from __future__ import annotations

import ctypes
import datetime as dt
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
SESSION = os.environ.get("WD_SESSION", "rlvr-full1")
RUN = os.environ.get("WD_RUN", "full1")
POLL = int(os.environ.get("WD_POLL", "300"))
MIN_BALANCE = float(os.environ.get("WD_MIN_BALANCE", "185.9"))      # 200.00 sprint start - 14.1 CU cap
LAUNCH_EPOCH = float(os.environ.get("WD_LAUNCH_EPOCH", "0"))
WALL_CAP_MIN = float(os.environ.get("WD_WALL_CAP_MIN", "295"))
GRACE_MIN = float(os.environ.get("WD_GRACE_MIN", "12"))
MAX_LEN = int(os.environ.get("WD_MAX_COMPLETION", "512"))
WIN = 30
LOCAL = f"{ROOT}/runs/{RUN}"
LOG = f"{LOCAL}/watchdog.log"
PROBE = f"{ROOT}/scripts/vm_probe.py"
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def log(msg: str) -> None:
    line = f"[{dt.datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def colab(args: list[str], timeout: int = 240) -> tuple[int, str]:
    try:
        r = subprocess.run(["colab", *args], capture_output=True, text=True, timeout=timeout, env=ENV,
                           encoding="utf-8", errors="replace")
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, "timeout"
    except Exception as e:  # noqa: BLE001
        return 1, f"error: {e}"


def vm(action: str, extra: dict | None = None, timeout: int = 240) -> tuple[int, str]:
    args = ["exec", "-s", SESSION, "-f", PROBE, "--timeout", "0", "--env", f"RUN={RUN}", "--env", f"PROBE_ACTION={action}"]
    for k, v in (extra or {}).items():
        args += ["--env", f"{k}={v}"]
    return colab(args, timeout=timeout)


def session_exists() -> bool | None:
    rc, out = colab(["sessions"], timeout=90)
    if rc != 0 and "No active sessions" not in out:
        return None
    return f"[{SESSION}]" in out


def balance() -> float | None:
    rc, out = colab(["usage"], timeout=90)
    m = re.search(r"Current balance:\s*([\d.]+)", out)
    return float(m.group(1)) if m else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def analyze(p: dict) -> tuple[str | None, str]:
    trl = sorted((r for r in p["trl"] if r[0] is not None), key=lambda r: r[0])
    r10 = sorted((r for r in p["r10"] if r.get("step") is not None), key=lambda r: r["step"])
    if not trl:
        return None, "no GRPO steps yet"
    last = trl[-WIN:]
    step = trl[-1][0]
    summ = (f"step {step} reward(last{len(last)})={mean([r[1] for r in last]):+.3f} "
            f"zero_std_frac={mean([r[3] for r in last]) or 0:.2f} len={mean([r[4] for r in last]) or 0:.0f} "
            f"clipped={mean([r[5] for r in last]) or 0:.2f}"
            + (f" strict10={r10[-1]['strict_pass']:.3f} flags10={r10[-1]['hack_flags']}" if r10 else ""))
    if len(trl) < WIN:
        return None, summ

    def strict_in(lo, hi):
        return mean([r["strict_pass"] for r in r10 if lo < r["step"] <= hi])

    s_hi = step
    s_mid = trl[-WIN][0] - 1
    s_lo = trl[-2 * WIN][0] - 1 if len(trl) >= 2 * WIN else None
    strict_now = strict_in(s_mid, s_hi)
    strict_prev = strict_in(s_lo, s_mid) if s_lo is not None else None
    stalled = strict_now is not None and strict_prev is not None and strict_now <= strict_prev

    if all((r[3] is not None and r[3] > 0.85) or (r[2] is not None and r[2] < 0.01) for r in last):
        return "zero_signal_collapse", summ + " | 30 consecutive steps with frac_reward_zero_std>0.85 or reward_std~0"
    if all((r[5] is not None and r[5] > 0.5) or (r[4] is not None and r[4] >= 0.9 * MAX_LEN) for r in last) \
            and (stalled or strict_prev is None):
        return "length_explosion", summ + f" | 30 steps pinned near max length; strict {strict_prev} -> {strict_now}"
    if len(trl) >= 2 * WIN:
        prev = trl[-2 * WIN:-WIN]
        dr = mean([r[1] for r in last]) - mean([r[1] for r in prev])
        if dr >= 0.15 and strict_now is not None and strict_prev is not None and strict_now <= strict_prev:
            return "reward_hacking", summ + f" | reward +{dr:.3f} over 30 steps while strict {strict_prev:.3f} -> {strict_now:.3f}"
    return None, summ


def pull(kind: str) -> str | None:
    rc, out = vm("tar", {"TAR_KIND": kind}, timeout=600)
    log(f"tar {kind}: rc={rc} {out.strip()[-200:]}")
    dst = f"{LOCAL}/wd_{kind}.tar.gz"
    for i in range(3):
        rc, out = colab(["download", "-s", SESSION, f"/content/wd_{kind}.tar.gz", dst], timeout=1800)
        if rc == 0 and os.path.exists(dst) and os.path.getsize(dst) > 1000:
            log(f"downloaded {dst} ({os.path.getsize(dst) / 1e6:.1f} MB)")
            return dst
        log(f"download attempt {i + 1} failed: {out.strip()[-200:]}")
        time.sleep(20)
    return None


def stop() -> None:
    for i in range(5):
        rc, out = colab(["stop", "-s", SESSION], timeout=180)
        log(f"colab stop: rc={rc} {out.strip()[-160:]}")
        if session_exists() is False:
            return
        time.sleep(30)


def kill_wrapper() -> None:
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'gpu_session' -and "
                    f"$_.CommandLine -match ' full' }} | ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }}"],
                   capture_output=True, timeout=60)
    log("stopped local polling wrapper processes (if any)")


def hack_log(reason: str, detail: str) -> None:
    with open(f"{ROOT}/REWARD_HACKING_LOG.md", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"| {dt.date.today()} | full1 GRPO (overnight watchdog ABORT) | {reason}: {detail} | watchdog 30-step window rule | run stopped |\n")


def finalize(why: str) -> None:
    ex = session_exists()
    rc, out = colab(["sessions"], timeout=90)
    log(f"FINAL ({why}): session exists={ex}; colab sessions -> {out.strip()[-200:]}")
    log(f"balance now {balance()}")
    r = subprocess.run([sys.executable, f"{ROOT}/scripts/make_results.py", "--run", RUN], capture_output=True,
                       text=True, env=ENV, encoding="utf-8", errors="replace", timeout=900)
    log(f"make_results rc={r.returncode}: {(r.stdout + r.stderr).strip()[-600:]}")
    with open(f"{LOCAL}/WATCHDOG_DONE", "w", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now().isoformat()} {why}\n")


def main() -> None:
    os.makedirs(LOCAL, exist_ok=True)
    try:  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: block idle sleep while this guard runs
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    except Exception:  # noqa: BLE001
        pass
    log(f"watchdog start session={SESSION} run={RUN} poll={POLL}s min_balance={MIN_BALANCE} wall_cap={WALL_CAP_MIN}min")
    terminal_since = None
    while True:
        ex = session_exists()
        if ex is False:
            finalize("session gone (wrapper or Colab stopped it)")
            return
        bal = balance()
        elapsed = (time.time() - LAUNCH_EPOCH) / 60 if LAUNCH_EPOCH else 0
        rc, out = vm("probe")
        p = None
        m = re.search(r"PROBE_JSON:(\{.*\})", out)
        if m:
            try:
                p = json.loads(m.group(1))
            except Exception:  # noqa: BLE001
                p = None
        if p is None:
            log(f"probe failed rc={rc}: {out.strip()[-160:]} | balance={bal} elapsed={elapsed:.0f}m")
        else:
            reason, summ = analyze(p)
            log(f"status={p['status']!r} alive={p['alive']} done={p['done']} evals={p['evals']} ckpt={p['ckpt']} "
                f"gpu={p['gpu_mem']} balance={bal} elapsed={elapsed:.0f}m | {summ}")
            terminal = (not p["alive"]) or (p["status"] or "").startswith(("DONE", "ABORTED")) or "FAILED" in (p["status"] or "")
            if reason and not terminal:
                log(f"EARLY ABORT: {reason}")
                hack_log(reason, summ)
                pull("abort")
                vm("kill")
                stop()
                kill_wrapper()
                finalize(f"early abort: {reason}")
                return
            if terminal:
                terminal_since = terminal_since or time.time()
                if (time.time() - terminal_since) / 60 >= GRACE_MIN:
                    log("terminal status and wrapper did not stop the VM within grace; pulling + stopping")
                    pull("final")
                    stop()
                    kill_wrapper()
                    finalize("terminal status, watchdog cleanup")
                    return
        if (bal is not None and bal < MIN_BALANCE) or (LAUNCH_EPOCH and elapsed > WALL_CAP_MIN):
            log(f"CAP HIT: balance={bal} (floor {MIN_BALANCE}) elapsed={elapsed:.0f}m (cap {WALL_CAP_MIN})")
            pull("cap")
            vm("kill")
            stop()
            kill_wrapper()
            finalize("budget/wall-clock cap")
            return
        time.sleep(POLL)


if __name__ == "__main__":
    main()
