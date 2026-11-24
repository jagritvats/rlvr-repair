"""Run on a Colab VM via `colab exec -f scripts/remote_bootstrap.py --timeout 0`.

Idempotent: installs PostgreSQL + verifier deps if missing, extracts
/content/bundle.tar.gz into a clean /content/work, then optionally runs
$RUN_CMD inside /content/work with live (unbuffered) output.
"""
import os
import shutil
import subprocess
import sys
import tarfile


def sh(cmd: str, check: bool = True) -> int:
    print(f"$ {cmd}", flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         env={**os.environ, "PYTHONUNBUFFERED": "1"})
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise SystemExit(f"command failed rc={rc}: {cmd}")
    return rc


if not os.path.exists("/usr/lib/postgresql"):
    sh("DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null && "
       "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq postgresql-16 >/tmp/apt.log 2>&1 || "
       "(tail -20 /tmp/apt.log; exit 1)")
try:
    import pglast  # noqa: F401
    import psycopg  # noqa: F401
    import pytest  # noqa: F401
except ImportError:
    sh("pip install -q pglast 'psycopg[binary]' pytest")

if os.path.exists("/content/bundle.tar.gz"):
    shutil.rmtree("/content/work", ignore_errors=True)
    os.makedirs("/content/work")
    with tarfile.open("/content/bundle.tar.gz") as t:
        t.extractall("/content/work", filter="data")
    print("extracted bundle ->", "/content/work", flush=True)

cmd = os.environ.get("RUN_CMD")
if cmd:
    os.chdir("/content/work")
    rc = sh(cmd, check=False)
    print(f"RUN_CMD exit={rc}", flush=True)
