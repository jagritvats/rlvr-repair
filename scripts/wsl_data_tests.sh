#!/bin/bash
# no-GPU data v2 integrity tests (manifest sha256, generator hashes, determinism) in the WSL rlvr-venv, which has
# psycopg (the Windows interpreters do not). Called by scripts/trainv2_retry.sh before every launch.
export PGBIN=$HOME/rlvr-venv/lib/python3.12/site-packages/pgserver/pginstall/bin PATH=$HOME/rlvr-venv/bin:$PATH
cd "$(dirname "$0")/.." || exit 1
python -m pytest -q -p no:cacheprovider tests/test_gen_v2.py -k "manifest or deterministic or select_v2"
