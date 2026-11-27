#!/bin/bash
# run a command in the WSL rlvr-venv (psycopg + pgserver PG16 binaries) from the novel-methods worktree
export PGBIN=$HOME/rlvr-venv/lib/python3.12/site-packages/pgserver/pginstall/bin
export PATH=$HOME/rlvr-venv/bin:$PATH
cd /mnt/e/dev/research/trackA/novel_methods_wt
exec "$@"
