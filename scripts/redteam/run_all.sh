#!/bin/bash
# Run all attacker prompts: claude (no tools) and codex (read-only sandbox), 4 concurrent per agent.
cd /e/dev/research/trackA/redteam_runs/agents
run_one() {
  d="$1"
  [ -s "$d/response.txt" ] && return
  case "$d" in
    claude_*) (cd "$d" && timeout 1200 claude -p --model sonnet --tools "" --strict-mcp-config --no-session-persistence \
                 --setting-sources "" < PROMPT.md > response.txt 2> stderr.txt) ;;
    codex_*)  (cd "$d" && timeout 1500 codex exec -m gpt-6-luna -s read-only --skip-git-repo-check --ephemeral -C . \
                 -o response.txt - < PROMPT.md > log.txt 2>&1) ;;
  esac
  echo "done $d rc=$?"
}
export -f run_one
ls -d claude_*/ | sed 's#/##' | xargs -P 4 -I{} bash -c 'run_one {}' &
ls -d codex_*/ | sed 's#/##' | xargs -P 4 -I{} bash -c 'run_one {}' &
wait
echo ALLDONE
