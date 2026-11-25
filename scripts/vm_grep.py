"""colab exec -f scripts/vm_grep.py --env CAT=<file> --env PAT=<regex>: matching lines (last 30)."""
import os, re
p, pat = os.environ["CAT"], re.compile(os.environ["PAT"])
lines = [l.rstrip() for l in open(p, errors="replace") if pat.search(l) and "Processed prompts" not in l] if os.path.exists(p) else []
print("\n".join(lines[-30:]) or "(no match)", flush=True)
