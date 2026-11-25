"""colab exec -f scripts/vm_cat.py --env CAT=/content/rescore.log : print a file's tail (default 60 lines)."""
import os
p = os.environ.get("CAT", "/content/rescore.log")
n = int(os.environ.get("TAIL", "60"))
print("".join(open(p, errors="replace").readlines()[-n:]) if os.path.exists(p) else f"(missing {p})", flush=True)
