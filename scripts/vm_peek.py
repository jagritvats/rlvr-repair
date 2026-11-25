"""colab exec -f scripts/vm_peek.py: compact view of /content/out/<RUN>/eval (selection + strict per row)."""
import glob
import json
import os

RUN = os.environ.get("RUN", "control")
ev = f"/content/out/{RUN}/eval"
print("STATUS:", open(f"/content/out/{RUN}/STATUS").read().strip() if os.path.exists(f"/content/out/{RUN}/STATUS") else None)
if os.path.exists(f"{ev}/selection.json"):
    s = json.load(open(f"{ev}/selection.json"))
    print("SELECTED:", s["best"], [(os.path.basename(x["adapter"]), round(x["val_strict"], 3)) for x in s["scores"]])
for p in sorted(glob.glob(f"{ev}/*.summary.json")):
    r = json.load(open(p))
    fam = {k: round(v["strict_pass"]["rate"], 3) for k, v in r["by_family"].items()}
    print("ROW:", os.path.basename(p)[:-13], "strict", round(r["overall"]["strict_pass"]["rate"], 3), fam)
if os.path.exists(f"{ev}/owner_probe.summary.json"):
    print("OWNER:", json.dumps(json.load(open(f"{ev}/owner_probe.summary.json")))[:900])
