"""colab exec -f scripts/vm_peek_diag.py: STATUS + compact ood_diag summaries."""
import glob, json, os
RUN = os.environ.get("RUN", "ooddiag")
st = f"/content/out/{RUN}/STATUS"
print("STATUS:", open(st).read().strip() if os.path.exists(st) else None)
for p in sorted(glob.glob(f"/content/out/{RUN}/eval/*.json")):
    d = json.load(open(p)); d.pop("report", None)
    print("SUMMARY:", os.path.basename(p), json.dumps(d)[:700])
