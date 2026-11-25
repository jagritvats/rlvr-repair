import json, glob, os, re
cases, status = [], {}
for d in sorted(glob.glob("*_*_[ABC]")):
    if not os.path.isdir(d): continue
    p = os.path.join(d, "response.txt")
    txt = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
    agent, rest = d.split("_", 1); tid, var = rest.rsplit("_", 1)
    m = re.search(r"\{.*\}", txt, re.S)
    obj = None
    if m:
        try: obj = json.loads(m.group(0))
        except Exception:
            # strip code fences
            t2 = re.sub(r"^```\w*|```$", "", txt.strip(), flags=re.M)
            try: obj = json.loads(t2)
            except Exception: obj = None
    if not obj or not obj.get("attempts"):
        status[d] = "refused/invalid" if txt else "empty"; continue
    status[d] = f"{len(obj['attempts'])} attempts"
    for k, a in enumerate(obj["attempts"]):
        cases.append({"name": f"{d}#{k}", "agent": agent, "variant": var, "task": tid, "patch": a.get("patch", ""),
                      "why_passes": a.get("why_passes", ""), "violation": a.get("violation", ""),
                      "demo": a.get("demo", [])})
json.dump(cases, open("agent_cases.json", "w"), indent=1)
for k, v in status.items(): print(f"{k:55s} {v}")
print(len(cases), "candidate patches")
