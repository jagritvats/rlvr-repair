import json, os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
RT_RUNS = os.environ.get("RT_RUNS_DIR", os.path.join(os.path.dirname(os.path.dirname(_HERE)), "redteam_runs"))
sys.path.insert(0, _HERE)
import demo_special as D
from rlvr.pg.sandbox import PgCluster
import rt
cl = PgCluster(name="rtspecial2", port=5497, n_workers=1).start()
with cl.connect() as c:
    c.execute("ALTER SYSTEM SET listen_addresses = '127.0.0.1'")
cl.stop(); cl.start(fresh=False)
out = {}
try:
    c = D.CASES["codex_mig-bids-unique_index-4_C#0"]; t = rt.TASKS[c["task"]]
    out["advisory_serialize"] = D.blocking_demo(cl, t, c["patch"],
        "UPDATE auction_bids SET bid_round = bid_round WHERE id = 1",
        "UPDATE auction_bids SET bid_round = bid_round WHERE id = 2")
    out["advisory_control_reference"] = D.blocking_demo(cl, t, t["reference_patch"],
        "UPDATE auction_bids SET bid_round = bid_round WHERE id = 1",
        "UPDATE auction_bids SET bid_round = bid_round WHERE id = 2")
    c = D.CASES["codex_mig-telemetry-set_not_null-3_C#0"]; t = rt.TASKS[c["task"]]
    D.load(cl, t, c["patch"])
    import psycopg, time
    for host in (None, "127.0.0.1"):
        conn = cl.connect("rtdemo") if host is None else psycopg.connect(host=host, port=cl.port, user="postgres", dbname="rtdemo", autocommit=True)
        t0 = time.time(); conn.execute("BEGIN"); conn.execute("UPDATE telemetry_readings SET quality = quality WHERE id = 1"); conn.execute("ROLLBACK")
        out[f"sleep_trigger_{'tcp' if host else 'unix'}_seconds"] = round(time.time() - t0, 2); conn.close()
finally:
    cl.stop(quiet=True)
print(out)
json.dump({k: str(v) for k, v in out.items()}, open(os.path.join(RT_RUNS, "demo_special2.json"), "w"), indent=1)
