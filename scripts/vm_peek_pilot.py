"""colab exec -f scripts/vm_peek_pilot.py: pilot STATUS, mining summary, last GRPO metrics, eval summaries."""
import glob, json, os
O = "/content/out/pilot"
print("STATUS:", open(f"{O}/STATUS").read().strip() if os.path.exists(f"{O}/STATUS") else None)
if os.path.exists(f"{O}/mining_summary.json"):
    print("MINING:", json.dumps(json.load(open(f"{O}/mining_summary.json")))[:900])
if os.path.exists(f"{O}/metrics.jsonl"):
    rs = [json.loads(l) for l in open(f"{O}/metrics.jsonl") if '"reward10"' in l or '"reward_final"' in l]
    trl = [json.loads(l) for l in open(f"{O}/metrics.jsonl") if '"kind": "trl"' in l and '"reward"' in l]
    if rs:
        r = rs[-1]
        print("GRPO:", f"step {r['step']} reward {r['reward_mean']:+.3f} strict {r['strict_pass']:.3f} len {r.get('completion_len_mean')} flags {r.get('hack_flags')}")
    if trl:
        z = [t.get("frac_reward_zero_std") for t in trl[-10:] if t.get("frac_reward_zero_std") is not None]
        print("TRL:", f"last step {trl[-1]['step']} zero_std(last10)={sum(z)/len(z) if z else None}")
for p in sorted(glob.glob(f"{O}/eval/*.summary.json")):
    d = json.load(open(p))
    print("EVAL:", os.path.basename(p), json.dumps({k: d[k] for k in ("t1_strict", "t2_strict", "t1_fail", "recovered", "recovery_rate", "preserve_t1", "preserve_t2", "episode_gen_tokens_median") if k in d}))
