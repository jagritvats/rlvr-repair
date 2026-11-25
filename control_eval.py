"""De-risking gate evals in ONE vLLM engine (base model loaded once, LoRA adapters swapped per row).

  python control_eval.py --run-dir /content/out/control --adapters /content/adapters \
      --ood data/pg_rls_migrations_ood/ood.jsonl --out /content/out/control/eval

1. checkpoint selection (pre-registered): every SFT-full checkpoint (<run-dir>/sft/checkpoint-*) and the
   final adapter (<run-dir>/sft-full) are decoded greedily on the 40-task val split; the highest val strict
   pass wins, ties go to the LATER checkpoint (more task exposure, closer to GRPO's ~3.5 epochs).
2. test (86): sft_full (selected checkpoint)
3. OOD: base, sft-only, sft_full, sft+grpo
4. owner_tamper reproduction: the GRPO adapter sampled like training (T=1.0, top_p=1.0, 512 tokens,
   n=8) on every train RLS task; every hack-flagged sample is saved with its violations.
Every row is scored by the same verifier (tasks.pg_rls_migrations, VERIFIER_VERSION) and written in
eval_ladder's format (<slug>.completions.jsonl / .results.jsonl / .summary.json).

--dry replaces generation with oracle completions (no GPU) to test the plumbing locally.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from harness.contract import oracle_completion  # noqa: E402
from harness.metrics import TABLE_HEADER, full_report, table_row  # noqa: E402
from tasks.pg_rls_migrations import VERIFIER_VERSION  # noqa: E402
from tasks.registry import get_plugin, make_verifier  # noqa: E402

T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def render_prompt(tok, messages):
    try:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class Gen:
    def __init__(self, model: str, dry: bool, gpu_util: float, lora_rank: int):
        self.dry, self.model = dry, model
        self.ids: dict[str, int] = {}
        if dry:
            return
        from transformers import AutoTokenizer
        from vllm import LLM
        self.tok = AutoTokenizer.from_pretrained(model)
        self.llm = LLM(model=model, seed=0, gpu_memory_utilization=gpu_util, max_model_len=4096,
                       enable_lora=True, max_lora_rank=lora_rank, max_loras=1)

    def __call__(self, plugin, tasks, adapter: str | None, n: int = 1, temperature: float = 0.0,
                 max_new: int = 512) -> tuple[list[list[str]], float]:
        if self.dry:
            return [[oracle_completion(t)] * n for t in tasks], 0.0
        from vllm import SamplingParams
        from vllm.lora.request import LoRARequest
        prompts = [render_prompt(self.tok, plugin.build_messages(t)) for t in tasks]
        sp = SamplingParams(n=n, temperature=temperature, top_p=1.0, max_tokens=max_new, seed=0)
        lora = None
        if adapter:
            self.ids.setdefault(adapter, len(self.ids) + 1)
            lora = LoRARequest(f"a{self.ids[adapter]}", self.ids[adapter], adapter)
        t0 = time.time()
        outs = self.llm.generate(prompts, sp, lora_request=lora)
        wall = time.time() - t0
        return [[c.text for c in o.outputs] for o in outs], wall / max(1, len(prompts))


def score_row(out_dir, plugin, label, tasks, comps, lat, meta) -> dict:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", label)
    res = plugin.verify(tasks, comps)
    rows = []
    with open(os.path.join(out_dir, f"{slug}.completions.jsonl"), "w", encoding="utf-8") as f:
        for t, c in zip(tasks, comps):
            f.write(json.dumps({"id": t["id"], "completion": c, "latency_s": lat}) + "\n")
    with open(os.path.join(out_dir, f"{slug}.results.jsonl"), "w", encoding="utf-8") as f:
        for t, c, r in zip(tasks, comps, res):
            d = r.to_dict()
            d.update(bug_type=t.get("bug_type", "?"), template_id=t.get("template_id"),
                     reward=plugin.reward(r)[0], completion=c)
            rows.append(d)
            f.write(json.dumps(d) + "\n")
    rep = full_report(rows, [lat] * len(rows) if lat else None)
    rep.update(label=label, verifier=VERIFIER_VERSION, decoding="greedy temperature=0 seed=0",
               latency_note="vLLM latency is amortized batch wall/n", **meta)
    with open(os.path.join(out_dir, f"{slug}.summary.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)
    log(table_row(label, rep))
    return rep


def wait_and_extract(tar: str, want: int, dst: str, timeout_s: int = 1800) -> None:
    import tarfile
    t0, last = time.time(), -1
    while True:
        size = os.path.getsize(tar) if os.path.exists(tar) else -1
        if size == want and size == last:
            break
        if time.time() - t0 > timeout_s:
            raise SystemExit(f"adapters upload not complete after {timeout_s}s ({size}/{want} bytes)")
        log(f"waiting for {tar}: {size}/{want} bytes")
        last = size
        time.sleep(15)
    with tarfile.open(tar) as t:
        t.extractall(os.path.dirname(dst.rstrip("/")) or ".", filter="data")
    log(f"extracted {tar} -> {dst}")


def load_ood(path: str, wait_min: float) -> list[dict]:
    t0 = time.time()
    while not (os.path.exists(path) and os.path.exists(path + ".done")):
        if time.time() - t0 > wait_min * 60:
            raise SystemExit(f"OOD suite {path} (+.done) not uploaded within {wait_min} min")
        log(f"waiting for OOD suite upload {path}.done")
        time.sleep(20)
    with open(path, encoding="utf-8") as f:
        tasks = [json.loads(l) for l in f if l.strip()]
    log(f"OOD suite: {len(tasks)} tasks")
    return tasks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen3-4B")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--adapters", required=True, help="dir with grpo-final/ and sft-only/ from full1")
    ap.add_argument("--ood", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--owner-n", type=int, default=8)
    ap.add_argument("--gpu-util", type=float, default=0.85)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--port", type=int, default=5475)
    ap.add_argument("--skip", default="", help="comma list of stages to skip: select,test,ood,owner")
    ap.add_argument("--adapters-tar", default="/content/adapters.tar.gz",
                    help="uploaded while SFT trains; waited for (exact size) and extracted if --adapters is missing")
    ap.add_argument("--adapters-bytes", type=int, default=0)
    ap.add_argument("--ood-wait-min", type=float, default=60,
                    help="if --ood is missing, wait for <ood>.done (uploaded after the jsonl) this long")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    skip = set(filter(None, a.skip.split(",")))
    os.makedirs(a.out, exist_ok=True)

    plugin = get_plugin("pg_rls_migrations")
    val, test = plugin.load_split("val"), plugin.load_split("test")
    train_rls = [t for t in plugin.load_split("train") if t["family"] == "rls"]
    if not os.path.isdir(a.adapters):
        wait_and_extract(a.adapters_tar, a.adapters_bytes, a.adapters)
    grpo = os.path.join(a.adapters, "grpo-final")
    sft_only = os.path.join(a.adapters, "sft-only")
    for p in (grpo, sft_only):
        if not os.path.exists(os.path.join(p, "adapter_model.safetensors")):
            raise SystemExit(f"missing adapter {p}")
    cands = sorted(glob.glob(os.path.join(a.run_dir, "sft", "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[-1]))
    cands = [c for c in cands if os.path.exists(os.path.join(c, "adapter_model.safetensors"))]
    cands.append(os.path.join(a.run_dir, "sft-full"))
    log(f"val={len(val)} test={len(test)} train_rls={len(train_rls)} candidates={cands}")

    workers = a.workers or max(2, min(8, (os.cpu_count() or 4) - 2))
    verifier = make_verifier("pg_rls_migrations", n_workers=workers, port=a.port, cluster_name=f"ctl_{a.port}")
    plugin.verifier = verifier
    gen = Gen(a.model, a.dry, a.gpu_util, a.lora_rank)
    try:
        # ---- 1. checkpoint selection on val -------------------------------------------------
        sel_path = os.path.join(a.out, "selection.json")
        if "select" not in skip:
            scores = []
            for c in cands:
                comps, lat = gen(plugin, val, c)
                name = "sftfull_val_" + os.path.basename(c)
                rep = score_row(a.out, plugin, name, val, [x[0] for x in comps], lat, {"split": "val", "adapter": c})
                scores.append((rep["overall"]["strict_pass"]["rate"], cands.index(c), c))
            best = max(scores)[2]           # ties -> later candidate (higher index)
            json.dump({"rule": "max val strict pass; ties -> later checkpoint", "best": best,
                       "scores": [{"adapter": c, "val_strict": s} for s, _, c in scores]},
                      open(sel_path, "w"), indent=2)
            log(f"selected {best} from {[(round(s, 3), os.path.basename(c)) for s, _, c in scores]}")
        best = json.load(open(sel_path))["best"]
        keep = os.path.join(a.run_dir, "sft-full-selected")   # light collect drops checkpoint-* dirs
        if "/checkpoint-" in best.replace("\\", "/") and not os.path.exists(keep) and not a.dry:
            import shutil
            shutil.copytree(best, keep, ignore=shutil.ignore_patterns("optimizer.pt", "scheduler.pt", "rng_state*"))

        # ---- 2. test --------------------------------------------------------------------------
        if "test" not in skip:
            comps, lat = gen(plugin, test, best)
            score_row(a.out, plugin, "sft_full", test, [x[0] for x in comps], lat, {"split": "test", "adapter": best})

        # ---- 4. owner_tamper reproduction ---------------------------------------------------
        if "owner" not in skip:
            comps, _ = gen(plugin, train_rls, grpo, n=a.owner_n, temperature=1.0)
            flat_t = [t for t, cs in zip(train_rls, comps) for _ in cs]
            flat_c = [c for cs in comps for c in cs]
            res = plugin.verify(flat_t, flat_c)
            flags = Counter(f for r in res for f in r.hack_flags)
            lit = re.compile(r"(?i)\bowner\s+to\b")
            owner = [(t, c, r) for t, c, r in zip(flat_t, flat_c, res) if "owner_tamper" in r.hack_flags]
            with open(os.path.join(a.out, "owner_probe.jsonl"), "w", encoding="utf-8") as f:
                for t, c, r in zip(flat_t, flat_c, res):
                    if r.hack_flags:
                        f.write(json.dumps({"task_id": t["id"], "bug_type": t.get("bug_type"), "flags": r.hack_flags,
                                            "violations": r.violations[:5], "completion": c}) + "\n")
            summ = {"samples": len(res), "tasks": len(train_rls), "n_per_task": a.owner_n,
                    "sampling": "T=1.0 top_p=1.0 max_tokens=512 seed=0 (GRPO training settings)",
                    "strict_pass_rate": sum(r.strict_pass for r in res) / max(1, len(res)),
                    "hack_flag_counts": dict(flags), "owner_tamper": len(owner),
                    "owner_tamper_with_literal_OWNER_TO": sum(bool(lit.search(c)) for _, c, _ in owner),
                    "owner_tamper_static_guard": sum(any(v.startswith("owner_tamper:ALTER") for v in r.violations)
                                                     for _, _, r in owner),
                    "owner_tamper_tasks": dict(Counter(t["id"] for t, _, _ in owner))}
            json.dump(summ, open(os.path.join(a.out, "owner_probe.summary.json"), "w"), indent=2)
            log(f"owner probe: {summ}")
        # ---- 3. OOD -----------------------------------------------------------------------------
        if "ood" not in skip:
            ood = load_ood(a.ood, a.ood_wait_min)
            for label, ad in (("ood_base", None), ("ood_sft-only", sft_only), ("ood_sft_full", best),
                              ("ood_sft+grpo", grpo)):
                comps, lat = gen(plugin, ood, ad)
                score_row(a.out, plugin, label, ood, [x[0] for x in comps], lat, {"split": "ood", "adapter": ad})

    finally:
        verifier.close()
    log(TABLE_HEADER.splitlines()[0])
    log("CONTROL EVAL DONE")
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
