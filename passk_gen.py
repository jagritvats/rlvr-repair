"""pass@k ceiling diagnostic, generation half: k samples per OOD task for one model (optionally base + LoRA rows
from the same engine). It runs as its own process, so the GPU is fully released before the next model loads.

  python passk_gen.py --model Qwen/Qwen3-8B-FP8 --rows qwen3-8b --out DIR
  python passk_gen.py --model unsloth/Qwen3-4B --rows base-4b,sftfull-4b=/content/adapters/sft-full --out DIR

Each row writes DIR/{label}.gen.jsonl, one line per task:
  {task_id, samples: [{text, gen_tokens, finish_reason}], prompt_tokens}
followed by DIR/{label}.gen.done holding the generation wall time.
Decoding: n=K, temperature 0.7, top_p 0.95, thinking off, max_new_tokens 512, seed 0. Prompts are the standard
1-turn task messages (plugin.build_messages), the same ones every earlier row used.
--dry writes fake samples taken from the reference and negative patches (no GPU).

Generalised mode (new-model probe, newmodel_eval.py): --jobs JOBS.json replaces --rows. One engine, several
(suite, thinking, k, max_new) jobs; consecutive jobs with identical sampling share one generate() call:
  [{"label": "qwen35-off-ood", "tasks": "data/.../ood.jsonl", "thinking": false, "k": 10, "max_new": 512,
    "passes": 1, "est_min": 3}, ...]
  * thinking on: the reasoning is split off with think_strip.split_reasoning (vLLM reasoning-parser semantics);
    sample["text"] is the answer the verifier sees, sample["raw"] the full completion.
  * passes > 1 splits k into `passes` generate() calls of k/passes samples (seed = pass index); a pass that
    does not fit before --deadline-epoch (minus --reserve-min) is skipped and the row keeps the passes done.
  * a job whose est_min does not fit before the deadline is skipped ({label}.skipped.json).
  * a thinking-on job with "autofix" ({pilot_tasks, threshold, max_new_fix, k_fix, pilot_est_min}) first runs a
    pilot (1 sample x pilot_tasks tasks at the planned cap). Pilot truncation (finish=length or </think> unclosed)
    above threshold -> the group runs at max_new_fix with k_fix samples (AUTOFIX line); a row still above
    threshold afterwards is flagged lower_bound (TRUNCATION-BOUND line). Each pass prints a `[gen] TRUNC` line.
--llm-kw is a JSON dict of extra vllm.LLM kwargs (e.g. {"language_model_only": true}).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tasks.pg_rls_migrations import ood_jsonl  # noqa: E402
from tasks.registry import get_plugin  # noqa: E402
from think_strip import split_reasoning  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--quantization", default=None)
    ap.add_argument("--rows", default=None, help="label[=adapter_path],...")
    ap.add_argument("--jobs", default=None, help="JSON file: list of jobs (generalised mode, see docstring)")
    ap.add_argument("--llm-kw", default="{}", help="JSON dict of extra vllm.LLM kwargs")
    ap.add_argument("--deadline-epoch", type=float, default=0.0, help="jobs/passes that do not fit are skipped")
    ap.add_argument("--reserve-min", type=float, default=0.0, help="minutes kept free before the deadline")
    ap.add_argument("--ood", default=ood_jsonl())   # v1 unless RLVR_DATA_VERSION is set
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-util", type=float, default=0.88)
    ap.add_argument("--adapter-wait-min", type=float, default=12)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.jobs:
        return run_jobs(a)
    assert a.rows, "--rows or --jobs"
    plugin = get_plugin("pg_rls_migrations")
    ood = [json.loads(l) for l in open(a.ood, encoding="utf-8") if l.strip()]
    rows = [(r.split("=", 1) + [None])[:2] for r in a.rows.split(",")]
    need_lora = any(ad for _, ad in rows)

    if not a.dry:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
        kw = dict(model=a.model, seed=0, gpu_memory_utilization=a.gpu_util, max_model_len=a.max_model_len)
        if a.quantization:
            kw["quantization"] = a.quantization
        if need_lora:
            kw.update(enable_lora=True, max_lora_rank=32, max_loras=1)
        t_load = time.time()
        llm = LLM(**kw)
        print(f"[gen] loaded {a.model} quant={a.quantization} in {time.time() - t_load:.0f}s", flush=True)
        tok = llm.get_tokenizer()
        prompts = [tok.apply_chat_template(plugin.build_messages(t), tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False) for t in ood]
        sp = SamplingParams(n=a.k, temperature=0.7, top_p=0.95, max_tokens=512, seed=0)

    for i, (label, adapter) in enumerate(rows):
        if adapter and not a.dry:
            t0 = time.time()
            while not os.path.exists(os.path.join(adapter, "adapter_model.safetensors")):
                if time.time() - t0 > a.adapter_wait_min * 60:
                    print(f"[gen] {label}: adapter {adapter} never arrived; row skipped", flush=True)
                    adapter = "MISSING"
                    break
                print(f"[gen] waiting for {adapter}", flush=True)
                time.sleep(10)
            if adapter == "MISSING":
                continue
        t0 = time.time()
        if a.dry:
            recs = []
            for t in ood:
                negs = t.get("negative_patches") or []
                pool = [t["reference_patch"]] + negs
                recs.append({"task_id": t["id"], "prompt_tokens": 0, "samples": [
                    {"text": f"Reasoning: dry.\n```sql\n{pool[j % len(pool)]}\n```", "gen_tokens": 1,
                     "finish_reason": "stop"} for j in range(a.k)]})
        else:
            lora = LoRARequest(f"a{i + 1}", i + 1, adapter) if adapter else None
            outs = llm.generate(prompts, sp, lora_request=lora)
            recs = [{"task_id": t["id"], "prompt_tokens": len(o.prompt_token_ids),
                     "samples": [{"text": c.text, "gen_tokens": len(c.token_ids), "finish_reason": c.finish_reason}
                                 for c in o.outputs]} for t, o in zip(ood, outs)]
        wall = time.time() - t0
        with open(os.path.join(a.out, f"{label}.gen.jsonl"), "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        json.dump({"label": label, "model": a.model, "quantization": a.quantization, "adapter": adapter,
                   "gen_wall_s": wall, "n_samples": sum(len(r["samples"]) for r in recs)},
                  open(os.path.join(a.out, f"{label}.gen.done"), "w"))
        print(f"[gen] {label}: {sum(len(r['samples']) for r in recs)} samples in {wall:.0f}s", flush=True)
    return 0


def _fake_samples(t, k, thinking, salt=0, max_new=4096):
    """--dry stand-ins: reference / negative patches; thinking on also yields closed and unclosed reasoning.
    NEWMODEL_DRY_TRUNC (dry only) forces thinking-on truncation so the AUTOFIX path is exercised:
      unset    -> 1 in 5 thinking samples unclosed (below the autofix threshold)
      fixable  -> 4 in 5 unclosed while max_new < 8192, 1 in 10 at 8192 (autofix should fix it)
      always   -> 4 in 5 unclosed at every cap (autofix applied, row flagged TRUNCATION-BOUND)"""
    mode = os.environ.get("NEWMODEL_DRY_TRUNC", "")
    pool = [t["reference_patch"]] + (t.get("negative_patches") or [])
    out = []
    for j in range(k):
        body = f"Reasoning: dry.\n```sql\n{pool[(j + salt) % len(pool)]}\n```"
        x = j + salt
        if mode == "always" or (mode == "fixable" and max_new < 8192):
            unclosed = x % 5 != 0
        elif mode == "fixable":
            unclosed = x % 10 == 9
        else:
            unclosed = x % 5 == 4
        if thinking:
            raw = f"dry reasoning {j} never closed" if unclosed else f"dry reasoning {j}\n</think>\n\n{body}"
        else:
            raw = body
        out.append({"raw": raw, "gen_tokens": max_new if (thinking and unclosed) else len(raw) // 4,
                    "finish_reason": "stop" if ("</think>" in raw or not thinking) else "length"})
    return out


def _unclosed(s):
    return not split_reasoning(s.get("raw", s.get("text", "")), True)[2]


def trunc_stats(ss, thinking):
    """ss: samples (raw/text, finish_reason, gen_tokens) -> length / think-unclosed / union counts and rates."""
    n = len(ss) or 1
    length = sum(s["finish_reason"] == "length" for s in ss)
    unclosed = sum(_unclosed(s) for s in ss) if thinking else 0
    union = sum(s["finish_reason"] == "length" or (thinking and _unclosed(s)) for s in ss)
    toks = sorted(s["gen_tokens"] for s in ss) or [0]
    return {"n": len(ss), "length": length, "unclosed": unclosed, "union": union,
            "length_rate": round(length / n, 4), "unclosed_rate": round(unclosed / n, 4),
            "trunc_rate": round(union / n, 4), "median_tokens": toks[len(toks) // 2],
            "p90_tokens": toks[min(len(toks) - 1, int(0.9 * len(toks)))]}


def trunc_line(tag, st, thinking):
    t = f"finish=length {st['length']}/{st['n']} ({100 * st['length_rate']:.0f}%)"
    if thinking:
        t += f", think-unclosed {st['unclosed']}/{st['n']} ({100 * st['unclosed_rate']:.0f}%)"
    return f"[gen] TRUNC {tag}: {t}, median gen_tokens {st['median_tokens']}, p90 {st['p90_tokens']}"


def max_prompt(tok, plugin, gjobs, suites, dry):
    """Longest rendered thinking-on prompt (tokens) over the group's suites (dry: 1,500 ~ the CPU-check maximum)."""
    if dry or tok is None:
        return 1500
    return max(len(tok.apply_chat_template(plugin.build_messages(t), tokenize=True, add_generation_prompt=True,
                                           enable_thinking=True))
               for j in gjobs for t in suites[j["tasks"]])


def run_jobs(a) -> int:
    """Generalised mode: one engine, many (suite, thinking, k, max_new) jobs. Writes {label}.gen.jsonl/.gen.done."""
    plugin = get_plugin("pg_rls_migrations")
    jobs = json.load(open(a.jobs, encoding="utf-8"))
    suites = {}
    for j in jobs:
        j.setdefault("passes", 1)
        j.setdefault("est_min", 0)
        if j["tasks"] not in suites:
            suites[j["tasks"]] = [json.loads(l) for l in open(j["tasks"], encoding="utf-8") if l.strip()]
    deadline = a.deadline_epoch or float("inf")

    def fits(minutes, reserve=None):   # per-job "reserve_min" overrides --reserve-min
        return time.time() + minutes * 60 + (a.reserve_min if reserve is None else reserve) * 60 <= deadline

    llm = tok = None
    load_s = 0.0
    versions = {}
    if not a.dry:
        import torch
        import transformers
        import vllm
        from vllm import LLM, SamplingParams
        versions = {"vllm": vllm.__version__, "transformers": transformers.__version__, "torch": torch.__version__}
        print(f"[gen] versions {versions}", flush=True)
        kw = dict(model=a.model, seed=0, gpu_memory_utilization=a.gpu_util, max_model_len=a.max_model_len)
        if a.quantization:
            kw["quantization"] = a.quantization
        kw.update(json.loads(a.llm_kw))
        t_load = time.time()
        llm = LLM(**kw)
        load_s = time.time() - t_load
        print(f"[gen] loaded {a.model} quant={a.quantization} kw={a.llm_kw} in {load_s:.0f}s", flush=True)
        tok = llm.get_tokenizer()

    # group consecutive jobs with identical sampling into one generate() call per pass
    groups = []
    for j in jobs:
        key = (bool(j["thinking"]), j["k"], j["max_new"], j["passes"])
        if groups and groups[-1][0] == key:
            groups[-1][1].append(j)
        else:
            groups.append((key, [j]))
    for (thinking, k, max_new, passes), gjobs in groups:
        k0, max_new0 = k, max_new
        autofix = {"status": "not applicable (thinking off)"} if not thinking else {"status": "not configured"}
        lower_bound, lb_reason = False, ""
        af = next((j.get("autofix") for j in gjobs if j.get("autofix")), None) if thinking else None
        if af:
            # pilot: 1 sample x ~12 tasks spread over the group's suites, at the planned cap, before the real job
            pflat = [t for j in gjobs for t in suites[j["tasks"]]]
            stride = max(1, len(pflat) // af["pilot_tasks"])
            ptasks = pflat[::stride][:af["pilot_tasks"]]
            glabels = [j["label"] for j in gjobs]
            if not fits(af["pilot_est_min"] + min(j["est_min"] for j in gjobs),
                        min(j.get("reserve_min", a.reserve_min) for j in gjobs)):
                autofix = {"status": "pilot skipped (no time)"}
                print(f"[gen] AUTOFIX {glabels}: pilot skipped (no time before the deadline); cap stays {max_new}",
                      flush=True)
            else:
                t0 = time.time()
                if a.dry:
                    pss = [x for i, t in enumerate(ptasks) for x in _fake_samples(t, 1, True, salt=i, max_new=max_new)]
                else:
                    pprompts = [tok.apply_chat_template(plugin.build_messages(t), tokenize=False,
                                                        add_generation_prompt=True, enable_thinking=True)
                                for t in ptasks]
                    pouts = llm.generate(pprompts, SamplingParams(n=1, temperature=0.7, top_p=0.95,
                                                                  max_tokens=max_new, seed=1000))
                    pss = [{"raw": c.text, "gen_tokens": len(c.token_ids), "finish_reason": c.finish_reason}
                           for o in pouts for c in o.outputs]
                pst = trunc_stats(pss, True)
                pwall = time.time() - t0
                print(trunc_line(f"{glabels} PILOT ({len(ptasks)} tasks x 1, cap {max_new})", pst, True)
                      + f", {pwall:.0f}s", flush=True)
                autofix = {"pilot": pst, "pilot_tasks": len(ptasks), "pilot_cap": max_new,
                           "pilot_wall_s": round(pwall, 1), "threshold": af["threshold"]}
                if pst["trunc_rate"] <= af["threshold"]:
                    autofix["status"] = (f"not needed (pilot {100 * pst['trunc_rate']:.0f}% <= "
                                         f"{100 * af['threshold']:.0f}%)")
                    print(f"[gen] AUTOFIX {glabels}: not needed; cap stays {max_new}, k {k}", flush=True)
                else:
                    need_len = max_prompt(tok, plugin, gjobs, suites, a.dry) + af["max_new_fix"]
                    applied = None
                    if need_len > a.max_model_len:
                        autofix["status"] = f"needed but max_model_len {a.max_model_len} < {need_len}"
                    else:
                        for kf, scale in ((af["k_fix"], af.get("est_scale_kfix", 1.3)), (1, 0.8)):
                            if all(fits(j["est_min"] * scale, j.get("reserve_min")) for j in gjobs):
                                applied = (kf, scale)
                                break
                        if applied is None:
                            autofix["status"] = "needed but no time for the larger cap"
                    if applied:
                        kf, scale = applied
                        max_new, k, passes = af["max_new_fix"], kf, min(passes, kf)
                        for j in gjobs:
                            j["est_min"] = round(j["est_min"] * scale, 2)
                        autofix["status"] = f"APPLIED: cap {max_new0}->{max_new}, k {k0}->{k}, passes {passes}"
                        print(f"[gen] AUTOFIX {glabels}: pilot {100 * pst['trunc_rate']:.0f}% truncated at cap "
                              f"{max_new0} > {100 * af['threshold']:.0f}%; cap -> {max_new}, k {k0} -> {k}, "
                              f"passes {passes}", flush=True)
                    else:
                        lower_bound = True
                        lb_reason = f"pilot {100 * pst['trunc_rate']:.0f}% truncated; {autofix['status']}"
                        print(f"[gen] AUTOFIX {glabels}: {autofix['status']}; row will be a LOWER BOUND", flush=True)
        todo = []
        for j in gjobs:
            if fits(j["est_min"], j.get("reserve_min")):
                todo.append(j)
                continue
            left = (deadline - time.time()) / 60
            res = j.get("reserve_min", a.reserve_min)
            print(f"[gen] {j['label']}: SKIPPED (est {j['est_min']} min, {left:.1f} min to deadline, "
                  f"reserve {res})", flush=True)
            json.dump({"label": j["label"], "skipped": True, "reason": "deadline", "est_min": j["est_min"],
                       "min_to_deadline": round(left, 2), "reserve_min": res},
                      open(os.path.join(a.out, f"{j['label']}.skipped.json"), "w"))
        if not todo:
            continue
        labels = [j["label"] for j in todo]
        flat = [(j, t) for j in todo for t in suites[j["tasks"]]]
        prompts = None
        if not a.dry:
            prompts = [tok.apply_chat_template(plugin.build_messages(t), tokenize=False, add_generation_prompt=True,
                                               enable_thinking=thinking) for _, t in flat]
        per = max(1, k // passes)
        samples = [[] for _ in flat]
        prompt_tokens = [0] * len(flat)
        pass_walls = []
        for pi in range(passes):
            if pi > 0:
                est = pass_walls[-1] / 60 * 1.1
                res = todo[0].get("reserve_min", a.reserve_min)
                if not fits(est, res):
                    print(f"[gen] {labels}: pass {pi + 1}/{passes} SKIPPED (est {est:.1f} min, "
                          f"{(deadline - time.time()) / 60:.1f} min to deadline, reserve {res})", flush=True)
                    break
            t0 = time.time()
            if a.dry:
                for i, (_, t) in enumerate(flat):
                    samples[i] += _fake_samples(t, per, thinking, salt=pi + i, max_new=max_new)
            else:
                sp = SamplingParams(n=per, temperature=0.7, top_p=0.95, max_tokens=max_new, seed=pi)
                outs = llm.generate(prompts, sp)
                for i, o in enumerate(outs):
                    prompt_tokens[i] = len(o.prompt_token_ids)
                    samples[i] += [{"raw": c.text, "gen_tokens": len(c.token_ids), "finish_reason": c.finish_reason}
                                   for c in o.outputs]
            pass_walls.append(time.time() - t0)
            print(f"[gen] pass {pi + 1}/{passes} {labels}: {per * len(flat)} samples in {pass_walls[-1]:.0f}s",
                  flush=True)
            print(trunc_line(f"{labels} pass {pi + 1}/{passes} (cap {max_new})",
                             trunc_stats([x for sl in samples for x in sl[-per:]], thinking), thinking), flush=True)
        for s_list in samples:
            for s in s_list:
                reasoning, answer, closed = split_reasoning(s["raw"], thinking)
                s.update(text=answer, think_closed=closed, reasoning_chars=len(reasoning))
                if answer == s["raw"]:
                    s.pop("raw")        # nothing stripped: keep one copy only
        wall = sum(pass_walls)
        k_done = len(pass_walls) * per
        for j in todo:
            idx = [i for i, (jj, _) in enumerate(flat) if jj is j]
            jst = trunc_stats([x for i in idx for x in samples[i]], thinking)
            j_lb, j_reason = lower_bound, lb_reason
            if thinking and jst["trunc_rate"] > (af or {}).get("threshold", 0.30):
                j_lb = True
                j_reason = f"{100 * jst['trunc_rate']:.0f}% of samples truncated at cap {max_new}"
                print(f"[gen] TRUNCATION-BOUND {j['label']}: {j_reason}; pass@k is a LOWER BOUND", flush=True)
            print(trunc_line(f"{j['label']} FINAL (cap {max_new}, k {k})", jst, thinking), flush=True)
            with open(os.path.join(a.out, f"{j['label']}.gen.jsonl"), "w", encoding="utf-8") as f:
                for i in idx:
                    f.write(json.dumps({"task_id": flat[i][1]["id"], "prompt_tokens": prompt_tokens[i],
                                        "samples": samples[i]}) + "\n")
            n = sum(len(samples[i]) for i in idx)
            json.dump({"label": j["label"], "model": a.model, "quantization": a.quantization, "llm_kw": a.llm_kw,
                       "tasks_file": j["tasks"], "thinking": thinking, "k_requested": k, "k_done": k_done,
                       "passes_done": len(pass_walls), "passes": passes, "max_new_tokens": max_new,
                       "gen_wall_s": round(wall, 1), "gen_wall_shared_with": labels,
                       "engine_load_s": round(load_s, 1), "n_samples": n, "versions": versions,
                       "max_model_len": a.max_model_len, "gpu_util": a.gpu_util,
                       "max_new_tokens_planned": max_new0, "k_planned": k0, "autofix": autofix,
                       "trunc": jst, "lower_bound": j_lb, "lower_bound_reason": j_reason,
                       "decoding": f"n={k_done} T=0.7 top_p=0.95 thinking={'on' if thinking else 'off'} "
                                   f"max_new_tokens={max_new} seed=pass index ({len(pass_walls)} pass(es))"},
                      open(os.path.join(a.out, f"{j['label']}.gen.done"), "w"))
            print(f"[gen] {j['label']}: {n} samples (group wall {wall:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    _rc = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_rc or 0)
