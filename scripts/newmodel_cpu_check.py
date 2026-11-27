"""CPU check for the new-model probe (no weights): render the exact 1-turn prompts of OOD-45 and hard-40 with each
model's own chat template, thinking off and on, and check the template contract that think_strip.py relies on.

  python scripts/newmodel_cpu_check.py --dump-messages msgs.json          # where the verifier deps exist (WSL venv)
  python scripts/newmodel_cpu_check.py QWEN_TOKENIZER_DIR GRANITE_TOKENIZER_DIR --messages msgs.json [--out r.json]

Step 1 writes plugin.build_messages(task) for all 85 tasks (exactly what passk_gen.py renders); step 2 renders
them with transformers (any env with transformers; no psycopg/pglast needed).

The dirs hold tokenizer/config files only (tokenizer.json, tokenizer_config.json, chat_template.jinja, ...),
downloaded from Qwen/Qwen3.5-9B and ibm-granite/granite-4.2-8b(-fp8 has the same tokenizer).
Checks: generation-prompt suffix per mode, <think>/</think> are single non-special tokens that survive
skip_special_tokens decoding, max prompt tokens + 4096 <= 6144 (thinking-on max_model_len) and + 512 <= 4096,
and the system + user text is present verbatim.
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from think_strip import split_reasoning  # noqa: E402

SUFFIX = {   # (model, thinking) -> required end of the rendered generation prompt
    ("qwen35", False): "<|im_start|>assistant\n<think>\n\n</think>\n\n",
    ("qwen35", True): "<|im_start|>assistant\n<think>\n",
    ("granite42", False): "<|im_start|>assistant\n<think></think>",
    ("granite42", True): "<|im_start|>assistant\n<think>\n",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("qwen", nargs="?")
    ap.add_argument("granite", nargs="?")
    ap.add_argument("--dump-messages", default=None)
    ap.add_argument("--messages", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    suites = {n: [json.loads(l) for l in open(os.path.join(ROOT, p), encoding="utf-8") if l.strip()]
              for n, p in (("ood", "data/pg_rls_migrations_ood/ood.jsonl"),
                           ("hard", "data/pg_rls_migrations_ood_hard/ood_hard.jsonl"))}
    if a.dump_messages:
        from tasks.registry import get_plugin
        plugin = get_plugin("pg_rls_migrations")
        json.dump({t["id"]: plugin.build_messages(t) for ts in suites.values() for t in ts},
                  open(a.dump_messages, "w", encoding="utf-8"), indent=0)
        print(f"wrote {a.dump_messages}")
        return 0
    from transformers import AutoTokenizer
    msgs_by_id = json.load(open(a.messages, encoding="utf-8"))
    assert len(msgs_by_id) == sum(len(v) for v in suites.values()) == 85, len(msgs_by_id)
    report, ok = {}, True
    for name, d in (("qwen35", a.qwen), ("granite42", a.granite)):
        tok = AutoTokenizer.from_pretrained(d)
        for t in ("<think>", "</think>"):
            ids = tok.encode(t, add_special_tokens=False)
            dec = tok.decode(ids, skip_special_tokens=True)
            good = len(ids) == 1 and dec == t
            ok &= good
            report[f"{name}:{t}"] = {"ids": ids, "decoded_skip_special": dec, "ok": good}
        eos = tok.eos_token
        for thinking in (False, True):
            lens = {}
            for sname, tasks in suites.items():
                n = []
                for task in tasks:
                    msgs = msgs_by_id[task["id"]]
                    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=thinking)
                    if not s.endswith(SUFFIX[(name, thinking)]):
                        ok = False
                        print(f"FAIL {name} thinking={thinking} {task['id']}: suffix {s[-60:]!r}")
                    if msgs[0]["content"] not in s or msgs[1]["content"] not in s:
                        ok = False
                        print(f"FAIL {name} {task['id']}: message text not verbatim in the prompt")
                    n.append(len(tok(s, add_special_tokens=False)["input_ids"]))
                lens[sname] = {"max": max(n), "mean": round(sum(n) / len(n), 1)}
            cap, new = (6144, 4096) if thinking else (4096, 512)
            fit = all(v["max"] + new <= cap for v in lens.values())
            ok &= fit
            report[f"{name}:thinking={thinking}"] = {"prompt_tokens": lens, "max_model_len": cap,
                                                     "max_new": new, "fits": fit}
        ex = tok.apply_chat_template(msgs_by_id[suites["ood"][0]["id"]], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
        report[f"{name}:example_tail"] = ex[-200:]
        report[f"{name}:eos"] = eos
        # what a thinking-on completion decodes to, and how it is split
        comp = tok.decode(tok.encode("plan\n</think>\n\nReasoning: x.\n```sql\nSELECT 1;\n```", add_special_tokens=False)
                          + [tok.convert_tokens_to_ids(eos)], skip_special_tokens=True)
        r, ans, closed = split_reasoning(comp, True)
        good = closed and ans.startswith("Reasoning: x.") and r == "plan"
        ok &= good
        report[f"{name}:roundtrip_split"] = {"decoded": comp, "answer": ans, "ok": good}
    print(json.dumps(report, indent=1))
    if a.out:
        json.dump(report, open(a.out, "w"), indent=1)
    print("CPU CHECK", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
