"""Build a GRPO --prompts-file (JSONL {task_id, messages}) with PostgreSQL docs in context, for method #2
("DocGRPO": RL with retrieved documentation in context, RAFT-style mix of relevant + distractor docs).

  python docrag/build_doc_prompts.py --tasks data/pg_rls_migrations/train.jsonl --out runs/docgrpo/prompts.jsonl
  python docrag/build_doc_prompts.py --tasks E:/dev/research/trackA/train_v2/data/pg_rls_migrations_v2/train.jsonl \
      --out runs/docgrpo/prompts_v2.jsonl

TRAIN-TIME privileged retrieval (allowed: these are training tasks, never OOD/hard/test): the 'hint' query is the SQL
statement vocabulary of the task's reference patch plus its bug_type words, so the retrieved chunks document the
statements the fix needs WITHOUT containing the fix itself (docs text only; identifiers are stripped from the query).
Per task we emit up to three variants (RAFT recipe, Zhang et al. 2024):
  hint  (p_hint)   : 2 hint chunks + 2 random distractors, shuffled          -> learn to find + use the relevant text
  distr (p_distr)  : 4 random distractors                                    -> learn to ignore irrelevant docs
  plain (always)   : the standard prompt                                     -> keep the no-docs skill
Chunk ids are recorded in 'meta' (ignored by train_rlvr.py).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from docrag.retrieve import BM25, PHRASE_TOKENS, SQL_KW, augment, load_chunks, tokenize  # noqa: E402
from tasks.pg_rls_migrations import SYSTEM_PROMPT  # noqa: E402

BUG_WORDS = {"wc": "with check", "rls": "row level security", "fk": "foreign key", "pk": "primary key",
             "idx": "index", "cidx": "create index concurrently", "notnull": "set not null", "guc": "current setting"}


def hint_query(task: dict) -> list[str]:
    ref = task.get("reference_patch", "")
    toks = [w for w in tokenize(ref) if w in SQL_KW or w in PHRASE_TOKENS]
    bug = " ".join(BUG_WORDS.get(w, w) for w in re.split(r"[_+\-\s]+", task.get("bug_type", "")) if w)
    return toks + tokenize(bug)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--p-hint", type=float, default=0.5)
    ap.add_argument("--p-distr", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    chunks = load_chunks()
    bm = BM25(chunks)
    tasks = [json.loads(l) for l in open(a.tasks, encoding="utf-8") if l.strip()]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    n = {"plain": 0, "hint": 0, "distr": 0}
    pages = {}
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for t in tasks:
            base = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": t["prompt"]}]
            f.write(json.dumps({"task_id": t["id"], "messages": base, "meta": {"variant": "plain"}}) + "\n")
            n["plain"] += 1
            if rng.random() < a.p_hint:
                hint = bm.top(hint_query(t), 2)
                ids = {c["id"] for c in hint}
                distr = [c for c in rng.sample(chunks, 6) if c["id"] not in ids][:2]
                sel = hint + distr
                rng.shuffle(sel)
                for c in hint:
                    pages[c["page"]] = pages.get(c["page"], 0) + 1
                msgs = [base[0], {"role": "user", "content": augment(t["prompt"], sel)}]
                f.write(json.dumps({"task_id": t["id"], "messages": msgs,
                                    "meta": {"variant": "hint", "hint": sorted(ids), "chunks": [c["id"] for c in sel]}}) + "\n")
                n["hint"] += 1
            elif rng.random() < a.p_distr / max(1e-9, 1 - a.p_hint):
                sel = rng.sample(chunks, 4)
                msgs = [base[0], {"role": "user", "content": augment(t["prompt"], sel)}]
                f.write(json.dumps({"task_id": t["id"], "messages": msgs,
                                    "meta": {"variant": "distr", "chunks": [c["id"] for c in sel]}}) + "\n")
                n["distr"] += 1
    top_pages = sorted(pages.items(), key=lambda kv: -kv[1])[:12]
    print(json.dumps({"tasks": len(tasks), "variants": n, "hint_pages_top": top_pages}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
