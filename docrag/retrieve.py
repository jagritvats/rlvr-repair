"""BM25 retrieval over the PostgreSQL 16 docs chunks + prompt builders for doc-augmented repair prompts.

Pure Python (no extra deps on the VM). The index is rebuilt in ~0.2 s from docrag/pg16_chunks.jsonl.

Query construction never uses hidden task fields (spec, reference_patch, negative_patches, setup_sql seed rows):
  * 'prompt'  : the task prompt with schema identifiers removed (SQL keywords and requirement prose remain)
  * 'draft'   : the same plus the model's OWN no-docs answer (HyDE-style draft-then-retrieve)
The 'oracle' condition (docrag/gold.py) is the only one that uses privileged knowledge (the task's theme); it is an
upper bound for "can the model use the right doc text at all", not a deployable method.
"""
from __future__ import annotations

import json
import math
import os
import random
import re
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
CHUNKS = os.path.join(HERE, "pg16_chunks.jsonl")

# multi-word Postgres terms -> single tokens (applied to docs and queries alike)
PHRASES = [
    "row level security", "with check", "security invoker", "security definer", "security barrier",
    "on conflict", "do update", "do nothing", "not valid", "validate constraint", "set not null", "drop not null",
    "create index concurrently", "index concurrently", "drop index concurrently", "using index", "attach partition",
    "detach partition", "foreign key", "primary key", "access exclusive", "share update exclusive", "share row exclusive",
    "lock timeout", "statement timeout", "grant option", "force row level security", "as restrictive", "as permissive",
    "current setting", "set config", "current user", "session user", "materialized view", "instead of",
    "for each row", "before insert", "after insert", "deferrable", "initially deferred", "nulls not distinct",
    "column privileges", "default privileges", "with grant option", "on delete cascade", "set default", "set null",
    "alter column", "add column", "drop column", "set data type", "add constraint", "drop constraint", "rename column",
    "returning", "leakproof", "check option", "updatable view", "table owner", "bypassrls",
]
SQL_KW = set("""
select insert update delete merge truncate references trigger create alter drop grant revoke policy policies table
tables view views index indexes unique constraint check default null not exists using with as for to on from where
and or in is any all some function functions returns return language plpgsql sql stable immutable volatile security
definer invoker begin end if then else elsif new old tg_op perform execute procedure each row statement before after
instead of enable disable force level role roles public owner schema sequence sequences usage concurrently valid
validate lock timeout set reset transaction commit rollback serial bigint integer int smallint text varchar numeric
date timestamp timestamptz uuid boolean bool jsonb json array partition partitioned attach detach range list hash
values primary foreign key cascade restrict deferrable deferred initially immediate column columns add rename type
nulls distinct coalesce lower upper current_setting set_config current_user session_user restrictive permissive
returning conflict nothing do materialized refresh barrier leakproof option options generated always identity
exclusive share mode nowait access rows count true false between like ilike case when join left inner order group
by having limit offset union distinct gen_random_uuid now interval cast collate
""".split())
STOP = set("""a an the of and or to in is are be by it this that these those for on with as at from into
its their them they we you your our can may must should will would shall not no nor so such than then there here
which who whom whose what when where why how all any each every both either neither one two also only same other
more most less least very just about above below over under again further once do does did done has have had having
was were been being if but because while until also e g i ie eg etc""".split())
TOK = re.compile(r"[a-z_][a-z0-9_]*")
FENCE = re.compile(r"```(?:sql)?\n(.*?)```", re.S)


def _phrase(text: str) -> str:
    t = text.lower().replace("-", " ")
    t = re.sub(r"\s+", " ", t)
    for p in PHRASES:
        t = t.replace(p, p.replace(" ", "_"))
    return t


def tokenize(text: str) -> list[str]:
    return [w for w in TOK.findall(_phrase(text)) if w not in STOP and len(w) > 1]


def schema_identifiers(prompt: str) -> set[str]:
    """Identifiers defined/used in the prompt's SQL blocks (table, column, policy, role names...), minus SQL words."""
    ids = set()
    for blk in FENCE.findall(prompt):
        for w in TOK.findall(blk.lower()):
            if w not in SQL_KW:
                ids.add(w)
    return ids


def query_from_prompt(prompt: str, draft: str | None = None) -> list[str]:
    ids = schema_identifiers(prompt)
    toks = [w for w in tokenize(prompt) if w not in ids]
    if draft:
        dsql = "\n".join(FENCE.findall(draft)) or draft
        toks += [w for w in tokenize(dsql) if w in SQL_KW or w in PHRASE_TOKENS]   # statement vocabulary only
    return toks


PHRASE_TOKENS = {p.replace(" ", "_") for p in PHRASES}


class BM25:
    def __init__(self, chunks: list[dict], k1: float = 1.2, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [Counter(tokenize(c["title"] + " " + c["section"] + " " + c["text"])) for c in chunks]
        self.len = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, q: list[str]) -> list[float]:
        qc = Counter(w for w in q if w in self.idf)
        out = []
        for d, L in zip(self.docs, self.len):
            s = 0.0
            for w, qf in qc.items():
                f = d.get(w)
                if f:
                    s += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg)) \
                         * (1 + math.log(qf))
            out.append(s)
        return out

    def top(self, q: list[str], k: int = 4) -> list[dict]:
        s = self.scores(q)
        idx = sorted(range(len(s)), key=lambda i: -s[i])[:k]
        return [self.chunks[i] | {"score": round(s[i], 3)} for i in idx if s[i] > 0]


def load_chunks(path: str = CHUNKS) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def render_docs(chunks: list[dict], max_words: int = 1000) -> str:
    parts, n = [], 0
    for c in chunks:
        w = len(c["text"].split())
        if parts and n + w > max_words:
            break
        parts.append(f"[{c['title']} - {c['section']}]\n{c['text'].strip()}")
        n += w
    return "\n\n".join(parts)


DOC_HEADER = ("Reference: excerpts from the PostgreSQL 16 documentation. They may or may not be relevant; use them "
              "only where they apply to the task.\n\n<docs>\n{docs}\n</docs>\n\n")


def augment(prompt: str, chunks: list[dict], max_words: int = 1000) -> str:
    """Docs go BEFORE the task so the task text and output contract stay at the end of the prompt."""
    if not chunks:
        return prompt
    return DOC_HEADER.format(docs=render_docs(chunks, max_words)) + prompt


def random_chunks(chunks: list[dict], k: int, seed: str) -> list[dict]:
    rng = random.Random(seed)
    return rng.sample(chunks, k)
