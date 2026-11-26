"""Build the PostgreSQL 16 docs retrieval corpus (docrag/pg16_chunks.jsonl) from raw HTML pages.

  python -I docrag/build_chunks.py E:/dev/research/cpt_mini/corpus/raw_html \
      E:/dev/research/trackA/novel_methods/docs_extra_html docrag/pg16_chunks.jsonl

Reuses the CPT mini-experiment's HTML->text converter (E:/dev/research/cpt_mini/tools/html2text.py, loaded by
path; set HTML2TEXT to override) so the text is identical to the CPT corpus. Source: https://www.postgresql.org/docs/16/
(PostgreSQL License). 71 CPT pages + rules-privileges (security_barrier views, LEAKPROOF).

Chunking: each page is cut at section headings (lines ending in ' #'), then sections are packed paragraph by
paragraph into chunks of <= MAX_WORDS words (a paragraph longer than that is split on lines). Each chunk keeps the
page title and the nearest section heading, which are also prepended to the text the model sees.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys

MAX_WORDS = 230
H2T = os.environ.get("HTML2TEXT", "E:/dev/research/cpt_mini/tools/html2text.py")


def load_h2t():
    spec = importlib.util.spec_from_file_location("html2text_cpt", H2T)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def page_title(raw: str, name: str) -> str:
    m = re.search(r"<title>(.*?)</title>", raw, re.S)
    t = re.sub(r"\s+", " ", m.group(1)).strip() if m else name
    t = re.sub(r"^PostgreSQL: Documentation: 16: ", "", t)
    return t.replace("&nbsp;", " ").replace("\u00a0", " ")


def chunk_page(name: str, title: str, text: str) -> list[dict]:
    sections, cur_head, cur = [], title, []
    for line in text.split("\n"):
        if line.rstrip().endswith(" #") and len(line) < 160:
            if cur:
                sections.append((cur_head, "\n".join(cur).strip()))
            cur_head, cur = line.rstrip()[:-2].strip(), []
        else:
            cur.append(line)
    if cur:
        sections.append((cur_head, "\n".join(cur).strip()))
    out = []
    for head, body in sections:
        if not body:
            continue
        paras = [p for p in re.split(r"\n\s*\n", body) if p.strip()]
        units = []
        for p in paras:
            if len(p.split()) <= MAX_WORDS:
                units.append(p)
            else:   # long paragraph / long <pre>: split on lines
                buf = []
                for ln in p.split("\n"):
                    if buf and len(" ".join(buf).split()) + len(ln.split()) > MAX_WORDS:
                        units.append("\n".join(buf)); buf = []
                    buf.append(ln)
                if buf:
                    units.append("\n".join(buf))
        buf, n = [], 0
        for u in units:
            w = len(u.split())
            if buf and n + w > MAX_WORDS:
                out.append((head, "\n\n".join(buf))); buf, n = [], 0
            buf.append(u); n += w
        if buf:
            out.append((head, "\n\n".join(buf)))
    # merge tiny chunks (< 40 words, e.g. one-line parameter entries) into the previous chunk of the same page
    merged = []
    for head, body in out:
        if merged and len(body.split()) < 40 and len(merged[-1][1].split()) + len(body.split()) <= MAX_WORDS + 60:
            ph, pb = merged[-1]
            merged[-1] = (ph, pb + f"\n\n{head}:\n{body}" if head != ph else pb + "\n\n" + body)
        else:
            merged.append((head, body))
    return [{"id": f"{name}#{i}", "page": name, "title": title, "section": h, "text": b}
            for i, (h, b) in enumerate(merged)]


def main() -> int:
    *srcs, dst = sys.argv[1:]
    h2t = load_h2t()
    names = []
    for s in srcs:
        names += [(s, f[:-5]) for f in sorted(os.listdir(s)) if f.endswith(".html")]
    chunks, seen = [], set()
    for src, name in names:
        if name in seen:
            continue
        seen.add(name)
        path = os.path.join(src, name + ".html")
        raw = open(path, encoding="utf-8", errors="replace").read()
        text = h2t.convert(path, h2t.KEEP_IDS.get(name))
        chunks += chunk_page(name, page_title(raw, name), text)
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    words = [len(c["text"].split()) for c in chunks]
    print(json.dumps({"pages": len(seen), "chunks": len(chunks), "words_total": sum(words),
                      "words_median": sorted(words)[len(words) // 2], "words_max": max(words),
                      "sha256": hashlib.sha256(open(dst, "rb").read()).hexdigest()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
