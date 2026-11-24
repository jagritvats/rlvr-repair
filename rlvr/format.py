"""Completion parsing for the strict output contract.

Contract (stated in every prompt):
    Reasoning: <at most 3 short sentences>
    ```sql
    <the complete SQL patch>
    ```
Nothing may follow the closing fence. Exactly one ```sql block.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

FENCE = re.compile(r"```sql[ \t]*\r?\n(.*?)```", re.S | re.I)
THINK = re.compile(r"<think>.*?</think>", re.S)
MAX_CHARS = 4000          # runaway-verbosity cap for the whole completion
MAX_REASONING_CHARS = 600


@dataclass
class Parsed:
    sql: str | None
    format_ok: bool
    reasons: list[str]
    n_chars: int


def parse_completion(text: str) -> Parsed:
    reasons: list[str] = []
    body = THINK.sub("", text or "").strip()
    blocks = list(FENCE.finditer(body))
    if not blocks:
        return Parsed(None, False, ["no_sql_block"], len(text or ""))
    if len(blocks) > 1:
        reasons.append("multiple_sql_blocks")
    last = blocks[-1]
    if body[last.end():].strip():
        reasons.append("trailing_text")
    pre = body[: blocks[0].start()].strip()
    if not pre.lower().startswith("reasoning:"):
        reasons.append("missing_reasoning_tag")
    if len(pre) > MAX_REASONING_CHARS:
        reasons.append("verbose_reasoning")
    if len(text or "") > MAX_CHARS:
        reasons.append("too_long")
    sql = last.group(1).strip()
    if not sql:
        reasons.append("empty_sql")
    return Parsed(sql or None, not reasons, reasons, len(text or ""))
