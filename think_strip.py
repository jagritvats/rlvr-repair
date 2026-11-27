"""Reasoning/answer split for thinking-mode generations (Qwen3 / Qwen3.5 and Granite 4.x chat templates).

Both templates open the reasoning block in the *prompt* when thinking is on (generation prompt ends with
"<think>\n"), so the completion is "<reasoning> </think> <answer>". With thinking off, Qwen3.5 pre-fills
"<think>\n\n</think>\n\n" and Granite pre-fills "<think></think>", so the completion is the answer.
<think> and </think> are ordinary (non-special) added tokens in both tokenizers, so they survive
skip_special_tokens decoding.

The split follows vLLM's reasoning parsers (Qwen3ReasoningParser, and DeepSeekR1ReasoningParser that
Granite's granite_thinking_parser subclasses):
  * the text before the FIRST "</think>" is reasoning (a leading "<think>" is dropped);
  * the text after it is the answer, with leading newlines stripped (Granite's parser does the same);
  * thinking on and no "</think>": the whole completion is unfinished reasoning, the answer is empty;
  * thinking off and no "</think>": the whole completion is the answer (Granite's enable_thinking=False rule).
"""
from __future__ import annotations

START, END = "<think>", "</think>"


def split_reasoning(text: str, thinking: bool) -> tuple[str, str, bool]:
    """-> (reasoning, answer, closed). `closed` is True when a "</think>" was found."""
    if END in text:
        reasoning, _, answer = text.partition(END)
        if START in reasoning:
            reasoning = reasoning.partition(START)[2]
        return reasoning.strip("\n"), answer.lstrip("\n"), True
    if thinking:
        return text.partition(START)[2] if START in text else text, "", False
    if text.lstrip().startswith(START):        # thinking off, but the model re-opened a block and never closed it
        return text.lstrip()[len(START):], "", False
    return "", text, False
