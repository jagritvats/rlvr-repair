"""Unit tests for think_strip.split_reasoning on synthetic Qwen3.5 / Granite 4.2 completions (no GPU, no DB)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from think_strip import split_reasoning  # noqa: E402

ANS = "Reasoning: fix it.\n```sql\nALTER TABLE t ENABLE ROW LEVEL SECURITY;\n```"


def test_thinking_on_closed_qwen35():
    # prompt ended with "<think>\n": completion = reasoning + "\n</think>\n\n" + answer
    r, a, c = split_reasoning("Let me think about RLS.\nOK.\n</think>\n\n" + ANS, thinking=True)
    assert c and a == ANS and r == "Let me think about RLS.\nOK."


def test_thinking_on_closed_granite_leading_newlines():
    r, a, c = split_reasoning("reasoning</think>\n\n\n" + ANS, thinking=True)
    assert c and a == ANS and r == "reasoning"


def test_thinking_on_with_explicit_open_tag():
    r, a, c = split_reasoning("<think>\nplan\n</think>\n" + ANS, thinking=True)
    assert c and a == ANS and r == "plan"


def test_thinking_on_unclosed_is_empty_answer():
    r, a, c = split_reasoning("I keep thinking ... ```sql\nSELECT 1;\n``` and more", thinking=True)
    assert not c and a == "" and r.startswith("I keep thinking")


def test_thinking_on_first_close_tag_wins():
    r, a, c = split_reasoning("x</think>\n" + ANS + "\n</think>tail", thinking=True)
    assert c and r == "x" and a == ANS + "\n</think>tail"


def test_thinking_off_plain_answer_unchanged():
    r, a, c = split_reasoning(ANS, thinking=False)
    assert a == ANS and r == "" and not c


def test_thinking_off_leading_whitespace_kept():
    # thinking off keeps the completion as-is (the verifier strips/extracts the sql block itself)
    r, a, c = split_reasoning("\n" + ANS, thinking=False)
    assert a == "\n" + ANS


def test_thinking_off_spurious_block_removed():
    r, a, c = split_reasoning("<think>\noops\n</think>\n\n" + ANS, thinking=False)
    assert c and a == ANS and r == "oops"


def test_thinking_off_spurious_unclosed_block():
    r, a, c = split_reasoning("  <think>\nnever ends", thinking=False)
    assert not c and a == ""


def test_empty():
    assert split_reasoning("", thinking=True) == ("", "", False)
    assert split_reasoning("", thinking=False) == ("", "", False)
