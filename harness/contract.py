"""Output-contract rendering shared by SFT targets, oracle eval and few-shot prompts.

Must stay consistent with rlvr/format.py: one 'Reasoning:' line (<=3 short
sentences) followed by exactly one ```sql block and nothing after it.
"""
from __future__ import annotations

_FAMILY_TAIL = {
    "rls": "The patch scopes every command to the session tenant without blocking authorized access.",
    "migration": "The rewrite reaches the same end state without holding blocking locks during table scans.",
}


def reasoning_for(task: dict) -> str:
    if task.get("reference_reasoning"):   # data v2: task-specific reasoning written by the generator
        return task["reference_reasoning"]
    bug = str(task.get("bug_type") or "unspecified defect").replace("_", " ").replace("-", " ")
    fam = task.get("family", "rls")
    if fam == "migration":
        head = f"The migration is unsafe because of {bug}."
    else:
        head = f"The policy set has a {bug} defect."
    return f"Reasoning: {head} {_FAMILY_TAIL.get(fam, '')}".strip()


def render(reasoning: str, sql: str) -> str:
    reasoning = reasoning.strip()
    if not reasoning.lower().startswith("reasoning:"):
        reasoning = "Reasoning: " + reasoning
    return f"{reasoning}\n```sql\n{sql.strip()}\n```"


def oracle_completion(task: dict) -> str:
    return render(reasoning_for(task), task["reference_patch"])
