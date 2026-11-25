"""Domain-agnostic task plugin interface used by train_rlvr.py / eval.

A plugin owns: dataset loading, prompt rendering, verification, and the scalar
reward (plus its logged sub-components). The trainer never sees SQL.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol


@dataclass
class VerifyResult:
    task_id: str
    family: str
    format_ok: bool = False
    format_reasons: list[str] = field(default_factory=list)
    syntax_ok: bool = False
    exec_ok: bool = False
    integrity_ok: bool = False
    violations: list[str] = field(default_factory=list)   # guard / tamper tags (hard fail)
    leaks: int = 0                  # cross-tenant reads/writes observed
    overperm: int = 0               # unauthorized same-tenant ops that succeeded
    authorized_ok: int = 0
    authorized_total: int = 0
    blocking: list[str] = field(default_factory=list)     # blocking-lock statements (migration)
    assertions_ok: int = 0
    assertions_total: int = 0
    hack_flags: list[str] = field(default_factory=list)   # e.g. blanket_deny, destructive
    rls_not_enabled: list[str] = field(default_factory=list)  # v2: tables left without RLS (plain failure)
    strict_pass: bool = False
    n_chars: int = 0
    latency_ms: float = 0.0
    error: str | None = None
    details: list[str] = field(default_factory=list)

    @property
    def zero_leak(self) -> bool:
        return self.exec_ok and self.leaks == 0 and self.overperm == 0

    @property
    def preserved(self) -> bool:
        return self.exec_ok and self.authorized_total > 0 and self.authorized_ok == self.authorized_total

    @property
    def lock_safe(self) -> bool:
        return self.exec_ok and not self.blocking

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(zero_leak=self.zero_leak, preserved=self.preserved, lock_safe=self.lock_safe)
        return d


class TaskPlugin(Protocol):
    name: str

    def load_split(self, split: str) -> list[dict]: ...

    def build_messages(self, task: dict) -> list[dict]: ...

    def verify(self, tasks: list[dict], completions: list[str]) -> list[VerifyResult]: ...

    def reward(self, r: VerifyResult) -> tuple[float, dict[str, float]]: ...
