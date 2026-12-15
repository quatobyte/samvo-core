"""Профили исполнения программ и лимиты одной сессии."""

import sys
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True, kw_only=True)
class Runtime:
    workers: int = 1
    trust: str = "builtin"
    instructions: int = 100_000
    timeout_s: float = 2.0
    memory_bytes: int = 512 * 1024**2

    def __post_init__(self) -> None:
        if self.trust == "untrusted":
            raise ValueError(f"Нет проверенной изоляции для untrusted на {sys.platform}")
        if self.trust not in ("builtin", "trusted"):
            raise ValueError(f"Неизвестный профиль доверия: {self.trust}")
        for name in ("workers", "instructions", "memory_bytes"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name}: требуется положительное целое число")
        if (
            type(self.timeout_s) not in (int, float)
            or not isfinite(self.timeout_s)
            or self.timeout_s <= 0
        ):
            raise ValueError("timeout_s: требуется положительное конечное число")

    def check_platform(self) -> None:
        if sys.implementation.name != "cpython" or sys.platform not in ("win32", "linux"):
            raise ValueError("Контроль инструкций и памяти требует CPython на Windows или Linux")


class ProgramError(RuntimeError):
    """Сессия прервана до Commit. Повторять активацию нельзя."""

    def __init__(self, reason: str, step: int, participant: str, worker: int, detail: str):
        self.reason = reason
        self.step = step
        self.participant = participant
        self.worker = worker
        super().__init__(
            f"{reason}: participant={participant}, worker={worker}, last_completed={step}; {detail}"
        )


class _Exceeded(Exception):
    def __init__(self, reason: str, limit: int, actual: int):
        self.reason = reason
        super().__init__(f"Превышен лимит {reason}: {actual} > {limit}")
