"""События целочисленной шкалы: до систем, после измерений, после связи."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass, field
from fractions import Fraction
from heapq import heapify, heappop, heappush
from math import ceil, isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .communication import Message
    from .core import World
    from .sensors import Measurement

EXTERNAL, MEASUREMENT, MESSAGE = range(3)


def delay_steps(seconds: float, hz: int) -> int:
    if type(seconds) not in (int, float) or not isfinite(seconds) or seconds < 0:
        raise ValueError("delay должна быть конечной неотрицательной задержкой в секундах")
    # Десятичное значение YAML: 0.07 с при 100 Гц — ровно 7, не 8 шагов.
    return ceil(Fraction(str(seconds)) * hz)


@dataclass(order=True, frozen=True, slots=True)
class Event:
    due_step: int
    stage: int
    priority: int
    source_uid: int
    sequence: int
    recipient: int = field(compare=False)
    payload: Callable[[World], None] | Measurement | Message = field(compare=False)


class EventQueue:
    def __init__(self) -> None:
        self._heap: list[Event] = []
        self._sequence = 0

    def push(
        self, step: int, stage: int, priority: int, source: int, recipient: int, payload
    ) -> None:
        heappush(
            self._heap, Event(step, stage, priority, source, self._sequence, recipient, payload)
        )
        self._sequence += 1

    def due(self, step: int, stage: int) -> Iterator[Event]:
        while self._heap:
            event = self._heap[0]
            if event.due_step > step or (event.due_step == step and event.stage > stage):
                break
            yield heappop(self._heap)

    def discard(self, removed: Collection[int]) -> None:
        if self._heap:
            self._heap = [event for event in self._heap if event.recipient not in removed]
            heapify(self._heap)
