"""Локальный журнал запуска. Публикация в реплей требует явного разрешения."""

import json
from collections import Counter, deque
from dataclasses import asdict, dataclass
from itertools import islice
from typing import TextIO

LEVELS = ("TRACE", "DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def _rank(level: str) -> int:
    if level not in LEVELS:
        raise ValueError(f"Неизвестный уровень журнала: {level}")
    return LEVELS.index(level)


@dataclass(frozen=True, slots=True)
class Record:
    step: int
    phase: str
    source: str
    local_seq: int
    level: str
    text: str
    public: bool
    uid: int | None
    group: str | None
    participant: str | None
    worker: int | None
    assignment_id: int | None
    truncated: int


class Journal:
    def __init__(
        self,
        *,
        capacity: int = 4096,
        max_chars: int = 2048,
        min_level: str = "TRACE",
        stream: TextIO | None = None,
    ) -> None:
        for name, value in (("capacity", capacity), ("max_chars", max_chars)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} должен быть положительным целым числом")
        self._ring: deque[Record] = deque(maxlen=capacity)
        self._max_chars = max_chars
        self._minimum = _rank(min_level)
        self._stream = stream
        self._step = -1
        self._sequence = Counter()
        self.cursor = 0
        self.dropped = 0
        self.truncated = 0

    def emit(
        self,
        step: int,
        phase: str,
        source: str,
        level: str,
        text: str,
        *,
        public: bool = False,
        uid: int | None = None,
        group: str | None = None,
        participant: str | None = None,
        worker: int | None = None,
        assignment_id: int | None = None,
        truncated: int = 0,
    ) -> None:
        if _rank(level) < self._minimum:
            return
        if type(public) is not bool or type(text) is not str:
            raise ValueError("Для журнала нужны строка text и логическое public")
        if type(step) is not int or step < 0 or type(truncated) is not int or truncated < 0:
            raise ValueError("step и truncated должны быть неотрицательными целыми числами")
        if not phase or not source or not isinstance(phase, str) or not isinstance(source, str):
            raise ValueError("Нужны фаза и источник журнала")
        if step != self._step:
            self._sequence.clear()
            self._step = step
        key = source, assignment_id
        # Не растим таблицу номеров без ограничения даже при динамических именах.
        if key not in self._sequence and len(self._sequence) >= 65536:
            self.dropped += 1
            return
        truncated += max(0, len(text) - self._max_chars)
        record = Record(
            step,
            phase,
            source,
            self._sequence[key],
            level,
            text[: self._max_chars],
            public,
            uid,
            group,
            participant,
            worker,
            assignment_id,
            truncated,
        )
        self._sequence[key] += 1
        if len(self._ring) == self._ring.maxlen:
            self.dropped += 1
        self._ring.append(record)
        self.cursor += 1
        self.truncated += truncated
        if self._stream is not None:
            self._stream.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    def records(
        self,
        *,
        through: int | None = None,
        min_level: str = "TRACE",
        source: str | None = None,
        uid: int | None = None,
        group: str | None = None,
        participant: str | None = None,
        worker: int | None = None,
        public_only: bool = False,
    ) -> tuple[Record, ...]:
        minimum = _rank(min_level)
        return tuple(
            r
            for r in self._ring
            if (through is None or r.step <= through)
            and _rank(r.level) >= minimum
            and (source is None or r.source == source)
            and (uid is None or r.uid == uid)
            and (group is None or r.group == group)
            and (participant is None or r.participant == participant)
            and (worker is None or r.worker == worker)
            and (not public_only or r.public)
        )

    def public_since(self, cursor: int) -> list[dict]:
        """Только доступный хвост кольца с предыдущей границы, в порядке поступления."""
        count = self.cursor - cursor
        if count == 0:
            return []
        result = [asdict(r) for r in islice(reversed(self._ring), count) if r.public]
        result.reverse()
        return result
