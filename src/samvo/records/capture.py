"""Построчный перехват внутри воркера. Лимиты действуют до сериализации ответа."""

from __future__ import annotations

from .journal import LEVELS

_MAX_LINES = 64
_MAX_CHARS = 2048


class _Stream:
    def __init__(self, capture: Capture, source: str, level: str):
        self.capture = capture
        self.source = source
        self.level = level
        self.pending = ""
        self.cut = 0

    def write(self, text: str) -> int:
        start = 0
        while start < len(text):
            end = text.find("\n", start)
            stop = len(text) if end < 0 else end
            keep = min(stop - start, _MAX_CHARS - len(self.pending))
            self.pending += text[start : start + keep]
            self.cut += stop - start - keep
            if end < 0:
                break
            self._emit()
            start = end + 1
        return len(text)

    def _emit(self) -> None:
        self.capture.add(self.source, self.level, self.pending, self.cut)
        self.pending = ""
        self.cut = 0

    def flush(self) -> None:
        if self.pending:
            self._emit()


class Capture:
    def __init__(self):
        self.stdout = _Stream(self, "stdout", "INFO")
        self.stderr = _Stream(self, "stderr", "ERROR")
        self.lines = []
        self.dropped = 0

    def add(self, source: str, level: str, text: str, cut: int) -> None:
        if len(self.lines) < _MAX_LINES:
            self.lines.append((source, level, text, cut))
        else:
            self.dropped += 1

    def log(self, text: str, level: str) -> None:
        if type(text) is not str or level not in LEVELS:
            raise ValueError("Нужны текст и допустимый уровень журнала")
        self.stdout.flush()
        self.stderr.flush()
        self.add("program", level, text[:_MAX_CHARS], max(0, len(text) - _MAX_CHARS))

    def finish(self) -> list:
        self.stdout.flush()
        self.stderr.flush()
        if self.dropped:
            self.lines.append(("program", "WARNING", f"Пропущено записей: {self.dropped}", 0))
            self.dropped = 0
        return self.lines
