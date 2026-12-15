"""Автономный реплей: заголовок, сцена, блоки данных, индекс и указатель на индекс.

Сцена, каждый блок и индекс — отдельные кадры Zstandard с JSON в UTF-8.
Индекс хранит вид, шаг и длину блока в порядке записи. Смещения вычисляются
один раз при открытии, без чтения самих блоков.
"""

import json
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from math import isfinite
from operator import itemgetter
from pathlib import Path
from struct import Struct
from typing import Self

import zstandard as zstd

_MAGIC = b"SAMVORPL"
_VERSION = 1
_HEADER = Struct("<8sIQ")
_FOOTER = Struct("<Q8s")
_MAX_BLOCK = 256 * 1024 * 1024


class ReplayError(ValueError):
    """Повреждение реплея или несовместимая схема данных."""


def _check_size(size: int) -> None:
    if not 0 < size <= _MAX_BLOCK:
        raise ReplayError(f"Недопустимый размер блока реплея: {size} байт")


def _finite(text: str) -> float:
    value = float(text)
    if not isfinite(value):
        raise ValueError("В реплее допустимы только конечные числа")
    return value


def _check_scene(scene: dict) -> None:
    if (
        not isinstance(scene, dict)
        or type(scene.get("physics_hz")) is not int
        or scene["physics_hz"] < 1
        or "dimensions" not in scene
        or type(scene["dimensions"]) not in (int, type(None))
        or not isinstance(scene.get("resources"), dict)
        or not isinstance(scene.get("types"), dict)
    ):
        raise ReplayError("Несовместимая схема сцены реплея")


def _step(record: dict) -> int:
    if not isinstance(record, dict) or type(record.get("step")) is not int or record["step"] < 0:
        raise ReplayError("Запись реплея должна содержать целый неотрицательный step")
    return record["step"]


def _frame_step(frame: dict) -> int:
    step = _step(frame)
    if (
        type(frame.get("number")) is not int
        or frame["number"] < 0
        or not isinstance(frame.get("entities"), list)
        or not isinstance(frame.get("groups"), dict)
        or not isinstance(frame.get("actions"), list)
        or not isinstance(frame.get("metrics"), dict)
    ):
        raise ReplayError("Несовместимая схема кадра реплея")
    return step


class ReplayWriter:
    """Запись нового файла без замены существующего, с завершением индекса при выходе."""

    def __init__(self, path: Path, scene: dict) -> None:
        self._path = path
        self._scene = scene
        self._compressor = zstd.ZstdCompressor(write_checksum=True)
        self._index: list[tuple[str, int, int]] = []
        self._last_frame = -1

    def _encode(self, value: object) -> bytes:
        try:
            data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            raw = data.encode("utf-8")
        except (TypeError, ValueError, RecursionError) as error:
            raise ReplayError("Данные реплея не представимы в JSON") from error
        _check_size(len(raw))
        block = self._compressor.compress(raw)
        _check_size(len(block))
        return block

    def __enter__(self) -> Self:
        _check_scene(self._scene)
        scene = self._encode(self._scene)
        self._file = self._path.open("xb")
        try:
            self._file.write(_HEADER.pack(_MAGIC, _VERSION, len(scene)))
            self._file.write(scene)
        except OSError:
            self._file.close()
            raise
        return self

    def _write(self, kind: str, step: int, value: object) -> None:
        block = self._encode(value)
        self._file.write(block)
        self._index.append((kind, step, len(block)))

    def append(self, frame: dict | None, events: Iterable[dict], logs: Iterable[dict]) -> None:
        """Записать завершённую границу, в том числе без выдачи кадра."""
        if frame is not None:
            step = _frame_step(frame)
            if step <= self._last_frame:
                raise ReplayError("Шаги кадров реплея должны строго возрастать")
            self._write("frame", step, frame)
            self._last_frame = step
        for kind, records in (("events", events), ("logs", logs)):
            by_step = defaultdict(list)
            for record in records:
                by_step[_step(record)].append(record)
            for step, batch in by_step.items():
                self._write(kind, step, batch)

    def __exit__(self, exc_type, exc, traceback) -> None:
        try:
            with self._file:
                index = self._encode(self._index)
                self._file.write(index)
                self._file.write(_FOOTER.pack(len(index), _MAGIC))
        except (OSError, ReplayError) as error:
            if exc is None:
                raise
            exc.add_note(f"Не удалось завершить реплей: {error}")


class Replay:
    """Чтение полных кадров и истории без запуска симуляции."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._decoder = zstd.ZstdDecompressor()

    def __enter__(self) -> Self:
        self._file = self._path.open("rb")
        try:
            self._open()
        except BaseException:
            self._file.close()
            raise
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self._file.close()

    def _read(self, offset: int, size: int) -> bytes:
        self._file.seek(offset)
        data = self._file.read(size)
        if len(data) != size:
            raise ReplayError(f"Оборван реплей по смещению {offset}")
        return data

    def _block(self, offset: int, size: int):
        data = self._read(offset, size)
        try:
            params = zstd.get_frame_parameters(data)
            if not params.has_checksum:
                raise ValueError("Нет контрольной суммы Zstandard")
            _check_size(params.content_size)
            raw = self._decoder.decompress(data, allow_extra_data=False)
            return json.loads(raw.decode("utf-8"), parse_constant=_finite, parse_float=_finite)
        except (zstd.ZstdError, ValueError, RecursionError) as error:
            raise ReplayError(f"Повреждён блок реплея по смещению {offset}") from error

    def _open(self) -> None:
        magic, version, scene_size = _HEADER.unpack(self._read(0, _HEADER.size))
        if magic != _MAGIC:
            raise ReplayError("Неверная сигнатура реплея")
        if version != _VERSION:
            raise ReplayError(f"Несовместимая версия реплея: {version}, ожидается {_VERSION}")
        footer = self._file.seek(0, 2) - _FOOTER.size
        index_size, magic = _FOOTER.unpack(self._read(footer, _FOOTER.size))
        start = footer - index_size
        offset = _HEADER.size + scene_size
        if magic != _MAGIC or start < offset:
            raise ReplayError("Оборван реплей или повреждён указатель на индекс")
        _check_size(scene_size)
        _check_size(index_size)
        self.scene = self._block(_HEADER.size, scene_size)
        _check_scene(self.scene)
        index = self._block(start, index_size)
        if not isinstance(index, list):
            raise ReplayError("Несовместимая схема индекса реплея")
        self._frames: dict[int, tuple[int, int]] = {}
        self._events: list[tuple[int, int, int]] = []
        self._logs: list[tuple[int, int, int]] = []
        for entry in index:
            if not isinstance(entry, list) or len(entry) != 3:
                raise ReplayError("Повреждена запись индекса реплея")
            kind, step, size = entry
            if type(step) is not int or step < 0 or type(size) is not int:
                raise ReplayError("Неверный шаг или размер в индексе реплея")
            _check_size(size)
            if kind == "frame":
                if self._frames and step <= next(reversed(self._frames)):
                    raise ReplayError("Нарушен порядок кадров в индексе реплея")
                self._frames[step] = offset, size
            elif kind == "events":
                self._events.append((step, offset, size))
            elif kind == "logs":
                self._logs.append((step, offset, size))
            else:
                raise ReplayError(f"Неизвестный вид блока реплея: {kind}")
            offset += size
        if offset != start:
            raise ReplayError("Длины блоков не соответствуют индексу реплея")
        self.steps = tuple(self._frames)
        # Внутри шага смещение сохраняет порядок записи даже для разных порций.
        self._events.sort()
        self._logs.sort()

    def frame(self, step: int) -> dict:
        """Прочитать ровно указанный кадр. Пропущенный шаг даёт KeyError."""
        frame = self._block(*self._frames[step])
        if _frame_step(frame) != step:
            raise ReplayError("Шаг кадра не соответствует индексу реплея")
        return frame

    def _history(self, index: list[tuple[int, int, int]], step: int, after: int) -> list[dict]:
        result = []
        for i in range(bisect_right(index, after, key=itemgetter(0)), len(index)):
            at, offset, size = index[i]
            if at > step:
                break
            batch = self._block(offset, size)
            if not isinstance(batch, list) or any(_step(item) != at for item in batch):
                raise ReplayError("История не соответствует индексу реплея")
            result.extend(batch)
        return result

    def events(self, step: int, *, after: int = -1) -> list[dict]:
        """События за интервал (after, step]."""
        return self._history(self._events, step, after)

    def logs(self, step: int, *, after: int = -1) -> list[dict]:
        """Записи журнала за интервал (after, step]."""
        return self._history(self._logs, step, after)
