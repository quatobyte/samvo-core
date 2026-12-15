"""Полная контрольная точка: заголовок с SHA-256 и одно дерево значений."""

import os
from contextlib import ExitStack
from hashlib import file_digest, sha256
from pathlib import Path
from struct import Struct
from tempfile import NamedTemporaryFile

from . import _values

_MAGIC = b"SAMVOCHK"
_VERSION = 1
_HEADER = Struct("<8sIQ32s")


class CheckpointError(ValueError):
    """Невозможно сохранить или восстановить контрольную точку."""


def _state(value: object) -> dict:
    if type(value) is not dict:
        raise ValueError("$: ожидался словарь состояния")
    return value


def read(path: Path) -> dict:
    try:
        with path.open("rb") as file:
            header = file.read(_HEADER.size)
            if len(header) != _HEADER.size:
                raise ValueError("Оборван заголовок контрольной точки")
            magic, version, size, digest = _HEADER.unpack(header)
            if magic != _MAGIC:
                raise ValueError("Неверная сигнатура контрольной точки")
            if version != _VERSION:
                raise ValueError(f"Неизвестная версия контрольной точки: {version}")
            if not 0 < size <= _values.MAX_BYTES:
                raise ValueError(f"Недопустимый размер контрольной точки: {size} байт")
            if os.fstat(file.fileno()).st_size != _HEADER.size + size:
                raise ValueError("Размер файла не совпадает с заголовком контрольной точки")
            payload = file.read(size)
        if len(payload) != size or sha256(payload).digest() != digest:
            raise ValueError("Неверная контрольная сумма контрольной точки")
        return _state(_values.loads(payload))
    except (OSError, ValueError) as error:
        raise CheckpointError(f"{path}: {error}") from error


def write(path: Path, state: dict) -> None:
    if path.exists():
        read(path)
    try:
        payload = _values.dumps(_state(state))
        digest = sha256(payload).digest()
        header = _HEADER.pack(_MAGIC, _VERSION, len(payload), digest)
        with ExitStack() as cleanup:
            with NamedTemporaryFile(dir=path.parent, delete=False) as file:
                temporary = Path(file.name)
                cleanup.callback(temporary.unlink, missing_ok=True)
                file.write(header)
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
                file.seek(0)
                if (
                    file.read(_HEADER.size) != header
                    or file_digest(file, "sha256").digest() != digest
                ):
                    raise ValueError("Повреждена временная контрольная точка")
            os.replace(temporary, path)
    except (OSError, ValueError) as error:
        raise CheckpointError(f"{path}: {error}") from error
