"""Безопасное дерево значений. Типы контейнеров, байты и ключи не приводятся к строкам."""

import json
import re
from binascii import hexlify, unhexlify
from io import BytesIO
from math import isfinite

MAX_BYTES = 256 * 1024 * 1024
_MAX_DEPTH = 64
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _scalar(value: object, path: str) -> object:
    if type(value) is int:
        if value.bit_length() > 256:
            raise ValueError(f"{path}: целое больше 256 бит")
    elif type(value) is float:
        if not isfinite(value):
            raise ValueError(f"{path}: неконечное число")
    elif type(value) is str:
        if not value.isascii() and _SURROGATE.search(value):
            raise ValueError(f"{path}: недопустимая строка Unicode")
    elif value is not None and type(value) is not bool:
        raise ValueError(f"{path}: неподдерживаемый тип значения")
    return value


def _check_key(key: object, path: str) -> None:
    if type(key) is tuple:
        for part in key:
            _check_key(part, path)
    elif type(key) is not str and type(key) is not int:
        raise ValueError(f"{path}: ключ должен быть str, int или кортежем таких ключей")


def dumps(value: object, *, max_bytes: int = MAX_BYTES) -> bytes:
    max_bytes = min(max_bytes, MAX_BYTES)
    # Запись по частям ограничивает размер и при многократном повторении одного кортежа.
    output = BytesIO()
    seen: set[int] = set()
    scalar_json = json.JSONEncoder(ensure_ascii=False, allow_nan=False).encode

    def emit(item: object, path: str, depth: int) -> None:
        if depth > _MAX_DEPTH:
            raise ValueError(f"{path}: превышена глубина {_MAX_DEPTH}")
        kind = type(item)
        if kind is list or kind is dict:
            if id(item) in seen:
                raise ValueError(f"{path}: цикл или повторная ссылка на изменяемое значение")
            seen.add(id(item))
        if kind is str or kind is bytes:
            minimum = len(item) if kind is str else 2 * len(item)
            if output.tell() + minimum > max_bytes:
                raise ValueError(f"{path}: превышен размер {max_bytes} байт")
        if kind is bytes:
            output.write(b'["bytes","')
            output.write(hexlify(item))
            output.write(b'"]')
        elif kind is list or kind is tuple:
            output.write(b'["list",[' if kind is list else b'["tuple",[')
            for i, child in enumerate(item):
                if i:
                    output.write(b",")
                emit(child, f"{path}[{i}]", depth + 1)
            output.write(b"]]")
        elif kind is dict:
            output.write(b'["dict",[')
            for i, (key, child) in enumerate(item.items()):
                if i:
                    output.write(b",")
                output.write(b"[")
                key_path = f"{path}.key[{i}]"
                emit(key, key_path, depth + 1)
                _check_key(key, key_path)
                output.write(b",")
                emit(child, f"{path}[{key!r}]", depth + 1)
                output.write(b"]")
            output.write(b"]]")
        else:
            output.write(scalar_json(_scalar(item, path)).encode("utf-8"))
        if output.tell() > max_bytes:
            raise ValueError(f"{path}: превышен размер {max_bytes} байт")

    emit(value, "$", 0)
    return output.getvalue()


def _decode(item: object, path: str, depth: int) -> object:
    if depth > _MAX_DEPTH:
        raise ValueError(f"{path}: превышена глубина {_MAX_DEPTH}")
    if type(item) is not list:
        return _scalar(item, path)
    if len(item) != 2:
        raise ValueError(f"{path}: ожидалась пара из тега и данных")
    tag, data = item
    if tag == "bytes" and type(data) is str:
        try:
            return unhexlify(data)
        except ValueError as error:
            raise ValueError(f"{path}: неверная запись bytes") from error
    if type(data) is list:
        if tag in ("list", "tuple"):
            values = (_decode(v, f"{path}[{i}]", depth + 1) for i, v in enumerate(data))
            return list(values) if tag == "list" else tuple(values)
        if tag == "dict":
            result = {}
            for i, pair in enumerate(data):
                key_path = f"{path}.key[{i}]"
                if type(pair) is not list or len(pair) != 2:
                    raise ValueError(f"{key_path}: ожидалась пара ключ-значение")
                key = _decode(pair[0], key_path, depth + 1)
                _check_key(key, key_path)
                if key in result:
                    raise ValueError(f"{key_path}: повторный ключ")
                result[key] = _decode(pair[1], f"{path}[{key!r}]", depth + 1)
            return result
    raise ValueError(f"{path}: неверный тег или тип данных")


def loads(data: bytes) -> object:
    if type(data) is not bytes or len(data) > MAX_BYTES:
        raise ValueError(f"$: ожидаются bytes размером до {MAX_BYTES} байт")
    try:
        tree = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as error:
        raise ValueError("$: неверный JSON UTF-8") from error
    return _decode(tree, "$", 0)
