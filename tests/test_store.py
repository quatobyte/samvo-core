import os
from hashlib import sha256
from math import copysign

import pytest

from samvo import _values
from samvo._store import CheckpointError, read, write
from samvo._values import dumps, loads


def test_exact_tree_round_trip():
    rng = (None, True, False, -(2**256 - 1), 5e-324, -0.0, "агент\0", b"\x00\xff")
    state = {2: [rng, rng], "2": (), ("agent", 2): {"next": 1.0}}
    decoded = loads(dumps(state))
    assert decoded == state
    assert list(decoded) == list(state)
    assert [type(x) for x in decoded[2][0]] == [type(x) for x in rng]
    assert copysign(1, decoded[2][0][5]) == -1
    assert type(decoded["agent", 2]["next"]) is float


class ForeignInt(int):
    def __reduce__(self):
        pytest.fail("Запущена пользовательская сериализация")


@pytest.mark.parametrize(
    "value",
    [
        ForeignInt(5),
        lambda: 1,
        {True: 1},
        {("x", 1.0): 2},
        2**256,
        float("nan"),
        float("inf"),
        "\ud800",
    ],
)
def test_unsupported_field_has_path(value):
    with pytest.raises(ValueError, match=r"\['agent'\]\[0\]\['field'\]"):
        dumps({"agent": [{"field": value}]})


def test_aliases_and_cycles_do_not_become_copies():
    data = []
    with pytest.raises(ValueError, match=r"\['other'\]\[0\]"):
        dumps({"first": data, "other": (data,)})
    data.append(data)
    with pytest.raises(ValueError, match="цикл"):
        dumps(data)


@pytest.mark.parametrize(
    "data",
    [
        b'"\xff"',
        b'"\\ud800"',
        b"NaN",
        b"-Infinity",
        b"1e309",
        str(2**256).encode(),
        b'{"a":1,"a":2}',
        b'["dict",[[1,2],[1,3]]]',
        b'["dict",[[true,2]]]',
        b'["dict",[[["tuple",[["list",[]]]],2]]]',
        b'["dict",[[1]]]',
        b'["list",0]',
        b'["tuple",[],1]',
        b'["bytes","00 ff"]',
        b'["pickle","00"]',
    ],
)
def test_invalid_wire_values_are_rejected(data):
    with pytest.raises(ValueError):
        loads(data)


def test_limits_apply_in_both_directions(monkeypatch):
    value = None
    for _ in range(65):
        value = [value]
    with pytest.raises(ValueError, match="глубина"):
        dumps(value)
    with pytest.raises(ValueError, match="глубина"):
        loads(b'["list",[' * 65 + b"null" + b"]]" * 65)
    raw = dumps("данные")
    with pytest.raises(ValueError, match="байт"):
        dumps("данные", max_bytes=len(raw) - 1)
    monkeypatch.setattr(_values, "MAX_BYTES", len(raw) - 1)
    with pytest.raises(ValueError, match="байт"):
        loads(raw)


def test_replace_and_invalid_field_preserve_last_good_state(tmp_path):
    path = tmp_path / "новая точка"
    write(path, {"k": 1})
    write(path, {"k": 2, "bytes": b"\x00"})
    with pytest.raises(CheckpointError, match="callback"):
        write(path, {"callback": print})
    assert read(path) == {"k": 2, "bytes": b"\x00"}
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda data: data[:7], "заголовок"),
        (lambda data: b"!" + data[1:], "сигнатура"),
        (lambda data: data[:8] + (999).to_bytes(4, "little") + data[12:], "версия.*999"),
        (lambda data: data[:12] + b"\xff" * 8 + data[20:], "размер"),
        (lambda data: data[:-1], "Размер файла"),
        (lambda data: data + b"!", "Размер файла"),
        (lambda data: data[:-1] + b"!", "контрольная сумма"),
    ],
)
def test_dirty_checkpoint_is_neither_loaded_nor_replaced(tmp_path, damage, message):
    path = tmp_path / "checkpoint"
    write(path, {"k": 1})
    damaged = damage(path.read_bytes())
    path.write_bytes(damaged)
    with pytest.raises(CheckpointError, match=message):
        read(path)
    with pytest.raises(CheckpointError, match=message):
        write(path, {"k": 2})
    assert path.read_bytes() == damaged


def test_valid_checksum_is_not_enough(tmp_path):
    path = tmp_path / "checkpoint"
    write(path, {"k": 1})
    payload = dumps([1])
    header = path.read_bytes()[:12] + len(payload).to_bytes(8, "little") + sha256(payload).digest()
    path.write_bytes(header + payload)
    with pytest.raises(CheckpointError, match="словарь"):
        write(path, {"k": 2})
    assert path.read_bytes() == header + payload


def test_detects_disk_damage_before_publication(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint"
    write(path, {"k": 1})
    fsync = os.fsync

    def corrupt(fd):
        os.lseek(fd, -1, os.SEEK_END)
        os.write(fd, b"!")
        fsync(fd)

    monkeypatch.setattr(os, "fsync", corrupt)
    with pytest.raises(CheckpointError, match="временная"):
        write(path, {"k": 2})
    assert read(path) == {"k": 1}
    assert list(tmp_path.iterdir()) == [path]


def test_failed_replace_keeps_old_file_and_cleans_up(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint"
    write(path, {"k": 1})

    def fail(source, target):
        raise PermissionError("занято")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(CheckpointError, match="занято"):
        write(path, {"k": 2})
    assert read(path) == {"k": 1}
    assert list(tmp_path.iterdir()) == [path]
