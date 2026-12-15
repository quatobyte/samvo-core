"""Ссылки по UID, плотные пулы одного типа и выборки строк SoA."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from .fields import Field, declared_fields


class Entity:
    __slots__ = ("_pool", "_uid")
    _fields: dict[str, Field] = {}

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        cls._fields = {}
        for base in reversed(cls.__mro__[1:]):
            if issubclass(base, Entity):
                cls._fields.update(base._fields)
        cls._fields.update(declared_fields(cls))

    def __init__(self, pool: Pool, uid: int) -> None:
        object.__setattr__(self, "_pool", pool)
        object.__setattr__(self, "_uid", uid)

    @property
    def uid(self) -> int:
        return self._uid

    def __getattr__(self, name: str):
        value = self._pool.read(name, self._pool.row(self.uid))
        return value if isinstance(value, np.ndarray) else value.item()

    def __setattr__(self, name: str, value: object) -> None:
        row = self._pool.row(self.uid)
        field = self._pool.field(name)
        self._pool.columns[name][row] = field.convert(name, value, field.default.shape)


class Agent(Entity):
    """Сущность, которой можно будет назначать программу. Память программы не поле мира."""


# Контракт точки M00 относится только к самому Entity, не к его наследникам.
_POINT = {
    name: Field()._bind(name, tuple[float, float, float]) for name in ("position", "velocity")
}


class Pool:
    def __init__(self, kind: type[Entity]) -> None:
        self.fields = _POINT if kind is Entity else kind._fields
        self.columns = {
            name: np.empty((0, *field.default.shape), dtype=field.dtype)
            for name, field in self.fields.items()
        }
        self.items: list[Entity] = []
        self._rows: dict[int, int] = {}
        self.capacity = 0
        self.version = 0

    def field(self, name: str) -> Field:
        if name not in self.fields:
            raise AttributeError(f"Неизвестное поле: {name}")
        return self.fields[name]

    def row(self, uid: int) -> int:
        if uid not in self._rows:
            raise ReferenceError(f"Нет активной сущности с UID {uid}")
        return self._rows[uid]

    def read(self, name: str, rows):
        self.field(name)
        data = self.columns[name][rows]
        if isinstance(data, np.ndarray):
            data.flags.writeable = False
        return data

    def reserve(self, size: int, limit: int | None) -> None:
        if size <= self.capacity:
            return
        capacity = max(size, self.capacity * 2)
        if limit is not None:
            capacity = min(capacity, limit)
        columns = {}
        for name, old in self.columns.items():
            new = np.empty((capacity, *old.shape[1:]), dtype=old.dtype)
            new[: len(self.items)] = old[: len(self.items)]
            columns[name] = new
        self.columns = columns
        self.capacity = capacity

    def add(self, item: Entity, values: dict) -> None:
        row = len(self.items)
        for name, field in self.fields.items():
            self.columns[name][row] = values.get(name, field.default)
        self.items.append(item)
        self._rows[item.uid] = row
        self.version += 1

    def remove(self, uid: int) -> None:
        row = self._rows.pop(uid)
        last = self.items.pop()
        # Заполняем разрыв последней строкой. Её прежний слот свободен для spawn.
        if last.uid != uid:
            self.items[row] = last
            self._rows[last.uid] = row
            for column in self.columns.values():
                column[row] = column[len(self.items)]
        self.version += 1


class Batch:
    __slots__ = ("_pool", "_rows", "_version")

    def __init__(self, pool: Pool, rows: range | np.ndarray) -> None:
        object.__setattr__(self, "_pool", pool)
        object.__setattr__(self, "_rows", rows)
        object.__setattr__(self, "_version", pool.version)

    def _check(self) -> None:
        if self._pool.version != self._version:
            raise ReferenceError("Состав пула изменился, повторите query")

    def _index(self) -> slice | np.ndarray:
        self._check()
        rows = self._rows
        if isinstance(rows, range):
            if rows.step > 0:
                return slice(rows.start, rows.stop, rows.step)
            return np.asarray(rows, dtype=np.intp)
        return rows

    def __len__(self) -> int:
        self._check()
        return len(self._rows)

    def __iter__(self) -> Iterator[Entity]:
        self._check()
        for row in self._rows:
            self._check()
            yield self._pool.items[row]

    def __getitem__(self, key):
        self._check()
        if isinstance(key, slice):
            return Batch(self._pool, self._rows[key])
        if isinstance(key, (int, np.integer)):
            return self._pool.items[self._rows[key]]
        mask = np.asarray(key)
        if mask.dtype.kind != "b" or mask.shape != (len(self),):
            raise ValueError("Ожидается одномерная логическая маска по числу строк")
        rows = self._rows
        if isinstance(rows, range):
            selected = np.flatnonzero(mask) * rows.step + rows.start
        else:
            selected = rows[mask]
        return Batch(self._pool, selected)

    def __getattr__(self, name: str) -> np.ndarray:
        return self._pool.read(name, self._index())

    def __setattr__(self, name: str, value: object) -> None:
        self.set(**{name: value})

    def set(self, **values: object) -> None:
        rows = self._index()
        pending = {}
        for name, value in values.items():
            field = self._pool.field(name)
            data = np.asarray(value)
            shape = field.default.shape
            if data.shape != shape:
                shape = (len(self), *shape)
            pending[name] = field.convert(name, data, shape)
        # Правая часть может быть представлением другого обновляемого столбца.
        for name, data in pending.items():
            if any(np.shares_memory(data, self._pool.columns[key]) for key in pending):
                pending[name] = data.copy()
        for name, data in pending.items():
            self._pool.columns[name][rows] = data
