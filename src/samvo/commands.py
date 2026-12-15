"""Пакеты тестового источника и правила действий доверенного модуля."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING, Literal

from .entities import Entity

if TYPE_CHECKING:
    from .communication import Message, Send
    from .core import World
    from .sensors import Measurement

Scalar = int | float | bool
Value = Scalar | tuple[Scalar, ...]


@dataclass(frozen=True, slots=True)
class Header:
    run_id: str
    step: int
    assignment_id: int
    version: int = 1


@dataclass(frozen=True, slots=True)
class Intent:
    target_uid: int
    action_id: str
    args: tuple[Value, ...]
    local_seq: int


@dataclass(frozen=True, slots=True)
class Packet:
    header: Header
    intents: tuple[Intent, ...] = ()
    part: int = 0
    parts: int = 1
    messages: tuple[Send, ...] = ()


@dataclass(frozen=True, slots=True)
class Candidate:
    assignment_id: int
    priority: int
    step: int
    intent: Intent

    @property
    def order(self) -> tuple[int, int, int]:
        return self.priority, self.assignment_id, self.intent.local_seq


@dataclass(frozen=True, slots=True)
class ActionResult:
    candidate: Candidate
    reason: str


@dataclass(frozen=True, slots=True)
class Target:
    uid: int
    fields: tuple[tuple[str, Value], ...]


def observe(world: World, uid: int) -> Target:
    """Общая неизменяемая проекция для всех обнаружений UID в одном Snapshot."""
    item = world.get(uid)
    if uid in world._observed:
        return world._observed[uid]
    fields = []
    for name, field in item._pool.fields.items():
        if field.visible:
            value = getattr(item, name)
            fields.append((name, tuple(value.tolist()) if field.default.ndim else value))
    target = Target(uid, tuple(fields))
    if world._computing:
        world._observed[uid] = target
    return target


@dataclass(frozen=True, slots=True)
class Observation:
    header: Header
    targets: tuple[Target, ...]
    results: tuple[ActionResult, ...]
    measurements: tuple[Measurement, ...] = ()
    messages: tuple[Message, ...] = ()
    events: tuple[ActionResult | Measurement | Message, ...] = ()


Source = Callable[[tuple[Observation, ...]], Iterable[Packet]]


@dataclass(frozen=True)
class Assignment:
    assignment_id: int
    rights: Mapping[int, Collection[str]]
    priority: int = 100
    owner_uid: int | None = None
    limit: int = 64
    frequency: int | None = None
    scheduling: str = "strict"
    group: str | None = None


@dataclass(frozen=True)
class Arg:
    kind: type
    min: int | float | None = None
    max: int | float | None = None
    size: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in (int, float, bool):
            raise TypeError("Аргумент команды: ожидается int, float или bool")
        if self.size is not None and (type(self.size) is not int or self.size < 1):
            raise ValueError("Аргумент команды: неверная длина вектора")
        for bound in (self.min, self.max):
            if bound is not None and (type(bound) not in (int, float) or not isfinite(bound)):
                raise ValueError("Аргумент команды: требуется конечная граница")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("Аргумент команды: min больше max")

    def check(self, value: Value) -> None:
        if self.size is None:
            self._scalar(value)
        elif type(value) is not tuple or len(value) != self.size:
            raise ValueError("Неверная форма аргумента команды")
        else:
            for item in value:
                self._scalar(item)

    def _scalar(self, value: Scalar) -> None:
        if type(value) is not self.kind:
            raise ValueError("Неверный тип аргумента команды")
        if self.kind is int and not -(2**63) <= value < 2**63:
            raise ValueError("Аргумент команды вне int64")
        if (
            not isfinite(value)
            or (self.min is not None and value < self.min)
            or (self.max is not None and value > self.max)
        ):
            raise ValueError("Аргумент команды вне допустимого диапазона")


@dataclass(frozen=True)
class Action:
    action_id: str
    channel: str
    handler: Callable[..., Literal["completed", "rejected"] | None] | None = None
    args: tuple[Arg, ...] = ()
    persistent: bool = False
    cancel: bool = False
    target_type: type[Entity] = Entity

    def __post_init__(self) -> None:
        if any(type(s) is not str or not s for s in (self.action_id, self.channel)):
            raise ValueError("Нужны имя команды и канал")
        if type(self.persistent) is not bool or type(self.cancel) is not bool:
            raise TypeError("persistent и cancel должны быть логическими")
        if self.cancel:
            if self.handler is not None or self.args or self.persistent:
                raise ValueError("Отмена не принимает аргументы, обработчик или persistent")
        elif not callable(self.handler):
            raise TypeError("Требуется обработчик команды")
        if type(self.args) is not tuple or not all(isinstance(arg, Arg) for arg in self.args):
            raise TypeError("args должен быть кортежем Arg")
        if not issubclass(self.target_type, Entity):
            raise TypeError("target_type должен наследовать Entity")


class ConflictResolver:
    def resolve(
        self, candidates: tuple[Candidate, ...], active: Candidate | None
    ) -> Candidate | None:
        """Выбрать одну заявку, иначе продолжить активную цель."""
        first = candidates[0]
        if active is not None and first.order[:2] > active.order[:2]:
            return active
        return first


class Draft:
    """Изменения одной заявки. Видны принятые ранее в этом Commit записи."""

    def __init__(self, world: World, accepted: dict) -> None:
        self._world = world
        self._accepted = accepted
        self._writes = {}

    def _target(self, uid: int) -> Entity:
        item = self._world.get(uid)
        if uid in self._world._deaths:
            raise ReferenceError(f"UID {uid} удаляется в этом Commit")
        return item

    def read(self, uid: int, name: str) -> Value:
        item = self._target(uid)
        key = uid, name
        data = self._writes.get(key, self._accepted.get(key))
        if data is None:
            data = item._pool.read(name, item._pool.row(uid))
        return tuple(data.tolist()) if data.ndim else data.item()

    def set(self, uid: int, **fields: object) -> None:
        item = self._target(uid)
        for name, value in fields.items():
            field = item._pool.field(name)
            data = field.convert(name, value, field.default.shape)
            self._writes[uid, name] = data.copy()
