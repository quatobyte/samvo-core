"""Группы и разрешение адресатов связи по снимку мира до Commit."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import KW_ONLY, dataclass
from math import dist
from sys import float_info
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .core import World


class Groups:
    """Группы точных классов и независимые именованные множества UID."""

    def __init__(self, world: World) -> None:
        self._world = world
        self._named: dict[str, set[int]] = {}

    def check_type(self, name: str) -> None:
        """При поздней регистрации класса в setup нельзя затереть группу."""
        if name in self._named:
            raise ValueError(f"Имя типа уже занято группой: {name}")

    def _check_write(self) -> None:
        if self._world._computing:
            raise RuntimeError("Нельзя менять группы во время Compute")

    def _check_member(self, name: str, uid: int) -> None:
        self._check_write()
        self._world.get(uid)
        if type(name) is not str or not name.strip() or name in self._world._types:
            raise ValueError(f"Недопустимое имя динамической группы: {name}")

    def add(self, name: str, uid: int) -> None:
        """Включить UID в группу, при необходимости создав её."""
        self._check_member(name, uid)
        if name not in self._named:
            self._named[name] = set()
        self._named[name].add(uid)

    def discard(self, name: str, uid: int) -> None:
        """Исключить UID из группы, сохранив и пустую группу."""
        self._check_member(name, uid)
        if name in self._named:
            self._named[name].discard(uid)

    def remove(self, uid: int) -> None:
        """Снять все динамические принадлежности при освобождении UID."""
        self._check_write()
        if type(uid) is not int:
            raise ValueError("UID должен быть целым числом")
        for group in self._named.values():
            group.discard(uid)

    def _uids(self, name: str) -> Iterable[int]:
        if type(name) is not str:
            raise ValueError("Имя группы должно быть строкой")
        kind = self._world._types.get(name)
        if kind is not None:
            return (item.uid for item in self._world.query(kind))
        if name not in self._named:
            raise ValueError(f"Неизвестная группа: {name}")
        return self._named[name]

    def contains(self, name: str, uid: int) -> bool:
        """Проверить одного адресата без построения полного списка группы."""
        kind = self._world._types.get(name)
        if kind is not None:
            return type(self._world.get(uid)) is kind
        return uid in self._named[name]

    def members(self, name: str) -> tuple[int, ...]:
        """Получить состав одной группы по возрастанию UID."""
        return tuple(sorted(self._uids(name)))


def _nonnegative(name: str, value: float) -> None:
    if type(value) not in (int, float) or not 0 <= value <= float_info.max:
        raise ValueError(f"{name}: требуется конечное неотрицательное число")


@dataclass(frozen=True, slots=True)
class Communication:
    """Общая дальность, задержка в секундах, потери на линии и лимиты отправки."""

    max_range: float | None = None
    delay: float = 0
    loss: float = 0
    max_bytes: int = 1024
    limit: int = 64

    def __post_init__(self) -> None:
        if self.max_range is not None:
            _nonnegative("max_range", self.max_range)
        _nonnegative("delay", self.delay)
        if type(self.loss) not in (int, float) or not 0 <= self.loss <= 1:
            raise ValueError("loss должна быть вероятностью от 0 до 1")
        for name, value in (("max_bytes", self.max_bytes), ("limit", self.limit)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name}: требуется неотрицательное целое число")


@dataclass(frozen=True, slots=True)
class Send:
    """Разовая отправка. Отправителя определяет назначение, а не пакет."""

    mode: Literal["send", "broadcast", "send_group", "send_nearby"]
    payload: bytes
    local_seq: int
    _: KW_ONLY
    target_uid: int | None = None
    groups: tuple[str, ...] = ()
    radius: float | None = None


@dataclass(frozen=True, slots=True)
class Message:
    """Доставленное сообщение с номером шага отправки."""

    sender_uid: int
    step: int
    payload: bytes
    local_seq: int


def route(world: World, sender_uid: int, request: Send) -> tuple[int, ...]:
    """Проверить отправку и выбрать адресатов до розыгрыша потерь и задержки."""
    config = world.communication
    if type(sender_uid) is not int or sender_uid not in world._entities:
        raise ValueError("Неизвестный UID отправителя")
    if type(request.payload) is not bytes or len(request.payload) > config.max_bytes:
        raise ValueError("Ожидаются bytes в пределах max_bytes")
    mode, target, groups = request.mode, request.target_uid, request.groups
    if (
        type(mode) is not str
        or mode not in ("send", "broadcast", "send_group", "send_nearby")
        or (target is not None) != (mode == "send")
        or type(groups) is not tuple
        or bool(groups) != (mode == "send_group")
        or (request.radius is not None) != (mode == "send_nearby")
    ):
        raise ValueError("Неверный режим или параметры адресации сообщения")

    radius = config.max_range
    if request.radius is not None:
        _nonnegative("radius", request.radius)
        radius = request.radius if radius is None else min(radius, request.radius)
    spatial = world.spatial if radius is not None else None
    if spatial is not None and sender_uid not in spatial.positions:
        raise ValueError("Для отправки с ограничением дальности нужна позиция отправителя")

    if target is not None:
        if type(target) is not int or target not in world._entities:
            raise ValueError("Неизвестный UID получателя")
        if sender_uid in world._deaths or target in world._deaths:
            return ()
        if spatial is not None:
            positions = spatial.positions
            if target not in positions or dist(positions[sender_uid], positions[target]) > radius:
                return ()
        return (target,)

    if groups:
        union = set()
        for name in groups:
            union.update(world.groups._uids(name))
        union.discard(sender_uid)
        union.difference_update(world._deaths)
        if sender_uid in world._deaths:
            return ()
        if spatial is None:
            return tuple(sorted(union))
        positions = spatial.positions
        origin = positions[sender_uid]
        return tuple(
            sorted(
                uid for uid in union if uid in positions and dist(origin, positions[uid]) <= radius
            )
        )

    if sender_uid in world._deaths:
        return ()
    if spatial is not None:
        nearby = spatial.nearby(sender_uid, radius)
        if not world._deaths:
            return nearby
        return tuple(uid for uid in nearby if uid not in world._deaths)
    # В мире UID добавляются только по возрастанию, независимо от слотов.
    return tuple(uid for uid in world._entities if uid != sender_uid and uid not in world._deaths)
