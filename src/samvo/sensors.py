"""Измерения стандартных и авторских сенсоров до начала Compute."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import islice
from math import cos, dist, hypot, isfinite, sin, sqrt, tau, ulp
from typing import TYPE_CHECKING

from .backends import Body2D, Body3D
from .commands import Target, Value, observe
from .events import delay_steps
from .scheduling import Cadence
from .spatial import Point, public_numeric

if TYPE_CHECKING:
    from numpy.random import Generator

    from .core import World


@dataclass(frozen=True, slots=True)
class Reading:
    """Значение с погрешностью и точный публичный снимок обнаруженной цели."""

    value: Value
    target: Target | None


@dataclass(frozen=True, slots=True)
class Measurement:
    """Шаг относится к измерению, а не к доставке. Пустая выдача не равна пропуску."""

    name: str
    step: int
    readings: tuple[Reading, ...]
    contact: bool = False


class Sensor(ABC):
    """Доверенный сенсор модуля; на каждую регистрацию выделяется свой поток RNG."""

    def prepare(self, world: World, uid: int) -> None:
        """Проверить совместимость с моделью и владельцем до первого шага."""
        return None

    @abstractmethod
    def measure(self, world: World, uid: int, rng: Generator) -> Iterable[tuple[Value, int | None]]:
        """Выдать пары (скаляр или вектор, UID цели либо None) в порядке отбора."""


def _nonnegative(name: str, value: float) -> None:
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError(f"{name}: требуется неотрицательное конечное число")


def _require(world: World, uid: int, field: str) -> None:
    item = world.get(uid)
    dimensions = world.capabilities.dimensions
    shape = (dimensions,)
    if field == "orientation":
        shape = () if dimensions == 2 else (4,)
    if dimensions not in (2, 3) or not public_numeric(item._pool, field, shape):
        raise ValueError(f"Сенсор UID {uid}: модель не поддерживает публичное поле {field}")


class _OwnField(Sensor):
    field: str

    def prepare(self, world, uid):
        _require(world, uid, self.field)

    def measure(self, world, uid, rng):
        value = getattr(world.get(uid), self.field)
        yield (tuple(value.tolist()) if hasattr(value, "tolist") else value), None


class Position(_OwnField):
    field = "position"


class Velocity(_OwnField):
    field = "velocity"


class Orientation(_OwnField):
    field = "orientation"


@dataclass(frozen=True)
class Radius(Sensor):
    """Расстояния до центров всех соседей в замкнутом шаре."""

    radius: float

    def prepare(self, world, uid):
        _require(world, uid, "position")
        _nonnegative("radius", self.radius)

    def measure(self, world, uid, rng):
        index = world.spatial
        origin = index.positions[uid]
        for other in index.nearby(uid, self.radius):
            yield dist(origin, index.positions[other]), other


def _forward(world: World, uid: int) -> Point:
    """Локальная ось +X в мировых координатах."""
    orientation = world.get(uid).orientation
    if world.capabilities.dimensions == 2:
        return cos(orientation), sin(orientation)
    norm = hypot(*orientation)
    if not norm or not isfinite(norm):
        raise ValueError("orientation: требуется кватернион с ненулевой конечной нормой")
    w, x, y, z = (float(q) / norm for q in orientation)
    return 1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)


def _offset(origin: Point, center: Point, axis: Point) -> tuple[Point, float]:
    delta = tuple(b - a for a, b in zip(origin, center, strict=True))
    projection = sum(v * d for v, d in zip(delta, axis, strict=True))
    return delta, projection


@dataclass(frozen=True)
class FieldOfView(Radius):
    """Сектор или конус вокруг +X. angle — полный угол в радианах."""

    angle: float

    def prepare(self, world, uid):
        super().prepare(world, uid)
        _require(world, uid, "orientation")
        _nonnegative("angle", self.angle)
        if self.angle > tau:
            raise ValueError("angle не должен превышать 2π")
        _forward(world, uid)

    def measure(self, world, uid, rng):
        positions = world.spatial.positions
        axis = _forward(world, uid)
        threshold = cos(self.angle / 2)
        for distance, other in super().measure(world, uid, rng):
            _, projection = _offset(positions[uid], positions[other], axis)
            if projection >= distance * threshold - 8 * ulp(distance):
                yield distance, other


@dataclass(frozen=True)
class Distance(Sensor):
    """Расстояние до центра заданной цели. После её удаления выдача пуста."""

    target_uid: int

    def prepare(self, world, uid):
        _require(world, uid, "position")
        _require(world, self.target_uid, "position")

    def measure(self, world, uid, rng):
        positions = world.spatial.positions
        if self.target_uid in positions:
            yield dist(positions[uid], positions[self.target_uid]), self.target_uid


@dataclass(frozen=True)
class Ray(Sensor):
    """Первое пересечение отрезка вдоль +X с точкой, диском или сферой."""

    length: float

    def prepare(self, world, uid):
        _require(world, uid, "position")
        _require(world, uid, "orientation")
        _nonnegative("length", self.length)
        _forward(world, uid)

    def measure(self, world, uid, rng):
        index = world.spatial
        origin = index.positions[uid]
        axis = _forward(world, uid)
        best = None
        for other in index.nearby(uid, self.length + index.max_radius):
            radius = index.radii.get(other, 0.0)
            delta, projection = _offset(origin, index.positions[other], axis)
            distance = hypot(*delta)
            if distance <= radius:
                yield 0.0, other
                return
            if projection < 0:
                continue
            # Расстояние до прямой без вычитания двух близких квадратов.
            lateral = hypot(*(v - projection * d for v, d in zip(delta, axis, strict=True)))
            tolerance = 8 * ulp(distance)
            if lateral > radius + tolerance:
                continue
            # В окрестности касания sqrt усиливает ошибку поворота оси.
            # При равенстве с точностью вычисления остаётся меньший UID.
            chord = 0.0
            if radius - lateral > tolerance:
                ratio = lateral / radius
                chord = radius * sqrt((1 - ratio) * (1 + ratio))
            hit = projection - chord
            if hit <= self.length + tolerance and (best is None or hit < best[0] - tolerance):
                best = max(0.0, min(hit, self.length)), other
        if best is not None:
            yield best


class Contact(Sensor):
    """Касание или перекрытие дисков и сфер на текущей границе шага."""

    def prepare(self, world, uid):
        item = world.get(uid)
        if (
            world.capabilities.contacts != "stop"
            or not isinstance(item, (Body2D, Body3D))
            or not public_numeric(item._pool, "radius", ())
        ):
            raise ValueError("Contact требует тело модели с contacts: stop")
        _require(world, uid, "position")

    def measure(self, world, uid, rng):
        index = world.spatial
        if uid not in index.radii:
            return
        radius = index.radii[uid]
        for other in index.nearby(uid, radius + index.max_radius):
            if other in index.radii:
                distance = dist(index.positions[uid], index.positions[other])
                if distance <= radius + index.radii[other]:
                    yield distance, other


@dataclass
class _Registration:
    sensor: Sensor
    cadence: Cadence
    delay: int
    noise: float
    drop: float
    limit: int | None


def _value(value: Value, sigma: float, rng: Generator | None) -> Value:
    vector = type(value) is tuple
    components = value if vector else (value,)
    for number in components:
        if type(number) not in (int, float, bool) or not isfinite(number):
            raise ValueError("Сенсор должен вернуть конечное число, bool или кортеж из них")
    if rng is None:
        return value
    noisy = tuple(
        number if type(number) is bool else number + rng.normal(0.0, sigma) for number in components
    )
    if not all(map(isfinite, noisy)):
        raise ValueError("Погрешность сенсора вывела значение за допустимый диапазон")
    return noisy if vector else noisy[0]


class SensorSuite:
    """Статические регистрации по UID и имени, без ссылок на строки пула."""

    def __init__(self) -> None:
        self._owners: dict[int, dict[str, _Registration]] = {}

    def __bool__(self) -> bool:
        return bool(self._owners)

    def add(
        self,
        world: World,
        uid: int,
        name: str,
        sensor: Sensor,
        *,
        frequency: int | None = None,
        scheduling: str = "strict",
        delay: float = 0.0,
        noise: float = 0.0,
        drop: float = 0.0,
        limit: int | None = None,
    ) -> None:
        world.get(uid)
        if type(name) is not str or not name or name in self._owners.get(uid, {}):
            raise ValueError(f"Пустое или повторное имя сенсора для UID {uid}")
        if not isinstance(sensor, Sensor):
            raise TypeError("Требуется экземпляр Sensor")
        _nonnegative("noise", noise)
        _nonnegative("drop", drop)
        if drop > 1:
            raise ValueError("drop не должен превышать 1")
        if limit is not None and (type(limit) is not int or not 0 <= limit < 2**63):
            raise ValueError("limit должен быть неотрицательным целым числом в пределах int64")
        hz = world.clock.physics_hz
        entry = _Registration(
            sensor, Cadence(hz, frequency, scheduling), delay_steps(delay, hz), noise, drop, limit
        )
        self._owners.setdefault(uid, {})[name] = entry

    def prepare(self, world: World) -> None:
        for uid, registrations in self._owners.items():
            for entry in registrations.values():
                entry.sensor.prepare(world, uid)

    def remove(self, uid: int) -> None:
        self._owners.pop(uid, None)

    def sample(self, world: World) -> Iterator[tuple[int, int, Measurement]]:
        """Выдать шаг доставки, UID владельца и уже отделённый от мира результат."""
        step = world.clock.k
        for uid, registrations in self._owners.items():
            for name, entry in registrations.items():
                if not entry.cadence.due(step, world.clock.physics_hz):
                    continue
                if entry.drop and world.rng_for("sensor", uid, name, "drop").random() < entry.drop:
                    continue
                rng = world.rng_for("sensor", uid, name, "measure")
                noise = world.rng_for("sensor", uid, name, "noise") if entry.noise else None
                results = entry.sensor.measure(world, uid, rng)
                if entry.limit is not None:
                    results = islice(results, entry.limit)
                readings = tuple(
                    Reading(
                        _value(value, entry.noise, noise),
                        observe(world, target) if target is not None else None,
                    )
                    for value, target in results
                )
                measurement = Measurement(name, step, readings, isinstance(entry.sensor, Contact))
                yield step + entry.delay, uid, measurement
