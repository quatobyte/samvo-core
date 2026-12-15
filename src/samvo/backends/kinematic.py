"""Кинематика в СИ. Коллайдеры — диски и сферы, без импульсного решателя."""

from __future__ import annotations

from itertools import combinations
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from ..fields import Field
from .base import Capabilities, ModelEntity, SimulationBackend

if TYPE_CHECKING:
    from ..core import World

Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]


class Body2D(ModelEntity):
    position: Vec2 = Field(unit="m")
    velocity: Vec2 = Field(unit="m/s")
    acceleration: Vec2 = Field(unit="m/s²")
    orientation: float = Field(unit="rad")
    angular_velocity: float = Field(unit="rad/s")
    angular_acceleration: float = Field(unit="rad/s²")
    radius: float = Field(min=0, unit="m")


class Body3D(ModelEntity):
    position: Vec3 = Field(unit="m")
    velocity: Vec3 = Field(unit="m/s")
    acceleration: Vec3 = Field(unit="m/s²")
    orientation: tuple[float, float, float, float] = (1, 0, 0, 0)
    angular_velocity: Vec3 = Field(unit="rad/s")
    angular_acceleration: Vec3 = Field(unit="rad/s²")
    radius: float = Field(min=0, unit="m")


def _limit(values: np.ndarray, maximum: float | None) -> None:
    if maximum is None:
        return
    if values.ndim == 1:
        np.clip(values, -maximum, maximum, out=values)
    else:
        norm = np.linalg.norm(values, axis=1, keepdims=True)
        values *= maximum / np.maximum(norm, maximum)


def _integrate(speed, acceleration, dt, maximum, max_acceleration):
    _limit(speed, maximum)
    _limit(acceleration, max_acceleration)
    displacement = speed * (dt / 2)
    speed += acceleration * dt
    _limit(speed, maximum)
    displacement += speed * (dt / 2)
    return displacement


def _normalize(q: np.ndarray) -> None:
    norm = np.linalg.norm(q, axis=1, keepdims=True)
    if not np.all(np.isfinite(norm) & (norm > 0)):
        raise ValueError("orientation: требуется ненулевой кватернион с конечной нормой")
    q /= norm


def _rotate(q: np.ndarray, rotation: np.ndarray) -> None:
    # Левое умножение на поворот в мировых осях. sinc непрерывна в нуле.
    half = np.linalg.norm(rotation, axis=1, keepdims=True) / 2
    scalar = np.cos(half)
    vector = rotation * (0.5 * np.sinc(half / np.pi))
    w, xyz = q[:, :1], q[:, 1:]
    new_w = scalar * w - np.sum(vector * xyz, axis=1, keepdims=True)
    xyz[:] = scalar * xyz + w * vector + np.cross(vector, xyz)
    w[:] = new_w
    _normalize(q)


def _contacts(bodies: list) -> None:
    # Порядок слотов меняется при удалении. Порядок UID — нет.
    bodies.sort(key=lambda body: body.uid)
    for a, b in combinations(bodies, 2):
        delta = b.position - a.position
        distance = np.linalg.norm(delta)
        separation = a.radius + b.radius
        if distance > separation:
            continue
        if distance == 0:
            delta[0] = 1
        else:
            delta /= distance
        if distance < separation:
            correction = delta * ((separation - distance) / 2)
            a.position = a.position - correction
            b.position = b.position + correction
        if (b.velocity - a.velocity) @ delta < 0:
            a.velocity = b.velocity = np.zeros_like(delta)


_LIMITS = ("max_speed", "max_acceleration", "max_angular_speed", "max_angular_acceleration")


class KinematicBackend(SimulationBackend):
    def __init__(self, config: dict | None = None) -> None:
        if config is None:
            config = {}
        unknown = config.keys() - {"dimensions", "units", "bounds", "contacts", *_LIMITS}
        if unknown:
            raise ValueError(f"kinematic: неизвестные параметры {unknown}")
        dimensions = config.get("dimensions", 3)
        if type(dimensions) is not int or dimensions not in (2, 3):
            raise ValueError("kinematic: dimensions должно быть 2 или 3")
        if config.get("units", "SI") != "SI":
            raise ValueError("kinematic: поддерживаются только units: SI")
        contacts = config.get("contacts", "stop")
        if contacts not in ("stop", "ignore"):
            raise ValueError("kinematic: contacts должно быть stop или ignore")
        self.capabilities = Capabilities(
            model=Body2D if dimensions == 2 else Body3D,
            dimensions=dimensions,
            shapes=("point", "disk" if dimensions == 2 else "sphere"),
            contacts=contacts,
        )
        for name in _LIMITS:
            value = config.get(name)
            if name in config and (
                type(value) not in (int, float) or not isfinite(value) or value <= 0
            ):
                raise ValueError(f"{name} должен быть положительным конечным числом")
            setattr(self, name, value)
        self.bounds = None
        if "bounds" in config:
            bounds = config["bounds"]
            if (
                not isinstance(bounds, list)
                or len(bounds) != 2
                or any(
                    not isinstance(row, list)
                    or len(row) != dimensions
                    or any(type(x) not in (int, float) or not isfinite(x) for x in row)
                    for row in bounds
                )
            ):
                raise ValueError("bounds: требуются два вектора координат в метрах")
            lower, upper = np.asarray(bounds, dtype=float)
            if np.any(lower >= upper):
                raise ValueError("bounds: нижняя граница должна быть меньше верхней")
            self.bounds = lower, upper

    def checkpoint_config(self) -> dict:
        return {
            "dimensions": self.capabilities.dimensions,
            "contacts": self.capabilities.contacts,
            "bounds": None if self.bounds is None else [row.tolist() for row in self.bounds],
            **{name: getattr(self, name) for name in _LIMITS},
        }

    def _confine(self, position, velocity, radius) -> None:
        lower, upper = self.bounds
        low, high = lower + radius, upper - radius
        if np.any(low > high):
            raise ValueError("radius: тело не помещается в bounds")
        np.clip(position, low, high, out=position)
        velocity[((position <= low) & (velocity < 0)) | ((position >= high) & (velocity > 0))] = 0

    def _apply_bounds(self, world: World) -> None:
        if self.bounds is None:
            return
        if self.capabilities.dimensions == 3:
            self._confine(world.position, world.velocity, 0)
        for kind in world.model_types:
            pool = world._pools[kind]
            rows = slice(len(pool.items))
            self._confine(
                pool.columns["position"][rows],
                pool.columns["velocity"][rows],
                pool.columns["radius"][rows, None],
            )

    def initialize(self, world: World) -> None:
        if self.capabilities.dimensions == 3:
            for kind in world.model_types:
                pool = world._pools[kind]
                _normalize(pool.columns["orientation"][: len(pool.items)])
        self._apply_bounds(world)

    def step(self, world: World, dt: float) -> None:
        if self.capabilities.dimensions == 3:
            velocity = world.velocity
            _limit(velocity, self.max_speed)
            world.position[:] += velocity * dt

        colliders = []
        for kind in world.model_types:
            pool = world._pools[kind]
            if not pool.items:
                continue
            rows = slice(len(pool.items))
            fields = pool.columns
            fields["position"][rows] += _integrate(
                fields["velocity"][rows],
                fields["acceleration"][rows],
                dt,
                self.max_speed,
                self.max_acceleration,
            )
            rotation = _integrate(
                fields["angular_velocity"][rows],
                fields["angular_acceleration"][rows],
                dt,
                self.max_angular_speed,
                self.max_angular_acceleration,
            )
            orientation = fields["orientation"][rows]
            if self.capabilities.dimensions == 2:
                orientation += rotation
            else:
                _rotate(orientation, rotation)
            if self.capabilities.contacts == "stop":
                colliders.extend(pool.items[i] for i in np.flatnonzero(fields["radius"][rows]))
        if len(colliders) > 1:
            _contacts(colliders)
        self._apply_bounds(world)
