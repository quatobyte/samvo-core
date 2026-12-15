"""Цикл симуляции и кинематика свободного движения без контактов."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .scheduling import Clock, Scheduler, System

Vector = tuple[float, float, float]


@dataclass(frozen=True)
class Entity:
    uid: int


class World:
    def __init__(self, *, physics_hz: int = 200, systems: Sequence[type[System]] = ()) -> None:
        self.clock = Clock(physics_hz)
        self.scheduler = Scheduler(self.clock, systems)
        self.entities: list[Entity] = []
        self._initial: list[tuple[Vector, Vector]] = []
        self._ready = False

    def spawn(
        self, kind: type[Entity], *, position: Vector, velocity: Vector = (0, 0, 0)
    ) -> Entity:
        if self._ready:
            raise RuntimeError("Создание объектов возможно только в setup()")
        entity = kind(uid=len(self.entities) + 1)
        self._initial.append((position, velocity))
        self.entities.append(entity)
        return entity

    def prepare(self) -> None:
        if self._ready:
            raise RuntimeError("Мир уже подготовлен")
        values = np.asarray(self._initial, dtype=np.float64)
        if values.size and (values.shape[1:] != (2, 3) or not np.isfinite(values).all()):
            raise ValueError("Ожидаются два конечных трёхмерных вектора")
        if self._initial and not values.size:
            raise ValueError("Пустые векторы недопустимы")
        values = values.reshape(-1, 2, 3)
        self.position: NDArray[np.float64] = values[:, 0].copy()
        self.velocity: NDArray[np.float64] = values[:, 1].copy()
        self._initial.clear()
        self._ready = True


class Module(ABC):
    systems: Sequence[type[System]] = ()

    @abstractmethod
    def setup(self, world: World) -> None:
        """Создать начальные сущности доверенного модуля."""


class SimulationBackend(Protocol):
    def step(self, world: World, dt: float) -> None: ...


class KinematicBackend:
    def step(self, world: World, dt: float) -> None:
        world.position += world.velocity * dt


def simulate(module: Module, backend: SimulationBackend, *, physics_hz: int, steps: int) -> dict:
    world = World(physics_hz=physics_hz, systems=module.systems)
    module.setup(world)
    world.prepare()
    dt = 1 / physics_hz
    with world.scheduler.session(world):
        for _ in range(steps):
            world.scheduler.update(world)
            backend.step(world, dt)
            world.clock._advance()
    return {
        "steps": world.clock.k,
        "time_s": world.clock.time_s,
        "entities": [
            {"uid": entity.uid, "position": position.tolist()}
            for entity, position in zip(world.entities, world.position, strict=True)
        ],
    }
