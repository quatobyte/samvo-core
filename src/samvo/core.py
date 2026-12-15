"""Цикл симуляции и кинематика свободного движения без контактов."""

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .entities import Agent, Batch, Entity, Pool
from .scheduling import Clock, Scheduler, System


class World:
    def __init__(
        self,
        *,
        physics_hz: int = 200,
        systems: Sequence[type[System]] = (),
        entity_types: Sequence[type[Entity]] = (),
        max_entities: int | None = None,
        seed: int = 0,
    ) -> None:
        self.clock = Clock(physics_hz)
        self.scheduler = Scheduler(self.clock, systems)
        if type(seed) is not int or seed < 0:
            raise ValueError("seed должен быть неотрицательным целым числом")
        if max_entities is not None and (type(max_entities) is not int or max_entities < 1):
            raise ValueError("max_entities должен быть положительным целым числом")
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self._limit = max_entities
        self._pools: dict[type[Entity], Pool] = {}
        self._types: dict[str, type[Entity]] = {}
        self._entities: dict[int, Entity] = {}
        self._next_uid = 1
        self._births: list[tuple[Entity, dict]] = []
        self._deaths: dict[int, Entity] = {}
        self._ready = False
        for kind in (Entity, Agent, *entity_types):
            self._register(kind)

    def _register(self, kind: type[Entity]) -> None:
        if not isinstance(kind, type) or not issubclass(kind, Entity):
            raise TypeError("Ожидается класс Entity")
        if kind in self._pools:
            return
        if kind.__name__ in self._types:
            raise ValueError(f"Неоднозначное имя типа: {kind.__name__}")
        self._types[kind.__name__] = kind
        self._pools[kind] = Pool(kind)

    def _load(self, entities: Sequence[dict]) -> None:
        for spec in entities:
            name = spec["type"]
            if name not in self._types:
                raise ValueError(f"Незарегистрированный тип сущности: {name}")
            self.spawn(self._types[name], **spec.get("fields", {}))

    @property
    def entities(self) -> tuple[Entity, ...]:
        return tuple(self._entities.values())

    @property
    def position(self) -> NDArray[np.float64]:
        pool = self._pools[Entity]
        return pool.columns["position"][: len(pool.items)]

    @position.setter
    def position(self, value: NDArray[np.float64]) -> None:
        self.query(Entity).position = value

    @property
    def velocity(self) -> NDArray[np.float64]:
        pool = self._pools[Entity]
        return pool.columns["velocity"][: len(pool.items)]

    @velocity.setter
    def velocity(self, value: NDArray[np.float64]) -> None:
        self.query(Entity).velocity = value

    def get(self, uid: int) -> Entity:
        if type(uid) is not int or uid not in self._entities:
            raise ReferenceError(f"Нет активной сущности с UID {uid}")
        return self._entities[uid]

    def query(self, kind: type[Entity]) -> Batch:
        pool = self._pools[kind]
        return Batch(pool, range(len(pool.items)))

    def _check_size(self, size: int) -> None:
        if self._limit is not None and size > self._limit:
            raise OverflowError(f"Превышен предел max_entities={self._limit}")

    def spawn(self, kind: type[Entity], /, **values: object) -> Entity:
        if not self._ready:
            self._register(kind)
        elif kind not in self._pools:
            raise ValueError(f"Тип не зарегистрирован до старта: {kind}")
        pool = self._pools[kind]
        for name, value in values.items():
            field = pool.field(name)
            data = field.convert(name, value, field.default.shape)
            # Отложенный запрос не должен зависеть от последующих изменений аргумента.
            values[name] = data.copy() if self._ready else data
        if not self._ready:
            self._check_size(len(self._entities) + 1)
            pool.reserve(len(pool.items) + 1, self._limit)
        item = kind(pool, self._next_uid)
        self._next_uid += 1
        if self._ready:
            self._births.append((item, values))
        else:
            pool.add(item, values)
            self._entities[item.uid] = item
        return item

    def destroy(self, uid: int) -> None:
        item = self.get(uid)
        if self._ready:
            self._deaths[uid] = item
        else:
            item._pool.remove(uid)
            del self._entities[uid]

    def prepare(self) -> None:
        if self._ready:
            raise RuntimeError("Мир уже подготовлен")
        self._ready = True

    def _commit(self) -> None:
        if not self._births and not self._deaths:
            return
        self._check_size(len(self._entities) + len(self._births) - len(self._deaths))
        changes = Counter(item._pool for item, _ in self._births)
        changes.subtract(item._pool for item in self._deaths.values())
        for pool, delta in changes.items():
            pool.reserve(len(pool.items) + delta, self._limit)
        for uid, item in self._deaths.items():
            item._pool.remove(uid)
            del self._entities[uid]
        for item, values in self._births:
            item._pool.add(item, values)
            self._entities[item.uid] = item
        self._deaths.clear()
        self._births.clear()


class Module(ABC):
    systems: Sequence[type[System]] = ()
    entity_types: Sequence[type[Entity]] = ()
    max_entities: int | None = None

    @abstractmethod
    def setup(self, world: World) -> None:
        """Дополнить или изменить загруженный мир доверенного модуля."""


class SimulationBackend(Protocol):
    def step(self, world: World, dt: float) -> None: ...


class KinematicBackend:
    def step(self, world: World, dt: float) -> None:
        world.position[:] += world.velocity * dt


def _report(item: Entity) -> dict:
    if type(item) is Entity:
        return {"uid": item.uid, "position": item.position.tolist()}
    result = {"uid": item.uid}
    for name, field in item._pool.fields.items():
        if field.visible:
            value = getattr(item, name)
            result[name] = value.tolist() if isinstance(value, np.ndarray) else value
    return result


def simulate(
    module: Module,
    backend: SimulationBackend,
    *,
    physics_hz: int,
    steps: int,
    seed: int = 0,
    entities: Sequence[dict] = (),
) -> dict:
    world = World(
        physics_hz=physics_hz,
        systems=module.systems,
        entity_types=module.entity_types,
        max_entities=module.max_entities,
        seed=seed,
    )
    world._load(entities)
    module.setup(world)
    world.prepare()
    dt = 1 / physics_hz
    with world.scheduler.session(world):
        for _ in range(steps):
            world.scheduler.update(world)
            world._commit()
            backend.step(world, dt)
            world.clock._advance()
    return {
        "steps": world.clock.k,
        "time_s": world.clock.time_s,
        "entities": [_report(item) for item in world.entities],
    }
