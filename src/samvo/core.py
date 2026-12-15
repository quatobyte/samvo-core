"""Мир, структурный барьер и цикл симуляции."""

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from weakref import WeakValueDictionary

import numpy as np
from numpy.typing import NDArray

from ._compute import Commands
from .backends import Capabilities, ModelEntity, SimulationBackend
from .commands import Action, ActionResult, Assignment, Candidate, ConflictResolver, Source
from .entities import Agent, Batch, Entity, Pool
from .scheduling import Clock, Scheduler, System

_POINT_WORLD = Capabilities(dimensions=3)


class _PointView(np.ndarray):
    """NumPy не отзывает запись у старых срезов при блокировке исходного массива."""

    def __array_finalize__(self, source) -> None:
        views = getattr(source, "_views", None)
        if views is not None and self.base is not None and np.shares_memory(self, source):
            self._views = views
            views[id(self)] = self


class World:
    def __init__(
        self,
        *,
        physics_hz: int = 200,
        systems: Sequence[type[System]] = (),
        entity_types: Sequence[type[Entity]] = (),
        max_entities: int | None = None,
        seed: int = 0,
        capabilities: Capabilities = _POINT_WORLD,
    ) -> None:
        self.clock = Clock(physics_hz)
        self.scheduler = Scheduler(self.clock, systems)
        if type(seed) is not int or seed < 0:
            raise ValueError("seed должен быть неотрицательным целым числом")
        if max_entities is not None and (type(max_entities) is not int or max_entities < 1):
            raise ValueError("max_entities должен быть положительным целым числом")
        self.capabilities = capabilities
        capacity = capabilities.capacity
        if capacity is not None and (max_entities is None or max_entities > capacity):
            raise ValueError(f"Backend требует max_entities не больше {capacity}")
        self.model_types: tuple[type[ModelEntity], ...] = ()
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
        self._commands: Commands | None = None
        self._computing = False
        self._point_views = WeakValueDictionary()
        if capabilities.dimensions == 3:
            self._register(Entity)
        if capabilities.model is not None:
            self._register(capabilities.model)
        for kind in (Agent, *entity_types):
            self._register(kind)

    def _register(self, kind: type[Entity]) -> None:
        if not isinstance(kind, type) or not issubclass(kind, Entity):
            raise TypeError("Ожидается класс Entity")
        if kind in self._pools:
            return
        if kind.__name__ in self._types:
            raise ValueError(f"Неоднозначное имя типа: {kind.__name__}")
        if kind is Entity and self.capabilities.dimensions != 3:
            raise ValueError("Точка Entity требует трёхмерный backend")
        if issubclass(kind, ModelEntity):
            model = self.capabilities.model
            if model is None or not issubclass(kind, model):
                raise ValueError(f"Тип {kind.__name__} несовместим с backend")
            for name, field in model._fields.items():
                if kind._fields[name] is not field:
                    raise ValueError(f"Нельзя переопределять поле модели: {name}")
            self.model_types += (kind,)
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

    def _points(self) -> Pool:
        if Entity not in self._pools:
            raise AttributeError("Точки Entity доступны только в трёхмерном мире")
        return self._pools[Entity]

    def _point_view(self, name: str) -> NDArray[np.float64]:
        pool = self._points()
        data = pool.columns[name][: len(pool.items)]
        if self._computing or (self._ready and self._commands is None):
            return data
        view = data.view(_PointView)
        view._views = self._point_views
        self._point_views[id(view)] = view
        return view

    @property
    def position(self) -> NDArray[np.float64]:
        return self._point_view("position")

    @position.setter
    def position(self, value: NDArray[np.float64]) -> None:
        self.query(Entity).position = value

    @property
    def velocity(self) -> NDArray[np.float64]:
        return self._point_view("velocity")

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
        if self._computing:
            raise RuntimeError("Нельзя менять состав мира во время Compute")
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
        if self._computing:
            raise RuntimeError("Нельзя менять состав мира во время Compute")
        item = self.get(uid)
        if self._ready:
            self._deaths[uid] = item
        else:
            item._pool.remove(uid)
            del self._entities[uid]

    def configure_commands(
        self,
        *,
        actions: Sequence[Action],
        assignments: Sequence[Assignment],
        source: Source,
        resolver: ConflictResolver | None = None,
    ) -> None:
        """Подключить доверенный тестовый источник один раз в setup."""
        if self._ready or self._commands is not None:
            raise RuntimeError("Конфигурация команд уже зафиксирована")
        self._commands = Commands(self, actions, assignments, source, resolver)

    @property
    def active_actions(self) -> tuple[Candidate, ...]:
        return tuple(self._commands.active.values()) if self._commands else ()

    @property
    def action_results(self) -> tuple[ActionResult, ...]:
        return self._commands.results if self._commands else ()

    @contextmanager
    def _snapshot(self) -> Iterator[None]:
        arrays = [column for pool in self._pools.values() for column in pool.columns.values()]
        arrays.extend(view for view in self._point_views.values() if view.flags.writeable)
        self._computing = True
        try:
            for array in arrays:
                array.flags.writeable = False
            yield
        finally:
            self._computing = False
            for array in arrays:
                array.flags.writeable = True

    def prepare(self) -> None:
        if self._ready:
            raise RuntimeError("Мир уже подготовлен")
        self._ready = True

    def _commit(self) -> None:
        try:
            if self._commands is None:
                self._commit_structure()
            else:
                with self._snapshot():
                    plan = self._commands.plan(self)
                self._commit_structure()
                self._commands.publish(self, plan)
        finally:
            self._deaths.clear()
            self._births.clear()

    def _commit_structure(self) -> None:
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


class Module(ABC):
    systems: Sequence[type[System]] = ()
    entity_types: Sequence[type[Entity]] = ()
    max_entities: int | None = None

    @abstractmethod
    def setup(self, world: World) -> None:
        """Дополнить или изменить загруженный мир доверенного модуля."""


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
    backend.validate_step(physics_hz)
    world = World(
        physics_hz=physics_hz,
        systems=module.systems,
        entity_types=module.entity_types,
        max_entities=module.max_entities,
        seed=seed,
        capabilities=backend.capabilities,
    )
    world._load(entities)
    module.setup(world)
    world.prepare()
    dt = 1 / physics_hz
    with backend.session(world), world.scheduler.session(world):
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
