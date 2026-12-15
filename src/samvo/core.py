"""Мир, структурный барьер и цикл симуляции."""

import json
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from hashlib import blake2b
from pathlib import Path
from weakref import WeakValueDictionary

import numpy as np
from numpy.typing import NDArray

from ._compute import Commands
from .backends import Capabilities, ModelEntity, SimulationBackend
from .checkpoint import CheckpointError, Checkpoints
from .commands import Action, ActionResult, Assignment, Candidate, ConflictResolver, Source, Target
from .communication import Communication, Groups
from .entities import Agent, Batch, Entity, Pool
from .events import EXTERNAL, MEASUREMENT, MESSAGE, Event, EventQueue
from .profile import Profile
from .programs import Program, Programs
from .records.frames import FrameStream, Recording
from .records.journal import Journal
from .runtime import Runtime
from .scheduling import Clock, Scheduler, System
from .sensors import Sensor, SensorSuite
from .spatial import SpatialHash

_POINT_WORLD = Capabilities(dimensions=3)
_DEFAULT_COMMUNICATION = Communication()
_DEFAULT_RUNTIME = Runtime()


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
        communication: Communication = _DEFAULT_COMMUNICATION,
        controller_modes: Sequence[str] = (),
        journal: Journal | None = None,
        _restore: bool = False,
    ) -> None:
        self.clock = Clock(physics_hz)
        self.journal = Journal() if journal is None else journal
        self._phase = "setup"
        self._recording: Recording | None = None
        self._profile: Profile | None = None
        self._finished = False
        self.scheduler = Scheduler(self.clock, systems, restore=_restore)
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
        self._streams: dict[tuple[str | int, ...], np.random.Generator] = {}
        self._communication = communication
        self._events = EventQueue()
        self._sensors = SensorSuite()
        self._spatial: SpatialHash | None = None
        self._observed: dict[int, Target] = {}
        self._limit = max_entities
        self._pools: dict[type[Entity], Pool] = {}
        self._types: dict[str, type[Entity]] = {}
        self._entities: dict[int, Entity] = {}
        self._next_uid = 1
        self._births: list[tuple[Entity, dict]] = []
        self._deaths: dict[int, Entity] = {}
        self._ready = False
        self._commands: Commands | None = None
        self._controller_modes = frozenset(controller_modes)
        if not self._controller_modes <= {"agent", "group", "team"}:
            raise ValueError("Неизвестный режим управления")
        self._computing = False
        self._point_views = WeakValueDictionary()
        self.groups = Groups(self)
        if capabilities.dimensions == 3:
            self._register(Entity)
        if capabilities.model is not None:
            self._register(capabilities.model)
        for kind in (Agent, *entity_types):
            self._register(kind)

    def log(
        self,
        text: str,
        *,
        level: str = "INFO",
        source: str = "module",
        public: bool = False,
        uid: int | None = None,
        group: str | None = None,
    ) -> None:
        self.journal.emit(
            self.clock.k, self._phase, source, level, text, public=public, uid=uid, group=group
        )

    def _logger(self, source: str) -> Callable[..., None]:
        def log(text: str, **context) -> None:
            self.log(text, source=source, **context)

        return log

    def finish(self) -> None:
        """Завершить запуск на ближайшей полной границе, без дополнительного шага."""
        self._finished = True

    def _register(self, kind: type[Entity]) -> None:
        if not isinstance(kind, type) or not issubclass(kind, Entity):
            raise TypeError("Ожидается класс Entity")
        if kind in self._pools:
            return
        if kind.__name__ in self._types:
            raise ValueError(f"Неоднозначное имя типа: {kind.__name__}")
        self.groups.check_type(kind.__name__)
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

    def _stream_seed(self, *keys: str | int) -> int:
        data = json.dumps((self.seed, *keys), separators=(",", ":")).encode()
        return int.from_bytes(blake2b(data, digest_size=16).digest(), "big")

    def rng_for(self, *keys: str | int) -> np.random.Generator:
        """Независимый поток с устойчивым ключом, без hash() процесса."""
        if not keys or any(type(key) not in (str, int) for key in keys):
            raise ValueError("Ключ RNG должен содержать строки или целые числа")
        if keys not in self._streams:
            self._streams[keys] = np.random.default_rng(self._stream_seed(*keys))
        return self._streams[keys]

    def schedule(
        self,
        step: int,
        callback: Callable[["World"], None],
        *,
        priority: int = 100,
        source_uid: int = 0,
    ) -> None:
        """Запланировать в setup разовый вызов перед системами на границе step."""
        if self._ready:
            raise RuntimeError("Статическое расписание уже зафиксировано")
        if type(step) is not int or step < 0 or type(priority) is not int or not callable(callback):
            raise ValueError("Неверный шаг, приоритет или обработчик события")
        if type(source_uid) is not int or source_uid != 0:
            self.get(source_uid)
        self._events.push(step, EXTERNAL, priority, source_uid, source_uid, callback)

    def add_sensor(self, uid: int, name: str, sensor: Sensor, **options) -> None:
        if self._ready:
            raise RuntimeError("Сенсоры регистрируются до старта")
        self._sensors.add(self, uid, name, sensor, **options)

    @property
    def communication(self) -> Communication:
        return self._communication

    @property
    def spatial(self) -> SpatialHash:
        # Только в неизменном снимке несколько запросов могут разделять индекс.
        if not self._computing:
            return SpatialHash.from_world(self)
        if self._spatial is None:
            self._spatial = SpatialHash.from_world(self)
        return self._spatial

    def _points(self) -> Pool:
        if Entity not in self._pools:
            raise AttributeError("Точки Entity доступны только в трёхмерном мире")
        return self._pools[Entity]

    def _point_view(self, name: str) -> NDArray[np.float64]:
        pool = self._points()
        data = pool.columns[name][: len(pool.items)]
        if self._computing or (self._ready and self._commands is None and not self._sensors):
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
            self._add(item, values)
        return item

    def _add(self, item: Entity, values: dict) -> None:
        item._pool.add(item, values)
        self._entities[item.uid] = item
        if isinstance(self._commands, Programs):
            self._commands.add_agent(self, item)

    def destroy(self, uid: int) -> None:
        if self._computing:
            raise RuntimeError("Нельзя менять состав мира во время Compute")
        item = self.get(uid)
        if self._ready:
            self._deaths[uid] = item
        else:
            self._remove({uid: item})

    def _remove(self, removed: dict[int, Entity]) -> None:
        self._events.discard(removed)
        obsolete = [
            key
            for key in self._streams
            if (key[0] == "sensor" and len(key) == 4 and key[1] in removed)
            or (key[0] == "link" and len(key) == 4 and (key[1] in removed or key[2] in removed))
        ]
        for key in obsolete:
            del self._streams[key]
        for uid, item in removed.items():
            self.groups.remove(uid)
            self._sensors.remove(uid)
            if self._commands is not None:
                self._commands.remove(uid)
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

    def configure_programs(
        self,
        *,
        actions: Sequence[Action],
        programs: Sequence[Program],
        resolver: ConflictResolver | None = None,
        runtime: Runtime = _DEFAULT_RUNTIME,
    ) -> None:
        """Назначить программы и зафиксировать профиль до запуска воркеров."""
        if self._ready or self._commands is not None:
            raise RuntimeError("Конфигурация команд уже зафиксирована")
        self._commands = Programs(
            self, actions, programs, self._controller_modes, resolver, runtime
        )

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
            self._spatial = None
            self._observed.clear()
            for array in arrays:
                array.flags.writeable = True

    def prepare(self) -> None:
        if self._ready:
            raise RuntimeError("Мир уже подготовлен")
        self._sensors.prepare(self)
        self._ready = True

    def _delivered(self, event: Event) -> None:
        if self._recording is not None:
            self._recording.delivered(event)
        if self._profile is not None:
            self._profile._delivered(event)

    def _commit(self) -> None:
        try:
            commands = self._commands
            if commands is not None or self._sensors:
                with self._snapshot():
                    for step, uid, measurement in self._sensors.sample(self):
                        if commands is not None:
                            self._events.push(step, MEASUREMENT, 0, uid, uid, measurement)
                    if commands is not None:
                        for event in self._events.due(self.clock.k, MESSAGE):
                            self._delivered(event)
                            commands.deliver(event)
                        plan = commands.plan(self)
            self._commit_structure()
            if commands is not None:
                commands.publish(self, plan)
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
        if self._deaths:
            self._remove(self._deaths)
        for item, values in self._births:
            self._add(item, values)


class Module(ABC):
    models: Mapping[str, str | dict] | None = None
    controller_modes: Sequence[str] = ()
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
    communication: Communication = _DEFAULT_COMMUNICATION,
    journal: Journal | None = None,
    replay: Path | FrameStream | None = None,
    frame_hz: int | None = None,
    checkpoint: Path | None = None,
    checkpoint_every: int | None = None,
    restore: Path | None = None,
    profile: Profile | None = None,
) -> dict:
    if profile is not None:
        profile._reset()
    backend.validate_step(physics_hz)
    if checkpoint_every is not None and (
        checkpoint is None or type(checkpoint_every) is not int or checkpoint_every < 1
    ):
        raise CheckpointError("checkpoint_every требует checkpoint и положительный интервал")
    if type(steps) is not int or steps < 0:
        raise ValueError("steps должен быть неотрицательным целым числом")
    if replay is None and frame_hz is not None:
        raise ValueError("Для frame_hz требуется replay")
    world = World(
        physics_hz=physics_hz,
        systems=module.systems,
        entity_types=module.entity_types,
        max_entities=module.max_entities,
        seed=seed,
        capabilities=backend.capabilities,
        communication=communication,
        controller_modes=module.controller_modes,
        journal=journal,
        _restore=restore is not None,
    )
    checkpoints = None
    if checkpoint is not None or restore is not None:
        checkpoints = Checkpoints(
            world, module, backend, entities, checkpoint, restore, checkpoint_every
        )
    recording = None
    if replay is not None:
        recording = Recording(replay, physics_hz, frame_hz, world.journal.cursor)
        world._recording = recording
    state = None
    if restore is not None:
        state = checkpoints.restore(world, restore, steps)
    else:
        world.log("Запуск", source="core", public=True)
        world._load(entities)
        module.setup(world)
        world.prepare()
    if profile is not None:
        profile._prepare(world, state)
        world._profile = profile
    dt = 1 / physics_hz
    commands = world._commands
    worker = commands.worker.session() if isinstance(commands, Programs) else nullcontext()
    output = (
        recording.session(world, {} if module.models is None else module.models)
        if recording
        else nullcontext()
    )
    if state is not None and (world.clock.k == steps or world._finished):
        if recording:
            with output:
                recording.resume(world, state["recording"], final=True)
        return _outcome(world)

    world._phase = "initialize"
    with (
        output,
        backend.session(world, state=state["backend"] if state else None),
        world.scheduler.session(world, restore=state is not None),
        worker,
    ):
        if state is not None:
            if isinstance(commands, Programs):
                commands.worker.import_state(state["commands"]["workers"])
            if recording:
                recording.resume(world, state["recording"], final=False)
            del state
        else:
            if recording:
                recording.boundary(world)
            if checkpoints:
                checkpoints.boundary(world, steps == 0 or world._finished)
        for _ in range(world.clock.k, steps):
            if world._finished:
                break
            if profile is not None:
                profile._begin()
            world._phase = "external"
            for event in world._events.due(world.clock.k, EXTERNAL):
                world._delivered(event)
                event.payload(world)
            world._phase = "systems"
            world.scheduler.update(world)
            world._phase = "compute"
            world._commit()
            world._phase = "physics"
            backend.step(world, dt)
            world.clock._advance()
            if profile is not None:
                profile._complete(world.clock.k)
            if recording or checkpoints:
                final = world.clock.k == steps or world._finished
                if recording:
                    recording.boundary(world, final=final)
                if checkpoints:
                    checkpoints.boundary(world, final)
        if profile is not None:
            profile._sample_peak()
        world._phase = "finish"
        world.log("Завершение", source="core", public=True)
    return _outcome(world)


def _outcome(world: World) -> dict:
    result = {
        "steps": world.clock.k,
        "time_s": world.clock.time_s,
        "entities": [_report(item) for item in world.entities],
    }
    if world._profile is not None:
        result["profile"] = world._profile._report(world)
    return result
