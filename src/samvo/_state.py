"""Схема v1 доверенной стороны. В файле нет классов, функций и путей импорта."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, astuple
from pathlib import Path
from types import FunctionType, MemberDescriptorType
from typing import TYPE_CHECKING

import numpy as np

from . import sensors
from ._compute import Commands
from ._store import CheckpointError
from ._workers import Workers
from .commands import (
    Action,
    ActionResult,
    Arg,
    Assignment,
    Candidate,
    ConflictResolver,
    Intent,
    Target,
)
from .communication import Message
from .entities import Entity
from .events import EXTERNAL, Event
from .programs import Program, Programs
from .records.journal import Record
from .runtime import Runtime
from .scheduling import Cadence
from .sensors import Measurement, Reading, Sensor, _Registration

if TYPE_CHECKING:
    from .core import Module, World


def _attrs(owner, world: World, *, skip=()) -> dict:
    """Обычные поля, включая __slots__. Служебные ссылки восстанавливаются отдельно."""
    values = vars(owner).copy()
    for cls in type(owner).__mro__:
        for name, descriptor in vars(cls).items():
            if isinstance(descriptor, MemberDescriptorType) and hasattr(owner, name):
                values[name] = getattr(owner, name)
    result = {}
    for name, value in values.items():
        if name in skip:
            continue
        if value is world:
            result[name] = ("world", None)
        elif isinstance(value, Entity) and world.get(value.uid) is value:
            result[name] = ("uid", value.uid)
        elif type(value) is type(Path()):
            result[name] = ("path", str(value))
        else:
            result[name] = ("data", value)
    return result


def _apply(owner, world: World, attrs: dict) -> None:
    vars(owner).clear()
    for name, (tag, value) in attrs.items():
        if tag == "world":
            value = world
        elif tag == "uid":
            value = world.get(value)
        elif tag == "path":
            value = Path(value)
        elif tag != "data":
            raise CheckpointError(f"Неизвестный тип поля {name}")
        object.__setattr__(owner, name, value)


class Symbols:
    """Только уже загруженные определения доверенного проекта и SDK."""

    def __init__(self, module: Module, world: World):
        self.classes = {}
        self.callbacks = {}
        namespace = module.setup.__globals__
        for item in (*vars(sensors).values(), *namespace.values(), *world._pools, ConflictResolver):
            if isinstance(item, type) and issubclass(item, (Sensor, Entity, ConflictResolver)):
                self.classes[item.__module__, item.__qualname__] = item
        for name, item in namespace.items():
            if type(item) is FunctionType and not item.__closure__ and item.__name__ == name:
                self.callbacks["function", name] = item
        for cls in reversed(type(module).__mro__):
            for name, item in vars(cls).items():
                if type(item) is FunctionType and not name.startswith("__"):
                    self.callbacks["method", name] = item.__get__(module)

    def kind(self, cls: type) -> tuple:
        key = cls.__module__, cls.__qualname__
        if self.classes.get(key) is not cls:
            raise CheckpointError(f"Тип {key} не объявлен в модуле проекта")
        return key

    def callback(self, fn) -> tuple | None:
        if fn is None:
            return None
        for key, current in self.callbacks.items():
            if current == fn:
                return key
        raise CheckpointError(f"Обработчик {fn!r}: нужна функция модуля или метод Module")


def _pools(world, symbols):
    return [
        {
            "type": symbols.kind(kind),
            "capacity": pool.capacity,
            "version": pool.version,
            "uids": [item.uid for item in pool.items],
            "fields": {
                name: (col.dtype.str, col.shape[1:], col[: len(pool.items)].tobytes())
                for name, col in pool.columns.items()
            },
        }
        for kind, pool in world._pools.items()
    ]


def _load_pools(world, symbols, state):
    for data in state["pools"]:
        kind = symbols.classes[data["type"]]
        world._register(kind)
        pool = world._pools[kind]
        uids = data["uids"]
        size = len(uids)
        capacity = data["capacity"]
        world._check_size(capacity)
        if (
            not size <= capacity <= 2 * state["next_uid"]
            or data["fields"].keys() != pool.fields.keys()
        ):
            raise CheckpointError(f"Несовместимый пул {kind.__name__}")
        pool.reserve(capacity, world._limit)
        for name, (dtype, shape, raw) in data["fields"].items():
            col = pool.columns[name]
            if (dtype, shape) != (col.dtype.str, col.shape[1:]):
                raise CheckpointError(f"Несовместимое поле {kind.__name__}.{name}")
            col[:size] = np.frombuffer(raw, col.dtype).reshape((size, *shape))
        for row, uid in enumerate(uids):
            item = object.__new__(kind)
            Entity.__init__(item, pool, uid)
            pool.items.append(item)
            pool._rows[uid] = row
            world._entities[uid] = item
        pool.version = data["version"]
    # Строки плотного пула могут идти не в порядке создания UID.
    world._entities = {uid: world.get(uid) for uid in state["order"]}
    world._next_uid = state["next_uid"]
    world.groups._named = {name: set(uids) for name, uids in state["groups"].items()}
    for name, uid, values in state["births"]:
        kind = world._types[name]
        item = object.__new__(kind)
        Entity.__init__(item, world._pools[kind], uid)
        world._births.append((item, values))
    world._deaths = {uid: world.get(uid) for uid in state["deaths"]}


def _payload(value):
    return type(value).__name__, astuple(value)


def _candidate(data):
    key, priority, step, intent = data
    return Candidate(key, priority, step, Intent(*intent))


def _decode(payload):
    kind, data = payload
    if kind == "Message":
        return Message(*data)
    if kind == "ActionResult":
        return ActionResult(_candidate(data[0]), data[1])
    if kind == "Measurement":
        name, step, readings, contact = data
        return Measurement(
            name,
            step,
            tuple(
                Reading(value, Target(*target) if target else None) for value, target in readings
            ),
            contact,
        )
    raise CheckpointError(f"Неизвестный тип события {kind}")


def _action(action, symbols):
    return (
        action.action_id,
        action.channel,
        symbols.callback(action.handler),
        tuple((arg.kind.__name__, arg.min, arg.max, arg.size) for arg in action.args),
        action.persistent,
        action.cancel,
        symbols.kind(action.target_type),
    )


def _load_action(data, symbols):
    name, channel, handler, args, persistent, cancel, target = data
    kinds = {t.__name__: t for t in (int, float, bool)}
    return Action(
        name,
        channel,
        symbols.callbacks[handler] if handler else None,
        tuple(Arg(kinds[kind], *options) for kind, *options in args),
        persistent,
        cancel,
        symbols.classes[target],
    )


def _program(program):
    data = vars(program).copy()
    data["scope"] = program.scope.__name__
    data["rights"] = tuple(sorted(program.rights))
    data["fixture"] = isinstance(program.fixture, Path), str(program.fixture)
    return data


def _commands(world, symbols):
    commands = world._commands
    if commands is None:
        return None
    state = {
        "run_id": commands.run_id,
        "actions": [_action(action, symbols) for action in commands.actions.values()],
        "resolver": (symbols.kind(type(commands.resolver)), _attrs(commands.resolver, world)),
        "assignments": [
            vars(a) | {"rights": {uid: sorted(names) for uid, names in a.rights.items()}}
            for a in commands.assignments.values()
        ],
        "cadences": {k: c.accumulator for k, c in commands._cadences.items()},
        "inbox": {k: [_payload(e) for e in events] for k, events in commands._inbox.items()},
        "active": {key: astuple(value) for key, value in commands.active.items()},
        "results": tuple(_payload(r) for r in commands.results),
    }
    if isinstance(commands, Programs):
        state.update(
            runtime=asdict(commands.worker.runtime),
            workers=commands.worker.export_state(),
            next_id=commands._next_id,
            classes=[_program(p) for entries in commands._classes.values() for p in entries],
        )
    else:
        state["source"] = symbols.callback(commands.source)
    return state


def _load_commands(world, symbols, state):
    if state is None:
        return
    kind, attrs = state["resolver"]
    resolver = object.__new__(symbols.classes[kind])
    _apply(resolver, world, attrs)
    actions = [_load_action(data, symbols) for data in state["actions"]]
    if "workers" in state:
        worker = Workers(
            Runtime(**state["runtime"]), world.clock, world.communication, world.journal
        )
        for name in state["workers"]["participants"]:
            worker.add_participant(name)
        commands = Programs.__new__(Programs)
        Commands.__init__(commands, world, actions, (), worker, resolver)
        commands.worker = worker
        commands._next_id = state["next_id"]
        commands._classes = defaultdict(list)
        for spec in state["classes"]:
            path, source = spec["fixture"]
            spec["fixture"] = Path(source) if path else source
            spec["scope"] = world._types[spec["scope"]]
            spec["rights"] = frozenset(spec["rights"])
            commands._classes[spec["scope"]].append(Program(**spec))
    else:
        commands = Commands(world, actions, (), symbols.callbacks[state["source"]], resolver)
    commands.run_id = state["run_id"]
    for spec in state["assignments"]:
        # Права группы могут содержать уже удалённые UID. Не выдавать их новым агентам.
        spec["rights"] = {uid: frozenset(names) for uid, names in spec["rights"].items()}
        assignment = Assignment(**spec)
        key = assignment.assignment_id
        cadence = commands._cadence(world, assignment)
        cadence.accumulator = state["cadences"][key]
        commands.assignments[key] = assignment
        commands._cadences[key] = cadence
        if assignment.owner_uid is not None:
            commands._listeners[assignment.owner_uid].append(key)
    for key, events in state["inbox"].items():
        commands._inbox[key] = [_decode(e) for e in events]
    commands.active = {key: _candidate(data) for key, data in state["active"].items()}
    commands.results = tuple(_decode(r) for r in state["results"])
    world._commands = commands


def _sensors(world, symbols):
    indices = {}
    instances = []
    registrations = []
    for uid, entries in world._sensors._owners.items():
        for name, entry in entries.items():
            sensor = entry.sensor
            if id(sensor) not in indices:
                indices[id(sensor)] = len(instances)
                instances.append((symbols.kind(type(sensor)), _attrs(sensor, world)))
            registrations.append(
                (
                    uid,
                    name,
                    indices[id(sensor)],
                    vars(entry.cadence),
                    entry.delay,
                    entry.noise,
                    entry.drop,
                    entry.limit,
                )
            )
    return instances, registrations


def _load_sensors(world, symbols, state):
    definitions, registrations = state
    instances = {}
    for index, (kind, attrs) in enumerate(definitions):
        instances[index] = object.__new__(symbols.classes[kind])
        _apply(instances[index], world, attrs)
    for uid, name, index, data, *options in registrations:
        cadence = Cadence.__new__(Cadence)
        vars(cadence).update(data)
        entries = world._sensors._owners.setdefault(uid, {})
        entries[name] = _Registration(instances[index], cadence, *options)


def export_world(world: World, module: Module, symbols: Symbols) -> dict:
    journal = world.journal
    return {
        "k": world.clock.k,
        "finished": world._finished,
        "profile": world._profile._export() if world._profile is not None else None,
        "pools": _pools(world, symbols),
        "order": list(world._entities),
        "groups": {name: sorted(group) for name, group in world.groups._named.items()},
        "next_uid": world._next_uid,
        "births": [
            (type(item).__name__, item.uid, {k: v.tolist() for k, v in values.items()})
            for item, values in world._births
        ],
        "deaths": list(world._deaths),
        "rng": world.rng.bit_generator.state,
        "streams": {key: rng.bit_generator.state for key, rng in world._streams.items()},
        "module": _attrs(module, world),
        "tasks": [
            (t.last_k, t.accumulator, _attrs(t.system, world, skip=("log", "rng")))
            for t in world.scheduler._tasks
        ],
        "sequence": world._events._sequence,
        "events": [
            (
                e.due_step,
                e.stage,
                e.priority,
                e.source_uid,
                e.sequence,
                e.recipient,
                symbols.callback(e.payload) if e.stage == EXTERNAL else _payload(e.payload),
            )
            for e in world._events._heap
        ],
        "sensors": _sensors(world, symbols),
        "commands": _commands(world, symbols),
        "journal": {
            "ring": [astuple(r) for r in journal._ring],
            "capacity": journal._ring.maxlen,
            "step": journal._step,
            "sequence": list(journal._sequence.items()),
            "cursor": journal.cursor,
            "dropped": journal.dropped,
            "truncated": journal.truncated,
        },
        "recording": world._recording.export_state() if world._recording else None,
    }


def import_world(world: World, module: Module, symbols: Symbols, state: dict) -> None:
    world.clock._k = state["k"]
    world._finished = state["finished"]
    _load_pools(world, symbols, state)
    world.rng.bit_generator.state = state["rng"]
    for key, rng in state["streams"].items():
        world.rng_for(*key).bit_generator.state = rng
    _apply(module, world, state["module"])
    for task, data in zip(world.scheduler._tasks, state["tasks"], strict=True):
        task.last_k, task.accumulator, attrs = data
        _apply(task.system, world, attrs)
    world._events._sequence = state["sequence"]
    for *header, payload in state["events"]:
        value = symbols.callbacks[payload] if header[1] == EXTERNAL else _decode(payload)
        world._events._heap.append(Event(*header, value))
    _load_sensors(world, symbols, state["sensors"])
    _load_commands(world, symbols, state["commands"])
    journal = world.journal
    data = state["journal"]
    journal._ring = deque((Record(*r) for r in data["ring"]), maxlen=data["capacity"])
    journal._step = data["step"]
    journal._sequence.clear()
    journal._sequence.update(dict(data["sequence"]))
    journal.cursor = data["cursor"]
    journal.dropped = data["dropped"]
    journal.truncated = data["truncated"]
    world._ready = True
