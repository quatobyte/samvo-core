"""Публичная проекция завершённых границ. Ни один блок не хранит объектов проекта."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING

from ..backends import Body2D, Body3D
from ..entities import Agent
from ..scheduling import Cadence
from ..sensors import Contact, Distance, FieldOfView, Orientation, Position, Radius, Ray, Velocity
from ..spatial import public_numeric
from .replay import ReplayWriter
from .visuals import parse_model

if TYPE_CHECKING:
    from ..commands import Candidate
    from ..core import World
    from ..events import Event


def _scene(world: World, models: Mapping[str, str | dict]) -> dict:
    if not isinstance(models, Mapping):
        raise ValueError("models: требуется сопоставление имён типов и моделей")
    for name in models:
        if name not in world._types:
            raise ValueError(f"Модель указана для неизвестного типа сцены: {name}")
    types = {}
    resources = {}
    for kind, pool in world._pools.items():
        name = kind.__name__
        fields = {
            key: {"dtype": str(field.dtype), "shape": field.default.shape, "unit": field.unit}
            for key, field in pool.fields.items()
            if field.visible
        }
        visual = None
        if public_numeric(pool, "position", (2,)) or public_numeric(pool, "position", (3,)):
            visual = {"primitive": "sphere", "resource": None}
        if name in models:
            if visual is None:
                raise ValueError(f"Для модели {name} нужна публичная позиция в 2D или 3D")
            model = models[name]
            if type(model) is str:
                if not model.strip():
                    raise ValueError(f"models.{name}: пустой путь к ресурсу GLB")
                resources[name] = {"uri": model}
                visual["resource"] = name
            else:
                visual.update(parse_model(f"models.{name}", model))
        collider = None
        if world.capabilities.contacts == "stop" and issubclass(kind, (Body2D, Body3D)):
            collider = "disk" if issubclass(kind, Body2D) else "sphere"
        types[name] = {
            "fields": fields,
            "visual": visual,
            "agent": issubclass(kind, Agent),
            "collider": collider,
        }
    return {
        "physics_hz": world.clock.physics_hz,
        "dimensions": world.capabilities.dimensions,
        "resources": resources,
        "types": types,
    }


# Только параметры геометрии штатных сенсоров, без чтения авторских классов и измерений.
_SENSOR_GEOMETRY = {
    Position: (),
    Velocity: (),
    Orientation: (),
    Contact: (),
    Radius: ("radius",),
    FieldOfView: ("radius", "angle"),
    Ray: ("length",),
    Distance: ("target_uid",),
}


def _sensors(world: World) -> list[dict]:
    sensors = []
    for uid, registrations in world._sensors._owners.items():
        for name, entry in registrations.items():
            kind = type(entry.sensor)
            geometry = _SENSOR_GEOMETRY.get(kind)
            if geometry is None:
                continue
            descriptor = {"uid": uid, "name": name, "kind": kind.__name__}
            for key in geometry:
                descriptor[key] = getattr(entry.sensor, key)
            sensors.append(descriptor)
    return sensors


def _action(candidate: Candidate) -> dict:
    intent = candidate.intent
    return {
        "assignment_id": candidate.assignment_id,
        "issued": candidate.step,
        "target_uid": intent.target_uid,
        "action_id": intent.action_id,
        "args": intent.args,
        "local_seq": intent.local_seq,
    }


class FrameStream(ABC):
    """Синхронный получатель тех же публичных границ, что и у реплея."""

    scene: dict

    @abstractmethod
    def append(self, frame: dict | None, events, logs) -> None:
        """Обработать порцию до возврата: списки событий переиспользуются."""


class Recording:
    def __init__(self, path: Path | FrameStream, hz: int, frequency: int | None, cursor: int):
        self.path = path
        self.cadence = Cadence(hz, frequency, "accumulator", "frame_hz")
        self.cursor = cursor
        self.number = 0
        self.pending = None
        self.events = []
        self.event_count = 0

    def delivered(self, event: Event) -> None:
        self.events.append(
            {
                "step": event.due_step,
                "kind": ("external", "measurement", "message")[event.stage],
                "source_uid": event.source_uid,
                "recipient": event.recipient,
                "sequence": event.sequence,
            }
        )

    def _frame(self, world: World) -> dict:
        entities = []
        for uid, item in world._entities.items():
            name = type(item).__name__
            pool = item._pool
            row = pool.row(uid)
            fields = {
                key: pool.columns[key][row].tolist() for key in self.scene["types"][name]["fields"]
            }
            entities.append({"uid": uid, "type": name, "fields": fields})
        groups = {
            name: world.groups.members(name) for name in (*world._types, *world.groups._named)
        }
        actions = [_action(candidate) for candidate in world.active_actions]
        return {
            "number": self.number,
            "step": world.clock.k,
            "time_s": world.clock.time_s,
            "history_through": world.clock.k,
            "entities": entities,
            "sensors": _sensors(world),
            "groups": groups,
            "actions": actions,
            "metrics": {
                "entities": len(entities),
                "active_actions": len(actions),
                "events": self.event_count,
                "logs_dropped": world.journal.dropped,
                "logs_truncated": world.journal.truncated,
            },
        }

    def boundary(self, world: World, *, final: bool = False) -> None:
        k = world.clock.k
        for result in world.action_results:
            self.events.append(
                {
                    "step": k,
                    "kind": "action",
                    "reason": result.reason,
                    "action": _action(result.candidate),
                }
            )
        self.event_count += len(self.events)
        # Системы следующего шага могут изменить поля ещё до отказа Compute.
        # Держим только последнюю публичную проекцию, без памяти программ и backend.
        self.pending = None
        frame = self._frame(world)
        if isinstance(self.path, FrameStream):
            frame["finished"] = world._finished
            if world._profile is not None:
                frame["profile"] = world._profile._report(world)
        publish = self.cadence.due(k, world.clock.physics_hz) or final
        self.writer.append(
            frame if publish else None, self.events, world.journal.public_since(self.cursor)
        )
        self.cursor = world.journal.cursor
        self.events.clear()
        if publish:
            self.number += 1
        else:
            self.pending = frame

    def export_state(self) -> dict:
        return {
            "frequency": self.cadence.frequency,
            "accumulator": self.cadence.accumulator,
            "number": self.number,
            "published": self.pending is None,
            "event_count": self.event_count,
        }

    def resume(self, world: World, state: dict | None, *, final: bool) -> None:
        """Открыть новый сегмент без повторной доставки событий и логов границы K."""
        self.cursor = world.journal.cursor
        self.cadence.accumulator = world.clock.k * self.cadence.frequency % world.clock.physics_hz
        if state is not None:
            self.event_count = state["event_count"]
            if self.cadence.frequency == state["frequency"]:
                self.cadence.accumulator = state["accumulator"]
                self.number = state["number"] - int(state["published"])
                if not state["published"] and not final:
                    self.pending = self._frame(world)
                    return
        self.writer.append(self._frame(world), (), ())
        self.number += 1

    @contextmanager
    def session(self, world: World, models: Mapping[str, str | dict]) -> Iterator[None]:
        self.scene = _scene(world, models)
        if isinstance(self.path, FrameStream):
            self.path.scene = self.scene
            output = nullcontext(self.path)
        else:
            output = ReplayWriter(self.path, self.scene)
        with output as self.writer:
            try:
                yield
            except BaseException:
                if self.pending is not None:
                    self.writer.append(self.pending, (), ())
                raise
            else:
                self.writer.append(None, (), world.journal.public_since(self.cursor))
