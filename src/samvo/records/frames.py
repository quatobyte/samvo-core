"""Публичная проекция завершённых границ. Ни один блок не хранит объектов проекта."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

from ..scheduling import Cadence
from .replay import ReplayWriter

if TYPE_CHECKING:
    from ..commands import Candidate
    from ..core import World
    from ..events import Event


def _scene(world: World, models: Mapping[str, str]) -> dict:
    if models.keys() - world._types.keys():
        raise ValueError("Модель указана для неизвестного типа сцены")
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
        if "position" in fields and fields["position"]["shape"] in ((2,), (3,)):
            visual = {"primitive": "sphere", "resource": None}
        if name in models:
            uri = models[name]
            if visual is None or type(uri) is not str or not uri.strip():
                raise ValueError(f"Для модели {name} нужны публичная позиция и путь к ресурсу")
            resources[name] = {"uri": uri}
            visual["resource"] = name
        types[name] = {"fields": fields, "visual": visual}
    return {
        "physics_hz": world.clock.physics_hz,
        "dimensions": world.capabilities.dimensions,
        "resources": resources,
        "types": types,
    }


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


class Recording:
    def __init__(self, path: Path, hz: int, frequency: int | None, cursor: int):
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
    def session(self, world: World, models: Mapping[str, str]) -> Iterator[None]:
        self.scene = _scene(world, models)
        with ReplayWriter(self.path, self.scene) as self.writer:
            try:
                yield
            except BaseException:
                if self.pending is not None:
                    self.writer.append(self.pending, (), ())
                raise
            else:
                self.writer.append(None, (), world.journal.public_since(self.cursor))
