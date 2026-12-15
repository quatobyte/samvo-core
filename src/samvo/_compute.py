"""Один обмен на границе шага. До публикации меняются только локальные буферы."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
from uuid import uuid4

from .commands import (
    Action,
    ActionResult,
    Assignment,
    Candidate,
    ConflictResolver,
    Draft,
    Header,
    Intent,
    Observation,
    Packet,
    Source,
    Target,
)

if TYPE_CHECKING:
    from .core import World

Channel = tuple[int, str]


def _index(value: int) -> bool:
    return type(value) is int and 0 <= value < 2**63


def _observe(world: World, uid: int) -> Target:
    item = world.get(uid)
    fields = []
    for name, field in item._pool.fields.items():
        if field.visible:
            value = getattr(item, name)
            fields.append((name, tuple(value.tolist()) if field.default.ndim else value))
    return Target(uid, tuple(fields))


@dataclass
class _Plan:
    active: dict[Channel, Candidate]
    results: list[ActionResult]
    writes: dict


class Commands:
    def __init__(
        self,
        world: World,
        actions: Sequence[Action],
        assignments: Sequence[Assignment],
        source: Source,
        resolver: ConflictResolver | None,
    ) -> None:
        self.run_id = uuid4().hex
        self.source = source
        self.resolver = ConflictResolver() if resolver is None else resolver
        self.actions = {action.action_id: action for action in actions}
        if len(self.actions) != len(actions):
            raise ValueError("Повторное имя команды")
        self.assignments = {}
        for assignment in assignments:
            key = assignment.assignment_id
            if not _index(key) or key in self.assignments:
                raise ValueError("Неверный или повторный ID назначения")
            if type(assignment.priority) is not int or not _index(assignment.limit):
                raise ValueError("Неверный приоритет или лимит назначения")
            if assignment.owner_uid is not None:
                world.get(assignment.owner_uid)
            rights = {}
            for uid, names in assignment.rights.items():
                item = world.get(uid)
                if isinstance(names, str):
                    raise TypeError("Права UID задаются коллекцией имён команд")
                for name in names:
                    if name not in self.actions or not isinstance(
                        item, self.actions[name].target_type
                    ):
                        raise ValueError(f"Команда {name} недоступна для UID {uid}")
                rights[uid] = frozenset(names)
            self.assignments[key] = replace(assignment, rights=dict(sorted(rights.items())))
        self.assignments = dict(sorted(self.assignments.items()))
        self.active: dict[Channel, Candidate] = {}
        self.results: tuple[ActionResult, ...] = ()

    def _snapshot(self, world: World) -> tuple[Observation, ...]:
        feedback = defaultdict(list)
        for result in self.results:
            feedback[result.candidate.assignment_id].append(result)
        targets = {}
        observations = []
        for key, assignment in self.assignments.items():
            if assignment.owner_uid is not None and assignment.owner_uid not in world._entities:
                continue
            visible = []
            for uid in assignment.rights:
                if uid in world._entities:
                    if uid not in targets:
                        targets[uid] = _observe(world, uid)
                    visible.append(targets[uid])
            observations.append(
                Observation(
                    Header(self.run_id, world.clock.k, key), tuple(visible), tuple(feedback[key])
                )
            )
        return tuple(observations)

    def _validate(self, intent: Intent, assignment: Assignment, world: World) -> None:
        if (
            type(intent) is not Intent
            or not _index(intent.target_uid)
            or not _index(intent.local_seq)
            or type(intent.action_id) is not str
            or type(intent.args) is not tuple
        ):
            raise ValueError("Неверный формат намерения")
        uid, name = intent.target_uid, intent.action_id
        if uid not in world._entities or name not in assignment.rights.get(uid, ()):
            raise ValueError(f"Нет прав на команду {name} для UID {uid}")
        action = self.actions[name]
        if len(intent.args) != len(action.args):
            raise ValueError(f"{name}: неверное число аргументов")
        for spec, value in zip(action.args, intent.args, strict=True):
            spec.check(value)

    def _collect(self, world: World) -> list[Candidate]:
        observations = self._snapshot(world)
        expected = {obs.header.assignment_id: obs.header for obs in observations}
        counts = {}
        received = defaultdict(set)
        sequences = defaultdict(set)
        candidates = []
        for packet in self.source(observations):
            if type(packet) is not Packet or type(packet.header) is not Header:
                raise ValueError("Неверный формат пакета")
            header = packet.header
            key = header.assignment_id
            if (
                not _index(key)
                or not _index(header.step)
                or not _index(header.version)
                or type(header.run_id) is not str
                or header != expected.get(key)
            ):
                raise ValueError("Неверный запуск, шаг, назначение или версия пакета")
            assignment = self.assignments[key]
            if (
                not _index(packet.part)
                or not _index(packet.parts)
                or not packet.part < packet.parts <= max(1, assignment.limit)
                or counts.setdefault(key, packet.parts) != packet.parts
                or packet.part in received[key]
            ):
                raise ValueError("Неверная или повторная часть пакета")
            received[key].add(packet.part)
            if (
                type(packet.intents) is not tuple
                or len(packet.intents) + len(sequences[key]) > assignment.limit
            ):
                raise ValueError("Неверный формат или превышен лимит команд")
            for intent in packet.intents:
                self._validate(intent, assignment, world)
                if intent.local_seq in sequences[key]:
                    raise ValueError("Повторный local_seq")
                sequences[key].add(intent.local_seq)
                candidates.append(Candidate(key, assignment.priority, header.step, intent))
        if any(len(received[key]) != counts.get(key) for key in expected):
            raise ValueError("Получены не все пакеты шага")
        return candidates

    def _removed(self, world: World, candidate: Candidate) -> str | None:
        if self.assignments[candidate.assignment_id].owner_uid in world._deaths:
            return "owner_removed"
        if candidate.intent.target_uid in world._deaths:
            return "target_removed"
        return None

    def _select(self, options: tuple[Candidate, ...], active: Candidate | None) -> Candidate | None:
        chosen = self.resolver.resolve(options, active)
        if chosen is None or chosen is active:
            return active
        # Допустим только исходный, уже проверенный экземпляр этого канала.
        if not any(chosen is option for option in options) or (
            active is not None and chosen.priority > active.priority
        ):
            raise ValueError("ConflictResolver вернул недопустимую заявку")
        return chosen

    def _apply(self, world: World, plan: _Plan, key: Channel, candidate: Candidate) -> bool:
        intent = candidate.intent
        action = self.actions[intent.action_id]
        previous = plan.active.get(key)
        if action.cancel:
            if previous is not None:
                del plan.active[key]
                plan.results.append(ActionResult(previous, "cancelled"))
            else:
                plan.results.append(ActionResult(candidate, "rejected"))
            return True

        draft = Draft(world, plan.writes)
        status = action.handler(draft, intent.target_uid, *intent.args)
        if status == "rejected":
            plan.results.append(ActionResult(candidate, status))
            if previous is candidate:
                del plan.active[key]
            return False
        if status not in (None, "completed"):
            raise ValueError(f"{action.action_id}: неизвестный результат действия")
        plan.writes.update(draft._writes)
        if previous is not None and previous is not candidate:
            plan.results.append(ActionResult(previous, "replaced"))
        if action.persistent and status is None:
            plan.active[key] = candidate
        else:
            plan.active.pop(key, None)
            plan.results.append(ActionResult(candidate, "completed"))
        return True

    def plan(self, world: World) -> _Plan:
        incoming = self._collect(world)
        plan = _Plan(self.active.copy(), [], {})
        for key, active in self.active.items():
            if reason := self._removed(world, active):
                del plan.active[key]
                plan.results.append(ActionResult(active, reason))

        channels = defaultdict(list)
        for candidate in sorted(incoming, key=lambda c: c.order):
            if reason := self._removed(world, candidate):
                plan.results.append(ActionResult(candidate, reason))
                continue
            intent = candidate.intent
            channels[intent.target_uid, self.actions[intent.action_id].channel].append(candidate)

        selected = {key: goal for key, goal in plan.active.items() if key not in channels}
        for key, options in channels.items():
            chosen = self._select(tuple(options), plan.active.get(key))
            if chosen is not None:
                selected[key] = chosen
            for option in options:
                if option is not chosen:
                    plan.results.append(ActionResult(option, "rejected"))

        # Между UID общий ресурс распределяет обработчик через Draft.read/set.
        for key, chosen in sorted(selected.items(), key=lambda pair: (pair[1].order, pair[1].step)):
            if not self._apply(world, plan, key, chosen) and key in plan.active:
                self._apply(world, plan, key, plan.active[key])
        return plan

    def publish(self, world: World, plan: _Plan) -> None:
        for (uid, name), data in plan.writes.items():
            pool = world.get(uid)._pool
            pool.columns[name][pool.row(uid)] = data
        self.active = plan.active
        self.results = tuple(plan.results)
