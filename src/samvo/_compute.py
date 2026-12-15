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
    observe,
)
from .communication import Message, Send, route
from .events import MESSAGE, Event, delay_steps
from .scheduling import Cadence
from .sensors import Measurement

if TYPE_CHECKING:
    from .core import World

Channel = tuple[int, str]


def _index(value: int) -> bool:
    return type(value) is int and 0 <= value < 2**63


@dataclass(frozen=True, slots=True)
class _Dispatch:
    assignment: Assignment
    message: Message
    recipients: tuple[int, ...]


@dataclass
class _Plan:
    active: dict[Channel, Candidate]
    results: list[ActionResult]
    writes: dict
    outgoing: list[_Dispatch]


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
        self._cadences = {}
        self._listeners = defaultdict(list)
        self._inbox = defaultdict(list)
        self._delay = max(1, delay_steps(world.communication.delay, world.clock.physics_hz))
        for assignment in assignments:
            self.register(world, assignment)
        self.assignments = dict(sorted(self.assignments.items()))
        self.active: dict[Channel, Candidate] = {}
        self.results: tuple[ActionResult, ...] = ()

    def _cadence(self, world: World, assignment: Assignment) -> Cadence:
        key = assignment.assignment_id
        if not _index(key) or key in self.assignments:
            raise ValueError("Неверный или повторный ID назначения")
        if type(assignment.priority) is not int or not _index(assignment.limit):
            raise ValueError("Неверный приоритет или лимит назначения")
        hz = world.clock.physics_hz
        cadence = Cadence(hz, assignment.frequency, assignment.scheduling, f"Assignment {key}")
        # Новое назначение на Commit k начинает с общей фазы расписания на k+1.
        if cadence.period is None:
            cadence.accumulator = world.clock.k * cadence.frequency % hz
        return cadence

    def _check_names(self, kind, names, target) -> None:
        if isinstance(names, str):
            raise TypeError("Права UID задаются коллекцией имён команд")
        for name in names:
            if name not in self.actions or not issubclass(kind, self.actions[name].target_type):
                raise ValueError(f"Команда {name} недоступна для {target}")

    def register(self, world: World, assignment: Assignment) -> None:
        key = assignment.assignment_id
        cadence = self._cadence(world, assignment)
        if assignment.group is not None:
            world.groups.members(assignment.group)
        rights = {}
        for uid, names in sorted(assignment.rights.items()):
            self._check_names(type(world.get(uid)), names, f"UID {uid}")
            rights[uid] = frozenset(names)
        if assignment.owner_uid is not None:
            world.get(assignment.owner_uid)
            self._listeners[assignment.owner_uid].append(key)
        self._cadences[key] = cadence
        self.assignments[key] = replace(assignment, rights=rights)

    def deliver(self, event: Event) -> None:
        for key in self._listeners.get(event.recipient, ()):
            self._inbox[key].append(event.payload)

    def remove(self, uid: int) -> None:
        for key in self._listeners.pop(uid, ()):
            del self.assignments[key], self._cadences[key]
            self._inbox.pop(key, None)

    @staticmethod
    def _in_scope(world: World, assignment: Assignment, uid: int) -> bool:
        return uid in world._entities and (
            assignment.group is None or world.groups.contains(assignment.group, uid)
        )

    def _snapshot(self, world: World) -> tuple[Observation, ...]:
        observations = []
        for key, assignment in self.assignments.items():
            if not self._cadences[key].due(world.clock.k, world.clock.physics_hz):
                continue
            if world._profile is not None and assignment.owner_uid is not None:
                world._profile._totals.activations += 1
            visible = tuple(
                observe(world, uid)
                for uid in assignment.rights
                if self._in_scope(world, assignment, uid)
            )
            events = tuple(self._inbox.pop(key, ()))
            observations.append(
                Observation(
                    Header(self.run_id, world.clock.k, key),
                    visible,
                    tuple(e for e in events if isinstance(e, ActionResult)),
                    tuple(e for e in events if isinstance(e, Measurement)),
                    tuple(e for e in events if isinstance(e, Message)),
                    events,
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
        if name not in assignment.rights.get(uid, ()) or not self._in_scope(world, assignment, uid):
            raise ValueError(f"Нет прав на команду {name} для UID {uid}")
        action = self.actions[name]
        if len(intent.args) != len(action.args):
            raise ValueError(f"{name}: неверное число аргументов")
        for spec, value in zip(action.args, intent.args, strict=True):
            spec.check(value)

    def _collect(self, world: World) -> tuple[list[Candidate], list[_Dispatch]]:
        observations = self._snapshot(world)
        expected = {obs.header.assignment_id: obs.header for obs in observations}
        counts = {}
        received = defaultdict(set)
        sequences = defaultdict(set)
        sent = defaultdict(set)
        candidates = []
        outgoing = []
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
                or not packet.part
                < packet.parts
                <= max(
                    1, assignment.limit, world.communication.limit if assignment.owner_uid else 0
                )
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
            if type(packet.messages) is not tuple:
                raise ValueError("Неверный формат сообщений")
            if packet.messages:
                sender = assignment.owner_uid
                if (
                    sender is None
                    or len(sent[key]) + len(packet.messages) > world.communication.limit
                ):
                    raise ValueError("Нет отправителя или превышен лимит сообщений")
                for request in packet.messages:
                    if (
                        type(request) is not Send
                        or not _index(request.local_seq)
                        or request.local_seq in sent[key]
                    ):
                        raise ValueError("Неверная отправка или повторный local_seq сообщения")
                    sent[key].add(request.local_seq)
                    recipients = route(world, sender, request)
                    if recipients:
                        message = Message(sender, header.step, request.payload, request.local_seq)
                        outgoing.append(_Dispatch(assignment, message, recipients))
        if any(len(received[key]) != counts.get(key) for key in expected):
            raise ValueError("Получены не все пакеты шага")
        return candidates, outgoing

    def _removed(self, world: World, candidate: Candidate) -> str | None:
        if self.assignments[candidate.assignment_id].owner_uid in world._deaths:
            return "owner_removed"
        if candidate.intent.target_uid in world._deaths:
            return "target_removed"
        assignment = self.assignments[candidate.assignment_id]
        if not self._in_scope(world, assignment, candidate.intent.target_uid):
            return "scope_lost"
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
        incoming, outgoing = self._collect(world)
        plan = _Plan(self.active.copy(), [], {}, outgoing)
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
        for result in self.results:
            key = result.candidate.assignment_id
            if key in self.assignments:
                self._inbox[key].append(result)

        # Порядок частей пакета не влияет ни на очередь, ни на выборку потерь.
        plan.outgoing.sort(key=lambda d: (d.assignment.assignment_id, d.message.local_seq))
        loss = world.communication.loss
        for dispatch in plan.outgoing:
            assignment, message = dispatch.assignment, dispatch.message
            sender = message.sender_uid
            for uid in dispatch.recipients:
                if uid not in self._listeners:
                    continue
                if (
                    loss
                    and world.rng_for("link", sender, uid, assignment.assignment_id).random() < loss
                ):
                    continue
                world._events.push(
                    message.step + self._delay, MESSAGE, assignment.priority, sender, uid, message
                )
