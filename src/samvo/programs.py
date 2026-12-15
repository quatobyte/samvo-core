"""Назначения программ. Режимы, участников и права определяет доверенный модуль."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from ._compute import Commands
from ._workers import Workers
from .commands import Action, Assignment, ConflictResolver
from .entities import Entity
from .runtime import Runtime

if TYPE_CHECKING:
    from .core import World


@dataclass(frozen=True)
class Program:
    mode: str
    fixture: str | Path
    rights: Collection[str] | Mapping[int, Collection[str]]
    _: KW_ONLY
    participant: str = "default"
    public_logs: bool = False
    scope: int | type[Entity] | str | None = None
    priority: int = 100
    limit: int = 64
    frequency: int | None = None
    scheduling: str = "strict"


class Programs(Commands):
    def __init__(
        self,
        world: World,
        actions: Sequence[Action],
        programs: Sequence[Program],
        modes: frozenset[str],
        resolver: ConflictResolver | None,
        runtime: Runtime,
    ) -> None:
        self.worker = Workers(runtime, world.clock, world.communication, world.journal)
        super().__init__(world, actions, (), self.worker, resolver)
        self._classes = defaultdict(list)
        self._next_id = 0
        if not isinstance(programs, Sequence) or not programs:
            raise ValueError("Нужна упорядоченная последовательность назначений программ")
        for program in programs:
            if type(program.public_logs) is not bool:
                raise ValueError("public_logs должен быть логическим")
            if program.mode not in modes:
                raise ValueError(f"Режим управления не разрешён: {program.mode}")
            self.worker.declare(program.participant, program.mode, program.fixture)
            scope = program.scope
            if program.mode == "agent":
                if isinstance(program.rights, str | Mapping):
                    raise TypeError("Для agent требуется коллекция имён команд")
                program = replace(program, rights=frozenset(program.rights))
                if type(scope) is int:
                    self._bind(world, program, scope)
                elif isinstance(scope, type) and scope in world._pools:
                    # Проверить схему и расписание даже для пока пустого класса.
                    self._check_names(scope, program.rights, scope.__name__)
                    self._cadence(world, self._assignment(program, {}))
                    self._classes[scope].append(program)
                    for uid in world.groups.members(scope.__name__):
                        self._bind(world, program, uid)
                else:
                    raise ValueError("Для agent нужен UID или зарегистрированный класс")
            else:
                if not isinstance(program.rights, Mapping):
                    raise TypeError("Для group и team требуется таблица прав по UID")
                if program.mode == "group" and type(scope) is not str:
                    raise ValueError("Для group нужно имя группы")
                if program.mode == "team" and scope is not None:
                    raise ValueError("Для team область задаётся только таблицей прав")
                self._bind(world, program, None)

    def _assignment(self, program: Program, rights, uid: int | None = None) -> Assignment:
        return Assignment(
            self._next_id,
            rights,
            priority=program.priority,
            owner_uid=uid,
            limit=program.limit,
            frequency=program.frequency,
            scheduling=program.scheduling,
            group=program.scope if program.mode == "group" else None,
        )

    def _bind(self, world: World, program: Program, uid: int | None) -> None:
        rights = program.rights if uid is None else {uid: program.rights}
        self.register(world, self._assignment(program, rights, uid))
        seed = world._stream_seed("program", program.participant, uid or 0, self._next_id)
        self.worker.bind(self._next_id, program, uid, seed)
        self._next_id += 1

    def add_agent(self, world: World, item: Entity) -> None:
        for program in self._classes.get(type(item), ()):
            self._bind(world, program, item.uid)

    def remove(self, uid: int) -> None:
        for key in self._listeners.get(uid, ()):
            self.worker.discard(key)
        super().remove(uid)
