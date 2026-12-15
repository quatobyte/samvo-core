"""Статические пулы участников. В полёте не больше одной активации на процесс."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from ._memory import peak_bytes
from ._worker import CONTROLLERS, Binding, decode, serve
from .commands import Observation, Packet
from .communication import Communication
from .records.journal import Journal
from .runtime import ProgramError, Runtime
from .scheduling import Clock

if TYPE_CHECKING:
    from .programs import Program


class _Slot:
    def __init__(self, participant: str, index: int, runtime: Runtime, clock: Clock):
        self.participant = participant
        self.index = index
        self.runtime = runtime
        self.clock = clock
        self.removed: list[int] = []
        self.queue: deque[tuple[Binding, Observation]] = deque()

    def start(self, communication: Communication) -> None:
        context = get_context("spawn")
        self.pipe, child = context.Pipe()
        self.process = context.Process(
            target=serve,
            args=(child, self.runtime.instructions, communication),
            name=f"samvo-{self.participant}-{self.index}",
        )
        with child:
            try:
                self.process.start()
            except BaseException:
                self.pipe.close()
                raise

    def error(self, reason: str, detail: str) -> ProgramError:
        step = self.clock.k
        if self.queue and reason != "memory_bytes":
            binding, obs = self.queue[0]
            detail = (
                f"{binding.source}, UID={binding.uid}, assignment={obs.header.assignment_id}, "
                f"step={step}\n{detail}"
            )
        return ProgramError(reason, step, self.participant, self.index, detail)

    def check_memory(self) -> None:
        try:
            peak = peak_bytes(self.process)
        except OSError as exc:
            raise self.error("monitor", str(exc)) from exc
        if peak > self.runtime.memory_bytes:
            raise self.error("memory_bytes", f"peak={peak}, limit={self.runtime.memory_bytes}")

    def ready(self) -> None:
        try:
            if not self.pipe.poll(30) or self.pipe.recv_bytes() != b"ready":
                raise self.error("startup", "Нет подтверждения запуска за 30 с")
        except (EOFError, OSError) as exc:
            raise self.error("startup", str(exc)) from exc
        self.check_memory()

    def dispatch(self) -> None:
        binding, observation = self.queue[0] if self.queue else (None, None)
        self.deadline = monotonic() + self.runtime.timeout_s
        try:
            self.pipe.send((self.removed, binding, observation))
        except (EOFError, OSError) as exc:
            raise self.error("exchange", str(exc)) from exc
        self.removed.clear()

    def check_deadline(self) -> None:
        if monotonic() >= self.deadline:
            raise self.error("timeout_s", f"limit={self.runtime.timeout_s}")

    def receive(self, logs: dict[int, list]) -> Packet | None:
        try:
            response = json.loads(self.pipe.recv_bytes())
        except (EOFError, OSError, ValueError) as exc:
            raise self.error("exchange", str(exc)) from exc
        self.check_deadline()
        if not self.queue:
            return None
        if response["logs"]:
            logs[self.queue[0][1].header.assignment_id] = response["logs"]
        if "error" in response:
            raise self.error(response["error"], response["traceback"])
        packet = decode(response["packet"])
        if packet.header != self.queue[0][1].header:
            raise self.error("exchange", "Ответ чужого назначения или шага")
        self.queue.popleft()
        return packet


class Workers:
    def __init__(
        self, runtime: Runtime, clock: Clock, communication: Communication, journal: Journal
    ):
        self.journal = journal
        runtime.check_platform()
        self.runtime = runtime
        self.clock = clock
        self.communication = communication
        self.pools: dict[str, list[_Slot]] = {}
        self._next: dict[str, int] = {}
        self._bindings: dict[int, tuple[_Slot, Binding]] = {}

    def declare(self, participant: str, mode: str, source: str | Path) -> None:
        if type(participant) is not str or not participant.strip():
            raise ValueError("participant: нужно непустое имя участника")
        if isinstance(source, Path):
            if self.runtime.trust != "trusted":
                raise ValueError("Для файла программы нужен явный профиль trusted")
            if source.suffix != ".py" or not source.is_file():
                raise ValueError(f"Нет файла программы Python: {source}")
        elif type(source) is not str or source not in CONTROLLERS[mode][1]:
            raise ValueError(f"Недоступная фикстура {mode}: {source}")
        if participant not in self.pools:
            self.pools[participant] = [
                _Slot(participant, index, self.runtime, self.clock)
                for index in range(self.runtime.workers)
            ]
            self._next[participant] = 0

    def bind(self, key: int, program: Program, uid: int | None, seed: int) -> None:
        participant = program.participant
        pool = self.pools[participant]
        index = self._next[participant]
        self._next[participant] = (index + 1) % len(pool)
        group = program.scope if program.mode == "group" else None
        binding = Binding(
            program.mode, program.fixture, uid, program.limit, seed, group, program.public_logs
        )
        self._bindings[key] = pool[index], binding

    def discard(self, key: int) -> None:
        slot, _ = self._bindings.pop(key)
        slot.removed.append(key)

    @contextmanager
    def session(self) -> Iterator[None]:
        started = []
        try:
            for pool in self.pools.values():
                for slot in pool:
                    slot.start(self.communication)
                    started.append(slot)
            for slot in started:
                slot.ready()
            yield
        except ProgramError as error:
            slot = self.pools[error.participant][error.worker]
            context = {}
            if slot.queue and error.reason != "memory_bytes":
                binding, obs = slot.queue[0]
                context = {
                    "uid": binding.uid,
                    "group": binding.group,
                    "assignment_id": obs.header.assignment_id,
                }
            self.journal.emit(
                error.step,
                "compute" if slot.queue else "initialize",
                "runtime",
                "ERROR",
                str(error),
                participant=slot.participant,
                worker=slot.index,
                **context,
            )
            raise
        finally:
            for slot in started:
                slot.pipe.close()
                if slot.queue and slot.process.is_alive():
                    slot.process.kill()
            for slot in started:
                process = slot.process
                process.join(timeout=0.2)
                if process.is_alive():
                    process.kill()
                    process.join()
                process.close()

    def __call__(self, observations: tuple[Observation, ...]) -> tuple[Packet, ...]:
        # За один обмен в памяти ядра не более 64 буферов вывода активаций.
        if len(observations) <= 64:
            return self._batch(observations)
        return tuple(
            packet
            for i in range(0, len(observations), 64)
            for packet in self._batch(observations[i : i + 64])
        )

    def _batch(self, observations: tuple[Observation, ...]) -> tuple[Packet, ...]:
        logs = {}
        try:
            return self._exchange(observations, logs)
        finally:
            # Вывод на диск — вне тайм-аутов активных программ и в порядке назначений.
            for key in sorted(logs):
                slot, binding = self._bindings[key]
                for source, level, text, cut in logs[key]:
                    self.journal.emit(
                        self.clock.k,
                        "compute",
                        source,
                        level,
                        text,
                        uid=binding.uid,
                        group=binding.group,
                        participant=slot.participant,
                        worker=slot.index,
                        assignment_id=key,
                        truncated=cut,
                        public=binding.public_logs,
                    )

    def _exchange(self, observations: tuple[Observation, ...], logs: dict) -> tuple[Packet, ...]:
        for obs in observations:
            slot, binding = self._bindings[obs.header.assignment_id]
            slot.queue.append((binding, obs))
        pending = {}
        for pool in self.pools.values():
            for slot in pool:
                if slot.queue or slot.removed:
                    slot.dispatch()
                    pending[slot.pipe] = slot

        packets = {}
        while pending:
            deadline = min(slot.deadline for slot in pending.values())
            ready = wait(pending, max(0, min(0.02, deadline - monotonic())))
            for slot in pending.values():
                slot.check_memory()
                slot.check_deadline()
            for pipe in ready:
                slot = pending[pipe]
                packet = slot.receive(logs)
                if packet is not None:
                    packets[packet.header.assignment_id] = packet
                if slot.queue:
                    slot.dispatch()
                else:
                    del pending[pipe]
        return tuple(packets[obs.header.assignment_id] for obs in observations)
