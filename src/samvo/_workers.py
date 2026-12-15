"""Статические пулы участников. В полёте не больше одной активации на процесс."""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from . import _values
from ._memory import peak_bytes
from ._worker import CONTROLLERS, STATE_LIMIT, Binding, StateRequest, decode, serve
from .commands import Observation, Packet
from .communication import Communication
from .records.journal import Journal
from .runtime import ProgramError, Runtime
from .scheduling import Clock

if TYPE_CHECKING:
    from .programs import Program


_BINDING_FIELDS = {
    "participant",
    "worker",
    "mode",
    "source",
    "file",
    "uid",
    "limit",
    "seed",
    "group",
    "public_logs",
    "instance",
}


def _index(value: object) -> bool:
    return type(value) is int and value >= 0


def _binding(record: dict, sources: dict) -> Binding:
    if type(record) is not dict or record.keys() != _BINDING_FIELDS:
        raise ValueError("Неверные поля назначения программы")
    mode, source = record["mode"], record["source"]
    uid, group = record["uid"], record["group"]
    if (
        type(mode) is not str
        or mode not in CONTROLLERS
        or type(source) is not str
        or type(record["file"]) is not bool
        or not _index(record["limit"])
        or not _index(record["seed"])
        or type(record["public_logs"]) is not bool
        or (uid is not None) != (mode == "agent")
        or (uid is not None and (not _index(uid) or uid == 0))
        or (group is not None) != (mode == "group")
        or (group is not None and type(group) is not str)
        or (record["instance"] is not None and type(record["instance"]) is not dict)
    ):
        raise ValueError("Неверные данные назначения программы")
    digest = None
    if record["file"]:
        if source not in sources:
            raise ValueError(f"Неизвестный файл программы: {source}")
        digest = sources[source]
        source = Path(source)
    elif source not in CONTROLLERS[mode][1]:
        raise ValueError(f"Недоступная фикстура {mode}: {source}")
    return Binding(
        mode, source, uid, record["limit"], record["seed"], group, record["public_logs"], digest
    )


class _Slot:
    def __init__(self, participant: str, index: int, runtime: Runtime, clock: Clock):
        self.participant = participant
        self.index = index
        self.runtime = runtime
        self.clock = clock
        self.removed: list[int] = []
        self.queue: deque[tuple[Binding, Observation]] = deque()
        self.checkpoint: tuple[Binding, int] | None = None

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

    def current(self) -> tuple[Binding, int] | None:
        if self.queue:
            binding, obs = self.queue[0]
            return binding, obs.header.assignment_id
        return self.checkpoint

    def error(self, reason: str, detail: str) -> ProgramError:
        step = self.clock.k
        current = self.current()
        if current and reason != "memory_bytes":
            binding, key = current
            detail = f"{binding.source}, UID={binding.uid}, assignment={key}, step={step}\n{detail}"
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

    def state(self, key: int, binding: Binding, restore: dict | None = None) -> dict | None:
        data = None if restore is None else _values.dumps(restore, max_bytes=STATE_LIMIT)
        self.checkpoint = binding, key
        self.deadline = monotonic() + self.runtime.timeout_s
        try:
            self.pipe.send(((), binding, StateRequest(key, data)))
            while not self.pipe.poll(max(0, min(0.02, self.deadline - monotonic()))):
                self.check_memory()
                self.check_deadline()
            response = self.pipe.recv_bytes(STATE_LIMIT)
            self.check_memory()
            self.check_deadline()
            packet = _values.loads(response)
        except (EOFError, OSError, TypeError, ValueError) as exc:
            raise self.error("checkpoint", str(exc)) from exc
        if type(packet) is not tuple or len(packet) != 2:
            raise self.error("checkpoint", "Неверный ответ воркера")
        reply, state = packet
        if (
            reply is None
            and type(state) is tuple
            and len(state) == 2
            and all(type(field) is str for field in state)
        ):
            raise self.error(*state)
        if (
            type(reply) is not int
            or reply != key
            or (state is not None and type(state) is not dict)
        ):
            raise self.error("checkpoint", "Неверное состояние назначения")
        self.checkpoint = None
        return state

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
        self.sources: dict[str, str] = {}
        self._running = False
        self._fresh = False

    def _digest(self, path: Path) -> str:
        if self.runtime.trust != "trusted":
            raise ValueError("Для файла программы нужен явный профиль trusted")
        if path.suffix != ".py" or not path.is_file():
            raise ValueError(f"Нет файла программы Python: {path}")
        try:
            return sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ValueError(f"Ошибка чтения программы: {path}") from exc

    def _verify_sources(self, sources: dict) -> None:
        if type(sources) is not dict or not self.sources.items() <= sources.items():
            raise ValueError("Изменены источники программ")
        for path, digest in sources.items():
            if type(path) is not str or self._digest(Path(path)) != digest:
                raise ValueError(f"Изменён код программы: {path}")

    def declare(self, participant: str, mode: str, source: str | Path) -> None:
        if isinstance(source, Path):
            digest = self._digest(source)
            if self.sources.setdefault(str(source.resolve()), digest) != digest:
                raise ValueError(f"Изменён код программы: {source}")
        elif type(source) is not str or source not in CONTROLLERS[mode][1]:
            raise ValueError(f"Недоступная фикстура {mode}: {source}")
        self.add_participant(participant)

    def add_participant(self, name: str) -> None:
        if type(name) is not str or not name.strip():
            raise ValueError("participant: нужно непустое имя участника")
        if name not in self.pools:
            self.pools[name] = [
                _Slot(name, index, self.runtime, self.clock)
                for index in range(self.runtime.workers)
            ]
            self._next[name] = 0

    def bind(self, key: int, program: Program, uid: int | None, seed: int) -> None:
        participant = program.participant
        pool = self.pools[participant]
        index = self._next[participant]
        self._next[participant] = (index + 1) % len(pool)
        group = program.scope if program.mode == "group" else None
        source = program.fixture
        digest = None
        if isinstance(source, Path):
            source = source.resolve()
            digest = self.sources.get(str(source))
            if digest is None:
                raise ValueError(f"Неизвестный файл программы: {source}")
        binding = Binding(
            program.mode, source, uid, program.limit, seed, group, program.public_logs, digest
        )
        self._bindings[key] = pool[index], binding

    def discard(self, key: int) -> None:
        slot, _ = self._bindings.pop(key)
        slot.removed.append(key)

    def export_state(self) -> dict:
        if not self._running or any(
            slot.current() for pool in self.pools.values() for slot in pool
        ):
            raise ValueError("Для сохранения нужна сессия без обмена в полёте")
        self._verify_sources(self.sources)
        self._exchange((), {})  # Включая удаления на последнем Commit без новых активаций.
        bindings = {}
        for key, (slot, binding) in self._bindings.items():
            bindings[key] = {
                "participant": slot.participant,
                "worker": slot.index,
                "mode": binding.mode,
                "source": str(binding.source),
                "file": isinstance(binding.source, Path),
                "uid": binding.uid,
                "limit": binding.limit,
                "seed": binding.seed,
                "group": binding.group,
                "public_logs": binding.public_logs,
                "instance": slot.state(key, binding),
            }
        return {
            "participants": list(self.pools),
            "workers": self.runtime.workers,
            "sources": self.sources.copy(),
            "next": self._next.copy(),
            "bindings": bindings,
        }

    def import_state(self, state: dict) -> None:
        if not self._running or not self._fresh:
            raise ValueError("Для восстановления нужна новая сессия воркеров")
        if type(state) is not dict or state.keys() != {
            "participants",
            "workers",
            "sources",
            "next",
            "bindings",
        }:
            raise ValueError("Неверная схема пулов программ")
        count = state["workers"]
        indices = state["next"]
        if (
            type(count) is not int
            or count != self.runtime.workers
            or state["participants"] != list(self.pools)
            or type(indices) is not dict
            or indices.keys() != self.pools.keys()
            or any(not _index(i) or i >= count for i in indices.values())
            or type(state["bindings"]) is not dict
        ):
            raise ValueError("Несовместимые пулы программ")
        self._verify_sources(state["sources"])
        bindings = {}
        for key, record in state["bindings"].items():
            binding = _binding(record, state["sources"])
            participant, index = record["participant"], record["worker"]
            if (
                not _index(key)
                or type(participant) is not str
                or participant not in self.pools
                or not _index(index)
                or index >= count
            ):
                raise ValueError(f"Неверное размещение назначения {key}")
            bindings[key] = self.pools[participant][index], binding
        self._fresh = False
        self._exchange((), {})
        for key, (slot, binding) in bindings.items():
            instance = state["bindings"][key]["instance"]
            if instance is not None:
                slot.state(key, binding, instance)
        self.sources = state["sources"].copy()
        self._bindings = bindings
        self._next = indices.copy()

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
            self._running = self._fresh = True
            yield
        except ProgramError as error:
            slot = self.pools[error.participant][error.worker]
            context = {}
            current = slot.current()
            if current and error.reason != "memory_bytes":
                binding, key = current
                context = {"uid": binding.uid, "group": binding.group, "assignment_id": key}
            phase = "compute" if slot.queue else "initialize"
            self.journal.emit(
                error.step,
                "checkpoint" if slot.checkpoint else phase,
                "runtime",
                "ERROR",
                str(error),
                participant=slot.participant,
                worker=slot.index,
                **context,
            )
            raise
        finally:
            self._running = False
            for slot in started:
                slot.pipe.close()
                if slot.current() and slot.process.is_alive():
                    slot.process.kill()
            for slot in started:
                process = slot.process
                process.join(timeout=0.2)
                if process.is_alive():
                    process.kill()
                    process.join()
                process.close()

    def __call__(self, observations: tuple[Observation, ...]) -> tuple[Packet, ...]:
        self._fresh = False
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
