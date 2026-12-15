"""Один процесс на сессию. Обратно в ядро идут только данные JSON, не pickle."""

from __future__ import annotations

import json
import runpy
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from multiprocessing import get_context
from multiprocessing.connection import Connection

from .commands import Header, Intent, Observation, Packet
from .communication import Send
from .player import AgentController, GroupController, TeamController

_CONTROLLERS = {
    "agent": (AgentController, {"Counter", "Probe", "Publisher", "Recorder", "Failing"}),
    "group": (GroupController, {"GroupCounter", "Trespass"}),
    "team": (TeamController, {"TeamSize"}),
}


class ProgramError(RuntimeError):
    """Воркер не смог завершить обмен. Повторять активацию нельзя."""


def _encode(packet: Packet) -> tuple:
    header = packet.header
    return (
        (header.run_id, header.step, header.assignment_id, header.version),
        [(i.target_uid, i.action_id, i.args, i.local_seq) for i in packet.intents],
        [
            (m.mode, m.payload.hex(), m.local_seq, m.target_uid, m.groups, m.radius)
            for m in packet.messages
        ],
    )


def _decode(data: list) -> Packet:
    header, intents, messages = data
    return Packet(
        Header(*header),
        tuple(
            Intent(uid, name, tuple(tuple(a) if isinstance(a, list) else a for a in args), seq)
            for uid, name, args, seq in intents
        ),
        messages=tuple(
            Send(mode, bytes.fromhex(payload), seq, target_uid=uid, groups=tuple(groups), radius=r)
            for mode, payload, seq, uid, groups, r in messages
        ),
    )


def _serve(pipe: Connection) -> None:
    instances = {}
    with pipe:
        while True:
            try:
                # Только доверенная сессия отправляет Observation и идентификаторы.
                removed, batch = pipe.recv()
            except EOFError:
                return
            for key in removed:
                instances.pop(key, None)
            replies = []
            try:
                for binding, observation in batch:
                    mode, fixture, uid = binding
                    header = observation.header
                    key = header.assignment_id
                    first = key not in instances
                    if first:
                        # Один исходник, но независимые globals и классы для каждого назначения.
                        kind = runpy.run_module("samvo._fixtures")[fixture]
                        if not issubclass(kind, _CONTROLLERS[mode][0]):
                            raise TypeError(f"Неверный тип контроллера {fixture}")
                        instances[key] = kind()
                    packet = instances[key]._activate(observation, first=first)
                    replies.append(_encode(packet))
                response = json.dumps({"packets": replies}, allow_nan=False).encode()
            except BaseException:
                error = (
                    f"{fixture}, UID={uid}, assignment={key}, step={header.step}\n"
                    f"{traceback.format_exc()}"
                )
                pipe.send_bytes(json.dumps({"error": error}).encode())
                return
            pipe.send_bytes(response)


class Worker:
    def __init__(self) -> None:
        self.bindings: dict[int, tuple[str, str, int | None]] = {}
        self._removed: list[int] = []

    @staticmethod
    def check_fixture(mode: str, fixture: str) -> None:
        if type(fixture) is not str or fixture not in _CONTROLLERS[mode][1]:
            raise ValueError(f"Недоступная фикстура {mode}: {fixture}")

    def discard(self, key: int) -> None:
        del self.bindings[key]
        self._removed.append(key)

    @contextmanager
    def session(self) -> Iterator[None]:
        context = get_context("spawn")
        self._pipe, child = context.Pipe()
        process = context.Process(target=_serve, args=(child,), name="samvo-worker")
        with self._pipe, child:
            process.start()
            child.close()
            try:
                yield
            finally:
                # EOF завершает цикл и при ошибке систем, валидации или backend.
                self._pipe.close()
                process.join()
                process.close()

    def __call__(self, observations: tuple[Observation, ...]) -> tuple[Packet, ...]:
        if not observations and not self._removed:
            return ()
        batch = [(self.bindings[o.header.assignment_id], o) for o in observations]
        try:
            self._pipe.send((self._removed, batch))
            self._removed.clear()
            response = json.loads(self._pipe.recv_bytes())
        except (EOFError, OSError) as exc:
            raise ProgramError("Оборван обмен с воркером") from exc
        if "error" in response:
            raise ProgramError(response["error"])
        return tuple(_decode(data) for data in response["packets"])
