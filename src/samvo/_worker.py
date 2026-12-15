"""Дочерняя сторона обмена. В ядро идут только данные JSON, не pickle."""

from __future__ import annotations

import builtins
import json
import runpy
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from hashlib import sha256
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace

from numpy.random import default_rng

from . import _values
from ._program_state import ProgramState
from .commands import Header, Intent, Observation, Packet
from .communication import Communication, Send
from .player import AgentController, GroupController, TeamController, _Controller
from .records.capture import Capture
from .runtime import _Exceeded

STATE_LIMIT = 1024**2
CONTROLLERS = {
    "agent": (AgentController, {"Counter", "Probe", "Publisher", "Recorder", "Failing"}),
    "group": (GroupController, {"GroupCounter", "Trespass"}),
    "team": (TeamController, {"TeamSize"}),
}


@dataclass(frozen=True, slots=True)
class Binding:
    mode: str
    source: str | Path
    uid: int | None
    limit: int
    seed: int
    group: str | None
    public_logs: bool
    digest: str | None


@dataclass(frozen=True, slots=True)
class StateRequest:
    key: int
    restore: bytes | None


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


def decode(data: list) -> Packet:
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


def _load(
    binding: Binding, communication: Communication, state: dict | None = None
) -> ProgramState:
    base = CONTROLLERS[binding.mode][0]
    source = binding.source
    if isinstance(source, Path):
        # Не делим модули, globals и атрибуты классов между назначениями.
        # Ограничение API доверенного кода, не защита от обхода средствами Python.
        local_base = type(base.__name__, (base,), {})
        api = SimpleNamespace(**{base.__name__: local_base})

        def import_player(name, globals=None, locals=None, fromlist=(), level=0):
            if level or name != "samvo.player" or fromlist != (base.__name__,):
                raise ImportError(f"Разрешён только from samvo.player import {base.__name__}")
            return api

        namespace = {
            "__name__": "__program__",
            "__builtins__": dict(vars(builtins), __import__=import_player),
        }
        data = source.read_bytes()
        if sha256(data).hexdigest() != binding.digest:
            raise ValueError(f"Изменён код программы: {source}")
        exec(compile(data, str(source), "exec", dont_inherit=True), namespace)
        kind = namespace["Behavior"]
    else:
        namespace = runpy.run_module("samvo._fixtures")
        kind = namespace[source]
    if not issubclass(kind, base):
        raise TypeError(f"Неверный тип контроллера {source}")
    program = ProgramState(namespace, kind, base, fixture=isinstance(source, str))
    instance = kind() if state is None else object.__new__(kind)
    program.instance = instance
    assign = setattr if state is None else object.__setattr__
    assign(instance, "rng", default_rng(binding.seed))
    assign(instance, "_command_limit", binding.limit)
    assign(instance, "_communication", communication)
    if state is not None:
        program.restore(state)
    return program


def _activate(instance: _Controller, obs: Observation, first: bool, limit: int) -> Packet:
    # Учитываем только кадры исходника программы, в том числе вложенные вызовы.
    namespace = instance.on_tick.__globals__
    count = 0

    def trace(frame, event, arg):
        nonlocal count
        if event == "call":
            if frame.f_globals is not namespace:
                return None
            frame.f_trace_lines = False
            frame.f_trace_opcodes = True
        elif event == "opcode":
            count += 1
            if count > limit:
                raise _Exceeded("instructions", limit, count)
        return trace

    # В CPython 3.12 флаг нужен уже в момент установки трассировщика.
    sys._getframe().f_trace_opcodes = True
    sys.settrace(trace)
    try:
        packet = instance._activate(obs, first=first)
    finally:
        sys.settrace(None)
    if count > limit:  # Программа могла перехватить исключение трассировщика.
        raise _Exceeded("instructions", limit, count)
    return packet


def _checkpoint(
    instances: dict[int, ProgramState],
    request: StateRequest,
    binding: Binding,
    communication: Communication,
) -> bytes:
    key = request.key
    state = None
    if request.restore is not None:
        saved = _values.loads(request.restore)
        if type(saved) is not dict or key in instances:
            raise ValueError(f"Неверное состояние назначения {key}")
        instances[key] = _load(binding, communication, saved)
    elif key in instances:
        state = instances[key].export()
    return _values.dumps((key, state), max_bytes=STATE_LIMIT)


def serve(pipe: Connection, instructions: int, communication: Communication) -> None:
    instances = {}
    with pipe:
        pipe.send_bytes(b"ready")
        while True:
            try:
                # Только доверенная сессия отправляет запросы и идентификаторы.
                removed, binding, observation = pipe.recv()
            except EOFError:
                return
            for key in removed:
                instances.pop(key, None)
            if observation is None:
                pipe.send_bytes(b"null")
                continue
            output = Capture()
            if isinstance(observation, StateRequest):
                try:
                    with redirect_stdout(output.stdout), redirect_stderr(output.stderr):
                        data = _checkpoint(instances, observation, binding, communication)
                except BaseException as exc:
                    detail = traceback.format_exc()[-65536:].encode("utf-8", "backslashreplace")
                    data = _values.dumps((None, (type(exc).__name__, detail.decode())))
                pipe.send_bytes(data)
                continue
            try:
                with redirect_stdout(output.stdout), redirect_stderr(output.stderr):
                    key = observation.header.assignment_id
                    first = key not in instances
                    if first:
                        instances[key] = _load(binding, communication)
                    instance = instances[key].instance
                    instance._output = output
                    packet = _activate(instance, observation, first, instructions)
                    del instance._output
                    response = {"packet": _encode(packet), "logs": output.finish()}
                    data = json.dumps(response, allow_nan=False).encode()
            except BaseException as exc:
                reason = exc.reason if isinstance(exc, _Exceeded) else type(exc).__name__
                error = {
                    "error": reason,
                    "traceback": traceback.format_exc(),
                    "logs": output.finish(),
                }
                data = json.dumps(error).encode()
            pipe.send_bytes(data)
