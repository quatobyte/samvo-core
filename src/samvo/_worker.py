"""Дочерняя сторона обмена. В ядро идут только данные JSON, не pickle."""

from __future__ import annotations

import builtins
import json
import runpy
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace

from numpy.random import default_rng

from .commands import Header, Intent, Observation, Packet
from .communication import Communication, Send
from .player import AgentController, GroupController, TeamController, _Controller
from .records.capture import Capture
from .runtime import _Exceeded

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


def _load(binding: Binding, communication: Communication) -> _Controller:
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
        exec(compile(source.read_bytes(), str(source), "exec", dont_inherit=True), namespace)
        kind = namespace["Behavior"]
    else:
        kind = runpy.run_module("samvo._fixtures")[source]
    if not issubclass(kind, base):
        raise TypeError(f"Неверный тип контроллера {source}")
    instance = kind()
    instance.rng = default_rng(binding.seed)
    instance._command_limit = binding.limit
    instance._communication = communication
    return instance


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


def serve(pipe: Connection, instructions: int, communication: Communication) -> None:
    instances = {}
    with pipe:
        pipe.send_bytes(b"ready")
        while True:
            try:
                # Только доверенная сессия отправляет Observation и идентификаторы.
                removed, binding, observation = pipe.recv()
            except EOFError:
                return
            for key in removed:
                instances.pop(key, None)
            if observation is None:
                pipe.send_bytes(b"null")
                continue
            output = Capture()
            try:
                with redirect_stdout(output.stdout), redirect_stderr(output.stderr):
                    key = observation.header.assignment_id
                    first = key not in instances
                    if first:
                        instances[key] = _load(binding, communication)
                    instance = instances[key]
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
