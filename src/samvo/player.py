"""Локальная память и намерения одной программы. Ссылок на World нет."""

from abc import ABC, abstractmethod

from numpy.random import Generator

from .commands import ActionResult, Intent, Observation, Packet, Value
from .communication import Communication, Message, Send
from .records.capture import Capture
from .runtime import _Exceeded
from .sensors import Measurement


class _Controller(ABC):
    observation: Observation
    rng: Generator
    _command_limit: int
    _communication: Communication
    _output: Capture

    def log(self, text: str, *, level: str = "INFO") -> None:
        """Записать сообщение. Доступ к реплею задаёт модуль, а не программа."""
        self._output.log(text, level)

    def _check(self, reason: str, limit: int, actual: int) -> None:
        if actual > limit:
            self._failure = _Exceeded(reason, limit, actual)
            raise self._failure

    def command(self, uid: int, name: str, *args: Value) -> None:
        self._check("commands", self._command_limit, len(self._intents) + 1)
        self._intents.append(Intent(uid, name, args, len(self._intents)))

    @abstractmethod
    def on_tick(self) -> None:
        """Принять решение после всех событий активации."""

    def _handle(self, name: str, *args) -> None:
        handler = getattr(self, name, None)
        if handler is not None:
            handler(*args)

    def _activate(self, observation: Observation, *, first: bool) -> Packet:
        self.observation = observation
        self._failure: _Exceeded | None = None
        self._intents: list[Intent] = []
        self._messages: list[Send] = []
        if first:
            self._handle("on_start")
        for event in observation.events:
            if isinstance(event, ActionResult):
                self._handle("on_result", event)
            elif isinstance(event, Message):
                self._handle("on_message", event)
            elif isinstance(event, Measurement):
                self._handle("on_measurement", event)
                if event.contact:
                    for reading in event.readings:
                        self._handle("on_collision", reading)
        self.on_tick()
        if self._failure is not None:
            raise self._failure
        return Packet(observation.header, tuple(self._intents), messages=tuple(self._messages))


class AgentController(_Controller):
    @property
    def uid(self) -> int:
        return self.observation.targets[0].uid

    def send(self, mode: str, payload: bytes, **address) -> None:
        self._check("messages", self._communication.limit, len(self._messages) + 1)
        self._check("message_bytes", self._communication.max_bytes, len(payload))
        self._messages.append(Send(mode, payload, len(self._messages), **address))


class GroupController(_Controller):
    """Один экземпляр для группы, включая группу точного класса."""


class TeamController(_Controller):
    """Один экземпляр для явно перечисленных UID команды."""
