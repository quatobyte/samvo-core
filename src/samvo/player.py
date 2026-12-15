"""Локальная память и намерения одной программы. Ссылок на World нет."""

from abc import ABC, abstractmethod

from .commands import ActionResult, Intent, Observation, Packet, Value
from .communication import Message, Send
from .sensors import Measurement


class _Controller(ABC):
    observation: Observation

    def command(self, uid: int, name: str, *args: Value) -> None:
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
        return Packet(observation.header, tuple(self._intents), messages=tuple(self._messages))


class AgentController(_Controller):
    @property
    def uid(self) -> int:
        return self.observation.targets[0].uid

    def send(self, mode: str, payload: bytes, **address) -> None:
        self._messages.append(Send(mode, payload, len(self._messages), **address))


class GroupController(_Controller):
    """Один экземпляр для группы, включая группу точного класса."""


class TeamController(_Controller):
    """Один экземпляр для явно перечисленных UID команды."""
