"""Контракт доверенного адаптера и выбор единственного владельца шага."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..entities import Entity

if TYPE_CHECKING:
    from ..core import World


class ModelEntity(Entity):
    """Тип, который можно создавать только с поддерживающим его адаптером."""


@dataclass(frozen=True)
class Capabilities:
    model: type[ModelEntity] | None = None
    dimensions: int | None = None
    shapes: tuple[str, ...] = ()
    contacts: str | None = None
    physics_hz: int | None = None
    capacity: int | None = None

    def __post_init__(self) -> None:
        for name in ("physics_hz", "capacity"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} должен быть положительным целым числом")


class SimulationBackend(ABC):
    capabilities: Capabilities

    def validate_step(self, physics_hz: int) -> None:
        if type(physics_hz) is not int or physics_hz < 1:
            raise ValueError("physics_hz должен быть положительным целым числом")
        required = self.capabilities.physics_hz
        if required is not None and physics_hz != required:
            raise ValueError(f"Для backend требуется physics_hz={required}, получено {physics_hz}")

    def initialize(self, world: World) -> None:
        """Проверить итоговый мир и подготовить ресурсы до запуска систем."""
        return None

    @abstractmethod
    def step(self, world: World, dt: float) -> None:
        """Перевести мир на следующую границу времени, dt в секундах."""

    def shutdown(self, world: World) -> None:
        """Освободить ресурсы после завершения систем."""
        return None

    def checkpoint_config(self) -> dict:
        """Неизменяемые параметры адаптера. Поддержку объявляет конкретный класс."""
        raise ValueError(f"{type(self).__name__}: backend не поддерживает checkpoint")

    def export_state(self, world: World) -> dict:
        """Дополнительная память адаптера, если она не входит в поля мира."""
        return {}

    def import_state(self, world: World, state: dict) -> None:
        """Восстановить адаптер вместо initialize."""
        if state:
            raise ValueError("Backend не поддерживает это состояние")

    @contextmanager
    def session(self, world: World, *, state: dict | None = None) -> Iterator[None]:
        if state is None:
            self.initialize(world)
        else:
            self.import_state(world, state)
        try:
            yield
        except BaseException as failure:
            try:
                self.shutdown(world)
            except BaseException as error:
                failure.add_note(f"{type(self).__name__}.shutdown: {error!r}")
            raise
        else:
            self.shutdown(world)


class BackendRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, Callable[[dict], SimulationBackend]] = {}

    def register(self, name: str, factory: Callable[[dict], SimulationBackend]) -> None:
        if not name or name in self._factories:
            raise ValueError(f"Пустое или повторное имя backend: {name}")
        self._factories[name] = factory

    def create(self, name: str, config: dict, physics_hz: int) -> SimulationBackend:
        if name not in self._factories:
            raise ValueError(f"Неизвестный backend: {name}")
        backend = self._factories[name](config)
        backend.validate_step(physics_hz)
        return backend
