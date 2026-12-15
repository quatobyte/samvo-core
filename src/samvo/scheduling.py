"""Модельное время и статическое расписание доверенных систем."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from numpy.random import Generator

    from .core import World


class Clock:
    def __init__(self, physics_hz: int) -> None:
        if type(physics_hz) is not int or physics_hz < 1:
            raise ValueError("physics_hz должен быть положительным целым числом")
        self._physics_hz = physics_hz
        self._k = 0

    @property
    def physics_hz(self) -> int:
        return self._physics_hz

    @property
    def k(self) -> int:
        return self._k

    @property
    def time_s(self) -> float:
        return self._k / self._physics_hz

    def _advance(self) -> None:
        self._k += 1


class System(ABC):
    log: Callable[..., None]
    rng: Generator
    frequency: int
    priority: int | float = 100
    scheduling = "strict"

    def initialize(self, world: World) -> None:
        """Подготовить систему после создания мира, до первого интервала."""
        return None

    @abstractmethod
    def update(self, world: World, dt: float) -> None:
        """Обработать границу. dt — секунды с прошлого вызова, вначале ноль."""

    def shutdown(self, world: World) -> None:
        """Освободить ресурсы успешно подготовленной системы."""
        return None


class Cadence:
    def __init__(self, hz: int, frequency: int | None, scheduling: str, name: str = "Задача"):
        if frequency is None:
            frequency = hz
        if type(frequency) is not int or not 0 < frequency <= hz:
            raise ValueError(f"{name}: frequency должна быть целым числом от 1 до {hz}")
        if scheduling not in ("strict", "accumulator"):
            raise ValueError(f"{name}: неизвестный режим scheduling")
        if scheduling == "strict" and hz % frequency:
            raise ValueError(f"{name}: в режиме strict frequency должна делить {hz}")
        self.frequency = frequency
        self.period = hz // frequency if scheduling == "strict" else None
        self.accumulator = 0

    def due(self, k: int, hz: int) -> bool:
        if self.period is not None:
            return k % self.period == 0
        if k == 0:
            return True
        self.accumulator += self.frequency
        if self.accumulator < hz:
            return False
        self.accumulator -= hz
        return True


class _Task(Cadence):
    def __init__(self, registration_id: int, kind: type[System], hz: int, restore: bool) -> None:
        if not isinstance(kind, type) or not issubclass(kind, System):
            raise TypeError("В Module.systems ожидаются классы System")
        super().__init__(hz, getattr(kind, "frequency", hz), kind.scheduling, kind.__name__)
        priority = kind.priority
        if type(priority) is not int and not (type(priority) is float and isfinite(priority)):
            raise ValueError(f"{kind.__name__}: priority должен быть конечным числом")
        self.registration_id = registration_id
        self.priority = priority
        self.system = object.__new__(kind) if restore else kind()
        self.last_k: int | None = None


class Scheduler:
    def __init__(self, clock: Clock, systems: Sequence[type[System]], *, restore=False) -> None:
        if not isinstance(systems, Sequence):
            raise TypeError("Module.systems должна быть упорядоченной последовательностью")
        self._clock = clock
        self._tasks = [_Task(i, kind, clock.physics_hz, restore) for i, kind in enumerate(systems)]
        self._tasks.sort(key=lambda task: task.priority)

    @contextmanager
    def session(self, world: World, *, restore: bool = False) -> Iterator[None]:
        initialized = []
        failure = None
        try:
            for task in self._tasks:
                task.system.rng = world.rng_for("system", task.registration_id)
                task.system.log = world._logger(
                    f"{type(task.system).__name__}:{task.registration_id}"
                )
                if not restore:
                    task.system.initialize(world)
                initialized.append(task.system)
            yield
        except BaseException as error:
            failure = error

        world._phase = "shutdown"
        for system in reversed(initialized):
            try:
                system.shutdown(world)
            except BaseException as error:
                if failure is None:
                    failure = error
                else:
                    failure.add_note(f"{type(system).__name__}.shutdown: {error!r}")
        if failure is not None:
            raise failure

    def update(self, world: World) -> None:
        k = self._clock.k
        hz = self._clock.physics_hz
        for task in self._tasks:
            if task.due(k, hz):
                dt = 0.0 if task.last_k is None else (k - task.last_k) / hz
                task.system.update(world, dt)
                task.last_k = k

    def state(self) -> dict:
        """Снять независимое состояние расписания без экземпляров систем."""
        return {
            "k": self._clock.k,
            "physics_hz": self._clock.physics_hz,
            "tasks": [
                {
                    "registration_id": task.registration_id,
                    "priority": task.priority,
                    "frequency": task.frequency,
                    "scheduling": "strict" if task.period is not None else "accumulator",
                    "last_k": task.last_k,
                    "accumulator": task.accumulator,
                }
                for task in self._tasks
            ],
        }
