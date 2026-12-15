"""Стандартный профиль активных шагов процесса сессии, без CPU и памяти воркеров."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter_ns, process_time_ns
from typing import TYPE_CHECKING, TypedDict

from ._memory import peak_bytes
from .entities import Agent
from .events import MESSAGE, Event
from .programs import Programs

if TYPE_CHECKING:
    from .core import World


class _Metrics(TypedDict):
    steps: int
    time_s: float
    wall_s: float
    rtf: float | None
    mean_step_s: float | None
    cpu_s: float
    cpu_percent: float | None
    peak_memory_bytes: int
    activations: int
    activations_per_s: float | None
    entities: int
    agents: int
    messages: int
    events: int


METRICS = tuple(_Metrics.__annotations__)


@dataclass(slots=True)
class _Totals:
    steps: int = 0
    wall_ns: int = 0
    cpu_ns: int = 0
    peak_memory_bytes: int = 0
    activations: int = 0
    messages: int = 0
    events: int = 0


class Profile:
    """Окно — от начала обработки событий до продвижения часов каждого полного шага.

    step — последняя завершённая граница, даже если следующий шаг оборвался.
    execution — пулы, источники и лимиты после setup или восстановления.
    """

    def __init__(self, worker_limit: int | None = None) -> None:
        if worker_limit is not None and (type(worker_limit) is not int or worker_limit < 0):
            raise ValueError("worker_limit должен быть неотрицательным целым числом")
        self.worker_limit = worker_limit
        self._reset()

    def _reset(self) -> None:
        self.step = 0
        self.execution: dict = {}

    def _prepare(self, world: World, state: dict | None) -> None:
        self.step = world.clock.k
        commands = world._commands
        worker = commands.worker if isinstance(commands, Programs) else None
        sources = {}
        if worker is not None:
            # import_state загружает источники только после запуска процессов.
            sources = worker.sources if state is None else state["commands"]["workers"]["sources"]
        count = sum(map(len, worker.pools.values())) if worker else 0
        self.execution = {
            "runtime": asdict(worker.runtime) if worker else None,
            "sources": sources.copy(),
            "participants": list(worker.pools) if worker else [],
            "worker_count": count,
            "command_limits": (
                {str(key): a.limit for key, a in commands.assignments.items()} if commands else {}
            ),
        }
        if self.worker_limit is not None and count > self.worker_limit:
            raise ValueError(f"Превышен лимит воркеров: {count} > {self.worker_limit}")

        saved = state["profile"] if state is not None else None
        self._totals = _Totals(**saved) if saved is not None else _Totals()
        self._peak_step = self.step if saved is not None else None

    def _begin(self) -> None:
        self._wall = perf_counter_ns()
        self._cpu = process_time_ns()

    def _complete(self, step: int) -> None:
        self.step = step
        totals = self._totals
        totals.cpu_ns += process_time_ns() - self._cpu
        totals.wall_ns += perf_counter_ns() - self._wall
        totals.steps += 1

    def _delivered(self, event: Event) -> None:
        self._totals.events += 1
        if event.stage == MESSAGE:
            self._totals.messages += 1

    def _sample_peak(self) -> None:
        # Пик за время жизни процесса. Не заменять замер на границе K после записи или K=N.
        if self._peak_step != self.step:
            totals = self._totals
            totals.peak_memory_bytes = max(totals.peak_memory_bytes, peak_bytes())
            self._peak_step = self.step

    def _export(self) -> dict:
        self._sample_peak()
        return asdict(self._totals)

    def _report(self, world: World) -> _Metrics:
        self._sample_peak()
        totals = self._totals
        wall = totals.wall_ns / 1e9
        cpu = totals.cpu_ns / 1e9
        elapsed = totals.steps / world.clock.physics_hz
        return {
            "steps": totals.steps,
            "time_s": elapsed,
            "wall_s": wall,
            "rtf": elapsed / wall if wall else None,
            "mean_step_s": wall / totals.steps if totals.steps else None,
            "cpu_s": cpu,
            "cpu_percent": 100 * cpu / wall if wall else None,
            "peak_memory_bytes": totals.peak_memory_bytes,
            "activations": totals.activations,
            "activations_per_s": totals.activations / wall if wall else None,
            "entities": len(world._entities),
            "agents": sum(len(p.items) for t, p in world._pools.items() if issubclass(t, Agent)),
            "messages": totals.messages,
            "events": totals.events,
        }
