"""Полные независимые точки одной сессии. Каталог продолжения не ветвится."""

from __future__ import annotations

import sys
import warnings
from dataclasses import astuple
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import _store, _values
from ._state import Symbols, _attrs, export_world, import_world
from ._store import CheckpointError
from .runtime import ProgramError

if TYPE_CHECKING:
    from .backends import SimulationBackend
    from .core import Module, World

__all__ = ["CheckpointError"]


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _code(module, backend, symbols):
    package = Path(__file__).parent
    paths = set(package.rglob("*.py"))
    for kind in (type(module), type(backend), *module.systems, *symbols.classes.values()):
        source = getattr(sys.modules.get(kind.__module__), "__file__", None)
        if source:
            paths.add(Path(source))
    for fn in (module.setup, *symbols.callbacks.values()):
        if not fn.__code__.co_filename.startswith("<"):
            paths.add(Path(fn.__code__.co_filename))
    return {str(p): _hash(p) for p in paths}


def _identity(world, module, backend, entities):
    if "checkpoint_config" not in vars(type(backend)):
        raise CheckpointError(f"{type(backend).__name__}: backend не поддерживает checkpoint")
    config = (
        sys.version,
        sys.platform,
        np.__version__,
        type(module).__qualname__,
        _attrs(module, world),
        type(backend).__qualname__,
        backend.checkpoint_config(),
        world.clock.physics_hz,
        world.seed,
        world._limit,
        astuple(world.communication),
        tuple(entities),
        tuple(sorted(world._controller_modes)),
        tuple(kind.__qualname__ for kind in module.systems),
        world.scheduler.state(),
    )
    return sha256(_values.dumps(config)).hexdigest()


def _check_sources(sources):
    for name, digest in sources.items():
        path = Path(name)
        if not path.is_file() or _hash(path) != digest:
            raise CheckpointError(f"Изменён или недоступен код: {name}")


def _points(directory: Path):
    return sorted(
        ((int(p.stem), p) for p in directory.glob("*.svc") if p.stem.isdecimal()),
        reverse=True,
    )


class Checkpoints:
    def __init__(
        self,
        world: World,
        module: Module,
        backend: SimulationBackend,
        entities,
        destination: Path | None,
        restore: Path | None,
        every: int | None,
    ):
        self.destination = destination
        self.every = every
        self.symbols = Symbols(module, world)
        self.module = module
        self.backend = backend
        self.code = _code(module, backend, self.symbols)
        try:
            self.identity = _identity(world, module, backend, entities)
        except ValueError as exc:
            raise CheckpointError(str(exc)) from exc
        if destination is not None:
            if restore is not None and destination.resolve() != restore.resolve():
                raise CheckpointError("Ветвление запрещено: нужен исходный каталог точек")
            if restore is None and _points(destination):
                raise CheckpointError("В каталоге уже есть точки; используйте restore")
            destination.mkdir(parents=True, exist_ok=True)

    def restore(self, world: World, directory: Path, target: int) -> dict:
        points = _points(directory)
        for k, path in points:
            if k > target:
                continue
            try:
                state = _store.read(path)
                if state["k"] != k:
                    raise CheckpointError("Шаг не совпадает с именем файла")
                if state["code"] != self.code:
                    raise CheckpointError("Изменён код модуля, backend или ядра")
                if state["identity"] != self.identity:
                    raise CheckpointError("Несовместимые входы, расписание или среда")
                commands = state["commands"]
                if commands and "workers" in commands:
                    _check_sources(commands["workers"]["sources"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                warnings.warn(f"{path}: {exc}", RuntimeWarning, stacklevel=2)
                continue
            if self.destination and k != points[0][0]:
                raise CheckpointError("Ветвление запрещено: запись только от последней точки")
            try:
                import_world(world, self.module, self.symbols, state)
            except (KeyError, TypeError, ValueError, IndexError, ReferenceError) as exc:
                raise CheckpointError(f"{path}: ошибка схемы состояния: {exc}") from exc
            return state
        raise CheckpointError(f"Нет совместимой контрольной точки K ≤ {target} в {directory}")

    def boundary(self, world: World, final: bool) -> None:
        k = world.clock.k
        if self.destination is None or not (final or (self.every and k % self.every == 0)):
            return
        path = self.destination / f"{k}.svc"
        if path.exists():
            raise CheckpointError(f"Точка уже существует: {path}")
        _check_sources(self.code)
        try:
            state = export_world(world, self.module, self.symbols)
            backend = self.backend.export_state(world)
            if type(backend) is not dict:
                raise CheckpointError("backend.export_state должен вернуть dict")
            state.update(identity=self.identity, code=self.code, backend=backend)
            _store.write(path, state)
        except (TypeError, ValueError, ReferenceError, ProgramError) as exc:
            raise CheckpointError(f"Не удалось сохранить шаг {k}: {exc}") from exc
