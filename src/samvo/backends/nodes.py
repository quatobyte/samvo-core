"""Минимальная дискретная модель: один переход по таблице за шаг."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..fields import Field
from .base import Capabilities, ModelEntity, SimulationBackend

if TYPE_CHECKING:
    from ..core import World


class Walker(ModelEntity):
    node: int = Field(min=0)


class NodeBackend(SimulationBackend):
    def __init__(self, config: dict) -> None:
        if config.keys() != {"physics_hz", "transitions"} or config["physics_hz"] is None:
            raise ValueError("nodes: требуются только physics_hz и transitions")
        self.capabilities = Capabilities(model=Walker, physics_hz=config["physics_hz"])
        targets = config["transitions"]
        if (
            not isinstance(targets, list)
            or not targets
            or any(type(n) is not int or not 0 <= n < len(targets) for n in targets)
        ):
            raise ValueError("nodes: transitions должен содержать индексы узлов таблицы")
        self._targets = np.asarray(targets, dtype=np.intp)

    def checkpoint_config(self) -> dict:
        return {"physics_hz": self.capabilities.physics_hz, "transitions": self._targets.tolist()}

    def _validate(self, nodes: np.ndarray) -> None:
        if nodes.size and nodes.max() >= len(self._targets):
            raise ValueError("nodes: неизвестный узел node")

    def initialize(self, world: World) -> None:
        for kind in world.model_types:
            self._validate(world.query(kind).node)

    def step(self, world: World, dt: float) -> None:
        for kind in world.model_types:
            walkers = world.query(kind)
            nodes = walkers.node
            self._validate(nodes)
            walkers.node = self._targets[nodes]
