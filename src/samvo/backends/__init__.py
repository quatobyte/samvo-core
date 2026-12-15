"""Встроенные адаптеры Samvo."""

from .base import BackendRegistry, Capabilities, ModelEntity, SimulationBackend
from .kinematic import Body2D, Body3D, KinematicBackend
from .nodes import NodeBackend, Walker

registry = BackendRegistry()
registry.register("kinematic", KinematicBackend)
registry.register("nodes", NodeBackend)

__all__ = [
    "BackendRegistry",
    "Body2D",
    "Body3D",
    "Capabilities",
    "KinematicBackend",
    "ModelEntity",
    "NodeBackend",
    "SimulationBackend",
    "Walker",
    "registry",
]
