"""Публичный API стартового проекта Samvo."""

from typing import TYPE_CHECKING

from .entities import Agent, Entity
from .fields import Field
from .scheduling import Clock, System

if TYPE_CHECKING:
    from .core import Module, World


def __getattr__(name: str):
    # Читатель реплея не загружает ядро и реестр физических адаптеров.
    if name in ("Module", "World"):
        from . import core

        return getattr(core, name)
    raise AttributeError(name)


__all__ = ["Agent", "Clock", "Entity", "Field", "Module", "System", "World"]
