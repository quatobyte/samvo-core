"""Индекс публичных координат одного шага и эталонный поиск по всем точкам."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from itertools import product
from math import dist, floor, inf, isfinite, nextafter
from types import MappingProxyType
from typing import TYPE_CHECKING

from .backends import Body2D, Body3D

if TYPE_CHECKING:
    from .core import World
    from .entities import Pool

Point = tuple[float, ...]


def public_numeric(pool: Pool, name: str, shape: tuple[int, ...]) -> bool:
    field = pool.fields.get(name)
    return bool(
        field and field.visible and field.default.shape == shape and field.dtype.kind in "iuf"
    )


def _check_radius(radius: float) -> None:
    if type(radius) not in (int, float) or not isfinite(radius) or radius < 0:
        raise ValueError("radius должен быть неотрицательным конечным числом")


def full_scan(positions: Mapping[int, Point], uid: int, radius: float) -> tuple[int, ...]:
    """Соседи по расстоянию между центрами, включая границу, без самого UID."""
    _check_radius(radius)
    center = positions.get(uid)
    if center is None:
        return ()
    return tuple(
        sorted(
            other
            for other, point in positions.items()
            if other != uid and dist(center, point) <= radius
        )
    )


class SpatialHash:
    """Разреженная сетка. Не хранит ссылок на изменяемые координаты мира."""

    def __init__(
        self,
        positions: Mapping[int, Point] | Iterable[tuple[int, Point]],
        cell_size: float = 1.0,
    ) -> None:
        if type(cell_size) not in (int, float) or not isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size должен быть положительным конечным числом")
        self._size = cell_size
        self._cells = defaultdict(list)
        points = {}
        dimensions = None
        items = positions.items() if isinstance(positions, Mapping) else positions
        for uid, position in items:
            point = tuple(position)
            if dimensions is None:
                dimensions = len(point)
            if dimensions not in (2, 3) or len(point) != dimensions:
                raise ValueError("Нужны координаты одной размерности: 2D или 3D")
            if not all(map(isfinite, point)):
                raise ValueError("Координаты должны быть конечными")
            if uid in points:
                raise ValueError(f"Повторный UID {uid}")
            points[uid] = point
            self._cells[tuple(map(self._cell, point))].append(uid)
        self._positions = MappingProxyType(points)
        self._radii = MappingProxyType({})
        self.max_radius = 0.0

    @classmethod
    def from_world(cls, world: World, cell_size: float = 1.0) -> SpatialHash:
        """Учитывать только доступные в данной модели публичные координаты."""
        dimensions = world.capabilities.dimensions
        if dimensions not in (2, 3):
            return cls({}, cell_size)
        radii = {}

        def points():
            for kind, pool in world._pools.items():
                if not pool.items or not public_numeric(pool, "position", (dimensions,)):
                    continue
                positions = pool.columns["position"]
                bodies = issubclass(kind, (Body2D, Body3D)) and public_numeric(pool, "radius", ())
                for row, item in enumerate(pool.items):
                    if bodies and (radius := pool.columns["radius"][row]):
                        radii[item.uid] = float(radius)
                    yield item.uid, tuple(positions[row].tolist())

        index = cls(points(), cell_size)
        index._radii = MappingProxyType(radii)
        index.max_radius = max(radii.values(), default=0.0)
        return index

    @property
    def positions(self) -> Mapping[int, Point]:
        return self._positions

    @property
    def radii(self) -> Mapping[int, float]:
        """Ненулевые радиусы дисков и сфер; прочие объекты считаются точками."""
        return self._radii

    def _cell(self, value: float) -> int:
        quotient = value / self._size
        if isfinite(quotient):
            return floor(quotient)
        # Конечные аргументы всё же могут переполнить частное float.
        a, b = value.as_integer_ratio()
        c, d = self._size.as_integer_ratio()
        return (a * d) // (b * c)

    def nearby(self, uid: int, radius: float) -> tuple[int, ...]:
        """В большом разреженном окне дешевле проверить точки, чем пустые ячейки."""
        _check_radius(radius)
        center = self._positions.get(uid)
        if center is None:
            return ()
        axes = []
        count = 1
        # Разность координат может округлиться к радиусу ровно на границе.
        extent = nextafter(radius, inf) if radius else 0.0
        for value in center:
            low, high = value - extent, value + extent
            if not isfinite(low) or not isfinite(high):
                return full_scan(self._positions, uid, radius)
            start, end = self._cell(low), self._cell(high)
            count *= end - start + 1
            if count > len(self._positions):
                return full_scan(self._positions, uid, radius)
            axes.append(range(start, end + 1))
        return tuple(
            sorted(
                other
                for cell in product(*axes)
                for other in self._cells.get(cell, ())
                if other != uid and dist(center, self._positions[other]) <= radius
            )
        )
