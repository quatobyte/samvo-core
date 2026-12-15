from math import inf, nan, nextafter
from random import Random

import pytest

from samvo import Agent, Entity, Field, World
from samvo.backends import Body3D, KinematicBackend
from samvo.spatial import SpatialHash, full_scan


def test_empty_and_missing_origin():
    for points in ({}, {1: (0, 0)}):
        assert SpatialHash(points).nearby(3, 0) == full_scan(points, 3, 0) == ()


@pytest.mark.parametrize("dimensions", [2, 3])
def test_signed_boundaries_coincidence_and_exact_radius(dimensions):
    def point(x, y=0):
        return (x, y) + (0,) * (dimensions - 2)

    points = {
        50: point(-1),
        37: point(-1),
        12: point(-2),
        5: point(0),
        13: point(nextafter(-2.0, -inf)),
        7: point(-1, -1),
        15: point(0, 1),
        4: point(-1),
    }
    # Достаточно удалённых точек, чтобы даже в 3D обходились именно ячейки.
    points.update((uid, point(uid)) for uid in range(100, 200))
    index = SpatialHash(points)
    assert index.nearby(50, 0) == full_scan(points, 50, 0) == (4, 37)
    assert index.nearby(50, 1) == full_scan(points, 50, 1) == (4, 5, 7, 12, 37)
    assert index.nearby(50, 1e100) == full_scan(points, 50, 1e100)


@pytest.mark.parametrize("dimensions", [2, 3])
@pytest.mark.parametrize("spread", [0.01, 20.0])
def test_dense_and_sparse_cells_match_full_scan(dimensions, spread):
    rng = Random(21)
    points = {
        uid: tuple(rng.uniform(-spread, spread) for _ in range(dimensions))
        for uid in reversed(range(1, 129))
    }
    index = SpatialHash(points, cell_size=0.25)
    for uid in points:
        for radius in (0, 0.008, 0.25, 0.49, 2.5):
            assert index.nearby(uid, radius) == full_scan(points, uid, radius)


def test_third_coordinate_and_extreme_grid_scale():
    points = {5: (0, 0, -2.0), 2: (0, 0, -1.0), 3: (0, 0, 1e300)}
    index = SpatialHash(points, cell_size=1e-200)
    assert index.nearby(5, 1) == full_scan(points, 5, 1) == (2,)
    assert index.nearby(3, 1e300) == full_scan(points, 3, 1e300) == (2, 5)


def test_world_snapshot_skips_private_and_absent_positions_and_tracks_uids():
    class Hidden(Agent):
        position: tuple[float, float, float] = Field(visible=False)

    world = World(capabilities=KinematicBackend().capabilities)
    point = world.spawn(Entity, position=(0, 1, 2))
    old = world.spawn(Body3D, position=(0, 1, 3))
    world.spawn(Hidden)
    world.spawn(Agent)
    index = SpatialHash.from_world(world)
    with pytest.raises(TypeError):
        index.positions[point.uid] = (2, 3, 4)
    point.position = (1, 1, 1)
    world.destroy(old.uid)
    new = world.spawn(Body3D, position=(2, 1, 1))
    assert index.positions == {point.uid: (0, 1, 2), old.uid: (0, 1, 3)}
    assert index.nearby(point.uid, 1) == (old.uid,)
    assert SpatialHash.from_world(world).nearby(point.uid, 1) == (new.uid,)


@pytest.mark.parametrize("value", [-1, nan, inf, True])
def test_invalid_lengths(value):
    with pytest.raises(ValueError, match="cell_size"):
        SpatialHash({}, cell_size=value)
    with pytest.raises(ValueError, match="radius"):
        SpatialHash({}).nearby(1, value)
    with pytest.raises(ValueError, match="radius"):
        full_scan({}, 1, value)


@pytest.mark.parametrize("points", [{1: (0,)}, {1: (0, 1), 2: (0, 1, 2)}, {1: (0, nan)}])
def test_invalid_coordinates(points):
    with pytest.raises(ValueError):
        SpatialHash(points)
