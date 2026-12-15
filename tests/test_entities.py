from __future__ import annotations

from typing import ClassVar

import numpy as np
import pytest

from samvo import Agent, Entity, Field, Module, World
from samvo.backends import KinematicBackend
from samvo.core import simulate


class Sensor(Agent):
    label: ClassVar[str] = "sensor"
    enabled: bool = True
    count: int = Field(default=1, dtype="uint8", visible=False)
    offset: tuple[float, float] = Field(default=(2, 3), min=-5, max=5, unit="m")


class Meter(Sensor):
    energy: float = Field(default=10, dtype="float32", min=0, max=20)
    total: float


def test_bodyless_agent_and_independent_defaults():
    class Scene(Module):
        def setup(self, world):
            first = world.spawn(Meter)
            second = world.spawn(Meter)
            assert isinstance(first, Entity) and first.label == "sensor"
            assert not hasattr(first, "position") and not hasattr(first, "velocity")
            assert world.position.shape == (0, 3)
            assert world.query(Meter).count.dtype == np.uint8
            assert world.query(Meter).energy.dtype == np.float32
            assert first.enabled is True and first.total == 0
            first.offset = (4, 5)
            assert second.offset.tolist() == [2, 3]
            with pytest.raises(AttributeError):
                first.memory = []
            with pytest.raises(AttributeError):
                first.uid = 42

    result = simulate(Scene(), KinematicBackend(), physics_hz=1, steps=1)
    assert result["entities"][0] == {
        "uid": 1,
        "enabled": True,
        "energy": 10,
        "total": 0,
        "offset": [4, 5],
    }


def test_object_slice_and_sparse_mask_write_through_same_columns():
    world = World()
    items = [world.spawn(Meter, energy=i) for i in range(6)]
    batch = world.query(Meter)
    items[2].energy = 8
    assert batch.energy.tolist() == [0, 1, 8, 3, 4, 5]
    part = batch[1:4]
    part.energy = part.energy + 1
    assert [item.energy for item in items] == [0, 2, 9, 4, 4, 5]
    sparse = batch[1:][[True, False, True, False, True]]
    sparse.set(energy=sparse.energy * 2, offset=[[1, 2], [3, 4], [4, 5]])
    assert [item.energy for item in batch] == [0, 4, 9, 8, 4, 10]
    assert [item.offset.tolist() for item in items] == [
        [2, 3],
        [1, 2],
        [2, 3],
        [3, 4],
        [2, 3],
        [4, 5],
    ]
    sparse[::2].enabled = False
    assert batch.enabled.tolist() == [True, False, True, True, True, False]
    batch[batch.energy > 20].energy = 0
    assert batch[::-2].energy.tolist() == [10, 8, 4]
    with pytest.raises(ValueError):
        batch.energy[0] = 100
    with pytest.raises(ValueError):
        items[1].offset[0] = 100


def test_batch_stages_aliased_inputs_before_writing():
    class Pair(Entity):
        a: int
        b: int

    world = World()
    world.spawn(Pair, a=1, b=2)
    world.spawn(Pair, a=3, b=4)
    batch = world.query(Pair)
    batch.set(a=batch.b, b=batch.a)
    assert batch.a.tolist() == [2, 4]
    assert batch.b.tolist() == [1, 3]


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("energy", -1),
        ("energy", 21),
        ("energy", float("nan")),
        ("offset", (0, float("inf"))),
        ("offset", (1,)),
        ("offset", (1, 6)),
        ("count", 256),
        ("count", -1),
        ("count", 1.5),
        ("enabled", 1),
    ],
)
def test_invalid_object_and_sparse_packet_change_nothing(name, bad):
    world = World()
    items = [world.spawn(Meter, total=i) for i in range(3)]
    batch = world.query(Meter)
    before = getattr(batch, name).copy()
    with pytest.raises((ValueError, TypeError)):
        setattr(items[0], name, bad)
    with pytest.raises((ValueError, TypeError)):
        batch[[True, False, True]].set(total=42, **{name: [before[0], bad]})
    assert batch.total.tolist() == [0, 1, 2]
    np.testing.assert_array_equal(getattr(batch, name), before)


def test_invalid_schema_and_initial_value_rejected_before_publication():
    with pytest.raises(ValueError, match="energy"):
        type("Bad", (Agent,), {"__annotations__": {"energy": float}, "energy": Field(2, max=1)})
    world = World(entity_types=[Meter])
    with pytest.raises(ValueError, match="offset"):
        world.spawn(Meter, energy=2, offset=(0, 10))
    with pytest.raises(AttributeError, match="unknown"):
        world.spawn(Meter, unknown=5)
    assert len(world.query(Meter)) == 0


def test_unregistered_yaml_type_is_rejected_before_setup():
    class Scene(Module):
        def setup(self, world):
            pytest.fail("setup до проверки YAML")

    with pytest.raises(ValueError, match="Meter"):
        simulate(Scene(), KinematicBackend(), physics_hz=1, steps=1, entities=[{"type": "Meter"}])
