import pytest

from samvo import Entity, Module, World
from samvo.backends import Capabilities, SimulationBackend
from samvo.core import simulate


def test_only_selected_backend_advances_world():
    class Scene(Module):
        def setup(self, world):
            world.spawn(Entity, position=(0, 1, 0), velocity=(10, 0, 0))
            world.spawn(Entity, position=(0, 2, 0))

    class Custom(SimulationBackend):
        capabilities = Capabilities(dimensions=3)

        def step(self, world, dt):
            world.position[:, 2] += 2 * dt

    result = simulate(Scene(), Custom(), physics_hz=4, steps=2)
    assert result["entities"] == [
        {"uid": 1, "position": [0.0, 1.0, 1.0]},
        {"uid": 2, "position": [0.0, 2.0, 1.0]},
    ]


@pytest.mark.parametrize("position", [(1, 2), (0, 0, float("nan")), (0, float("inf"), 0)])
def test_bad_vector(position):
    world = World()
    with pytest.raises(ValueError):
        world.spawn(Entity, position=position)
    assert not world.entities


def test_point_arrays_and_objects_share_storage():
    world = World()
    point = world.spawn(Entity, position=(1, 0, 0))
    world.prepare()
    world.velocity += (2, 0, 0)
    world.position += world.velocity
    assert point.position.tolist() == [3, 0, 0]
    point.velocity = (0, 0, 1)
    assert world.velocity.tolist() == [[0, 0, 1]]


def test_empty_scene():
    world = World()
    world.prepare()
    assert world.position.shape == world.velocity.shape == (0, 3)
