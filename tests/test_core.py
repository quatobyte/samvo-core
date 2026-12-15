import pytest

from samvo import Entity, Module, World
from samvo.core import simulate


def test_only_selected_backend_advances_world():
    class Scene(Module):
        def setup(self, world):
            world.spawn(Entity, position=(0, 1, 0), velocity=(10, 0, 0))
            world.spawn(Entity, position=(0, 2, 0))

    class Custom:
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
    world.spawn(Entity, position=position)
    with pytest.raises(ValueError):
        world.prepare()


def test_empty_scene():
    world = World()
    world.prepare()
    assert world.position.shape == world.velocity.shape == (0, 3)
