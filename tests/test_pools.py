import numpy as np
import pytest

from samvo import Agent, Entity, Module, System, World
from samvo.backends import Capabilities, KinematicBackend, SimulationBackend
from samvo.core import simulate


class Node(Agent):
    charge: int = 7
    pair: tuple[int, int] = (1, 2)


def test_growth_preserves_values_and_references():
    world = World()
    first = world.spawn(Node, charge=3, pair=(4, 5))
    world.prepare()
    for i in range(32):
        world.spawn(Node, charge=i)
    assert len(world.query(Node)) == 1
    world._commit()
    first.charge += 1
    assert world.query(Node).charge.tolist() == [4, *range(32)]
    assert world.get(first.uid).pair.tolist() == [4, 5]


def test_delete_moves_last_row_without_changing_its_uid():
    world = World()
    first, middle, last = [world.spawn(Node, charge=i) for i in range(3)]
    world.prepare()
    world.destroy(middle.uid)
    assert world.get(middle.uid) is middle
    world._commit()
    assert list(world.query(Node)) == [first, last]
    last.charge = 20
    assert world.query(Node).charge.tolist() == [0, 20]
    with pytest.raises(ReferenceError):
        world.destroy(middle.uid)


def test_stale_reference_and_selection_cannot_target_replacement():
    world = World()
    old = world.spawn(Node)
    batch = world.query(Node)[[True]]
    world.prepare()
    world.destroy(old.uid)
    new = world.spawn(Node, charge=99)
    world._commit()
    with pytest.raises(ReferenceError):
        world.get(old.uid)
    with pytest.raises(ReferenceError):
        _ = old.charge
    with pytest.raises(ReferenceError):
        old.charge = 0
    with pytest.raises(ReferenceError):
        batch.charge = 0
    with pytest.raises(ReferenceError):
        list(batch)
    assert world.get(new.uid).charge == 99


def test_fixed_limit_rejects_whole_commit_before_backend():
    class Replace(System):
        def update(self, world, dt):
            world.destroy(1)
            world.spawn(Node)
            world.spawn(Entity, position=(1, 2, 3))

    class Scene(Module):
        max_entities = 1
        systems = [Replace]

        def setup(self, world):
            self.world = world
            self.old = world.spawn(Node, charge=42)

    class Backend(SimulationBackend):
        capabilities = Capabilities(dimensions=3)

        def step(self, world, dt):
            pytest.fail("backend не должен видеть отклонённую структуру")

    scene = Scene()
    with pytest.raises(OverflowError, match="max_entities"):
        simulate(scene, Backend(), physics_hz=1, steps=1)
    assert scene.world.entities == (scene.old,)
    assert scene.world.clock.k == 0
    assert scene.old.charge == 42
    assert len(scene.world.position) == 0


def test_reuse_full_slot_resets_all_fields():
    world = World(max_entities=1)
    old = world.spawn(Node, charge=100, pair=(8, 9))
    address = world.query(Node).pair.ctypes.data
    with pytest.raises(OverflowError):
        world.spawn(Node)
    world.prepare()
    new = world.spawn(Node)
    world.destroy(old.uid)
    world._commit()
    assert world.query(Node).pair.ctypes.data == address
    assert new.uid != old.uid
    assert new.charge == 7 and new.pair.tolist() == [1, 2]


def test_structural_barrier_after_all_systems_before_motion():
    observed = []

    class Replace(System):
        def update(self, world, dt):
            if world.clock.k == 0:
                world.destroy(1)
                speed = np.array([4.0, 0, 0])
                future = world.spawn(Entity, position=(0, 0, 0), velocity=speed)
                speed[0] = 100
                with pytest.raises(ReferenceError):
                    world.get(future.uid)

    class Observe(System):
        def update(self, world, dt):
            (point,) = world.query(Entity)
            observed.append((point.uid, point.position[0]))

    class Scene(Module):
        systems = [Replace, Observe]

        def setup(self, world):
            world.spawn(Entity, position=(10, 0, 0))

    result = simulate(Scene(), KinematicBackend(), physics_hz=2, steps=2)
    assert observed == [(1, 10), (2, 2)]
    assert result["entities"] == [{"uid": 2, "position": [4, 0, 0]}]
