from math import pi, sqrt

import numpy as np
import pytest

from samvo import Agent, Module, System
from samvo.backends import Body2D, Body3D, KinematicBackend
from samvo.core import simulate


class Scene(Module):
    def setup(self, world):
        self.world = world


def run(config, *bodies, steps=1, hz=1):
    backend = KinematicBackend(config)
    name = backend.capabilities.model.__name__
    result = simulate(
        Scene(),
        backend,
        physics_hz=hz,
        steps=steps,
        seed=42,
        entities=[{"type": name, "fields": fields} for fields in bodies],
    )
    return result["entities"]


def test_2d_constant_acceleration_in_si():
    (body,) = run(
        {"dimensions": 2, "units": "SI"},
        dict(
            position=[1, 2],
            velocity=[3, -1],
            acceleration=[-2, 4],
            orientation=0.25,
            angular_velocity=pi,
            angular_acceleration=-pi / 2,
        ),
        steps=16,
        hz=8,
    )
    # t = 2 с: x = x0 + v0 t + a t²/2; угол не сворачивается по модулю 2π.
    assert body["position"] == pytest.approx([3, 8])
    assert body["velocity"] == pytest.approx([-1, 7])
    assert body["orientation"] == pytest.approx(0.25 + pi)
    assert body["angular_velocity"] == pytest.approx(0)


def test_3d_world_axis_quaternion_and_linear_motion():
    (body,) = run(
        {"dimensions": 3},
        dict(
            position=[-2, 1, 2],
            velocity=[0, 3, 1],
            acceleration=[2, 0, -4],
            orientation=[2, 2, 0, 0],
            angular_velocity=[0, 0, pi / 4],
            angular_acceleration=[0, 0, pi / 2],
        ),
        steps=20,
        hz=20,
    )
    assert body["position"] == pytest.approx([-1, 4, 1])
    assert body["velocity"] == pytest.approx([2, 3, -3])
    # Поворот на π/2 вокруг мировой Z после π/2 вокруг X, а не наоборот.
    assert body["orientation"] == pytest.approx([0.5] * 4)
    assert body["angular_velocity"] == pytest.approx([0, 0, 3 * pi / 4])


@pytest.mark.parametrize("dimensions", [2, 3])
def test_euclidean_limits_and_trapezoid(dimensions):
    tail = [0] * (dimensions - 2)
    angular = 8 if dimensions == 2 else [0, 0, 8]
    (body,) = run(
        dict(
            dimensions=dimensions,
            max_speed=2,
            max_acceleration=3,
            max_angular_speed=pi,
            max_angular_acceleration=4,
        ),
        dict(acceleration=[6, 8, *tail], angular_acceleration=angular),
    )
    assert body["acceleration"] == pytest.approx([1.8, 2.4, *tail])
    assert body["velocity"] == pytest.approx([1.2, 1.6, *tail])
    assert body["position"] == pytest.approx([0.6, 0.8, *tail])
    assert body["angular_acceleration"] == pytest.approx(4 if dimensions == 2 else [0, 0, 4])
    assert body["angular_velocity"] == pytest.approx(pi if dimensions == 2 else [0, 0, pi])
    expected = pi / 2 if dimensions == 2 else [sqrt(0.5), 0, 0, sqrt(0.5)]
    assert body["orientation"] == pytest.approx(expected)


@pytest.mark.parametrize("dimensions", [2, 3])
def test_boundary_preserves_tangential_velocity(dimensions):
    tail = [0] * (dimensions - 2)
    (body,) = run(
        {"dimensions": dimensions, "bounds": [[-2] * dimensions, [2] * dimensions]},
        dict(radius=0.5, velocity=[-2, 1, *tail]),
    )
    assert body["position"] == [-1.5, 1, *tail]
    assert body["velocity"] == [0, 1, *tail]


@pytest.mark.parametrize("dimensions", [2, 3])
@pytest.mark.parametrize("rule", ["stop", "ignore"])
def test_contact_rule(dimensions, rule):
    tail = [0] * (dimensions - 1)
    a, b = run(
        {"dimensions": dimensions, "contacts": rule},
        dict(radius=1, position=[-2, *tail], velocity=[1.5, *tail]),
        dict(radius=1, position=[2, *tail], velocity=[-1.5, *tail]),
    )
    distance, speed = (1, 0) if rule == "stop" else (0.5, 1.5)
    assert a["position"] == [-distance, *tail] and b["position"] == [distance, *tail]
    assert a["velocity"] == [speed, *tail] and b["velocity"] == [-speed, *tail]


def test_contact_tie_uses_uid_after_pool_compaction_and_growth():
    class Replace(System):
        def update(self, world, dt):
            world.destroy(1)
            world.spawn(Body2D, position=[4, 0], velocity=[1, 0])
            world.spawn(Body2D, position=[8, 0])

    scene = Scene()
    scene.systems = [Replace]
    simulate(
        scene,
        KinematicBackend({"dimensions": 2}),
        physics_hz=1,
        steps=1,
        entities=[{"type": "Body2D", "fields": {"radius": 1}}] * 3,
    )
    world = scene.world
    assert world.get(2).position.tolist() == [-1, 0]
    assert world.get(3).position.tolist() == [1, 0]
    assert world.get(4).position.tolist() == [5, 0]


def test_custom_body_and_agent_fields_share_storage():
    class Drone(Body3D, Agent):
        energy: int = 7

    class Flight(Module):
        def setup(self, world):
            self.drone = world.spawn(Drone)
            world.query(Drone).velocity = [1, 2, 3]
            self.drone.acceleration = [-2, 0, 2]

    scene = Flight()
    simulate(scene, KinematicBackend(), physics_hz=10, steps=10)
    np.testing.assert_allclose(scene.drone.position, [0, 2, 4], atol=1e-14)
    assert scene.drone.energy == 7


@pytest.mark.parametrize(
    ("config", "fields", "message"),
    [
        ({}, {"orientation": [0] * 4}, "orientation"),
        ({"dimensions": 2}, {"velocity": [0] * 3}, "velocity"),
        ({"bounds": [[0] * 3, [1] * 3]}, {"radius": 1}, "radius"),
        ({}, {"radius": -1}, "radius"),
    ],
)
def test_invalid_initial_body_before_systems(config, fields, message):
    class Probe(System):
        def initialize(self, world):
            pytest.fail("Запуск с несовместимым телом")

        def update(self, world, dt):
            pytest.fail("Шаг с несовместимым телом")

    scene = Scene()
    scene.systems = [Probe]
    backend = KinematicBackend(config)
    with pytest.raises(ValueError, match=message):
        simulate(
            scene,
            backend,
            physics_hz=1,
            steps=1,
            entities=[{"type": backend.capabilities.model.__name__, "fields": fields}],
        )
