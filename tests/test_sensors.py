from dataclasses import FrozenInstanceError
from math import inf, nan, pi

import pytest

from samvo import Agent, Entity, Field, Module, System, World
from samvo.backends import Body2D, Body3D, KinematicBackend, NodeBackend, Walker
from samvo.commands import Assignment, Packet
from samvo.core import simulate
from samvo.sensors import (
    Contact,
    Distance,
    FieldOfView,
    Orientation,
    Position,
    Radius,
    Ray,
    Sensor,
    Velocity,
)


def run(setup, *, steps=1, hz=4, dimensions=2, seed=42, frequency=None, systems=()):
    history = {}

    def source(observations):
        for observation in observations:
            history[observation.header.step] = observation.measurements
            yield Packet(observation.header)

    class Scene(Module):
        def setup(self, world):
            owner = setup(world)
            assignment = Assignment(0, {}, owner_uid=owner, frequency=frequency)
            world.configure_commands(actions=(), assignments=[assignment], source=source)

    scene = Scene()
    scene.systems = systems
    backend = KinematicBackend({"dimensions": dimensions})
    simulate(scene, backend, physics_hz=hz, steps=steps, seed=seed)
    return history


def test_delayed_public_snapshot_survives_mutation_removal_and_slot_reuse():
    class Beacon(Body2D):
        score: int = 12
        secret: int = Field(default=713, visible=False)

    def setup(world):
        owner = world.spawn(Body2D)
        beacon = world.spawn(Beacon, position=(3, 4))
        world.add_sensor(owner.uid, "track", Distance(beacon.uid), delay=0.51)
        return owner.uid

    class Replace(System):
        def update(self, world, dt):
            if world.clock.k == 1:
                world.get(2).score = 33
                world.get(2).position = (1, 0)
                world.destroy(2)
                world.spawn(Beacon, score=90)

    # 0.51 с при 4 Гц — три шага. Получатель активен только на 0, 4, 8.
    history = run(setup, systems=[Replace], steps=9, frequency=1)
    assert history[0] == ()
    first, second = history[4]
    assert (first.name, first.step, second.step) == ("track", 0, 1)
    (reading,) = first.readings
    assert (reading.value, reading.target.uid) == (5, 2)
    fields = dict(reading.target.fields)
    assert fields == {
        "position": (3, 4),
        "velocity": (0, 0),
        "acceleration": (0, 0),
        "orientation": 0,
        "angular_velocity": 0,
        "angular_acceleration": 0,
        "radius": 0,
        "score": 12,
    }
    with pytest.raises(FrozenInstanceError):
        reading.value = 6
    with pytest.raises(TypeError):
        fields["position"][0] = 9
    assert second.readings[0].value == 1
    assert dict(second.readings[0].target.fields)["score"] == 33
    assert [(m.step, m.readings) for m in history[8]] == [(i, ()) for i in range(2, 6)]


@pytest.mark.parametrize("dimensions", [2, 3])
def test_view_cone_local_axis_contacts_and_nearest_surface(dimensions):
    body = Body2D if dimensions == 2 else Body3D
    orientation = pi / 2 if dimensions == 2 else (1, 0, -1, 0)

    def point(side, forward):
        return (side, forward) if dimensions == 2 else (side, 0, forward)

    def setup(world):
        owner = world.spawn(body, radius=1, orientation=orientation)
        world.spawn(body, position=point(0, 3), radius=1)  # Поверхность на конце луча.
        world.spawn(body, position=point(0, -2), radius=1)  # Касание сзади.
        world.spawn(body, position=point(1, 1))  # На границе обзора.
        world.spawn(body, position=point(1, 0))
        world.spawn(body, position=point(1, 2), radius=1)  # Касательная, тот же шаг луча.
        world.add_sensor(owner.uid, "view", FieldOfView(3, pi / 2))
        world.add_sensor(owner.uid, "ray", Ray(2))
        world.add_sensor(owner.uid, "short", Ray(1.9))
        world.add_sensor(owner.uid, "touch", Contact())
        world.add_sensor(owner.uid, "near", Radius(2))
        return owner.uid

    results = {m.name: m.readings for m in run(setup, dimensions=dimensions)[0]}
    assert [r.target.uid for r in results["view"]] == [2, 4, 6]
    assert [r.target.uid for r in results["near"]] == [3, 4, 5]
    assert [(r.target.uid, r.value) for r in results["touch"]] == [(3, 2)]
    assert [(r.target.uid, r.value) for r in results["ray"]] == [(2, pytest.approx(2))]
    assert results["short"] == ()


def test_ray_chooses_by_hit_distance_not_uid_or_center_and_detects_inside():
    def setup(world):
        owner = world.spawn(Body2D)
        world.spawn(Body2D, position=(3, 0))
        world.spawn(Body2D, position=(4, 0), radius=2)
        world.add_sensor(owner.uid, "ray", Ray(4))
        return owner.uid

    class Move(System):
        def update(self, world, dt):
            if world.clock.k == 1:
                world.get(3).position = (-1, 0)

    history = run(setup, steps=2, systems=[Move])
    hits = [measurements[0].readings[0] for measurements in history.values()]
    assert [(r.target.uid, r.value) for r in hits] == [(3, 2), (3, 0)]


def test_own_fields_strict_accumulator_and_refresh_after_motion():
    def setup(world):
        owner = world.spawn(Body2D, velocity=(10, 0), orientation=1.5)
        world.add_sensor(owner.uid, "position", Position(), frequency=2)
        world.add_sensor(owner.uid, "velocity", Velocity(), frequency=3, scheduling="accumulator")
        world.add_sensor(owner.uid, "angle", Orientation(), frequency=1)
        world.add_sensor(owner.uid, "near", Radius(0))
        world.spawn(Body2D, position=(3, 0))
        return owner.uid

    history = run(setup, hz=10, steps=10)
    values = {name: [] for name in ("position", "velocity", "angle", "near")}
    for step, measurements in history.items():
        for measurement in measurements:
            assert measurement.step == step
            for reading in measurement.readings:
                if measurement.name != "near":
                    assert reading.target is None
                values[measurement.name].append((step, reading.value))
    assert values == {
        "position": [(0, (0, 0)), (5, (5, 0))],
        "velocity": [(i, (10, 0)) for i in (0, 4, 7)],
        "angle": [(0, 1.5)],
        "near": [(3, 0)],
    }


class Probe(Sensor):
    def prepare(self, world, uid):
        if not isinstance(world.get(uid), Agent):
            raise ValueError("Требуется агент")

    def measure(self, world, uid, rng):
        yield (rng.random(), False), None
        yield 10, None


def test_custom_sensor_rng_noise_drop_and_limit_are_independent():
    def collect(seed, extra, sigma):
        def setup(world):
            owner = world.spawn(Agent)
            if extra:
                other = world.spawn(Agent)
                world.add_sensor(other.uid, "probe", Probe(), noise=0.25, drop=0.5)
                world.add_sensor(owner.uid, "silent", Probe(), drop=1)
                world.add_sensor(owner.uid, "unrelated", Probe(), noise=0.25)
            world.add_sensor(owner.uid, "probe", Probe(), limit=1, noise=sigma, drop=0.5)
            return owner.uid

        history = run(setup, steps=32, seed=seed)
        samples = {}
        for step, measurements in history.items():
            for measurement in measurements:
                assert measurement.name != "silent"
                if measurement.name == "probe":
                    (reading,) = measurement.readings
                    value, boolean = reading.value
                    assert boolean is False
                    samples[step] = value
        return samples

    noisy = collect(123, True, 0.25)
    clean = collect(123, False, 0)
    assert 0 < len(noisy) < 32
    assert noisy == collect(123, False, 0.25)
    assert noisy != collect(124, True, 0.25)
    assert noisy.keys() == clean.keys() and noisy != clean


def test_removing_owner_does_not_sample_the_reused_slot():
    class Monitor(Sensor):
        def measure(self, world, uid, rng):
            yield world.get(uid).uid, None

    def setup(world):
        old = world.spawn(Agent)
        survivor = world.spawn(Agent)
        world.add_sensor(old.uid, "id", Monitor(), delay=0.25)
        world.add_sensor(survivor.uid, "id", Monitor(), delay=0.25)
        return survivor.uid

    class Replace(System):
        def update(self, world, dt):
            if world.clock.k == 0:
                world.destroy(1)
                world.spawn(Agent)

    history = run(setup, steps=3, systems=[Replace])
    assert history[0] == ()
    assert [(m.step, m.readings[0].value) for ms in history.values() for m in ms] == [
        (0, 2),
        (1, 2),
    ]


def test_limit_keeps_uid_order_and_noise_never_changes_public_target():
    def setup(world):
        owner = world.spawn(Body2D)
        world.spawn(Body2D, position=(0, 4))
        world.spawn(Body2D, position=(1, 0))
        world.add_sensor(owner.uid, "one", Radius(4), noise=0.25, limit=1)
        return owner.uid

    (measurement,) = run(setup)[0]
    (reading,) = measurement.readings
    assert reading.value != 4
    assert reading.target.uid == 2
    assert dict(reading.target.fields)["position"] == (0, 4)


@pytest.mark.parametrize(
    "sensor",
    [
        Radius(1),
        FieldOfView(1, pi),
        Ray(1),
        Distance(1),
        Position(),
        Velocity(),
        Orientation(),
        Contact(),
    ],
)
def test_nonspatial_model_rejected_at_prepare(sensor):
    backend = NodeBackend({"physics_hz": 1, "transitions": [0]})
    world = World(physics_hz=1, capabilities=backend.capabilities)
    uid = world.spawn(Walker).uid
    world.add_sensor(uid, "invalid", sensor)
    with pytest.raises(ValueError):
        world.prepare()


@pytest.mark.parametrize("sensor", [Position(), Velocity(), Orientation(), Radius(1), Ray(1)])
def test_private_fields_are_not_a_sensor_source(sensor):
    class Hidden(Agent):
        position: tuple[float, float, float] = Field(visible=False)
        velocity: tuple[float, float, float] = Field(visible=False)
        orientation: tuple[float, float, float, float] = Field(visible=False)

    world = World()
    world.add_sensor(world.spawn(Hidden).uid, "hidden", sensor)
    with pytest.raises(ValueError, match="публичное поле"):
        world.prepare()


def test_contact_requires_enabled_colliders_and_custom_prepare_runs():
    world = World(capabilities=KinematicBackend({"contacts": "ignore"}).capabilities)
    world.add_sensor(world.spawn(Body3D).uid, "touch", Contact())
    with pytest.raises(ValueError, match="contacts"):
        world.prepare()
    world = World()
    world.add_sensor(world.spawn(Entity).uid, "probe", Probe())
    with pytest.raises(ValueError, match="агент"):
        world.prepare()


@pytest.mark.parametrize(
    "options",
    [
        {"frequency": 3},
        {"frequency": 0},
        {"scheduling": "unknown"},
        {"noise": nan},
        {"noise": -0.1},
        {"delay": inf},
        {"delay": -0.1},
        {"drop": 1.1},
        {"drop": -0.1},
        {"limit": -1},
        {"limit": True},
    ],
)
def test_invalid_sensor_options(options):
    world = World(physics_hz=4)
    uid = world.spawn(Entity).uid
    with pytest.raises(ValueError):
        world.add_sensor(uid, "invalid", Position(), **options)


def test_mutable_custom_results_do_not_cross_snapshot():
    class Unsafe(Sensor):
        def measure(self, world, uid, rng):
            yield [world.get(uid)], None

    def setup(world):
        owner = world.spawn(Agent)
        world.add_sensor(owner.uid, "unsafe", Unsafe())
        return owner.uid

    with pytest.raises(ValueError, match="кортеж"):
        run(setup)
