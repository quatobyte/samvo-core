import pytest

from samvo import Entity, Module, System
from samvo.backends import Capabilities, KinematicBackend, SimulationBackend
from samvo.core import simulate


class Scene(Module):
    def setup(self, world):
        world.spawn(Entity, position=(0, 0, 0))


def test_first_second_and_scheduler_state():
    strict = []
    accumulated = []
    states = []

    class Slow(System):
        frequency = 10

        def update(self, world, dt):
            strict.append((world.clock.k, world.clock.time_s, dt))

        def shutdown(self, world):
            states.append(world.scheduler.state())

    class Fast(System):
        frequency = 30
        scheduling = "accumulator"
        priority = 5

        def update(self, world, dt):
            accumulated.append((world.clock.k, world.clock.time_s, dt))

    scene = Scene()
    scene.systems = [Slow, Fast]
    simulate(scene, KinematicBackend(), physics_hz=200, steps=200)
    assert strict == [(k, k / 200, 0 if k == 0 else 0.1) for k in range(0, 200, 20)]
    assert len(accumulated) == 30
    assert [k for k, _, _ in accumulated[:7]] == [0, 7, 14, 20, 27, 34, 40]
    previous = 0
    for k, time_s, dt in accumulated:
        assert time_s == k / 200
        assert dt == (k - previous) / 200
        previous = k

    (state,) = states
    assert state["k"] == state["physics_hz"] == 200
    fast, slow = state["tasks"]
    assert (fast["registration_id"], fast["last_k"], fast["accumulator"]) == (1, 194, 170)
    assert (slow["registration_id"], slow["last_k"], slow["accumulator"]) == (0, 180, 0)


def test_accumulator_without_drift_or_final_tick():
    calls = []

    class Probe(System):
        frequency = 30
        scheduling = "accumulator"

        def update(self, world, dt):
            calls.append(world.clock.k)

    scene = Scene()
    scene.systems = [Probe]
    simulate(scene, KinematicBackend(), physics_hz=200, steps=20_000)
    assert calls == [(n * 200 + 29) // 30 for n in range(3000)]


@pytest.mark.parametrize(
    ("mode", "rate"),
    [
        ("strict", 30),
        ("strict", 0),
        ("strict", 10.5),
        ("strict", 201),
        ("accumulator", -1),
        ("accumulator", True),
        ("accumulator", 30.0),
        ("accumulator", 201),
        ("unknown", 10),
    ],
)
def test_invalid_schedule_before_start(mode, rate):
    class Probe(System):
        def initialize(self, world):
            pytest.fail("initialized before validation")

        def update(self, world, dt):
            pytest.fail("unexpected activation")

    class Invalid(Probe):
        scheduling = mode
        frequency = rate

    class Backend(SimulationBackend):
        capabilities = Capabilities(dimensions=3)

        def step(self, world, dt):
            pytest.fail("advanced before validation")

    scene = Scene()
    scene.systems = [Probe, Invalid]
    with pytest.raises(ValueError, match="Invalid"):
        simulate(scene, Backend(), physics_hz=200, steps=1)


@pytest.mark.parametrize("hz", [0, -2, 1.5, True])
def test_invalid_clock_frequency(hz):
    with pytest.raises(ValueError, match="physics_hz"):
        simulate(Scene(), KinematicBackend(), physics_hz=hz, steps=1)


@pytest.mark.parametrize("priority_value", [True, "high", float("nan"), float("inf")])
def test_priority_must_define_a_numeric_order(priority_value):
    class Invalid(System):
        priority = priority_value

        def update(self, world, dt):
            pytest.fail("unexpected activation")

    scene = Scene()
    scene.systems = [Invalid]
    with pytest.raises(ValueError, match="priority"):
        simulate(scene, KinematicBackend(), physics_hz=4, steps=1)


def test_full_rate_accumulators_are_independent_across_registrations_and_runs():
    calls = []

    class Counter(System):
        frequency = 4
        scheduling = "accumulator"
        count = 0

        def update(self, world, dt):
            self.count += 1
            calls.append((world.clock.k, dt, self.count))

    scene = Scene()
    scene.systems = [Counter, Counter]
    for _ in range(2):
        simulate(scene, KinematicBackend(), physics_hz=4, steps=2)
    assert calls == ([(0, 0, 1)] * 2 + [(1, 0.25, 2)] * 2) * 2


def test_stable_priority_and_one_backend_step_per_interval():
    events = []

    class First(System):
        frequency = 2
        digit = 1

        def initialize(self, world):
            assert world.position[0, 0] == 0
            events.append(("init", type(self).__name__, world.clock.k))

        def update(self, world, dt):
            events.append(("update", type(self).__name__, world.clock.k))
            world.velocity[0, 0] = 10 * world.velocity[0, 0] + self.digit

        def shutdown(self, world):
            events.append(("stop", type(self).__name__, world.clock.k))

    class Second(First):
        priority = 100
        digit = 2

    class Early(First):
        priority = -0.5
        digit = 3

    class Backend(SimulationBackend):
        capabilities = Capabilities(dimensions=3)

        def step(self, world, dt):
            events.append(("step", world.clock.k, dt, world.velocity[0, 0]))
            world.velocity[0, 0] = 0

    scene = Scene()
    scene.systems = [First, Early, Second]
    simulate(scene, Backend(), physics_hz=4, steps=4)
    order = ["Early", "First", "Second"]
    assert events == [
        *(("init", name, 0) for name in order),
        *(("update", name, 0) for name in order),
        ("step", 0, 0.25, 312),
        ("step", 1, 0.25, 0),
        *(("update", name, 2) for name in order),
        ("step", 2, 0.25, 312),
        ("step", 3, 0.25, 0),
        *(("stop", name, 4) for name in reversed(order)),
    ]


@pytest.mark.parametrize("failure", ["initialize", "update", "step", "shutdown"])
def test_shutdown_preserves_first_failure(failure):
    original = RuntimeError(failure)
    stopped = []

    class First(System):
        def update(self, world, dt):
            if failure == "update" and world.clock.k == 1:
                raise original

        def shutdown(self, world):
            stopped.append((type(self).__name__, world.clock.k))
            raise RuntimeError("cleanup")

    class Second(First):
        def shutdown(self, world):
            stopped.append(("Second", world.clock.k))
            if failure == "shutdown":
                raise original
            raise RuntimeError("cleanup")

    class Third(First):
        def initialize(self, world):
            if failure == "initialize":
                raise original

        def shutdown(self, world):
            stopped.append(("Third", world.clock.k))

    class Backend(SimulationBackend):
        capabilities = Capabilities(dimensions=3)

        def step(self, world, dt):
            if failure == "step" and world.clock.k == 1:
                raise original

    scene = Scene()
    scene.systems = [First, Second, Third]
    with pytest.raises(RuntimeError) as caught:
        simulate(scene, Backend(), physics_hz=4, steps=2)
    assert caught.value is original
    if failure == "initialize":
        assert stopped == [("Second", 0), ("First", 0)]
    else:
        k = 2 if failure == "shutdown" else 1
        assert stopped == [("Third", k), ("Second", k), ("First", k)]
