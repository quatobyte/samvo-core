from dataclasses import FrozenInstanceError, replace

import pytest

from samvo import Agent, Entity, Field, Module, System
from samvo.backends import KinematicBackend
from samvo.commands import Action, Arg, Assignment, Intent, Packet
from samvo.core import simulate


class Meter(Agent):
    value: int = Field(min=0)
    secret: int = Field(default=42, visible=False)


def increment(draft, uid, amount):
    draft.set(uid, value=draft.read(uid, "value") + amount)


def steer(draft, uid, speed):
    draft.set(uid, velocity=speed)


class Request(System):
    def update(self, world, dt):
        if world.clock.k == 1:
            world.destroy(3)
            world.spawn(Meter, value=9)


class Scenario(Module):
    systems = [Request]
    actions = [
        Action("increment", "value", increment, (Arg(int, min=-5, max=5),), persistent=True),
        Action("steer", "motor", steer, (Arg(float, size=3),)),
        Action("reset", "value", cancel=True),
    ]

    def __init__(self, source):
        self.source = source

    def setup(self, world):
        self.world = world
        self.meter = world.spawn(Meter)
        world.spawn(Entity, velocity=(1, 0, 0))
        world.spawn(Meter, value=8)
        self.saved = world.velocity[:, 0]
        world.configure_commands(
            actions=self.actions,
            assignments=[
                Assignment(1, {1: ("increment",)}, limit=2),
                Assignment(2, {2: ("steer",)}, limit=2),
            ],
            source=self.source,
        )

    def run(self):
        simulate(self, KinematicBackend(), physics_hz=1, steps=2, seed=42)


ADD = Intent(1, "increment", (2,), 0)
MOVE = Intent(2, "steer", ((4.0, 0.0, 0.0),), 0)


def test_compute_locks_columns_old_views_and_structure_until_last_reply():
    snapshots = []

    def source(observations):
        a, b = observations
        snapshots.append(a)
        assert [target.uid for target in a.targets] == [1]
        assert [target.uid for target in b.targets] == [2]
        assert dict(b.targets[0].fields)["position"] == (4 * a.header.step, 0, 0)
        with pytest.raises(FrozenInstanceError):
            a.header.step = 4
        yield Packet(a.header, (ADD,))
        world = scene.world
        with pytest.raises(ValueError):
            scene.meter.value = 9
        with pytest.raises(ValueError):
            world.query(Meter)[[True, False]].value = 9
        with pytest.raises(ValueError):
            world.position[0] = 9
        with pytest.raises(ValueError):
            scene.saved[:] = 9
        with pytest.raises(RuntimeError, match="Compute"):
            world.spawn(Meter)
        with pytest.raises(RuntimeError, match="Compute"):
            world.destroy(1)
        yield Packet(b.header, (MOVE,))
        assert scene.meter.value == 2 * a.header.step

    scene = Scenario(source)
    scene.run()
    assert [dict(obs.targets[0].fields) for obs in snapshots] == [{"value": 0}, {"value": 2}]
    assert scene.world.position.tolist() == [[8, 0, 0]]
    assert scene.world.get(4).value == 9
    assert scene.meter.value == 4
    scene.saved[:] = 1
    assert scene.world.velocity[0, 0] == 1


def assert_failed_boundary(scene):
    world = scene.world
    assert world.clock.k == 1
    assert [item.uid for item in world.entities] == [1, 2, 3]
    assert world.get(3).value == 8
    assert world.position.tolist() == [[1, 0, 0]]
    assert world.velocity.tolist() == [[1, 0, 0]]
    assert scene.meter.value == 2
    (goal,) = world.active_actions
    assert goal.step == 0 and goal.intent == ADD
    assert not world.action_results
    scene.meter.value = 3
    assert world.query(Meter).value.tolist() == [3, 8]


@pytest.mark.parametrize(
    "corrupt",
    [
        pytest.param(lambda p: [replace(p, header=replace(p.header, step=0))], id="late"),
        pytest.param(lambda p: [replace(p, header=replace(p.header, step=2))], id="future"),
        pytest.param(lambda p: [replace(p, header=replace(p.header, run_id="old"))], id="run"),
        pytest.param(lambda p: [replace(p, header=replace(p.header, version=True))], id="version"),
        pytest.param(lambda p: [replace(p, header=replace(p.header, assignment_id=3))], id="id"),
        pytest.param(lambda p: [p, p], id="replay"),
        pytest.param(lambda p: [], id="missing"),
        pytest.param(lambda p: [replace(p, parts=2)], id="missing-part"),
        pytest.param(lambda p: [replace(p, parts=2), p], id="inconsistent-parts"),
        pytest.param(lambda p: [replace(p, part=1)], id="bad-index"),
        pytest.param(lambda p: [replace(p, intents=[MOVE])], id="format"),
        pytest.param(lambda p: [replace(p, intents=(ADD,))], id="foreign-uid"),
        pytest.param(lambda p: [replace(p, intents=(replace(MOVE, target_uid=4),))], id="unborn"),
        pytest.param(
            lambda p: [replace(p, intents=(replace(MOVE, action_id="bad"),))], id="unknown"
        ),
        pytest.param(lambda p: [replace(p, intents=(Intent(2, "reset", (), 0),))], id="forbidden"),
        pytest.param(lambda p: [replace(p, intents=(replace(MOVE, local_seq=-1),))], id="seq"),
        pytest.param(lambda p: [replace(p, intents=(replace(MOVE, args=()),))], id="arity"),
        pytest.param(
            lambda p: [replace(p, parts=2), replace(p, part=1, parts=2)], id="duplicate-seq"
        ),
        pytest.param(
            lambda p: [replace(p, parts=2), replace(p, part=1, parts=2, intents=(MOVE, MOVE))],
            id="total-limit",
        ),
        *[
            pytest.param(lambda p, x=x: [replace(p, intents=(replace(MOVE, args=(x,)),))], id=name)
            for x, name in [
                ((1.0, 2.0), "shape"),
                ((True, 1.0, 1.0), "bool"),
                ((float("nan"), 1.0, 1.0), "nan"),
                ((float("inf"), 1.0, 1.0), "inf"),
            ]
        ],
    ],
)
def test_bad_reply_aborts_entire_step(corrupt):
    def source(observations):
        a, b = observations
        yield Packet(a.header, (ADD,))
        if a.header.step == 0:
            yield Packet(b.header)
        else:
            yield from corrupt(Packet(b.header, (MOVE,)))

    scene = Scenario(source)
    with pytest.raises(ValueError):
        scene.run()
    assert_failed_boundary(scene)


@pytest.mark.parametrize("failure", ["source", "limit", "range", "handler"])
def test_compute_or_commit_failure_discards_actions_and_structure(failure):
    class Overflow(System):
        def update(self, world, dt):
            if world.clock.k == 1:
                world.spawn(Meter)

    def source(observations):
        a, b = observations
        if a.header.step == 0:
            yield Packet(a.header, (ADD,))
            yield Packet(b.header)
            return
        yield Packet(b.header, (MOVE,))
        if failure == "source":
            raise RuntimeError("exchange failed")
        amount = {"range": 6, "handler": -5}.get(failure, 1)
        yield Packet(a.header, (replace(ADD, args=(amount,)),))

    scene = Scenario(source)
    if failure == "limit":
        scene.max_entities = 3
        scene.systems = [Request, Overflow]
    error = {"source": RuntimeError, "limit": OverflowError}.get(failure, ValueError)
    with pytest.raises(error):
        scene.run()
    assert_failed_boundary(scene)
