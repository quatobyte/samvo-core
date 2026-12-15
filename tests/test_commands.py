from dataclasses import replace
from itertools import permutations

import pytest

from samvo import Agent, Entity, Field, Module, System
from samvo.backends import KinematicBackend
from samvo.commands import Action, Arg, Assignment, ConflictResolver, Intent, Packet
from samvo.core import simulate


class Unit(Agent):
    progress: int = Field(min=0)
    owns: bool
    private: int = Field(default=123, visible=False)


class Resource(Entity):
    owner: int


def advance(draft, uid, amount):
    value = draft.read(uid, "progress") + amount
    draft.set(uid, progress=value)
    if value >= 10:
        return "completed"


def claim(draft, uid):
    draft.set(uid, owns=True)
    if draft.read(3, "owner"):
        return "rejected"
    draft.set(3, owner=uid)


ACTIONS = (
    Action("advance", "motion", advance, (Arg(int, min=1),), persistent=True),
    Action("claim", "resource", claim, target_type=Unit),
    Action("stop", "motion", cancel=True),
)


class Scene(Module):
    def __init__(self, source, assignments, resolver=None):
        self.source = source
        self.assignments = assignments
        self.resolver = resolver

    def setup(self, world):
        self.world = world
        world.spawn(Unit)
        world.spawn(Unit)
        world.spawn(Resource)
        world.configure_commands(
            actions=ACTIONS,
            assignments=self.assignments,
            source=self.source,
            resolver=self.resolver,
        )

    def run(self, steps=1):
        return simulate(self, KinematicBackend(), physics_hz=4, steps=steps, seed=42)["entities"]


def test_shared_resource_channels_and_packet_permutations():
    assignments = [
        Assignment(8, {1: ("advance", "claim")}, priority=1),
        Assignment(2, {2: ("claim",)}, priority=2),
    ]
    first = (Intent(1, "advance", (4,), 3), Intent(1, "claim", (), 1))
    second = (Intent(2, "claim", (), 0),)

    def run(order):
        def source(observations):
            b, a = observations
            if len(order) == 2:
                packets = [Packet(a.header, first), Packet(b.header, second)]
            else:
                packets = [
                    Packet(a.header, first[1:], 0, 2),
                    Packet(a.header, first[:1], 1, 2),
                    Packet(b.header, second),
                ]
            return [packets[i] for i in order]

        scene = Scene(source, assignments)
        return scene.run(), scene.world.active_actions, scene.world.action_results

    expected = run((0, 1))
    entities, (goal,), results = expected
    assert entities == [
        {"uid": 1, "progress": 4, "owns": True},
        {"uid": 2, "progress": 0, "owns": False},
        {"uid": 3, "owner": 1},
    ]
    assert goal.intent == first[0]
    assert [(r.candidate.assignment_id, r.reason) for r in results] == [
        (8, "completed"),
        (2, "rejected"),
    ]
    assert run((1, 0)) == expected
    for order in permutations(range(3)):
        assert run(order) == expected


def test_active_goal_survives_silence_weak_cancel_and_completes_once():
    history = []

    def source(observations):
        weak, owner = observations
        step = owner.header.step
        history.append(
            (dict(owner.targets[0].fields)["progress"], [r.reason for r in owner.results])
        )
        yield Packet(weak.header, (Intent(1, "stop", (), 0),) if step == 1 else ())
        yield Packet(owner.header, (Intent(1, "advance", (3,), 0),) if step == 0 else ())

    scene = Scene(source, [Assignment(1, {1: ("stop",)}, 5), Assignment(2, {1: ("advance",)}, 1)])
    assert scene.run(6)[0]["progress"] == 12
    assert history == [(0, []), (3, []), (6, []), (9, []), (12, ["completed"]), (12, [])]
    assert not scene.world.active_actions


def test_owner_replaces_then_cancels_once():
    history = []

    def source(observations):
        (obs,) = observations
        history.append([(r.candidate.step, r.reason) for r in obs.results])
        intents = [
            (Intent(1, "advance", (1,), 0),),
            (Intent(1, "advance", (4,), 9),),
            (Intent(1, "stop", (), 0),),
            (),
            (),
        ]
        return [Packet(obs.header, intents[obs.header.step])]

    scene = Scene(source, [Assignment(4, {1: ("advance", "stop")})])
    assert scene.run(5)[0]["progress"] == 5
    assert history == [[], [], [(0, "replaced")], [(1, "cancelled")], []]
    assert not scene.world.active_actions


def competing(observations):
    for obs in reversed(observations):
        value = obs.header.assignment_id
        yield Packet(obs.header, (Intent(1, "advance", (5,), 3), Intent(1, "advance", (value,), 1)))


BOTH = [Assignment(i, {1: ("advance",)}) for i in (2, 1)]


def test_default_ties_and_custom_resolver_receive_stable_order():
    class ChooseLast(ConflictResolver):
        def resolve(self, candidates, active):
            assert [c.order for c in candidates] == [
                (100, 1, 1),
                (100, 1, 3),
                (100, 2, 1),
                (100, 2, 3),
            ]
            if active is not None:
                assert active.assignment_id == 2 and active.step == 0
                return active
            return candidates[-1]

    assert Scene(competing, BOTH).run()[0]["progress"] == 1
    assert Scene(competing, BOTH, ChooseLast()).run(2)[0]["progress"] == 10


def test_resolver_cannot_forge_a_winner():
    class Forge(ConflictResolver):
        def resolve(self, candidates, active):
            return replace(candidates[0], priority=0)

    scene = Scene(competing, BOTH, Forge())
    with pytest.raises(ValueError, match="ConflictResolver"):
        scene.run()
    assert scene.world.get(1).progress == 0
    assert not scene.world.active_actions


@pytest.mark.parametrize(("removed", "reason"), [(1, "target_removed"), (2, "owner_removed")])
def test_removal_ends_goal_without_transferring_rights_to_reused_slot(removed, reason):
    class Remove(System):
        def update(self, world, dt):
            if world.clock.k == 1:
                world.destroy(removed)
                world.spawn(Unit)

    observed = []

    def source(observations):
        observed.append([[t.uid for t in obs.targets] for obs in observations])
        for obs in observations:
            intents = (Intent(1, "advance", (1,), 0),) if obs.header.step == 0 else ()
            yield Packet(obs.header, intents)

    scene = Scene(source, [Assignment(1, {1: ("advance",)}, owner_uid=2)])
    scene.systems = [Remove]
    scene.run(2)
    assert not scene.world.active_actions
    assert [r.reason for r in scene.world.action_results] == [reason]
    assert scene.world.get(4).progress == 0
    scene.run(3)
    assert observed[-1] == ([[]] if removed == 1 else [])
    assert not scene.world.action_results


def test_commit_writes_follow_uid_when_last_row_moves():
    class Swap(System):
        def update(self, world, dt):
            world.destroy(1)
            world.spawn(Unit, progress=7)

    def source(observations):
        yield Packet(observations[0].header, (Intent(2, "advance", (3,), 0),))

    scene = Scene(source, [Assignment(1, {2: ("advance",)})])
    scene.systems = [Swap]
    scene.max_entities = 3
    scene.run()
    assert scene.world.query(Unit).progress.tolist() == [3, 7]
