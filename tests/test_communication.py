from dataclasses import FrozenInstanceError, replace

import pytest

from samvo import Agent, Entity, Module, World
from samvo.backends import KinematicBackend
from samvo.commands import Action, Assignment, Intent, Packet
from samvo.communication import Communication, Message, Send, route
from samvo.core import simulate
from samvo.events import MESSAGE


class Network(Module):
    """Доверенный обмен. Ключи почты — пара (назначение, шаг)."""

    def __init__(self, outgoing, *, events=(), extra=()):
        self.outgoing = outgoing
        self.events = events
        self.extra = extra
        self.inbox = {}

    def setup(self, world):
        self.world = world
        for x in (0, 2, 3):
            world.spawn(Entity, position=(x, 0, 0))
        world.spawn(Agent)
        for uid in (1, 2, 4):
            world.groups.add("red", uid)
        for uid in (2, 3):
            world.groups.add("blue", uid)
        for step, callback in self.events:
            world.schedule(step, callback)
        assignments = [Assignment(uid, {}, owner_uid=uid, limit=0) for uid in range(1, 5)]
        world.configure_commands(
            actions=[], assignments=[*assignments, *self.extra], source=self.source
        )

    def source(self, observations):
        for obs in reversed(observations):
            key = obs.header.assignment_id, obs.header.step
            self.inbox[key] = obs.messages
            yield Packet(obs.header, messages=self.outgoing.get(key, ()))

    def run(self, steps=2, seed=42, **options):
        simulate(
            self,
            KinematicBackend(),
            physics_hz=4,
            steps=steps,
            seed=seed,
            communication=Communication(**options),
        )
        return self.inbox


def test_modes_union_self_and_stable_order_despite_reversed_replies():
    sends = (
        Send("send", b"direct", 0, target_uid=4),
        Send("broadcast", b"all", 1),
        Send("send_group", b"union", 2, groups=("blue", "red", "blue")),
        Send("send_nearby", b"near", 3, radius=2),
        Send("send_group", b"class", 4, groups=("Entity",)),
        Send("send", b"self", 5, target_uid=1),
    )
    inbox = Network({(1, 0): sends[::-1], (3, 0): (Send("send", b"other", 0, target_uid=2),)}).run(
        steps=3, loss=0
    )
    expected = tuple(Message(1, 0, s.payload, s.local_seq) for s in sends)
    direct, broadcast, union, near, by_class, self_message = expected
    assert inbox[1, 1] == (self_message,)
    assert inbox[2, 1] == (broadcast, union, near, by_class, Message(3, 0, b"other", 0))
    assert inbox[3, 1] == (broadcast, union, by_class)
    assert inbox[4, 1] == (direct, broadcast, union)
    assert all(not inbox[uid, step] for uid in range(1, 5) for step in (0, 2))
    with pytest.raises(FrozenInstanceError):
        inbox[2, 1][0].payload = b"changed"


def test_max_range_caps_every_mode_and_skips_nonspatial_recipients():
    sends = (
        Send("send", b"edge", 0, target_uid=2),
        Send("send", b"far", 1, target_uid=3),
        Send("broadcast", b"all", 2),
        Send("send_group", b"group", 3, groups=("red", "blue")),
        Send("send_nearby", b"large", 4, radius=5),
        Send("send_nearby", b"small", 5, radius=1),
    )
    inbox = Network({(1, 0): sends}).run(max_range=2)
    assert [m.payload for m in inbox[2, 1]] == [b"edge", b"all", b"group", b"large"]
    assert not inbox[1, 1] and not inbox[3, 1] and not inbox[4, 1]
    with pytest.raises(ValueError):
        Network({(4, 0): (sends[4],)}).run()


def test_delayed_group_uses_members_and_positions_at_send_time():
    def move(world):
        world.groups.discard("red", 2)
        world.groups.add("red", 3)
        world.get(2).position = (9, 0, 0)
        world.get(3).position = (1, 0, 0)

    request = Send("send_group", b"red", 0, groups=("red",))
    inbox = Network({(1, 0): (request,), (1, 1): (request,)}, events=[(1, move)]).run(
        steps=4, max_range=2, delay=0.26
    )
    assert {key: msgs for key, msgs in inbox.items() if msgs} == {
        (2, 2): (Message(1, 0, b"red", 0),),
        (3, 3): (Message(1, 1, b"red", 0),),
    }


def test_each_assignment_accumulates_until_its_own_activation():
    request = Send("send", b"data", 0, target_uid=2)
    outgoing = {(1, k): (request,) for k in range(4)}
    slow = Assignment(9, {}, owner_uid=2, frequency=1)
    inbox = Network(outgoing, extra=[slow]).run(steps=9, delay=0.26)
    sent = tuple(Message(1, k, b"data", 0) for k in range(4))
    assert {k: msgs for (key, k), msgs in inbox.items() if key == 9} == {
        0: (),
        4: sent[:3],
        8: sent[3:],
    }
    assert [inbox[2, k] for k in range(2, 6)] == [(message,) for message in sent]


def test_link_losses_repeat_and_survive_removal_of_an_earlier_recipient():
    outgoing = {(1, k): (Send("broadcast", b"data", 0),) for k in range(32)}

    def delivered(seed=42, loss=0.5, events=()):
        inbox = Network(outgoing, events=events).run(steps=33, seed=seed, loss=loss)
        return tuple(tuple(msg.step for k in range(33) for msg in inbox[uid, k]) for uid in (3, 4))

    assert delivered(loss=1) == ((), ())
    baseline = delivered()
    assert all(0 < len(link) < 32 for link in baseline)
    assert baseline[0] != baseline[1]
    assert baseline == delivered() == delivered(events=[(7, lambda w: w.destroy(2))])
    assert baseline != delivered(seed=43)


def test_class_groups_are_exact_reserved_and_track_setup_deletions():
    class Radio(Agent):
        pass

    class Later(Agent):
        pass

    world = World()
    first = world.spawn(Agent)
    second = world.spawn(Radio)
    groups = world.groups
    assert groups.members("Agent") == (first.uid,)
    assert groups.members("Radio") == (second.uid,)
    with pytest.raises(ValueError):
        groups.add("Agent", second.uid)
    with pytest.raises(ValueError):
        groups.discard("Radio", second.uid)
    groups.add("Later", first.uid)
    with pytest.raises(ValueError):
        world.spawn(Later)
    assert groups.members("Later") == (first.uid,)
    world.destroy(first.uid)
    assert not groups.members("Agent") and not groups.members("Later")
    with pytest.raises(ReferenceError):
        groups.add("Later", first.uid)


def test_compute_blocks_group_changes_until_all_packets_arrive():
    class Locked(Network):
        def source(self, observations):
            for packet in super().source(observations):
                yield packet
                groups = self.world.groups
                with pytest.raises(RuntimeError, match="Compute"):
                    groups.add("red", 3)
                with pytest.raises(RuntimeError, match="Compute"):
                    groups.discard("red", 2)
                with pytest.raises(RuntimeError, match="Compute"):
                    groups.remove(2)
                assert groups.members("red") == (1, 2, 4)

    scene = Locked({})
    scene.run(steps=1)
    scene.world.groups.discard("red", 2)
    assert scene.world.groups.members("red") == (1, 4)


def test_replacement_does_not_inherit_mail_or_groups_of_deleted_uid():
    def replace_member(world):
        world.destroy(2)
        world.spawn(Entity)
        assert route(world, 1, Send("broadcast", b"", 0)) == (3, 4)
        assert not route(world, 2, Send("broadcast", b"", 0))
        assert not route(world, 1, Send("send", b"", 0, target_uid=2))

    request = Send("send", b"old", 0, target_uid=2)
    scene = Network({(1, 0): (request,)}, events=[(1, replace_member)])
    scene.max_entities = 4
    inbox = scene.run(steps=2, delay=0.5)
    assert not any(inbox.values())
    assert not list(scene.world._events.due(2, MESSAGE))
    assert scene.world.groups.members("Entity") == (1, 3, 5)
    assert scene.world.groups.members("red") == (1, 4)
    assert scene.world.groups.members("blue") == (3,)
    with pytest.raises(ValueError):
        route(scene.world, 1, request)


@pytest.mark.parametrize(
    "options",
    [
        {"max_range": -1},
        {"max_range": float("inf")},
        {"delay": float("nan")},
        {"delay": -0.5},
        {"loss": -0.1},
        {"loss": 1.1},
        {"loss": True},
        {"max_bytes": 1.5},
        {"max_bytes": -1},
        {"limit": False},
        {"limit": -1},
    ],
)
def test_reject_invalid_communication_options(options):
    with pytest.raises(ValueError):
        Communication(**options)


VALID = Send("send", b"ok", 0, target_uid=2)
NEXT = replace(VALID, local_seq=1)


class Split(Module):
    def __init__(self, last_part, owner=1):
        self.last_part = last_part
        self.owner = owner

    def setup(self, world):
        self.world = world
        world.spawn(Entity)
        world.spawn(Entity)
        world.schedule(0, lambda w: w.spawn(Entity))

        def move(draft, uid):
            draft.set(uid, velocity=(4, 0, 0))

        world.configure_commands(
            actions=[Action("move", "motion", move)],
            assignments=[
                Assignment(1, {1: ("move",)}, owner_uid=self.owner, limit=2),
                Assignment(2, {}, owner_uid=2),
            ],
            source=self.source,
        )

    def source(self, observations):
        a, b = observations
        self.received = b.messages
        yield Packet(b.header)
        if a.header.step == 0:
            yield Packet(a.header, (Intent(1, "move", (), 0),), parts=2, messages=(VALID,))
            yield Packet(a.header, part=1, parts=2, messages=self.last_part)
        else:
            yield Packet(a.header)

    def run(self):
        simulate(
            self,
            KinematicBackend(),
            physics_hz=4,
            steps=2,
            seed=42,
            communication=Communication(limit=2, max_bytes=2),
        )


def test_message_and_command_budgets_and_sequences_are_independent():
    scene = Split((NEXT,))
    scene.run()
    assert scene.world.get(1).position.tolist() == [2, 0, 0]
    assert scene.received == (Message(1, 0, b"ok", 0), Message(1, 0, b"ok", 1))


@pytest.mark.parametrize(
    "last_part",
    [
        [NEXT],
        (b"not a Send",),
        (NEXT, replace(NEXT, local_seq=2)),
        (VALID,),
        (replace(NEXT, local_seq=True),),
        (replace(NEXT, local_seq=-1),),
        (replace(NEXT, payload=bytearray(b"ok")),),
        (replace(NEXT, payload=b"abc"),),
        (replace(NEXT, target_uid=True),),
        (replace(NEXT, target_uid=3),),
        (replace(NEXT, target_uid=None),),
        (replace(NEXT, mode="broadcast"),),
        (Send("unknown", b"", 1),),
        (Send("send_group", b"", 1, groups=("missing",)),),
        (Send("send_group", b"", 1, groups=["Entity"]),),
        (Send("send_group", b"", 1),),
        (Send("send_nearby", b"", 1, radius=-1),),
        (Send("send_nearby", b"", 1, radius=float("nan")),),
    ],
)
def test_bad_message_in_last_part_discards_mail_actions_and_births(last_part):
    scene = Split(last_part)
    with pytest.raises(ValueError):
        scene.run()
    world = scene.world
    assert world.clock.k == 0
    assert [item.uid for item in world.entities] == [1, 2]
    assert world.get(1).velocity.tolist() == [0, 0, 0]
    assert not list(world._events.due(100, MESSAGE))


def test_right_to_issue_commands_does_not_grant_a_sender_uid():
    with pytest.raises(ValueError):
        Split((NEXT,), owner=None).run()
