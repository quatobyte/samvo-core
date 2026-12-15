import pytest

from samvo import Agent, Entity, Module, System, World
from samvo.backends import KinematicBackend
from samvo.commands import Action, Assignment, Intent, Packet
from samvo.communication import Communication, Send
from samvo.core import simulate
from samvo.sensors import Position


def test_static_queue_orders_before_systems_and_cancels_removed_sources():
    seen = []

    class Recorder(System):
        def update(self, world, dt):
            seen.append((world.clock.k, "system"))
            if world.clock.k == 0:
                world.destroy(2)
                world.spawn(Agent)

    class Scene(Module):
        systems = [Recorder]

        def setup(self, world):
            world.spawn(Agent)
            world.spawn(Agent)
            for k, priority, uid, name in (
                (1, 0, 2, "deleted"),
                (2, 0, 1, "end boundary"),
                (1, 100, 1, "late"),
                (0, 2, 2, "b"),
                (0, 2, 1, "a-1"),
                (0, 1, 2, "first"),
                (0, 2, 1, "a-2"),
            ):
                world.schedule(
                    k,
                    lambda w, n=name: seen.append((w.clock.k, n)),
                    priority=priority,
                    source_uid=uid,
                )

    simulate(Scene(), KinematicBackend(), physics_hz=4, steps=2)
    assert seen == [
        (0, "first"),
        (0, "a-1"),
        (0, "a-2"),
        (0, "b"),
        (0, "system"),
        (1, "late"),
        (1, "system"),
    ]


def test_static_queue_rejects_bad_registration_and_late_changes():
    world = World()
    for step in (True, -1, 1.5):
        with pytest.raises(ValueError):
            world.schedule(step, lambda w: None)
    with pytest.raises(ReferenceError):
        world.schedule(1, lambda w: None, source_uid=13)
    world.prepare()
    with pytest.raises(RuntimeError):
        world.schedule(1, lambda w: None)


def test_registration_rng_is_independent_of_world_and_other_system_draws():
    def run(seed, extra):
        samples = []

        class Draw(System):
            def initialize(self, world):
                self.index = len(samples)
                samples.append([])

            def update(self, world, dt):
                if self.index == 0:
                    world.rng.random(extra)
                    self.rng.random(extra)
                samples[self.index].append(self.rng.random())

        class Scene(Module):
            systems = (Draw, Draw)

            def setup(self, world):
                self.world = world

        scene = Scene()
        simulate(scene, KinematicBackend(), physics_hz=4, steps=3, seed=seed)
        for key in [("uid", 1), ("uid", "1"), ("assignment", 1)]:
            samples.append([scene.world.rng_for(*key).random() for _ in range(3)])
        return samples

    base = run(42, 0)
    assert base == run(42, 0)
    assert len(set(map(tuple, base))) == len(base)
    assert base[1:] == run(42, 17)[1:]
    assert base[1:] != run(43, 0)[1:]


def test_rare_owner_accumulates_separate_feedback_and_measurements_until_activation():
    received = []

    def source(observations):
        for obs in observations:
            received.append(obs)
            start = obs.header.assignment_id == 1 and obs.header.step == 0
            command = (Intent(1, "hold", (), 0),) if start else ()
            yield Packet(obs.header, command)

    class Scene(Module):
        def setup(self, world):
            world.spawn(Entity, velocity=(10, 0, 0))
            world.add_sensor(1, "location", Position())
            world.configure_commands(
                actions=[Action("hold", "move", lambda draft, uid: None)],
                assignments=[
                    Assignment(
                        1, {1: ("hold",)}, owner_uid=1, frequency=3, scheduling="accumulator"
                    ),
                    Assignment(2, {}, owner_uid=1, frequency=5),
                ],
                source=source,
            )

    simulate(Scene(), KinematicBackend(), physics_hz=10, steps=8)
    a, b = ([o for o in received if o.header.assignment_id == key] for key in (1, 2))
    assert [o.header.step for o in a] == [0, 4, 7]
    assert [[m.step for m in o.measurements] for o in a] == [[0], [1, 2, 3, 4], [5, 6, 7]]
    assert [m.readings[0].value[0] for o in a for m in o.measurements] == list(range(8))
    assert [[r.reason for r in o.results] for o in a] == [[], ["completed"], []]
    assert [[m.step for m in o.measurements] for o in b] == [[0], [1, 2], [3, 4], [5, 6]]
    assert all(not o.results for o in b)


def test_equal_due_messages_use_priority_sender_and_sequence_not_packet_order():
    def run(reverse):
        delivered = []

        def source(observations):
            packets = []
            for obs in observations:
                if obs.header.assignment_id == 4:
                    delivered.extend((obs.header.step, m.payload) for m in obs.messages)
                if obs.header.step or obs.header.assignment_id == 4:
                    packets.append(Packet(obs.header))
                    continue
                for seq in (1, 0):
                    data = bytes([obs.header.assignment_id, seq])
                    send = Send("send", data, seq, target_uid=4)
                    packets.append(Packet(obs.header, part=seq, parts=2, messages=(send,)))
            return reversed(packets) if reverse else packets

        class Scene(Module):
            def setup(self, world):
                for _ in range(4):
                    world.spawn(Agent)
                world.configure_commands(
                    actions=[],
                    assignments=[
                        Assignment(i, {}, priority=p, owner_uid=uid, limit=0)
                        for i, p, uid in [(1, 5, 2), (2, 5, 1), (3, 0, 3), (4, 0, 4)]
                    ],
                    source=source,
                )

        simulate(
            Scene(),
            KinematicBackend(),
            physics_hz=100,
            steps=9,
            communication=Communication(delay=0.07, limit=2),
        )
        return delivered

    assert run(True) == run(False) == [(7, bytes([i, seq])) for i in (3, 2, 1) for seq in (0, 1)]
