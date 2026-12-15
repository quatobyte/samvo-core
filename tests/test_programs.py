import os
import sys
from multiprocessing import active_children

import pytest

from samvo import Agent, Field, Module
from samvo.backends import Body3D, KinematicBackend
from samvo.commands import Action, Arg
from samvo.core import simulate
from samvo.programs import Program
from samvo.runtime import ProgramError
from samvo.sensors import Contact


class Meter(Agent):
    value: int = 0
    secret: int = Field(default=42, visible=False)


class Scene(Module):
    controller_modes = ("agent", "group", "team")

    def __init__(self, *programs, persistent=False, events=()):
        self.programs = programs
        self.events = events
        self.persistent = persistent
        self.history = []

    def record(self, draft, uid, value):
        self.history.append((self.world.clock.k, uid, value))
        draft.set(uid, value=value)

    def setup(self, world):
        self.world = world
        for uid in (1, 2, 3):
            world.spawn(Meter)
            if uid != 3:
                world.groups.add("red", uid)
            if uid != 1:
                world.groups.add("blue", uid)
        for step, callback in self.events:
            world.schedule(step, callback)
        action = Action("record", "display", self.record, (Arg(int),), persistent=self.persistent)
        world.configure_programs(actions=[action], programs=self.programs)

    def run(self, steps=3):
        simulate(self, KinematicBackend(), physics_hz=4, steps=steps, seed=42)
        return {item.uid: item.value for item in self.world.entities}


RECORD = ("record",)


def test_class_instances_follow_uids_and_not_reused_slots():
    def replace(world):
        world.destroy(2)
        world.spawn(Meter)

    scene = Scene(Program("agent", "Counter", RECORD, scope=Meter), events=[(0, replace)])
    scene.controller_modes = ("agent",)
    assert scene.run() == {1: 3, 3: 3, 4: 2}
    assert scene.history == [
        (0, 1, 1),
        (0, 3, 1),
        (1, 1, 2),
        (1, 3, 2),
        (1, 4, 1),
        (2, 1, 3),
        (2, 3, 3),
        (2, 4, 2),
    ]


def test_one_spawn_worker_private_globals_public_fields_and_shutdown():
    scene = Scene(Program("agent", "Probe", RECORD, scope=Meter))
    values = scene.run()
    (pid,) = set(values.values())
    assert pid != os.getpid()
    assert {value for _, _, value in scene.history} == {pid}
    assert "samvo._fixtures" not in sys.modules
    assert pid not in {child.pid for child in active_children()}


def test_one_group_instance_survives_membership_changes_and_empty_scope():
    scene = Scene(
        Program("group", "GroupCounter", {1: RECORD, 3: RECORD}, scope="red"),
        events=[
            (1, lambda w: w.groups.discard("red", 1)),
            (2, lambda w: w.groups.add("red", 3)),
            (3, lambda w: w.groups.add("red", 1)),
        ],
    )
    scene.controller_modes = ("group",)
    assert scene.run(4) == {1: 4, 2: 0, 3: 4}
    assert scene.history == [(0, 1, 1), (2, 3, 3), (3, 1, 4), (3, 3, 4)]
    assert {r.candidate.assignment_id for r in scene.world.action_results} == {0}


def test_group_exit_revokes_persistent_command_between_activations():
    scene = Scene(
        Program("group", "GroupCounter", {2: RECORD}, scope="blue", frequency=1),
        persistent=True,
        events=[(1, lambda w: w.groups.discard("blue", 2))],
    )
    scene.run(2)
    assert scene.history == [(0, 2, 1)]
    assert not scene.world.active_actions
    assert [r.reason for r in scene.world.action_results] == ["scope_lost"]


@pytest.mark.parametrize("priority, expected", [(10, 2), (20, 1), (30, 1)])
def test_team_competes_with_class_group_by_priority_then_id(priority, expected):
    scene = Scene(
        Program("group", "GroupCounter", {1: RECORD, 2: RECORD}, scope="Meter", priority=20),
        Program("team", "TeamSize", {2: RECORD, 3: RECORD}, priority=priority),
    )
    assert scene.run(1) == {1: 1, 2: expected, 3: 2}


@pytest.mark.parametrize(
    "program, error",
    [
        (Program("team", "TeamSize", {1: RECORD}), "не разрешён"),
        (Program("class", "Counter", RECORD, scope=Meter), "не разрешён"),
        (Program("agent", "GroupCounter", RECORD, scope=1), "фикстура"),
        (Program("agent", "external.py:Behavior", RECORD, scope=1), "фикстура"),
        (Program("agent", "Counter", RECORD, scope=1, frequency=3), "strict"),
    ],
)
def test_only_declared_modes_and_builtin_fixtures(program, error):
    scene = Scene(program)
    scene.controller_modes = ("agent",)
    with pytest.raises(ValueError, match=error):
        scene.run()
    assert scene.world.clock.k == 0


@pytest.mark.parametrize("scope, allowed", [("red", 1), ("blue", 3)])
def test_overlap_does_not_authorize_another_controllers_target(scope, allowed):
    scene = Scene(
        Program("agent", "Counter", RECORD, scope=2),
        Program("group", "Trespass", {allowed: RECORD}, scope=scope),
    )
    with pytest.raises(ValueError, match="Нет прав.*UID 2"):
        scene.run()
    assert not scene.history and scene.world.clock.k == 0


@pytest.mark.parametrize(
    "rights, limit, exception, error",
    [((), 1, ValueError, "Нет прав"), (RECORD, 0, ProgramError, "лимит")],
)
def test_core_checks_worker_commands_before_any_handler(rights, limit, exception, error):
    scene = Scene(
        Program("agent", "Counter", RECORD, scope=1),
        Program("agent", "Counter", rights, scope=2, limit=limit),
    )
    with pytest.raises(exception, match=error):
        scene.run()
    assert not scene.history and scene.world.clock.k == 0


def test_events_keep_delivery_order_across_slow_ticks():
    history = []

    class Contacts(Module):
        controller_modes = ("agent",)

        def setup(self, world):
            world.spawn(Body3D, radius=1)
            world.spawn(Body3D, radius=1, position=(2, 0, 0))
            world.add_sensor(2, "touch", Contact())

            def record(draft, uid, trace):
                history.append((world.clock.k, trace))

            world.configure_programs(
                actions=[Action("record", "trace", record, (Arg(int),))],
                programs=[
                    Program("agent", "Publisher", (), scope=1),
                    Program("agent", "Recorder", RECORD, scope=2, frequency=2),
                ],
            )

    simulate(Contacts(), KinematicBackend(), physics_hz=4, steps=5, seed=42)
    # 1=start, 2=measurement, 5=collision, 3=message, 4=result, 9=tick.
    assert history == [(0, 1259), (2, 4253259), (4, 425259)]


def test_handler_failure_discards_whole_step_and_joins_worker():
    def change(world):
        world.destroy(3)
        world.spawn(Meter)

    scene = Scene(
        Program("agent", "Counter", RECORD, scope=1),
        Program("agent", "Publisher", (), scope=3),
        Program("agent", "Failing", RECORD, scope=2),
        events=[(1, change)],
    )
    before = {child.pid for child in active_children()}
    with pytest.raises(RuntimeError, match="Failing, UID=2, assignment=2, step=1") as failure:
        scene.run()
    assert "on_message" in str(failure.value) and "message failed" in str(failure.value)
    assert {child.pid for child in active_children()} <= before
    assert scene.history == [(0, 1, 1), (0, 2, 7)]
    assert scene.world.clock.k == 1
    assert [(item.uid, item.value) for item in scene.world.entities] == [(1, 1), (2, 7), (3, 0)]
