from multiprocessing import active_children
from textwrap import dedent

import pytest

from samvo import Agent, Module
from samvo.backends import KinematicBackend
from samvo.commands import Action, Arg
from samvo.communication import Communication
from samvo.core import simulate
from samvo.programs import Program
from samvo.runtime import ProgramError, Runtime


class Meter(Agent):
    value: int = 0


RECORD = ("record",)
DEFAULT_RUNTIME = Runtime()
DEFAULT_COMMUNICATION = Communication()


class Scene(Module):
    controller_modes = ("agent", "group")

    def __init__(self, *programs, runtime=DEFAULT_RUNTIME, change=None):
        self.programs = programs
        self.runtime = runtime
        self.change = change
        self.trace = []

    def setup(self, world):
        self.world = world
        for _ in range(4):
            world.spawn(Meter)
        if self.change:
            world.schedule(1, self.change)

        def record(draft, uid, value):
            self.trace.append((world.clock.k, uid, value))
            draft.set(uid, value=value)

        world.configure_programs(
            actions=[Action("record", "display", record, (Arg(int),))],
            programs=self.programs,
            runtime=self.runtime,
        )

    def run(self, *, seed=42, communication=DEFAULT_COMMUNICATION):
        before = {child.pid for child in active_children()}
        try:
            return simulate(
                self,
                KinematicBackend(),
                physics_hz=4,
                steps=4,
                seed=seed,
                communication=communication,
            )
        finally:
            assert {child.pid for child in active_children()} <= before


def behavior(tmp_path, body):
    path = tmp_path / "trusted program.py"
    path.write_text("from samvo.player import AgentController\n" + dedent(body), encoding="utf-8")
    return path


def test_static_pools_are_disjoint_and_new_uids_do_not_move_neighbors():
    def replace(world):
        world.destroy(2)
        world.spawn(Meter)

    scene = Scene(
        Program("agent", "Probe", RECORD, scope=Meter, participant="left"),
        Program("agent", "Probe", RECORD, scope=3, participant="right", priority=1),
        runtime=Runtime(workers=2),
        change=replace,
    )
    scene.run()
    pids = {}
    for _, uid, pid in scene.trace:
        assert pids.setdefault(uid, pid) == pid
    assert pids[1] == pids[5] and pids[2] == pids[4]
    assert len({pids[1], pids[2], pids[3]}) == 3


def test_same_trace_private_state_events_and_rng_across_placements(tmp_path):
    path = behavior(
        tmp_path,
        """
        owners = []
        class Behavior(AgentController):
            seen = []
            def on_start(self):
                owners.append(self.uid)
                self.messages = 0
            def on_message(self, message):
                self.messages += 1
            def on_tick(self):
                assert owners == [self.uid]
                self.seen.append(self.uid)
                assert self.seen == [self.uid] * len(self.seen)
                self.send('broadcast', b'hi')
                value = len(self.seen) * 10**9 + self.messages * 10**6
                self.command(self.uid, 'record', value + int(self.rng.integers(10**6)))
        """,
    )

    def run(workers, seed=42, remove=False):
        scene = Scene(
            Program("agent", path, RECORD, scope=Meter),
            runtime=Runtime(workers=workers, trust="trusted"),
            change=(lambda w: w.destroy(2)) if remove else None,
        )
        result = scene.run(seed=seed)
        return scene.trace, result, scene.world.action_results

    reference = run(1)
    assert run(3) == reference
    trace = reference[0]
    assert [v // 10**6 for _, uid, v in trace if uid == 1] == [1000, 2003, 3006, 4009]
    assert len({v for k, _, v in trace if k == 0}) == 4
    assert run(1, seed=43)[0] != trace
    remaining = run(2, remove=True)[0]
    assert [v % 10**6 for _, uid, v in remaining if uid == 3] == [
        v % 10**6 for _, uid, v in trace if uid == 3
    ]


@pytest.mark.parametrize(
    "reason, operation, limit",
    [
        ("instructions", "while True: pass", 2000),
        ("timeout_s", "sum(range(10**9))", 0.3),
        ("memory_bytes", "self.buffer = b'x' * (144 * 1024**2)", 128 * 1024**2),
        ("commands", "self.command(self.uid, 'record', 88)", 1),
        ("messages", "self.send('broadcast', b'x')", 0),
        ("message_bytes", "self.send('broadcast', b'xx')", 1),
    ],
)
def test_limit_aborts_every_participant_without_partial_commit(tmp_path, reason, operation, limit):
    path = behavior(
        tmp_path,
        f"""
        class Behavior(AgentController):
            def on_tick(self):
                self.command(self.uid, 'record', 7)
                if self.observation.header.step == 1:
                    {operation}
        """,
    )
    options = {reason: limit} if reason in ("instructions", "timeout_s", "memory_bytes") else {}
    communication = Communication(
        limit=limit if reason == "messages" else 1,
        max_bytes=limit if reason == "message_bytes" else 2,
    )
    scene = Scene(
        Program("agent", "Counter", RECORD, scope=1, participant="left"),
        Program("agent", path, RECORD, scope=2, participant="right", limit=1),
        runtime=Runtime(trust="trusted", **options),
        change=lambda w: w.destroy(4),
    )
    with pytest.raises(ProgramError) as failure:
        scene.run(communication=communication)
    error = failure.value
    assert error.reason == reason and error.participant == "right"
    assert error.step == scene.world.clock.k == 1
    assert str(limit) in str(error) and "last_completed=1" in str(error)
    if reason == "memory_bytes":
        assert "UID=" not in str(error) and "peak=" in str(error)
    else:
        assert "trusted program.py, UID=2, assignment=1, step=1" in str(error)
        if reason != "timeout_s":
            assert "on_tick" in str(error)
    assert scene.trace == [(0, 1, 1), (0, 2, 7)]
    assert [(e.uid, e.value) for e in scene.world.entities] == [(1, 1), (2, 7), (3, 0), (4, 0)]


def test_handlers_and_tick_share_one_instruction_budget(tmp_path):
    path = behavior(
        tmp_path,
        """
        class Behavior(AgentController):
            def work(self):
                value = 0
                for i in range(200):
                    value += i
            def on_message(self, message):
                self.work()
            def on_tick(self):
                self.work()
                self.command(self.uid, 'record', 1)
        """,
    )
    scene = Scene(
        Program("agent", "Publisher", (), scope=1),
        Program("agent", path, RECORD, scope=2),
        runtime=Runtime(trust="trusted", instructions=2000),
    )
    with pytest.raises(ProgramError, match="instructions.*last_completed=1") as failure:
        scene.run()
    assert "on_tick" in str(failure.value)
    assert scene.trace == [(0, 2, 1)]


def test_no_shared_modules_or_implicit_trust(tmp_path):
    path = behavior(
        tmp_path,
        """
        import multiprocessing.shared_memory
        class Behavior(AgentController):
            def on_tick(self):
                self.command(self.uid, 'record', 7)
        """,
    )
    program = Program("agent", path, RECORD, scope=1)
    with pytest.raises(ValueError, match="trusted"):
        Scene(program).run()
    with pytest.raises(ProgramError, match="ImportError") as failure:
        Scene(program, runtime=Runtime(trust="trusted")).run()
    assert "multiprocessing.shared_memory" in str(failure.value)


def test_participant_cannot_expand_command_scope(tmp_path):
    path = behavior(
        tmp_path,
        """
        class Behavior(AgentController):
            def on_tick(self):
                assert len(self.observation.targets) == 1
                self.command(1, 'record', 7)
        """,
    )
    scene = Scene(
        Program("agent", "Counter", RECORD, scope=1, participant="left"),
        Program("agent", path, RECORD, scope=2, participant="right"),
        runtime=Runtime(trust="trusted"),
    )
    with pytest.raises(ValueError, match="Нет прав.*UID 1"):
        scene.run()
    assert not scene.trace and scene.world.clock.k == 0


def test_unsupported_isolation_fails_closed():
    with pytest.raises(ValueError, match="Нет проверенной изоляции"):
        Runtime(trust="untrusted")
    with pytest.raises(ValueError, match="профиль"):
        Runtime(trust="typo")
    with pytest.raises(ValueError, match="participant"):
        Scene(Program("agent", "Counter", RECORD, scope=1, participant=" ")).run()


@pytest.mark.parametrize(
    "name, value",
    [
        ("workers", True),
        ("workers", 0),
        ("instructions", -1),
        ("memory_bytes", 0),
        ("timeout_s", float("nan")),
        ("timeout_s", 0),
    ],
)
def test_invalid_runtime_limits(name, value):
    with pytest.raises(ValueError, match=name):
        Runtime(**{name: value})
