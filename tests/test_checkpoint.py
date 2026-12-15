import json
import os
import subprocess
import sys
from textwrap import dedent

import pytest

from samvo import Agent, Entity, Module, System
from samvo.backends import KinematicBackend, NodeBackend, Walker
from samvo.checkpoint import CheckpointError
from samvo.commands import Action, Assignment, Intent, Packet
from samvo.core import simulate
from samvo.project import scaffold
from samvo.records import Journal, Replay


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "space in path" / "project"
    scaffold(root)
    (root / "configs/world.yaml").write_text(
        "physics_hz: 5\nsteps: 11\nseed: 42\ncommunication: {delay: 0.4}\n", encoding="utf-8"
    )
    (root / "module.py").write_text(
        dedent("""
        from pathlib import Path
        from samvo import Agent, Entity, Field, Module, System
        from samvo.commands import Action, Arg
        from samvo.programs import Program
        from samvo.runtime import Runtime
        from samvo.sensors import Sensor

        def note(text):
            with Path(__file__).with_name("trace").open("a") as f:
                print(text, file=f)

        class Meter(Agent):
            value: int
            count: int
            events: int
            secret: int = Field(default=7, visible=False)

        class Pulse(System):
            frequency = 2
            scheduling = "accumulator"

            def __init__(self):
                note("constructor")

            def initialize(self, world):
                note("initialize")
                self.total = 0

            def update(self, world, dt):
                note(f"update {world.clock.k} {dt}")
                self.total += int(self.rng.integers(30)) + int(world.rng.integers(100))
                world.get(1).secret += self.total + round(dt * 5)

            def shutdown(self, world):
                note("shutdown")

        class Sample(Sensor):
            def prepare(self, world, uid):
                note("prepare")
                self.counter = 0

            def measure(self, world, uid, rng):
                self.counter += 1
                yield self.counter + int(rng.integers(100)), 1

        def change(world):
            world.destroy(2)
            world.spawn(Meter)

        def add(world):
            world.spawn(Meter)
            world.groups.add("red", 3)

        def record(draft, uid, n, events):
            draft.set(uid, value=draft.read(uid, "value") + n + draft.read(uid, "secret"),
                      count=draft.read(uid, "count") + 1, events=events)

        class Demo(Module):
            systems = (Pulse,)
            controller_modes = ("agent",)
            max_entities = 5

            def setup(self, world):
                note("setup")
                for _ in range(3):
                    world.spawn(Meter)
                world.spawn(Entity, velocity=(1, 0, 0))
                world.groups.add("red", 1)
                world.schedule(1, change)
                world.schedule(4, self.replace)
                world.add_sensor(1, "sample", Sample(), frequency=3, scheduling="accumulator",
                                 delay=0.2, noise=0.02)
                world.configure_programs(
                    actions=[Action("record", "motion", record, (Arg(int), Arg(int)),
                                    persistent=True)],
                    programs=[Program("agent", Path(__file__).with_name("behavior.py"),
                                      ("record",), scope=Meter, frequency=2,
                                      scheduling="accumulator", public_logs=True)],
                    runtime=Runtime(trust="trusted", workers=2),
                )

            def replace(self, world):
                world.destroy(5)
                add(world)
    """),
        encoding="utf-8",
    )
    (root / "behavior.py").write_text(
        dedent("""
        from samvo.player import AgentController

        class Behavior(AgentController):
            def on_start(self):
                self.history = {"ticks": [], "payload": (b"data", True, None)}
                self.events = 0
                self.log("start")

            def on_message(self, message):
                self.events += int(message.payload)

            def on_measurement(self, measurement):
                self.events += round(measurement.readings[0].value * 100)

            def on_result(self, result):
                self.events += 10

            def on_tick(self):
                self.history["ticks"].append(int(self.rng.integers(100)))
                if self.uid == 1:
                    self.send("broadcast", b"7")
                self.command(self.uid, "record", sum(self.history["ticks"]), self.events)
    """),
        encoding="utf-8",
    )
    return root


def run(root, *args, error=False):
    result = subprocess.run(
        [sys.executable, "-m", "samvo", "run", root, "--headless", *args],
        capture_output=True,
        timeout=30,
        encoding="utf-8",
        env=dict(os.environ, PYTHONIOENCODING="utf-8"),
    )
    if error:
        assert result.returncode != 0
        return result.stderr
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_new_process_between_activations_and_at_exact_boundary(project):
    points = project / "save points"
    trace = project / "trace"
    full = project / "full.svr"
    segment = project / "segment.svr"
    expected = run(project, "--replay", full)
    expected_next = run(project, "--until", "3")
    at_k = run(project, "--until", "2", "--checkpoint", points, "--replay", project / "start.svr")
    assert at_k["entities"][0]["count"] == 2  # одна команда действует два шага
    assert [row["uid"] for row in at_k["entities"]] == [1, 3, 4, 5]
    trace.write_text("")
    assert run(project, "--restore", points, "--until", "2") == at_k
    assert trace.read_text() == ""
    assert run(project, "--restore", points, "--until", "3") == expected_next
    assert trace.read_text().splitlines() == ["shutdown"]
    trace.write_text("")
    assert run(project, "--restore", points, "--replay", segment) == expected
    assert trace.read_text().splitlines() == [
        "update 3 0.6",
        "update 5 0.4",
        "update 8 0.6",
        "update 10 0.4",
        "shutdown",
    ]
    assert expected["entities"][1]["events"] >= 7
    with Replay(full) as before, Replay(segment) as after:
        assert after.steps == tuple(range(2, 12))
        for k in after.steps:
            assert after.frame(k) == before.frame(k)
        assert after.events(11) == [
            e for e in before.events(11) if e["step"] >= (3 if e["kind"] == "action" else 2)
        ]
        assert after.logs(11) == [r for r in before.logs(11) if r["step"] >= 2]
        assert [r["uid"] for r in after.logs(11) if r["text"] == "start"] == [5, 6]


def test_changed_worker_and_module_code_never_replace_point(project):
    points = project / "points"
    run(project, "--checkpoint", points, "--until", "1")
    saved = (points / "1.svc").read_bytes()
    for name in ("behavior.py", "module.py"):
        path = project / name
        source = path.read_bytes()
        path.write_bytes(source + b"\n# changed\n")
        diagnostics = run(project, "--restore", points, "--checkpoint", points, error=True)
        assert "код" in diagnostics and "Нет совместимой" in diagnostics
        assert (points / "1.svc").read_bytes() == saved
        path.write_bytes(source)


def test_worker_executable_rejected_without_partial_publication(project):
    behavior = project / "behavior.py"
    with behavior.open("a", encoding="utf-8") as file:
        file.write("\n        if self.observation.header.step == 3: self.bad = lambda: 5\n")
    points = project / "checkpoints"
    diagnostics = run(project, "--checkpoint", points, "--checkpoint-every", "2", error=True)
    assert "bad" in diagnostics
    assert sorted(p.name for p in points.iterdir()) == ["0.svc", "2.svc"]
    assert run(project, "--restore", points, "--until", "3") == run(project, "--until", "3")


class Point(Module):
    def setup(self, world):
        self.world = world
        self.point = world.spawn(Entity, velocity=(1, 0, 0))
        world.configure_commands(
            actions=[Action("move", "motion", self.move, persistent=True)],
            assignments=[Assignment(1, {1: ["move"]})],
            source=self.source,
        )

    def source(self, observations):
        for obs in observations:
            yield Packet(obs.header, () if obs.header.step else (Intent(1, "move", (), 0),))

    def move(self, draft, uid):
        self.world.log(str(self.world.clock.k), public=True)
        draft.set(uid, velocity=(2, 0, 0))


def point_run(steps, **kwargs):
    return simulate(Point(), KinematicBackend(), physics_hz=5, steps=steps, seed=42, **kwargs)


def test_latest_compatible_skip_damage_no_branch_sparse_replay(tmp_path):
    points = tmp_path / "series"
    full, segment = tmp_path / "full", tmp_path / "segment"
    expected = point_run(9, checkpoint=points, checkpoint_every=2, replay=full, frame_hz=2)
    assert point_run(1, restore=points) == point_run(1)
    with pytest.raises(CheckpointError, match="Ветвление"):
        point_run(5, restore=points, checkpoint=points)
    with pytest.raises(CheckpointError, match="Ветвление"):
        point_run(10, restore=points, checkpoint=tmp_path / "new")
    (points / "9.svc").write_bytes(b"dirty")
    previous = (points / "8.svc").read_bytes()
    with pytest.warns(RuntimeWarning, match="заголовок"):
        assert point_run(9, restore=points, replay=segment, frame_hz=2) == expected
    assert (points / "8.svc").read_bytes() == previous
    with Replay(full) as first, Replay(segment) as second:
        assert second.steps == (8, 9)
        assert second.frame(9) == first.frame(9)
        assert [r["text"] for r in second.logs(9)] == ["8", "Завершение"]


def test_partial_recording_resume_and_extend(tmp_path):
    points = tmp_path / "series"
    full, segment = tmp_path / "full", tmp_path / "segment"
    point_run(7, checkpoint=points, checkpoint_every=2, replay=full, frame_hz=2)
    stream = Journal()
    point_run(5, restore=points, journal=stream, replay=segment, frame_hz=2)
    with Replay(full) as first, Replay(segment) as second:
        assert second.steps == (5,)
        assert second.frame(5) == first.frame(5)
    assert [r.text for r in stream.records()] == ["Запуск", "0", "1", "2", "3", "4", "Завершение"]
    assert point_run(10, restore=points, checkpoint=points) == point_run(10)
    assert point_run(10, restore=points) == point_run(10)


def test_no_point_and_incompatible_inputs(tmp_path):
    point_run(4, checkpoint=tmp_path)
    with pytest.raises(CheckpointError, match="Нет совместимой"):
        point_run(3, restore=tmp_path)
    with pytest.warns(RuntimeWarning, match="входы"), pytest.raises(CheckpointError):
        simulate(Point(), KinematicBackend(), physics_hz=5, steps=5, seed=0, restore=tmp_path)


class Ticker(KinematicBackend):
    def checkpoint_config(self):
        return super().checkpoint_config()

    def initialize(self, world):
        self.n = 0

    def step(self, world, dt):
        self.n += 1
        world.get(1).position = (self.n, 0, 0)

    def export_state(self, world):
        return {"n": self.n}

    def import_state(self, world, state):
        self.n = state["n"]


def test_adapter_opt_in_and_state(tmp_path):
    class Unsupported(Ticker):
        pass

    with pytest.raises(CheckpointError, match="backend"):
        simulate(Point(), Unsupported(), physics_hz=5, steps=1, checkpoint=tmp_path)
    simulate(Point(), Ticker(), physics_hz=5, steps=3, checkpoint=tmp_path)
    result = simulate(Point(), Ticker(), physics_hz=5, steps=4, restore=tmp_path)
    assert result["entities"][0]["position"] == [4, 0, 0]


def test_dense_pool_order_capacity_private_state_and_nodes(tmp_path):
    class Scene(Module):
        def setup(self, world):
            self.world = world
            for _ in range(4):
                world.spawn(Walker)
            world.destroy(1)
            world.groups.add("team", 4)

    def run_nodes(scene, steps, **kwargs):
        backend = NodeBackend({"physics_hz": 1, "transitions": [1, 2, 0]})
        return simulate(scene, backend, physics_hz=1, steps=steps, **kwargs)

    run_nodes(Scene(), 1, checkpoint=tmp_path)
    scene = Scene()
    assert run_nodes(scene, 2, restore=tmp_path) == run_nodes(Scene(), 2)
    world = scene.world
    assert [item.uid for item in world.query(Walker)] == [4, 2, 3]
    assert world.groups.members("team") == (4,)
    assert world._pools[Walker].capacity == 4
    assert world.spawn(Walker).uid == 5
    with pytest.raises(ReferenceError):
        world.get(1)


def test_bad_system_data_and_failed_step_leave_only_completed_points(tmp_path):
    class Bad(System):
        def update(self, world, dt):
            if world.clock.k == 1:
                self.invalid = {"callback": print}

    class Scene(Module):
        systems = (Bad,)

        def setup(self, world):
            world.spawn(Agent)

    with pytest.raises(CheckpointError, match="invalid.*callback"):
        simulate(
            Scene(),
            KinematicBackend(),
            physics_hz=1,
            steps=2,
            checkpoint=tmp_path,
            checkpoint_every=1,
        )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["0.svc", "1.svc"]

    class Broken(System):
        def update(self, world, dt):
            if world.clock.k == 1:
                raise RuntimeError("failed step")

    Scene.systems = (Broken,)
    output = tmp_path / "broken"
    with pytest.raises(RuntimeError, match="failed step"):
        simulate(
            Scene(),
            KinematicBackend(),
            physics_hz=1,
            steps=2,
            checkpoint=output,
            checkpoint_every=1,
        )
    assert sorted(p.name for p in output.iterdir()) == ["0.svc", "1.svc"]
