import json
import subprocess
import sys
from textwrap import dedent

import pytest

from samvo import Agent, Entity, Field, Module, System
from samvo.backends import KinematicBackend
from samvo.commands import Action, Arg, Assignment, Intent, Packet
from samvo.core import simulate
from samvo.programs import Program
from samvo.records import Journal, Replay
from samvo.runtime import ProgramError, Runtime


class Meter(Agent):
    value: int
    secret: int = Field(default=987654, visible=False)


class Monitor(System):
    def initialize(self, world):
        self.log("init", public=True)

    def update(self, world, dt):
        self.log(str(world.clock.k), uid=2, group="team", public=True)
        world.get(2).secret += int(self.rng.integers(10))

    def shutdown(self, world):
        self.log("exit", public=True)


class Scene(Module):
    systems = (Monitor,)
    models = {"Entity": "models/point.glb"}

    def setup(self, world):
        self.world = world
        self.trace = []
        world.spawn(Entity, velocity=(1, 0, 0))
        world.spawn(Meter)
        world.spawn(Meter)
        world.groups.add("team", 2)
        world.groups.add("team", 3)
        world.log("private setup")

        def replace(w):
            w.destroy(3)
            w.spawn(Meter, value=9)

        def increment(draft, uid, amount):
            value = draft.read(uid, "value") + amount
            self.trace.append((world.clock.k, value, draft.read(uid, "secret")))
            draft.set(uid, value=value)
            if value == 5:
                return "completed"

        def source(observations):
            (obs,) = observations
            intents = () if obs.header.step else (Intent(2, "count", (1,), 0),)
            return [Packet(obs.header, intents)]

        world.schedule(1, replace, source_uid=2)
        world.configure_commands(
            actions=[Action("count", "counter", increment, (Arg(int),), persistent=True)],
            assignments=[Assignment(4, {2: ["count"]})],
            source=source,
        )


def run(scene, **options):
    result = simulate(scene, KinematicBackend(), physics_hz=5, steps=7, seed=42, **options)
    return result, scene.trace, scene.world.get(2).secret, scene.world.scheduler.state()


def test_frame_cadence_preserves_physics_logic_rng_and_public_scene(tmp_path):
    dense = tmp_path / "dense.svr"
    sparse = tmp_path / "sparse.svr"
    expected = run(Scene())
    assert run(Scene(), replay=dense) == expected
    scene = Scene()
    scene.models = {}
    assert run(scene, replay=sparse, frame_hz=2) == expected
    with Replay(dense) as full, Replay(sparse) as replay:
        assert full.steps == tuple(range(8))
        assert replay.steps == (0, 3, 5, 7)
        assert full.scene["resources"]["Entity"]["uri"] == "models/point.glb"
        assert full.scene["types"]["Entity"]["visual"]["resource"] == "Entity"
        assert replay.scene["resources"] == {}
        assert replay.scene["types"]["Entity"]["visual"]["primitive"] == "sphere"
        assert replay.scene["types"]["Meter"]["fields"].keys() == {"value"}
        for number, step in enumerate(replay.steps):
            assert replay.frame(step) == full.frame(step) | {"number": number}
        frame = replay.frame(3)
        assert frame["entities"][0]["fields"]["position"] == pytest.approx([0.6, 0, 0])
        assert frame["entities"][1] == {"uid": 2, "type": "Meter", "fields": {"value": 3}}
        assert frame["groups"]["team"] == [2]
        assert frame["groups"]["Meter"] == [2, 4]
        assert replay.frame(0)["groups"]["team"] == [2, 3]
        assert frame["metrics"]["active_actions"] == 1
        assert frame["actions"][0]["target_uid"] == 2
        assert frame["actions"][0]["args"] == [1]
        assert replay.frame(5)["actions"] == []
        assert replay.events(5)[-1]["reason"] == "completed"
        assert [(e["step"], e["kind"]) for e in replay.events(3)] == [(1, "external")]
        logs = replay.logs(7)
        assert logs[-1]["text"] == "exit" and logs[-1]["phase"] == "shutdown"
        assert "private setup" not in [line["text"] for line in logs]
        before = replay.logs(frame["history_through"])
        assert [x["text"] for x in before if x["uid"] == 2] == ["0", "1", "2", "3"]
        assert before[-1]["source"] == "Monitor:0" and before[-1]["group"] == "team"


def test_early_finish_and_standalone_reader(tmp_path):
    class Short(Scene):
        def setup(self, world):
            super().setup(world)
            world.schedule(1, lambda w: w.finish())

    path = tmp_path / "ранний финиш.svr"
    result, trace, *_ = run(Short(), replay=path, frame_hz=1)
    assert result["steps"] == len(trace) == 2
    code = """
        import json, sys
        from pathlib import Path
        from samvo.records import Replay
        with Replay(Path(sys.argv[1])) as replay:
            assert replay.steps == (0, 2)
            print(json.dumps(replay.frame(2)['entities'][1]))
        assert 'samvo.core' not in sys.modules and 'samvo.backends' not in sys.modules
    """
    output = subprocess.check_output(
        [sys.executable, "-I", "-c", dedent(code), path], cwd=tmp_path, timeout=15
    )
    assert json.loads(output) == {"type": "Meter", "uid": 2, "fields": {"value": 2}}


class Programs(Module):
    controller_modes = ("agent", "group")

    def __init__(self, path):
        self.path = path

    def setup(self, world):
        world.spawn(Entity, velocity=(1, 0, 0))
        world.spawn(Meter)
        world.configure_programs(
            actions=[],
            programs=[
                Program("agent", self.path, (), scope=1, participant="one", public_logs=True),
                Program("agent", self.path, (), scope=2, participant="two"),
            ],
            runtime=Runtime(trust="trusted"),
        )


def test_worker_output_without_replay_and_with_access_control(tmp_path, capfd):
    path = tmp_path / "trusted program.py"
    path.write_text(
        dedent("""
        from samvo.player import AgentController
        print('loaded')
        class Behavior(AgentController):
            def on_tick(self):
                self.log('uid=' + str(self.uid), level='DEBUG')
                print('part', end='')
                print(self.uid)
                print('z' * 3000)
                print('x\\n' * 100, end='')
    """),
        encoding="utf-8",
    )
    journal = Journal()
    simulate(Programs(path), KinematicBackend(), physics_hz=5, steps=1, seed=42, journal=journal)
    assert "loaded" not in capfd.readouterr().out
    records = journal.records(participant="two", worker=0, uid=2)
    assert [r.text for r in records[:3]] == ["loaded", "uid=2", "part2"]
    assert records[1].level == "DEBUG" and records[1].phase == "compute"
    assert records[1].assignment_id == 1 and records[1].step == 0
    assert records[3].truncated == 952 and len(records[3].text) == 2048
    assert records[-1].level == "WARNING" and "40" in records[-1].text
    assert journal.records(min_level="WARNING", uid=2) == (records[-1],)
    replay_path = tmp_path / "public.svr"
    simulate(Programs(path), KinematicBackend(), physics_hz=5, steps=1, seed=42, replay=replay_path)
    with Replay(replay_path) as replay:
        logs = replay.logs(1)
        assert [r["text"] for r in logs if r["source"] == "program"] == ["uid=1", records[-1].text]
        assert all(r["participant"] != "two" for r in logs)


def test_late_batch_failure_keeps_logs_but_publishes_no_commands(tmp_path):
    program = tmp_path / "batch.py"
    program.write_text(
        dedent("""
        from samvo.player import AgentController
        class Behavior(AgentController):
            def on_tick(self):
                print(self.uid, end='')
                self.command(self.uid, 'count')
                if self.uid == 65:
                    raise RuntimeError('last assignment')
    """),
        encoding="utf-8",
    )

    class Many(Module):
        controller_modes = ("agent",)

        def setup(self, world):
            self.world = world
            for _ in range(65):
                world.spawn(Meter)
            world.configure_programs(
                actions=[Action("count", "counter", lambda draft, uid: draft.set(uid, value=1))],
                programs=[Program("agent", program, ("count",), scope=Meter)],
                runtime=Runtime(trust="trusted"),
            )

    scene = Many()
    journal = Journal()
    with pytest.raises(ProgramError, match="last assignment"):
        simulate(scene, KinematicBackend(), physics_hz=1, steps=1, seed=42, journal=journal)
    assert [int(r.text) for r in journal.records(source="stdout")] == list(range(1, 66))
    assert journal.records(source="runtime")[0].uid == 65
    assert all(m.value == 0 for m in scene.world.entities)


def test_failed_step_keeps_previous_sparse_frame_and_private_diagnostic(tmp_path):
    path = tmp_path / "failure.py"
    path.write_text(
        dedent("""
        from samvo.player import AgentController
        class Behavior(AgentController):
            def on_tick(self):
                if self.observation.header.step == 2:
                    print('before failure')
                    raise RuntimeError('private reason')
    """),
        encoding="utf-8",
    )

    class Failure(Programs):
        def setup(self, world):
            super().setup(world)
            world.schedule(2, lambda w: setattr(w.get(1), "position", [99, 0, 0]))

    journal = Journal()
    replay_path = tmp_path / "aborted.svr"
    with pytest.raises(ProgramError, match="private reason"):
        simulate(
            Failure(path),
            KinematicBackend(),
            physics_hz=5,
            steps=5,
            seed=42,
            replay=replay_path,
            frame_hz=1,
            journal=journal,
        )
    assert journal.records(source="stdout")[-1].text == "before failure"
    assert "private reason" in journal.records(source="runtime")[-1].text
    with Replay(replay_path) as replay:
        assert replay.steps == (0, 2)
        assert replay.frame(2)["entities"][0]["fields"]["position"] == [0.4, 0, 0]
        assert [line["source"] for line in replay.logs(2)] == ["core"]
        assert replay.events(2) == []
