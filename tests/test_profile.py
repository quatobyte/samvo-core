import json
from dataclasses import asdict
from hashlib import sha256
from multiprocessing.process import BaseProcess

import pytest

from samvo import Agent, Entity, Module
from samvo.backends import KinematicBackend
from samvo.commands import Assignment, Packet
from samvo.communication import Send
from samvo.core import simulate
from samvo.profile import Profile
from samvo.programs import Program
from samvo.runtime import Runtime
from samvo.sensors import Position


class Tracker(Agent):
    position: tuple[float, float, float]


class Traffic(Module):
    def setup(self, world):
        world.spawn(Tracker)
        world.spawn(Agent)
        world.spawn(Entity, velocity=(4, 0, 0))
        world.schedule(2, self.replace)
        world.schedule(3, self.stop)
        world.schedule(4, self.replace)
        world.add_sensor(1, "position", Position(), delay=0.25)
        world.configure_commands(
            actions=[],
            assignments=[
                Assignment(0, {}),
                Assignment(1, {}, owner_uid=1),
                Assignment(2, {}, owner_uid=2, frequency=2),
            ],
            source=self.source,
        )

    def source(self, observations):
        for obs in observations:
            if obs.header.assignment_id == 1:
                yield Packet(obs.header, parts=2, messages=(Send("broadcast", b"now", 0),))
                yield Packet(obs.header, part=1, parts=2)
            else:
                yield Packet(obs.header)

    def replace(self, world):
        world.destroy(2)
        world.spawn(Tracker)
        world.spawn(Agent)

    def stop(self, world):
        world.finish()


class TimedBackend(KinematicBackend):
    """Один такт на первом шаге, два на втором и т. д.; дорогие служебные операции."""

    ticks = 0
    checkpoint_config = KinematicBackend.checkpoint_config

    def initialize(self, world):
        self.ticks += 100
        super().initialize(world)

    def step(self, world, dt):
        self.ticks += world.clock.k + 1
        super().step(world, dt)

    def export_state(self, world):
        self.ticks += 100
        return super().export_state(world)

    def shutdown(self, world):
        self.ticks += 100
        super().shutdown(world)


def test_active_window_counts_and_early_finish_across_checkpoints(tmp_path, monkeypatch):
    backend = TimedBackend()
    monkeypatch.setattr("samvo.profile.perf_counter_ns", lambda: backend.ticks * 500_000_000)
    monkeypatch.setattr("samvo.profile.process_time_ns", lambda: backend.ticks * 125_000_000)
    monkeypatch.setattr("samvo.profile.peak_bytes", lambda: 9500)
    plain = simulate(Traffic(), backend, physics_hz=4, steps=9)
    assert "profile" not in plain
    first = simulate(
        Traffic(), backend, physics_hz=4, steps=2, checkpoint=tmp_path, profile=Profile()
    )
    assert first["profile"]["wall_s"] == 1.5
    assert first["profile"]["messages"] == 1
    monkeypatch.setattr("samvo.profile.peak_bytes", lambda: 8000)
    profile = Profile(worker_limit=0)
    resumed = simulate(
        Traffic(),
        backend,
        physics_hz=4,
        steps=9,
        restore=tmp_path,
        checkpoint=tmp_path,
        checkpoint_every=1,
        profile=profile,
    )
    assert profile.step == resumed["steps"] == 4
    assert profile.execution["worker_count"] == 0
    finished = simulate(
        Traffic(), backend, physics_hz=4, steps=9, restore=tmp_path, profile=Profile()
    )
    assert finished == resumed
    # Четыре активации отправителя и две получателя, независимо от числа частей пакета.
    # Две доставки сообщений, три созревших измерения, два внешних события.
    assert resumed.pop("profile") == {
        "steps": 4,
        "time_s": 1,
        "wall_s": 5,
        "rtf": 0.2,
        "mean_step_s": 1.25,
        "cpu_s": 1.25,
        "cpu_percent": 25,
        "peak_memory_bytes": 9500,
        "activations": 6,
        "activations_per_s": 1.2,
        "entities": 4,
        "agents": 3,
        "messages": 2,
        "events": 7,
    }
    assert resumed == plain


def test_profile_begins_at_unmeasured_checkpoint(tmp_path):
    simulate(Traffic(), KinematicBackend(), physics_hz=4, steps=2, checkpoint=tmp_path)
    outcome = simulate(
        Traffic(), KinematicBackend(), physics_hz=4, steps=4, restore=tmp_path, profile=Profile()
    )
    measured = outcome["profile"]
    assert outcome["steps"] == 4
    assert (measured["steps"], measured["time_s"]) == (2, 0.5)
    assert (measured["activations"], measured["messages"], measured["events"]) == (3, 1, 5)


def test_empty_window_and_last_completed_boundary():
    class Failure(Traffic):
        def stop(self, world):
            raise RuntimeError("Ошибка системы")

    profile = Profile()
    with pytest.raises(RuntimeError, match="Ошибка системы"):
        simulate(Failure(), KinematicBackend(), physics_hz=4, steps=9, profile=profile)
    assert profile.step == 3
    empty = simulate(Traffic(), KinematicBackend(), physics_hz=4, steps=0, profile=profile)
    metrics = empty["profile"]
    assert profile.step == metrics["steps"] == 0
    assert metrics["time_s"] == metrics["wall_s"] == metrics["cpu_s"] == 0
    assert metrics["events"] == metrics["activations"] == 0
    assert metrics["peak_memory_bytes"] > 0
    for name in ("mean_step_s", "rtf", "cpu_percent", "activations_per_s"):
        assert metrics[name] is None


class Scripts(Module):
    controller_modes = ("agent",)
    runtime = Runtime(trust="trusted", instructions=90000)

    def __init__(self, path):
        self.path = path

    def setup(self, world):
        world.spawn(Agent)
        world.spawn(Agent)
        world.configure_programs(
            actions=[],
            programs=[Program("agent", self.path, (), scope=Agent, limit=3, frequency=2)],
            runtime=self.runtime,
        )


def test_real_worker_sources_and_activations_on_restore(tmp_path):
    source = tmp_path / "agent program.py"
    source.write_text(
        "from samvo.player import AgentController\n"
        "class Behavior(AgentController):\n"
        "    def on_tick(self):\n"
        "        self.send('broadcast', b'hello')\n",
        encoding="utf-8",
    )
    execution = {
        "runtime": asdict(Scripts.runtime),
        "participants": ["default"],
        "worker_count": 1,
        "sources": {str(source.resolve()): sha256(source.read_bytes()).hexdigest()},
        "command_limits": {"0": 3, "1": 3},
    }

    def run(steps, **options):
        profile = Profile(worker_limit=1)
        result = simulate(
            Scripts(source),
            KinematicBackend(),
            physics_hz=4,
            steps=steps,
            profile=profile,
            **options,
        )
        assert json.loads(json.dumps(profile.execution)) == execution
        return result["profile"]

    first = run(1, checkpoint=tmp_path)
    assert first["messages"] == 0
    assert run(1, restore=tmp_path) == first
    total = run(3, restore=tmp_path)
    assert total["activations"] == 4
    assert total["messages"] == total["events"] == 2
    assert total["wall_s"] > first["wall_s"] > 0
    assert total["cpu_s"] >= first["cpu_s"] >= 0
    assert total["peak_memory_bytes"] >= first["peak_memory_bytes"] > 0


def test_static_pools_rejected_before_first_process_even_without_agents(monkeypatch):
    class Pools(Module):
        controller_modes = ("agent",)

        def setup(self, world):
            world.configure_programs(
                actions=[],
                programs=[
                    Program("agent", "Publisher", (), scope=Agent, participant=name)
                    for name in ("one", "two", "one")
                ],
                runtime=Runtime(workers=2),
            )

    def forbidden_start(self):
        pytest.fail("Запуск процесса до проверки бюджета")

    monkeypatch.setattr(BaseProcess, "start", forbidden_start)
    profile = Profile(worker_limit=3)
    with pytest.raises(ValueError, match="4 > 3"):
        simulate(Pools(), KinematicBackend(), physics_hz=4, steps=1, profile=profile)
    assert profile.execution["participants"] == ["one", "two"]
    assert profile.execution["worker_count"] == 4
    assert profile.step == 0
