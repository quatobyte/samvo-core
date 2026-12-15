from textwrap import dedent

import pytest

from samvo import _values
from samvo._workers import Workers
from samvo.commands import Header, Observation, Target
from samvo.communication import Communication
from samvo.programs import Program
from samvo.records.journal import Journal
from samvo.runtime import ProgramError, Runtime
from samvo.scheduling import Clock


def _workers(count=1):
    runtime = Runtime(workers=count, trust="trusted")
    return Workers(runtime, Clock(10), Communication(), Journal())


def _source(tmp_path, code):
    path = tmp_path / "trusted program.py"
    path.write_text("from samvo.player import AgentController\n" + dedent(code), encoding="utf-8")
    return path


def _bind(pool, key, source):
    pool.bind(key, Program("agent", source, ("record",)), key + 1, 123 + key)


def _tick(pool, step, *keys):
    observations = tuple(
        Observation(Header("run", step, key), (Target(key + 1, ()),), ()) for key in keys
    )
    return tuple(packet.intents[0].args[0] for packet in pool(observations))


def test_state_preserves_slots_globals_rng_late_start_and_placement(tmp_path):
    source = _source(
        tmp_path,
        """
        history = []
        class Behavior(AgentController):
            __slots__ = ("__counter", "unused")
            seen = []
            def __init__(self):
                self.new = True
            def on_start(self):
                del self.new
                self.__counter = 0
                self.private = {(1, 'a'): b'abc'}
            def on_tick(self):
                assert not hasattr(self, 'new') and not hasattr(self, 'unused')
                assert self.private[1, 'a'] == b'abc'
                history.append(self.uid)
                self.seen.append(self.uid)
                self.__counter += 1
                assert history == self.seen == [self.uid] * self.__counter
                value = self.__counter * 10**6 + int(self.rng.integers(10**6))
                self.command(self.uid, 'record', value)
        """,
    )
    pool = _workers(2)
    for key, program in enumerate((source, "Counter", "Probe", "Counter")):
        pool.declare("default", "agent", program)
        _bind(pool, key, program)
    with pool.session():
        _tick(pool, 0, 0, 2, 3)
        pool.discard(3)
        saved = _values.dumps(pool.export_state())
        reference = [_tick(pool, step, 0, 1) for step in (1, 2)]
    assert [counter for _, counter in reference] == [1, 2]

    restored = _workers(2)
    restored.add_participant("default")
    with restored.session():
        restored.import_state(_values.loads(saved))
        assert _values.dumps(restored.export_state()) == saved
        _bind(restored, 4, "Probe")
        left, right = _tick(restored, 1, 2, 4)
        assert left == right  # Удаление последнего назначения не сдвигает очередь пула.
        assert [_tick(restored, step, 0, 1) for step in (1, 2)] == reference


@pytest.mark.parametrize(
    ("value", "message"),
    [("lambda: 7", "private"), ("self.shared", "private"), ("b'x' * 1024**2", "1048576")],
)
def test_unsupported_program_memory_names_the_assignment(tmp_path, value, message):
    source = _source(
        tmp_path,
        f"""
        class Behavior(AgentController):
            def on_tick(self):
                self.shared = []
                self.private = {value}
                self.command(self.uid, 'record', 1)
        """,
    )
    pool = _workers()
    pool.declare("default", "agent", source)
    _bind(pool, 7, source)
    with pytest.raises(ProgramError, match=message) as error, pool.session():
        _tick(pool, 0, 7)
        pool.export_state()
    assert "UID=8, assignment=7" in str(error.value)


def test_changed_source_rejected_before_first_activation_and_unbound_restore(tmp_path):
    source = _source(tmp_path, "class Behavior(AgentController):\n    def on_tick(self): pass\n")
    pool = _workers()
    pool.declare("default", "agent", source)
    with pytest.raises(ProgramError, match="Изменён код"), pool.session():
        saved = pool.export_state()
        _bind(pool, 0, source)
        source.write_text("raise RuntimeError('must not execute')", encoding="utf-8")
        _tick(pool, 0, 0)

    restored = _workers()
    restored.add_participant("default")
    with pytest.raises(ValueError, match="Изменён код"), restored.session():
        restored.import_state(saved)
