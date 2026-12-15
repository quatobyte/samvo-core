import pytest
import zstandard as zstd

from samvo.records.replay import Replay, ReplayError, ReplayWriter

SCENE = {
    "physics_hz": 100,
    "dimensions": 2,
    "resources": {"body": "круг"},
    "types": {"Body": {"position": "float[2]"}},
}


def _frame(step, number):
    return {
        "step": step,
        "number": number,
        "entities": [{"uid": 12, "position": [step * 0.25, 0.0]}],
        "groups": {"team": [12]},
        "actions": [{"uid": 12, "kind": "move"}],
        "metrics": {"score": step},
    }


def test_seek_skips_damaged_earlier_frame(tmp_path):
    path = tmp_path / "два кадра.svr"
    with ReplayWriter(path, SCENE) as writer:
        writer.append(_frame(0, 0), [], [])
        writer.append(_frame(7, 1), [], [])

    data = bytearray(path.read_bytes())
    scene = data.index(zstd.FRAME_HEADER)
    first = data.index(zstd.FRAME_HEADER, scene + 1)
    second = data.index(zstd.FRAME_HEADER, first + 1)
    data[second - 1] ^= 1  # Контрольная сумма первого кадра.
    path.write_bytes(data)

    with Replay(path) as replay:
        assert replay.scene == SCENE
        assert replay.steps == (0, 7)
        assert replay.frame(7) == _frame(7, 1)
        with pytest.raises(KeyError):
            replay.frame(6)
        with pytest.raises(ReplayError, match="Повреждён блок"):
            replay.frame(0)


def test_history_uses_own_steps_and_stable_order_across_batches(tmp_path):
    path = tmp_path / "history.svr"
    events = [{"step": i, "uid": uid} for uid, i in enumerate((0, 1, 1, 1, 2))]
    logs = [
        {"step": 0, "text": "старт"},
        {"step": 0, "text": "расчёт"},
        {"step": 1, "text": "а"},
        {"step": 1, "text": "б"},
        {"step": 2, "text": "в"},
        {"step": 2, "text": "остановка"},
    ]
    with ReplayWriter(path, SCENE) as writer:
        writer.append(_frame(0, 0), [], [logs[0]])
        writer.append(None, iter(events[1:3]), logs[1:3])
        writer.append(_frame(2, 1), [events[4], events[0], events[3]], reversed(logs[3:5]))
        writer.append(None, [], [logs[5]])

    with Replay(path) as replay:
        assert replay.steps == (0, 2)
        assert replay.events(2) == events
        assert replay.logs(2) == logs
        assert replay.events(1) == events[:4]
        assert replay.logs(1) == logs[:4]
        assert replay.events(0) == events[:1]
        assert replay.logs(0) == logs[:2]


def test_failure_keeps_completed_steps_and_existing_file_is_not_replaced(tmp_path):
    path = tmp_path / "failure.svr"
    with pytest.raises(RuntimeError, match="ошибка системы"), ReplayWriter(path, SCENE) as writer:
        writer.append(_frame(0, 0), [], [])
        writer.append(None, [], [{"step": 1, "text": "готово"}])
        raise RuntimeError("ошибка системы")

    with pytest.raises(FileExistsError), ReplayWriter(path, SCENE) as writer:
        writer.append(_frame(2, 0), [], [])
    with Replay(path) as replay:
        assert replay.steps == (0,)
        assert replay.frame(0) == _frame(0, 0)
        assert replay.logs(1) == [{"step": 1, "text": "готово"}]


@pytest.mark.parametrize("keep", [5, -1, -32])
def test_truncated_replay_is_rejected_at_open(tmp_path, keep):
    path = tmp_path / "truncated.svr"
    with ReplayWriter(path, SCENE) as writer:
        writer.append(_frame(0, 0), [], [])
    path.write_bytes(path.read_bytes()[:keep])
    with pytest.raises(ReplayError, match="Оборван"), Replay(path):
        pytest.fail("Открыт оборванный реплей")


def test_incompatible_version_is_rejected_before_reading_blocks(tmp_path):
    path = tmp_path / "future.svr"
    with ReplayWriter(path, SCENE) as writer:
        writer.append(_frame(0, 0), [], [])
    with path.open("r+b") as file:
        file.seek(8)  # После сигнатуры следует версия формата uint32 LE.
        file.write((999).to_bytes(4, "little"))
    with pytest.raises(ReplayError, match="версия реплея: 999"), Replay(path):
        pytest.fail("Открыт реплей неизвестной версии")


def test_invalid_frame_is_not_indexed(tmp_path):
    path = tmp_path / "invalid.svr"
    with ReplayWriter(path, SCENE) as writer:
        writer.append(_frame(0, 0), [], [])
        with pytest.raises(ReplayError, match="схема кадра"):
            writer.append({"step": 1}, [], [])
        with pytest.raises(ReplayError, match="JSON"):
            writer.append(_frame(1, 1) | {"metrics": {"bad": float("nan")}}, [], [])
    with Replay(path) as replay:
        assert replay.steps == (0,)
        assert replay.frame(0) == _frame(0, 0)
