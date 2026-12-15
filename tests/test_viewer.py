import json
import subprocess
import sys
from pathlib import Path

import pytest

from samvo.core import simulate
from samvo.project import inspect_project, scaffold
from samvo.records import Replay
from samvo.viewer import _model
from samvo.viewer.sessions import Live, Playback


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "путь с пробелами" / "cart"
    scaffold(root)
    sdk = Path(__file__).resolve().parents[1] / "docs" / "SDK.md"
    section = sdk.read_text(encoding="utf-8").split("## Сцена и инструменты", 1)[1]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    (root / "module.py").write_text(code, encoding="utf-8")
    return root


def test_live_pause_single_step_and_batched_advance_match_headless(project):
    with Live(inspect_project(project)) as session:
        start = session.read(0, False)
        assert start["frame"]["step"] == 0 and not start["done"]
        assert start["frame"]["profile"]["rtf"] is None
        assert session.scene["types"]["Cart"]["visual"]["parts"][1]["primitive"] == "arrow"
        assert start["frame"]["sensors"][0]["kind"] == "FieldOfView"
        assert [r["text"] for r in start["logs"]] == ["Запуск", "Маршрут задан"]
        tick = session.read(1, True)
        assert tick["frame"]["actions"][0]["action_id"] == "drive"
        assert tick["frame"]["actions"][0]["target_uid"] == 1
        assert tick["trails"][1] == [[0, 0, 0], [0.005, 0, 0]]
        assert session.read(0, False)["frame"] == tick["frame"]
        assert session.read(49, False)["frame"]["profile"]["steps"] == 50
        with pytest.raises(ValueError, match="256"):
            session.read(257, False)
        final = session.read(200, True)
        assert final["done"] and final["logs"][-1]["phase"] == "finish"
        assert final["results"][1]["reason"] == "completed" and not final["frame"]["actions"]
        assert len(final["trails"][1]) == 64
        assert final["frame"]["profile"]["rtf"] > 0
        assert session.read(1, False)["frame"]["step"] == 200
    # Никаких графических зависимостей в процессе run, включая при импорте CLI.
    code = """
import sys
from samvo.cli import main
sys.argv[0] = 'samvo'
assert main() == 0
assert 'samvo.viewer' not in sys.modules and 'webbrowser' not in sys.modules
"""
    result = subprocess.check_output(
        [sys.executable, "-I", "-c", code, "run", project, "--headless"], timeout=15
    )
    expected = json.loads(result)["entities"]
    assert expected[0]["position"][0] == pytest.approx(0.5)
    assert [{"uid": e["uid"], **e["fields"]} for e in final["frame"]["entities"]] == expected


def test_sparse_seek_restores_only_past_results_logs_and_trails(project, tmp_path):
    spec = inspect_project(project)
    path = tmp_path / "cart.svr"
    simulate(
        spec.load_module()(), spec.backend, physics_hz=200, steps=200, replay=path, frame_hz=10
    )
    spec.entry.write_text("raise RuntimeError('не исполнять')", encoding="utf-8")
    with Replay(path) as replay:
        player = Playback(replay)
        end = player.read(10, False)
        assert end["done"] and end["results"][1]["reason"] == "completed"
        assert end["logs"][-1]["phase"] == "finish"
        early = player.read(1, True)
        assert early["frame"]["step"] == 20 and early["frame"]["actions"][0]["issued"] == 0
        assert not early["results"] and not early["done"]
        assert all(r["step"] <= 20 for r in early["logs"])
        assert early["trails"][1][-1][0] == pytest.approx(0.1)
        assert len(player.read(4, True)["trails"][1]) == 5
        assert player.read(10, False) == end
        with pytest.raises(ValueError, match="кадра"):
            player.read(-1, False)


def test_early_finish_and_closing_a_paused_session(project):
    spec = inspect_project(project)
    with Live(spec) as paused:
        assert paused.read(1, False)["frame"]["step"] == 1
    assert not paused.thread.is_alive() and paused.frame["step"] == 1
    entry = spec.entry.read_text(encoding="utf-8")
    spec.entry.write_text(entry + "\n        world.schedule(2, lambda w: w.finish())\n", "utf-8")
    with Live(inspect_project(project)) as live:
        data = live.read(25, False)
        assert data["done"] and data["frame"]["step"] == 3
        assert data["logs"][-1]["phase"] == "finish"


def test_failed_setup_does_not_leave_server_waiting(project):
    spec = inspect_project(project)
    spec.entry.write_text("raise ValueError('bad setup')", "utf-8")
    with pytest.raises(ValueError, match="bad setup"), Live(spec):
        pytest.fail("Не должно быть первой границы")


def test_only_explicit_local_glb_is_read(project):
    model = project / "модель.glb"
    model.write_bytes(b"glTF")
    outside = project.parent / "outside.glb"
    outside.write_bytes(b"private")
    resources = {"Cart": {"uri": model.name}}
    assert _model(project, resources, "Cart") == b"glTF"
    with pytest.raises(ValueError, match="assets"):
        _model(None, resources, "Cart")
    for uri in ("../outside.glb", str(outside), "missing.glb", "module.py", "https://a/b.glb"):
        with pytest.raises(ValueError):
            _model(project, {"Cart": {"uri": uri}}, "Cart")
