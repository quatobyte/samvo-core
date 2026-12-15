import csv
import json
import os
import subprocess
import sys
from itertools import product
from pathlib import Path
from textwrap import dedent

import pytest
import yaml

from samvo.experiments import run_experiment
from samvo.project import scaffold


@pytest.fixture
def template(tmp_path):
    root = tmp_path / "space in path" / "project"
    scaffold(root)
    return root, tmp_path / "inputs.yaml", tmp_path / "run results"


@pytest.fixture
def project(template):
    root, _, _ = template
    (root / "configs/world.yaml").write_text("physics_hz: 4\nsteps: 4\n", encoding="utf-8")
    return template


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "samvo", *args], capture_output=True, text=True, timeout=60
    )


def test_sdk_matrix_order_assignments_and_resume(template):
    root, matrix, output = template
    sdk = Path(__file__).resolve().parents[1] / "docs" / "SDK.md"
    section = sdk.read_text(encoding="utf-8").split("## Эксперименты и профиль", 1)[1]
    for path, lang in ((root / "module.py", "python"), (matrix, "yaml")):
        text = section.split(f"```{lang}\n", 1)[1].split("```", 1)[0]
        path.write_text(text, encoding="utf-8")
    result = _cli("experiment", root, matrix, "--output", output)
    assert result.returncode == 0, (result.stderr, _json(output / "results.json"))
    assert json.loads(result.stdout) == {"ok": 20, "error": 0, "timeout": 0}
    rows = _json(output / "results.json")
    assert len({r["run_id"] for r in rows}) == 20
    plan = _json(output / "manifest.json")
    assert [r["run_id"] for r in plan["runs"]] == [r["run_id"] for r in rows]
    assert plan["execution"]["parallel_runs"] == 2
    assert plan["origin"]["module"]["version"] == "0.1.0"
    assert plan["origin"]["backend"]["name"] == "kinematic"
    assert set(plan["origin"]["inputs_sha256"]) == {
        "module.py",
        "manifest.yaml",
        "configs/world.yaml",
    }
    cases = product((2, 3), ("one", "all"), range(1, 6))
    for row, (size, strategy, seed) in zip(rows, cases, strict=True):
        assert row["parameters"] == {"population": size}
        assert (row["strategy"], row["seed"], row["repeat"]) == (strategy, seed, 0)
        assert row["execution"]["worker_count"] == 1
        profile = row["profile"]
        assert profile["agents"] == profile["entities"] == size
        assert profile["time_s"] == 1
        assert profile["activations"] == 200 * (1 if strategy == "one" else size)
        assert profile["messages"] == (0 if strategy == "one" else size * (size - 1))
    with (output / "results.csv").open(encoding="utf-8", newline="") as file:
        assert [r["run_id"] for r in csv.DictReader(file)] == [r["run_id"] for r in rows]
    assert [g["ok"] for g in _json(output / "aggregates.json")] == [5] * 4
    # Потеря производного файла не должна перезапускать сессии даже при K=N.
    (output / "results.csv").unlink()
    assert run_experiment(*template) == rows
    assert (output / "results.csv").is_file()
    (root / "module.py").write_text("raise RuntimeError('changed')", encoding="utf-8")
    with pytest.raises(ValueError, match="входы"):
        run_experiment(*template)
    assert _json(output / "results.json") == rows


def test_interrupt_then_continue_from_last_full_boundary_without_reopening_rows(project):
    root, matrix, output = project
    matrix.write_text("seeds: [10, 20, 30]\ncheckpoint_every: 2\n", encoding="utf-8")
    (root / "module.py").write_text(
        dedent("""
        from pathlib import Path
        from samvo import Agent, Module, System

        class StopOnce(System):
            def update(self, world, dt):
                flag = Path(__file__).with_name('interrupted')
                if world.seed == 20 and world.clock.k == 2 and not flag.exists():
                    flag.touch()
                    raise KeyboardInterrupt
                world.spawn(Agent)

        class Demo(Module):
            systems = (StopOnce,)

            def setup(self, world):
                Path(__file__).with_name(str(world.seed)).touch(exist_ok=False)
        """),
        encoding="utf-8",
    )
    with pytest.raises(KeyboardInterrupt):
        run_experiment(*project)
    first, second, third = [output / r["run_id"] for r in _json(output / "manifest.json")["runs"]]
    closed = _json(first / "result.json")
    assert (second / "points/2.svc").is_file()
    assert not (second / "result.json").exists() and not third.exists()
    rows = run_experiment(*project)
    assert rows[0] == closed
    assert [r["seed"] for r in rows] == [10, 20, 30]
    assert [r["profile"]["agents"] for r in rows] == [4, 4, 4]
    assert rows[1]["profile"]["steps"] == 4 and rows[1]["profile"]["time_s"] == 1
    assert _json(output / "aggregates.json")[0]["ok"] == 3


def test_failures_do_not_cancel_neighbors_or_contribute_zero(project):
    root, matrix, output = project
    matrix.write_text("seeds: [1, 2, 3, 4, 5]\nprocess_budget: 3\n", encoding="utf-8")
    (root / "module.py").write_text(
        dedent("""
        import os
        from samvo import Agent, Module

        class Demo(Module):
            def setup(self, world):
                if world.seed == 2:
                    raise ValueError('bad input')
                if world.seed == 3:
                    raise TimeoutError('deadline')
                if world.seed == 4:
                    os._exit(7)
                for _ in range(world.seed):
                    world.spawn(Agent)
        """),
        encoding="utf-8",
    )
    result = _cli("experiment", root, matrix, "--output", output)
    assert result.returncode == 1, result.stderr
    assert json.loads(result.stdout) == {"ok": 2, "error": 2, "timeout": 1}
    rows = _json(output / "results.json")
    assert [r["status"] for r in rows] == ["ok", "error", "timeout", "error", "ok"]
    assert "ValueError: bad input" in rows[1]["error"] and rows[1]["profile"] is None
    assert "exitcode=7" in rows[3]["error"]
    (output / "aggregates.json").write_text("[]", encoding="utf-8")
    assert run_experiment(*project) == rows
    (summary,) = _json(output / "aggregates.json")
    assert summary["metrics"]["agents"] == {"min": 1, "mean": 3, "max": 5, "stddev": 2}


def test_budget_counts_each_participant_and_limits_numeric_threads(project, monkeypatch):
    root, matrix, output = project
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "7")
    matrix.write_text("seeds: [1, 2]\nprocess_budget: 4\nworkers_per_run: 1", encoding="utf-8")
    (root / "module.py").write_text(
        dedent("""
        import os
        from samvo import Agent, Module
        from samvo.programs import Program

        class Demo(Module):
            controller_modes = ('agent',)

            def setup(self, world):
                assert os.environ['OPENBLAS_NUM_THREADS'] == os.environ['OMP_NUM_THREADS'] == '1'
                world.configure_programs(actions=[], programs=[
                    Program('agent', 'Publisher', (), participant=str(i),
                            scope=world.spawn(Agent).uid)
                    for i in range(world.seed)
                ])
        """),
        encoding="utf-8",
    )
    valid, excessive = run_experiment(*project)
    assert os.environ["OPENBLAS_NUM_THREADS"] == "7"
    assert _json(output / "manifest.json")["execution"]["parallel_runs"] == 1
    assert valid["status"] == "ok" and valid["execution"]["worker_count"] == 1
    assert excessive["status"] == "error" and excessive["execution"]["worker_count"] == 2
    assert excessive["profile"] is None


def test_template_profile_and_repeats(project):
    root, matrix, _ = project
    run = _cli("run", root, "--headless", "--profile")
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result["profile"]["steps"] == result["steps"] == 4
    assert result["profile"]["entities"] == 1
    matrix.write_text("seeds: [42]\nrepeats: 2", encoding="utf-8")
    first, second = run_experiment(*project)
    assert first["run_id"] != second["run_id"] and (first["repeat"], second["repeat"]) == (0, 1)
    assert first["profile"]["time_s"] == second["profile"]["time_s"] == 1


@pytest.mark.parametrize(
    "patch",
    [
        {"parameters": {"seed": [0]}},
        {"parameters": {"size": []}},
        {"parameters": {"x": [float("nan")]}},
        {"strategies": ["a", "a"]},
        {"seeds": [True]},
        {"seeds": [1, 1]},
        {"repeats": 0},
        {"process_budget": 3, "workers_per_run": 2},
        {"checkpoint_every": -1},
        {"typo": 1},
    ],
)
def test_invalid_matrix_before_module_import(project, patch):
    root, matrix, output = project
    (root / "module.py").write_text("raise RuntimeError('imported')", encoding="utf-8")
    matrix.write_text(yaml.safe_dump({"seeds": [1], **patch}), encoding="utf-8")
    with pytest.raises(ValueError):
        run_experiment(*project)
    assert not output.exists()
