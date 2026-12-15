import ast
import json
import subprocess
import sys
import sysconfig
from pathlib import Path

import numpy as np
import pytest
import yaml

from samvo.backends import BackendRegistry, KinematicBackend, NodeBackend
from samvo.core import simulate
from samvo.project import inspect_project, scaffold
from samvo.records import Replay


@pytest.fixture
def project(tmp_path):
    directory = tmp_path / "space in path" / "my_project"
    scaffold(directory)
    return directory


def invoke(*args):
    return subprocess.run(
        [sys.executable, "-m", "samvo", *args],
        capture_output=True,
        text=True,
        timeout=30,
    )


def installed(name):
    executable = f"{name}.exe" if sys.platform == "win32" else name
    return Path(sysconfig.get_path("scripts")) / executable


def test_installed_create_and_headless(tmp_path):
    path = tmp_path / "space in path" / "my_project"
    create = [installed("create"), path]
    subprocess.run(create, check=True, timeout=30)
    assert subprocess.run(create, capture_output=True, timeout=30).returncode != 0
    assert invoke("check", path).returncode == 0
    run = invoke("run", path, "--headless")
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result["steps"] == 200 and result["time_s"] == 1
    assert len(result["entities"]) == 1
    assert result["entities"][0]["position"] == pytest.approx([1.0, 0.0, 0.0])
    assert invoke("run", path, "--headless").stdout == run.stdout


@pytest.mark.parametrize("order", [("my_project", "graph"), ("graph", "my_project")])
def test_sdk_independent_projects(tmp_path, monkeypatch, order):
    sdk = Path(__file__).resolve().parents[1] / "docs" / "SDK.md"
    section = sdk.read_text(encoding="utf-8").split("## Два независимых проекта", 1)[1]
    root = tmp_path / "два проекта"
    root.mkdir()
    factories = {"my_project": ("kinematic", KinematicBackend), "graph": ("nodes", NodeBackend)}
    registry = BackendRegistry()
    for name in order:
        subprocess.run([installed("create"), name], cwd=root, check=True, timeout=30)
        registry.register(*factories[name])
    graph = root / "graph"
    for path, block in zip(
        ("manifest.yaml", "configs/graph.yaml"), section.split("```yaml\n")[1:3], strict=True
    ):
        (graph / path).write_text(block.split("```", 1)[0], encoding="utf-8")
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    (graph / "module.py").write_text(code, encoding="utf-8")

    # Отдельный реестр на перестановку; оба одноимённых класса живут одновременно.
    monkeypatch.setattr("samvo.project.registry", registry)
    projects = [inspect_project(root / name) for name in order]
    modules = [spec.load_module() for spec in projects]
    for name, spec, module in zip(order, projects, modules, strict=True):
        result = simulate(
            module(),
            spec.backend,
            physics_hz=spec.physics_hz,
            steps=spec.steps,
            seed=spec.seed,
            entities=spec.entities,
            communication=spec.communication,
        )
        assert result["steps"] == 200 and result["time_s"] == 1
        if name == "graph":
            assert result["entities"] == [{"uid": 1, "node": 2}, {"uid": 2, "node": 0}]
        else:
            (point,) = result["entities"]
            assert point["position"] == pytest.approx([1, 0, 0])
        subprocess.run([installed("samvo"), "check", name], cwd=root, check=True, timeout=30)
        output = subprocess.check_output(
            [installed("samvo"), "run", name, "--headless"], cwd=root, timeout=30
        )
        assert json.loads(output) == result


def test_sdk_two_points(project):
    sdk = Path(__file__).resolve().parents[1] / "docs" / "SDK.md"
    section = sdk.read_text(encoding="utf-8").split("## Создание и запуск проекта", 1)[1]
    for path, lang in (("manifest.yaml", "yaml"), ("module.py", "python")):
        code = section.split(f"```{lang}\n", 1)[1].split("```", 1)[0]
        (project / path).write_text(code, encoding="utf-8")
    run = invoke("run", project, "--headless")
    assert run.returncode == 0, run.stderr
    first, second = json.loads(run.stdout)["entities"]
    assert first["position"] == pytest.approx([1, 0, 0])
    assert second["position"] == pytest.approx([1, 0, 0])


def test_sdk_replay_reader(project):
    sdk = Path(__file__).resolve().parents[1] / "docs" / "SDK.md"
    section = sdk.read_text(encoding="utf-8").split("## Журнал и реплей", 1)[1]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    archive = project.parent / "public.svr"
    run = invoke("run", project, "--headless", "--replay", archive, "--frame-hz", "10")
    assert run.returncode == 0, run.stderr
    output = subprocess.check_output(
        [sys.executable, "-I", "-X", "utf8", "-c", code],
        cwd=archive.parent,
        encoding="utf-8",
        timeout=30,
    )
    steps, position, _ = output.splitlines()
    assert ast.literal_eval(steps) == tuple(range(0, 201, 20))
    assert ast.literal_eval(position) == pytest.approx([0.5, 0, 0])


def test_template_checkpoint_cli(project):
    points = project / "save points"
    args = ("run", project, "--headless")
    saved = invoke(*args, "--checkpoint", points, "--checkpoint-every", "25", "--until", "100")
    assert saved.returncode == 0, saved.stderr
    assert json.loads(saved.stdout)["entities"][0]["position"][0] == pytest.approx(0.5)
    assert {p.stem for p in points.glob("*.svc")} == {"0", "25", "50", "75", "100"}
    next_step = invoke(*args, "--restore", points, "--until", "101")
    assert next_step.returncode == 0, next_step.stderr
    assert json.loads(next_step.stdout)["entities"][0]["position"][0] == pytest.approx(0.505)
    resumed = invoke(*args, "--restore", points)
    assert resumed.returncode == 0, resumed.stderr
    assert resumed.stdout == invoke(*args).stdout
    assert invoke(*args, "--checkpoint-every", "10").returncode != 0
    assert invoke(*args, "--checkpoint", points, "--checkpoint-every", "0").returncode != 0
    assert invoke(*args, "--until", "-1").returncode != 0


def test_headless_log_and_replay_options(project):
    path = project / "run log.jsonl"
    archive = project / "run frames.svr"
    args = ("run", project, "--headless")
    logged = invoke(*args, "--log", path)
    assert logged.returncode == 0, logged.stderr
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [(r["step"], r["phase"]) for r in lines] == [(0, "setup"), (200, "finish")]
    recorded = invoke(*args, "--replay", archive, "--frame-hz", "3", "--log-level", "WARNING")
    assert recorded.returncode == 0, recorded.stderr
    assert recorded.stdout == logged.stdout
    with Replay(archive) as replay:
        assert replay.steps == (0, 67, 134, 200)
        assert replay.logs(200) == []
        assert replay.frame(200)["entities"][0]["fields"]["position"][0] == pytest.approx(1.0)
    assert invoke(*args, "--frame-hz", "1").returncode != 0
    assert invoke(*args, "--replay", archive, "--frame-hz", "201").returncode != 0
    assert invoke(*args, "--log", path).returncode != 0
    assert invoke(*args, "--replay", archive).returncode != 0


def test_sdk_spawn_programs_example(project):
    sdk = Path(__file__).resolve().parents[1] / "docs" / "SDK.md"
    section = sdk.read_text(encoding="utf-8").split("## Программы и контроллеры", 1)[1]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    (project / "module.py").write_text(code, encoding="utf-8")
    assert invoke("check", project).returncode == 0
    run = invoke("run", project, "--headless")
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["entities"] == [{"uid": 1, "value": 2}, {"uid": 2, "value": 200}]


@pytest.mark.parametrize("workers", [1, 2])
def test_sdk_trusted_workers_example(project, workers):
    sdk = Path(__file__).resolve().parents[1] / "docs" / "SDK.md"
    section = sdk.read_text(encoding="utf-8").split("## Участники и бюджеты", 1)[1]
    blocks = section.split("```python\n")[1:3]
    for name, block in zip(("behavior.py", "module.py"), blocks, strict=True):
        code = block.split("```", 1)[0].replace("workers=2", f"workers={workers}")
        (project / name).write_text(code, encoding="utf-8")
    run = invoke("run", project, "--headless")
    assert run.returncode == 0, run.stderr
    assert json.loads(run.stdout)["entities"] == [{"uid": 1, "value": 2}, {"uid": 2, "value": 2}]


def test_sdk_delayed_message_example(project):
    sdk = Path(__file__).resolve().parents[1] / "docs" / "SDK.md"
    section = sdk.read_text(encoding="utf-8").split("## Сенсоры и связь", 1)[1]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    config = section.split("```yaml\n", 1)[1].split("```", 1)[0]
    (project / "module.py").write_text(code, encoding="utf-8")
    (project / "configs/world.yaml").write_text(config, encoding="utf-8")
    assert invoke("check", project).returncode == 0
    run = invoke("run", project, "--headless")
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result["entities"][1]["position"] == pytest.approx([2.5, 0, 0])


@pytest.mark.parametrize(
    "options", ["null", "{typo: 1}", "{delay: -1}", "{loss: 2}", "{limit: true}"]
)
def test_invalid_communication_yaml(project, options):
    config = f"physics_hz: 5\nsteps: 1\ncommunication: {options}"
    (project / "configs/world.yaml").write_text(config, encoding="utf-8")
    with pytest.raises(ValueError):
        inspect_project(project)


def test_sdk_command_example(project):
    sdk = Path(__file__).resolve().parents[1] / "docs" / "SDK.md"
    section = sdk.read_text(encoding="utf-8").split("## Снимок и команды", 1)[1]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    (project / "module.py").write_text(code, encoding="utf-8")
    assert invoke("check", project).returncode == 0
    run = invoke("run", project, "--headless")
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result["steps"] == 200 and result["time_s"] == 1
    assert result["entities"][0]["position"] == pytest.approx([2, 0, 0])


def test_sdk_system_example(project):
    sdk = Path(__file__).resolve().parents[1] / "docs" / "SDK.md"
    section = sdk.read_text(encoding="utf-8").split("## Системы и время", 1)[1]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    (project / "module.py").write_text(code, encoding="utf-8")
    run = invoke("run", project, "--headless")
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result["steps"] == 200 and result["time_s"] == 1
    assert result["entities"][0]["position"] == pytest.approx([1.5, 0, 0])


def test_sdk_yaml_before_setup_and_seeded_generation(project):
    sdk = Path(__file__).resolve().parents[1] / "docs" / "SDK.md"
    section = sdk.read_text(encoding="utf-8").split("## Сущности и поля", 1)[1]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    config = section.split("```yaml\n", 1)[1].split("```", 1)[0]
    (project / "module.py").write_text(code, encoding="utf-8")
    path = project / "configs/world.yaml"
    path.write_text(config, encoding="utf-8")
    assert invoke("check", project).returncode == 0

    def run():
        result = invoke("run", project, "--headless")
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)["entities"]

    first = run()
    assert first[0] == {"uid": 1, "energy": 69, "consumption": 2}
    initial = np.random.default_rng(42).integers(10, 100)
    assert first[1] == {"uid": 2, "energy": initial - 0.125, "consumption": 0.25}
    assert run() == first
    path.write_text(config.replace("seed: 42", "seed: 43"), encoding="utf-8")
    changed = run()
    assert changed[0] == first[0]
    assert changed[1]["energy"] != first[1]["energy"]


@pytest.mark.parametrize(
    "extra",
    [
        "seed: true",
        "seed: -1",
        "seed: 2.5",
        "entities: null",
        "entities: [null]",
        "entities: [{type: 3}]",
        "entities: [{type: Entity, typo: 1}]",
        "entities: [{type: Entity, fields: [1]}]",
    ],
)
def test_invalid_world_config(project, extra):
    (project / "configs/world.yaml").write_text(f"physics_hz: 5\nsteps: 1\n{extra}", "utf-8")
    with pytest.raises(ValueError, match="seed|entities"):
        inspect_project(project)


def configure_backend(project, name, config):
    manifest = project / "manifest.yaml"
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    data.update(backend=name, physics="configs/physics.yaml")
    manifest.write_text(yaml.safe_dump(data), encoding="utf-8")
    (project / "configs/physics.yaml").write_text(config, encoding="utf-8")


def test_sdk_same_module_two_backend_files(project):
    sdk = Path(__file__).resolve().parents[1] / "docs" / "SDK.md"
    section = sdk.read_text(encoding="utf-8").split("## Модели мира", 1)[1]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    (project / "module.py").write_text(code, encoding="utf-8")
    for name, block in zip(("kinematic", "nodes"), section.split("```yaml\n")[1:3], strict=True):
        configure_backend(project, name, block.split("```", 1)[0])
        assert invoke("check", project).returncode == 0
        result = invoke("run", project, "--headless")
        assert result.returncode == 0, result.stderr
        (item,) = json.loads(result.stdout)["entities"]
        if name == "kinematic":
            assert item["position"] == pytest.approx([2, 0])
            assert item["velocity"] == pytest.approx([3, 0])
        else:
            assert item == {"uid": 1, "node": 2}


@pytest.mark.parametrize(
    ("backend", "config", "message"),
    [
        ("other", "{}", "backend"),
        ("nodes", "physics_hz: 10\ntransitions: [0]", "physics_hz"),
        ("kinematic", "transitions: [0]", "transitions"),
    ],
)
def test_incompatible_project_stops_before_import(project, backend, config, message):
    configure_backend(project, backend, config)
    (project / "module.py").write_text("raise RuntimeError('imported')", encoding="utf-8")
    for args in [("check", project), ("run", project, "--headless")]:
        result = invoke(*args)
        assert result.returncode == 2 and message in result.stderr
        assert "imported" not in result.stderr


@pytest.mark.parametrize(
    ("backend", "config"),
    [
        ("nodes", {}),
        ("nodes", {"physics_hz": 200, "transitions": [1]}),
        ("nodes", {"physics_hz": 200, "transitions": [True]}),
        ("nodes", {"physics_hz": 200, "transitions": []}),
        ("nodes", {"physics_hz": 200, "transitions": [0], "dimensions": 2}),
        ("kinematic", {"dimensions": 4}),
        ("kinematic", {"dimensions": 2.0}),
        ("kinematic", {"units": "cm"}),
        ("kinematic", {"bounds": [[0, 0], [1, 1]]}),
        ("kinematic", {"bounds": [[0, 0, 0], [1, 0, 1]]}),
        ("kinematic", {"max_speed": float("inf")}),
        ("kinematic", {"max_angular_speed": True}),
        ("kinematic", {"max_acceleration": 0}),
        ("kinematic", {"contacts": "unknown"}),
    ],
)
def test_invalid_adapter_yaml(project, backend, config):
    configure_backend(project, backend, yaml.safe_dump(config))
    with pytest.raises(ValueError):
        inspect_project(project)


def test_physics_path_must_stay_inside_project(project):
    (project.parent / "outside.yaml").write_text("dimensions: 2", encoding="utf-8")
    with (project / "manifest.yaml").open("a", encoding="utf-8") as manifest:
        manifest.write("\nphysics: ../outside.yaml\n")
    with pytest.raises(ValueError, match="outside.yaml"):
        inspect_project(project)


def test_existing_directory_untouched(project):
    entry = project / "module.py"
    entry.write_text("customized", encoding="utf-8")
    with pytest.raises(FileExistsError):
        scaffold(project)
    assert entry.read_text(encoding="utf-8") == "customized"


def test_check_never_runs_module(project):
    (project / "module.py").write_text("raise RuntimeError('unexpected import')", encoding="utf-8")
    assert invoke("check", project).returncode == 0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("backend", "unknown"),
        ("core_api", True),
        ("core_api", 2),
        ("entrypoint", "bad"),
        ("entrypoint", "module.py:2"),
        ("world", "../external.yaml"),
        ("name", None),
    ],
)
def test_invalid_manifest(project, key, value):
    (project.parent / "external.yaml").write_text("physics_hz: 5\nsteps: 1", encoding="utf-8")
    path = project / "manifest.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data[key] = value
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError):
        inspect_project(project)


@pytest.mark.parametrize("value", ["false", "0", "-1", "25.5"])
def test_invalid_frequency(project, value):
    (project / "configs/world.yaml").write_text(f"physics_hz: {value}\nsteps: 20", encoding="utf-8")
    with pytest.raises(ValueError, match="physics_hz"):
        inspect_project(project)


def test_free_layout(project):
    config = project / "configs" / "world.yaml"
    config.rename(project / "scene.yml")
    entry = project / "module.py"
    entry.rename(project / "logic.py")
    path = project / "manifest.yaml"
    path.write_text(
        path.read_text(encoding="utf-8")
        .replace("configs/world.yaml", "scene.yml")
        .replace("module.py", "logic.py"),
        encoding="utf-8",
    )
    assert inspect_project(project).entry.name == "logic.py"
