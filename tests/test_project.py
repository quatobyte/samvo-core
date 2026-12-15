import json
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest
import yaml

from samvo.project import inspect_project, scaffold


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


def test_installed_create_and_headless(tmp_path):
    executable = "create.exe" if sys.platform == "win32" else "create"
    path = tmp_path / "space in path" / "my_project"
    subprocess.run([Path(sysconfig.get_path("scripts")) / executable, path], check=True, timeout=30)
    assert invoke("check", path).returncode == 0
    run = invoke("run", path, "--headless")
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result["steps"] == 200 and result["time_s"] == 1
    assert len(result["entities"]) == 1
    assert result["entities"][0]["position"] == pytest.approx([1.0, 0.0, 0.0])
    assert invoke("run", path, "--headless").stdout == run.stdout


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
