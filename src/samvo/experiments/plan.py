"""Упорядоченная матрица и неизменяемые входы серии."""

import json
import platform
import sys
from dataclasses import asdict
from hashlib import file_digest, sha256
from importlib.metadata import version
from itertools import product
from keyword import iskeyword
from math import isfinite
from pathlib import Path

import yaml

from ..project import Project

_OPTIONS = {
    "parameters",
    "strategies",
    "seeds",
    "repeats",
    "process_budget",
    "workers_per_run",
    "checkpoint_every",
}


def _digest(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def _hashes(root: Path, paths) -> dict[str, str]:
    hashes = {}
    for path in sorted(paths):
        with path.open("rb") as stream:
            hashes[path.relative_to(root).as_posix()] = file_digest(stream, "sha256").hexdigest()
    return hashes


def _origin(root: Path, spec: Project) -> dict:
    package = Path(__file__).resolve().parents[1]
    core = version("samvo")
    return {
        "core": {"version": core, "sha256": _digest(_hashes(package, package.rglob("*.py")))},
        "module": {"name": spec.name, "version": spec.version, "class": spec.classname},
        "backend": {"name": spec.backend_name, "version": core},
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "packages": {name: version(name) for name in ("numpy", "PyYAML", "zstandard")},
        },
        "inputs_sha256": _hashes(root, set(spec.inputs).union(root.rglob("*.py"))),
        "physics_hz": spec.physics_hz,
        "steps": spec.steps,
        "communication": asdict(spec.communication),
    }


def _axis(name: str, values, valid) -> list:
    if not isinstance(values, list) or not values or not all(map(valid, values)):
        raise ValueError(f"{name}: нужен непустой список допустимых значений")
    if len({(type(v), v) for v in values}) != len(values):
        raise ValueError(f"{name}: повторное значение, для повторов используйте repeats")
    return values


def _scalar(value) -> bool:
    return type(value) in (str, bool, int) or (type(value) is float and isfinite(value))


def manifest(root: Path, spec: Project, matrix: Path) -> dict:
    data = yaml.safe_load(matrix.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.keys() - _OPTIONS:
        raise ValueError("Ожидается отображение с известными полями эксперимента")
    parameters = data.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError("parameters: требуется отображение имён в списки значений")
    for name, values in parameters.items():
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or iskeyword(name)
            or name in ("seed", "strategy")
        ):
            raise ValueError(f"Недопустимое имя параметра: {name}")
        _axis(name, values, _scalar)
    strategies = _axis(
        "strategies",
        data.get("strategies", ["default"]),
        lambda s: isinstance(s, str) and s.strip(),
    )
    seeds = _axis("seeds", data.get("seeds"), lambda s: type(s) is int and s >= 0)
    repeats = data.get("repeats", 1)
    budget = data.get("process_budget", 2)
    workers = data.get("workers_per_run", 0)
    every = data.get("checkpoint_every")
    for key, value, minimum in (
        ("repeats", repeats, 1),
        ("process_budget", budget, 2),
        ("workers_per_run", workers, 0),
        ("checkpoint_every", data.get("checkpoint_every", 1), 1),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key}: нужно целое число ≥ {minimum}")
    parallel = (budget - 1) // (1 + workers)
    if not parallel:
        raise ValueError("process_budget не вмещает координатор, сессию и workers_per_run")

    origin = _origin(root, spec)
    execution = {
        "method": "spawn",
        "process_budget": budget,
        "workers_per_run": workers,
        "parallel_runs": parallel,
        "numeric_threads_per_process": 1,
        "profile": {
            "window": "external..clock.advance",
            "cpu": "session_process",
            "memory": "session_process_peak_rss",
        },
        "checkpoint_every": every,
        "pass_strategy": "strategies" in data,
    }
    identity = _digest([origin, execution])
    runs = []
    for *values, strategy, seed, repeat in product(
        *parameters.values(), strategies, seeds, range(repeats)
    ):
        run = {
            "parameters": dict(zip(parameters, values, strict=True)),
            "strategy": strategy,
            "seed": seed,
            "repeat": repeat,
        }
        runs.append({"run_id": _digest([identity, run]), **run})
    return {"format": 1, "origin": origin, "execution": execution, "runs": runs}
