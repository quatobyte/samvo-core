"""Создание каталога и статическая проверка описания проекта."""

import keyword
from dataclasses import dataclass
from pathlib import Path

import yaml

from .backends import SimulationBackend, registry
from .communication import Communication


def scaffold(destination: Path) -> None:
    name = destination.name
    if not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError("Имя проекта должно быть допустимым идентификатором Python")
    destination.mkdir(parents=True, exist_ok=False)
    template = Path(__file__).with_name("template")
    for item in ("module.py", "configs/world.yaml"):
        target = destination / item
        target.parent.mkdir(exist_ok=True)
        target.write_bytes((template / item).read_bytes())
    spec = (template / "manifest.yaml").read_text(encoding="utf-8")
    (destination / "manifest.yaml").write_text(
        spec.replace("__NAME__", f'"{name}"'), encoding="utf-8"
    )


def _read(path: Path) -> dict:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} должен содержать отображение YAML")
    return value


def _file(root: Path, relative: str, suffixes: tuple[str, ...]) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path.suffix not in suffixes or not path.is_file():
        raise ValueError(f"Недоступен файл внутри проекта — {relative}")
    return path


@dataclass(frozen=True)
class Project:
    entry: Path
    classname: str
    physics_hz: int
    steps: int
    seed: int
    entities: tuple[dict, ...]
    backend: SimulationBackend
    communication: Communication


def inspect_project(directory: Path) -> Project:
    root = directory.resolve()
    data = _read(_file(root, "manifest.yaml", (".yaml",)))
    if type(data.get("core_api")) is not int or data["core_api"] != 1:
        raise ValueError("Поддерживается core_api 1")
    for key in ("name", "version", "entrypoint", "world", "backend"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"Требуется строковое поле {key}")
    filename, _, classname = data["entrypoint"].rpartition(":")
    if not classname.isidentifier() or keyword.iskeyword(classname):
        raise ValueError("Ожидается entrypoint вида module.py:Demo")
    entry = _file(root, filename, (".py",))
    config = _read(_file(root, data["world"], (".yaml", ".yml")))
    for key in ("physics_hz", "steps"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"{key} должен быть положительным целым числом")
    seed = config.get("seed", 0)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed должен быть неотрицательным целым числом")
    entities = config.get("entities", [])
    if not isinstance(entities, list):
        raise ValueError("entities должен быть списком")
    for index, spec in enumerate(entities):
        if not isinstance(spec, dict) or spec.keys() - {"type", "fields"}:
            raise ValueError(f"entities[{index}]: ожидаются type и необязательные fields")
        name = spec.get("type")
        if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError(f"entities[{index}].type: ожидается имя класса")
        fields = spec.get("fields", {})
        if not isinstance(fields, dict) or not all(isinstance(k, str) for k in fields):
            raise ValueError(f"entities[{index}].fields: ожидается отображение с именами полей")
    physics = {}
    if "physics" in data:
        path = data["physics"]
        if not isinstance(path, str) or not path.strip():
            raise ValueError("physics должен быть путём к YAML адаптера")
        physics = _read(_file(root, path, (".yaml", ".yml")))
    hz = config["physics_hz"]
    backend = registry.create(data["backend"], physics, hz)
    options = config.get("communication", {})
    if not isinstance(options, dict) or options.keys() - {
        "max_range",
        "delay",
        "loss",
        "max_bytes",
        "limit",
    }:
        raise ValueError("communication: ожидается отображение с параметрами связи")
    return Project(
        entry,
        classname,
        hz,
        config["steps"],
        seed,
        tuple(entities),
        backend,
        Communication(**options),
    )
