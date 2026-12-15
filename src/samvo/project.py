"""Создание каталога и статическая проверка описания проекта."""

import keyword
from dataclasses import dataclass
from pathlib import Path

import yaml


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


def inspect_project(directory: Path) -> Project:
    root = directory.resolve()
    data = _read(_file(root, "manifest.yaml", (".yaml",)))
    if type(data.get("core_api")) is not int or data["core_api"] != 1:
        raise ValueError("Поддерживается core_api 1")
    if data.get("backend") != "kinematic":
        raise ValueError("В M00 доступен только backend kinematic")
    for key in ("name", "version", "entrypoint", "world"):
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
    return Project(entry, classname, config["physics_hz"], config["steps"])
