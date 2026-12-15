"""CLI Samvo. Только run исполняет доверенный Python-код модуля."""

import argparse
import json
from pathlib import Path
from runpy import run_path

import yaml

from .core import Module, simulate
from .project import inspect_project, scaffold


def create() -> int:
    parser = argparse.ArgumentParser(description="Создать базовый проект Samvo")
    parser.add_argument("directory", type=Path)
    target = parser.parse_args().directory
    try:
        scaffold(target)
    except FileExistsError:
        parser.error(f"Каталог уже существует — {target}")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f'samvo run "{target}" --headless')
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(prog="samvo")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Проверить YAML и пути без импорта модуля")
    check.add_argument("directory", type=Path)
    run = commands.add_parser("run", help="Запустить доверенный локальный модуль")
    run.add_argument("directory", type=Path)
    run.add_argument("--headless", action="store_true", required=True, help="Без графики")
    args = parser.parse_args()
    try:
        spec = inspect_project(args.directory)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    if args.command == "check":
        print("OK")
        return 0
    namespace = run_path(str(spec.entry))
    module = namespace.get(spec.classname)
    if not isinstance(module, type) or not issubclass(module, Module):
        parser.error(f"{spec.classname} должен наследоваться от Module")
    outcome = simulate(
        module(),
        spec.backend,
        physics_hz=spec.physics_hz,
        steps=spec.steps,
        seed=spec.seed,
        entities=spec.entities,
        communication=spec.communication,
    )
    print(json.dumps(outcome, allow_nan=False))
    return 0
