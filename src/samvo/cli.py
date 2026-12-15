"""CLI Samvo. Команды run и experiment исполняют доверенный код модуля."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import yaml

from .checkpoint import CheckpointError
from .core import simulate
from .experiments import run_experiment
from .profile import Profile
from .project import inspect_project, scaffold
from .records.journal import LEVELS, Journal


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
    experiment = commands.add_parser("experiment", help="Выполнить или продолжить серию")
    experiment.add_argument("directory", type=Path, help="Доверенный проект")
    experiment.add_argument("matrix", type=Path, help="Матрица YAML")
    experiment.add_argument("--output", type=Path, required=True, help="Каталог серии")
    view = commands.add_parser("view", help="Открыть доверенный проект или запись в браузере")
    view.add_argument("source", type=Path, help="Каталог проекта или файл реплея")
    view.add_argument("--assets", type=Path, help="Каталог моделей для реплея")
    view.add_argument("--matrix", type=Path, help="Матрица серии для проекта")
    view.add_argument("--output", type=Path, help="Каталог результатов серии")
    view.add_argument("--no-browser", action="store_true", help="Только вывести локальный адрес")
    run = commands.add_parser("run", help="Запустить доверенный локальный модуль")
    run.add_argument("directory", type=Path)
    run.add_argument("--headless", action="store_true", required=True, help="Без графики")
    run.add_argument("--profile", action="store_true", help="Добавить профиль к результату")
    run.add_argument("--log", type=Path, help="Записать полный локальный журнал JSONL")
    run.add_argument("--log-level", choices=LEVELS, default="TRACE", help="Минимальный уровень")
    run.add_argument("--replay", type=Path, help="Записать публичный реплей")
    run.add_argument("--frame-hz", type=int, help="Частота кадров реплея в Гц")
    run.add_argument("--checkpoint", type=Path, help="Каталог полных точек")
    run.add_argument("--checkpoint-every", type=int, help="Интервал сохранения в шагах")
    run.add_argument("--restore", type=Path, help="Восстановить из каталога точек")
    run.add_argument("--until", type=int, help="Целевая граница вместо steps из YAML")
    args = parser.parse_args()
    try:
        if args.command == "view":
            from .viewer import serve

            return serve(args.source, args.assets, args.matrix, args.output, not args.no_browser)
        if args.command == "experiment":
            rows = run_experiment(args.directory, args.matrix, args.output)
            counts = {s: sum(r["status"] == s for r in rows) for s in ("ok", "error", "timeout")}
            print(json.dumps(counts))
            return int(counts["ok"] != len(rows))
        spec = inspect_project(args.directory)
    except (OSError, ValueError, yaml.YAMLError) as error:
        parser.error(str(error))
    if args.command == "check":
        print("OK")
        return 0
    if args.frame_hz is not None and (
        args.replay is None or not 1 <= args.frame_hz <= spec.physics_hz
    ):
        parser.error("--frame-hz требует --replay и частоту от 1 до physics_hz")
    if args.log and args.replay and args.log.resolve() == args.replay.resolve():
        parser.error("Журнал и реплей требуют разных файлов")
    if args.until is not None and args.until < 0:
        parser.error("--until требует неотрицательный номер шага")
    if args.checkpoint_every is not None and (args.checkpoint is None or args.checkpoint_every < 1):
        parser.error("--checkpoint-every требует --checkpoint и положительный интервал")
    try:
        module = spec.load_module()
    except ValueError as error:
        parser.error(str(error))
    try:
        with args.log.open("x", encoding="utf-8") if args.log else nullcontext() as stream:
            outcome = simulate(
                module(),
                spec.backend,
                physics_hz=spec.physics_hz,
                steps=spec.steps if args.until is None else args.until,
                seed=spec.seed,
                entities=spec.entities,
                communication=spec.communication,
                journal=Journal(stream=stream, min_level=args.log_level),
                replay=args.replay,
                frame_hz=args.frame_hz,
                checkpoint=args.checkpoint,
                checkpoint_every=args.checkpoint_every,
                restore=args.restore,
                profile=Profile() if args.profile else None,
            )
    except CheckpointError as error:
        parser.error(str(error))
    except FileExistsError as error:
        parser.error(f"Файл уже существует — {error.filename}")
    print(json.dumps(outcome, allow_nan=False))
    return 0
