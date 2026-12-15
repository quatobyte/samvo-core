"""Один координатор, новый процесс spawn и отдельный каталог на каждый запуск."""

import json
import os
import traceback
from contextlib import contextmanager
from hashlib import file_digest
from multiprocessing import get_context
from multiprocessing.connection import wait
from pathlib import Path

from ..core import simulate
from ..profile import Profile
from ..project import inspect_project
from ..runtime import ProgramError
from .plan import manifest
from .results import export, write_json

_THREAD_LIMITS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OPENBLAS_DEFAULT_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


@contextmanager
def _single_thread():
    # spawn импортирует NumPy до вызова target; ограничение наследуют и пулы M07.
    previous = {key: os.environ.get(key) for key in _THREAD_LIMITS}
    try:
        os.environ.update(dict.fromkeys(_THREAD_LIMITS, "1"))
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _session(root: Path, path: Path, run: dict, options: dict) -> None:
    profile = Profile(worker_limit=options["workers_per_run"])
    row = {**run, "status": "ok", "error": None, "profile": None}
    try:
        project = inspect_project(root)
        arguments = run["parameters"].copy()
        if options["pass_strategy"]:
            arguments["strategy"] = run["strategy"]
        module = project.load_module()(**arguments)
        every = options["checkpoint_every"]
        points = path.parent / "points" if every else None
        restore = points if points and any(points.glob("*.svc")) else None
        outcome = simulate(
            module,
            project.backend,
            physics_hz=project.physics_hz,
            steps=project.steps,
            seed=run["seed"],
            entities=project.entities,
            communication=project.communication,
            profile=profile,
            checkpoint=points,
            checkpoint_every=every,
            restore=restore,
        )
        row["profile"] = outcome["profile"]
    except KeyboardInterrupt:
        # Незакрытый запуск можно продолжить. Это не ошибка модели.
        raise SystemExit(130) from None
    except (Exception, SystemExit) as exc:
        timeout = isinstance(exc, TimeoutError) or (
            isinstance(exc, ProgramError) and exc.reason == "timeout_s"
        )
        row["status"] = "timeout" if timeout else "error"
        row["error"] = f"last_completed={profile.step}\n{traceback.format_exc()}"
    row["execution"] = profile.execution
    write_json(path, row)


def _closed(path: Path, run: dict) -> dict:
    row = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(row, dict)
        or any(row.get(key) != value for key, value in run.items())
        or row.get("status") not in ("ok", "error", "timeout")
        or (row["status"] == "ok") != isinstance(row.get("profile"), dict)
    ):
        raise ValueError(f"Повреждён результат запуска: {path}")
    for name, digest in row["execution"].get("sources", {}).items():
        with Path(name).open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != digest:
                raise ValueError(f"Изменён код программы: {name}")
    return row


def _schedule(root: Path, pending: list, options: dict) -> None:
    context = get_context("spawn")
    active = {}
    queue = iter(pending)
    try:
        while True:
            while len(active) < options["parallel_runs"]:
                job = next(queue, None)
                if job is None:
                    break
                path, run = job
                path.parent.mkdir(exist_ok=True)
                child = context.Process(target=_session, args=(root, path, run, options))
                with _single_thread():
                    child.start()
                active[child.sentinel] = child, path, run
            if not active:
                break
            for handle in wait(active):
                child, path, run = active.pop(handle)
                child.join()
                code = child.exitcode
                child.close()
                if code == 130:
                    raise KeyboardInterrupt
                if not path.exists():
                    error = f"Сессия завершена без результата: exitcode={code}"
                    row = dict(run, status="error", error=error, execution={}, profile=None)
                    write_json(path, row)
    finally:
        # Не бросать сессии вместе с вложенными пулами при остановке координатора.
        for child, _, _ in active.values():
            child.join()
            child.close()


def run_experiment(directory: Path, matrix: Path, output: Path) -> list[dict]:
    """Выполнить или продолжить одну серию; каталог принадлежит одному координатору."""
    root = directory.resolve()
    plan = manifest(root, inspect_project(root), matrix)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    index = output / "manifest.json"
    if index.exists():
        previous = json.loads(index.read_text(encoding="utf-8"))
        if isinstance(previous, dict):
            previous.pop("sessions", None)
        if previous != plan:
            raise ValueError("Изменены входы или среда эксперимента; нужен новый каталог")
    elif any(output.iterdir()):
        raise ValueError("Каталог результатов не пуст и не содержит manifest.json")
    else:
        write_json(index, plan)

    jobs = [(output / run["run_id"] / "result.json", run) for run in plan["runs"]]
    rows = {}
    pending = []
    for path, run in jobs:
        if path.exists():
            rows[path] = _closed(path, run)
        else:
            pending.append((path, run))
    if pending:
        _schedule(root, pending, plan["execution"])
        for path, run in pending:
            rows[path] = _closed(path, run)
    ordered = [rows[path] for path, _ in jobs]
    plan["sessions"] = {row["run_id"]: row["execution"] for row in ordered}
    write_json(index, plan)
    export(output, ordered)
    return ordered
