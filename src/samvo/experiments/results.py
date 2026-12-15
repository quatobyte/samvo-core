"""Исходные запуски серии и статистика по параметрам и стратегии."""

import csv
import json
import os
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import fmean, pstdev
from tempfile import NamedTemporaryFile
from typing import TextIO

from ..profile import METRICS

_STATS = {"mean": fmean, "min": min, "max": max, "stddev": pstdev}
_STATUSES = ("ok", "error", "timeout")
_cell = json.JSONEncoder(
    ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
).encode


@contextmanager
def _atomic_text(path: Path) -> Iterator[TextIO]:
    with ExitStack() as cleanup:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as file:
            temporary = Path(file.name)
            cleanup.callback(temporary.unlink, missing_ok=True)
            yield file
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)


def write_json(path: Path, value: object) -> None:
    with _atomic_text(path) as file:
        json.dump(value, file, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def _aggregate(group: list[dict]) -> dict:
    counts = Counter(row["status"] for row in group)
    profiles = [row["profile"] for row in group if row["status"] == "ok" and row["profile"]]
    metrics = {}
    for name in METRICS:
        values = [value for profile in profiles if (value := profile.get(name)) is not None]
        metrics[name] = {key: fn(values) if values else None for key, fn in _STATS.items()}
    return {
        "parameters": group[0]["parameters"],
        "strategy": group[0]["strategy"],
        "total": len(group),
        **{status: counts[status] for status in _STATUSES},
        "metrics": metrics,
    }


def export(directory: Path, rows: list[dict]) -> None:
    """Заменить четыре файла по строкам в порядке матрицы, не дописывая старые итоги."""
    directory.mkdir(parents=True, exist_ok=True)
    write_json(directory / "results.json", rows)
    groups = defaultdict(list)
    with _atomic_text(directory / "results.csv") as file:
        writer = csv.writer(file)
        fields = ("strategy", "seed", "repeat", "status", "error")
        writer.writerow(("run_id", "parameters", *fields, "execution", *METRICS))
        for row in rows:
            parameters = _cell(row["parameters"])
            groups[parameters, row["strategy"]].append(row)
            profile = row["profile"] or {}
            writer.writerow(
                (
                    row["run_id"],
                    parameters,
                    *(row[field] for field in fields),
                    _cell(row["execution"]),
                    *(profile.get(name) for name in METRICS),
                )
            )

    aggregates = []
    with _atomic_text(directory / "aggregates.csv") as file:
        writer = csv.writer(file)
        columns = [f"{name}_{stat}" for name in METRICS for stat in _STATS]
        writer.writerow(("parameters", "strategy", "total", *_STATUSES, *columns))
        for (parameters, strategy), group in groups.items():
            summary = _aggregate(group)
            aggregates.append(summary)
            writer.writerow(
                (
                    parameters,
                    strategy,
                    summary["total"],
                    *(summary[status] for status in _STATUSES),
                    *(summary["metrics"][name][stat] for name in METRICS for stat in _STATS),
                )
            )
    write_json(directory / "aggregates.json", aggregates)
