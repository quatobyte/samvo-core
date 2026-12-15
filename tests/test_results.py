import csv
import json
import os

import pytest

from samvo.experiments.results import export, write_json
from samvo.profile import METRICS


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _row(run_id, seed, repeat=0, *, status="ok", steps=4, rtf=2.0):
    profile = dict.fromkeys(METRICS, 0)
    profile.update(steps=steps, rtf=rtf, events=3)
    return {
        "run_id": run_id,
        "parameters": {"мир": {"границы": [2, 5], "размер": 9}},
        "strategy": "поиск",
        "seed": seed,
        "repeat": repeat,
        "status": status,
        "error": None if status == "ok" else 'сбой, "причина"\nописание',
        "execution": {"workers": 2, "limits": {"cpu": 3}},
        "profile": profile if status == "ok" else None,
    }


def test_export_orders_groups_and_uses_only_available_successful_measurements(tmp_path):
    directory = tmp_path / "серия с пробелами"
    rows = [
        _row("z", 42, steps=0, rtf=None),
        _row("a", 42, 1, status="error"),
        _row("b", 17, steps=6),
        _row("c", 17, 1, status="timeout"),
        {**_row("d", 42), "strategy": "другая"},
        {**_row("e", 42), "parameters": {"мир": {"размер": 2}}},
    ]
    rows[2]["parameters"] = {"мир": {"размер": 9, "границы": [2, 5]}}
    export(directory, rows)
    assert _json(directory / "results.json") == rows
    raw = _csv(directory / "results.csv")
    assert [row["run_id"] for row in raw] == ["z", "a", "b", "c", "d", "e"]
    assert json.loads(raw[0]["parameters"]) == rows[0]["parameters"]
    assert json.loads(raw[0]["execution"]) == rows[0]["execution"]
    assert raw[0]["steps"] == "0" and raw[0]["rtf"] == ""
    assert raw[1]["error"] == rows[1]["error"] and raw[1]["steps"] == ""
    assert raw[1]["repeat"] == "1" and raw[1]["seed"] == "42"
    assert raw[3]["status"] == "timeout"

    groups = _json(directory / "aggregates.json")
    assert [(g["parameters"], g["strategy"]) for g in groups] == [
        (rows[i]["parameters"], rows[i]["strategy"]) for i in (0, 4, 5)
    ]
    first = groups[0]
    assert (first["total"], first["ok"], first["error"], first["timeout"]) == (4, 2, 1, 1)
    assert first["metrics"]["steps"] == {"mean": 3, "min": 0, "max": 6, "stddev": 3}
    assert first["metrics"]["rtf"] == {"mean": 2, "min": 2, "max": 2, "stddev": 0}
    assert groups[1]["metrics"]["steps"]["mean"] == 4
    flat = _csv(directory / "aggregates.csv")
    assert len(flat) == len(groups)
    for record, group in zip(flat, groups, strict=True):
        assert json.loads(record["parameters"]) == group["parameters"]
        assert record["strategy"] == group["strategy"]
        for field in ("total", "ok", "error", "timeout"):
            assert int(record[field]) == group[field]
        for name, stats in group["metrics"].items():
            for stat, value in stats.items():
                assert float(record[f"{name}_{stat}"]) == value


def test_rebuild_replaces_old_rows_and_retains_null_metrics_for_failed_series(tmp_path):
    failed = _row("x", 5, status="error")
    export(tmp_path, [_row("y", 4), failed])
    export(tmp_path, [failed])
    assert _json(tmp_path / "results.json") == [failed]
    assert [row["run_id"] for row in _csv(tmp_path / "results.csv")] == ["x"]
    (summary,) = _json(tmp_path / "aggregates.json")
    assert summary["total"] == summary["error"] == 1
    assert summary["ok"] == summary["timeout"] == 0
    empty = {"mean": None, "min": None, "max": None, "stddev": None}
    assert summary["metrics"] == dict.fromkeys(METRICS, empty)
    (flat,) = _csv(tmp_path / "aggregates.csv")
    assert all(flat[f"{name}_{stat}"] == "" for name in METRICS for stat in empty)
    previous = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    export(tmp_path, [failed])
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == previous


def test_failed_json_write_preserves_previous_file(tmp_path):
    path = tmp_path / "результат запуска.json"
    write_json(path, {"seed": 2})
    with pytest.raises(ValueError):
        write_json(path, {"seed": 3, "wall_s": float("nan")})
    assert _json(path) == {"seed": 2}
    assert list(tmp_path.iterdir()) == [path]


def test_failed_csv_replace_preserves_previous_file(tmp_path, monkeypatch):
    export(tmp_path, [_row("first", 1)])
    files = set(tmp_path.iterdir())
    replace = os.replace

    def fail_csv(source, target):
        if target == tmp_path / "results.csv":
            raise PermissionError("файл занят")
        replace(source, target)

    monkeypatch.setattr(os, "replace", fail_csv)
    with pytest.raises(PermissionError, match="файл занят"):
        export(tmp_path, [_row("next", 2)])
    assert [row["run_id"] for row in _csv(tmp_path / "results.csv")] == ["first"]
    assert set(tmp_path.iterdir()) == files
