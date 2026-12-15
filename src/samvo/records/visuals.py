"""Проверка и отделение описаний фигур от изменяемых данных модуля."""

import re
from sys import float_info

_PRIMITIVES = ("sphere", "box", "cylinder", "capsule", "cone", "plane", "line", "arrow", "ring")
_MODEL_KEYS = {"primitive", "color", "size", "parts"}
_PART_KEYS = {"primitive", "color", "size", "offset", "rotation"}


def _vector(path: str, value: object, *, positive: bool) -> list:
    if (
        type(value) not in (list, tuple)
        or len(value) != 3
        or any(
            type(x) not in (int, float) or not -float_info.max <= x <= float_info.max for x in value
        )
    ):
        raise ValueError(f"{path}: требуется вектор из трёх конечных чисел")
    if positive and min(value) <= 0:
        raise ValueError(f"{path}: размеры должны быть положительными")
    return list(value)


def parse_model(path: str, model: dict, *, part: bool = False) -> dict:
    if type(model) is not dict:
        expected = "словарь части" if part else "путь к GLB или словарь модели"
        raise ValueError(f"{path}: требуется {expected}")
    unknown = model.keys() - (_PART_KEYS if part else _MODEL_KEYS)
    if unknown:
        raise ValueError(f"{path}: неизвестные параметры {unknown}")
    primitive = model.get("primitive", "sphere" if "parts" in model else None)
    if type(primitive) is not str or primitive not in _PRIMITIVES:
        raise ValueError(f"{path}.primitive: выберите из {', '.join(_PRIMITIVES)}")
    result = {"primitive": primitive}
    if "color" in model:
        color = model["color"]
        if type(color) is not str or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ValueError(f"{path}.color: требуется цвет #rrggbb")
        result["color"] = color
    for key in ("size", "offset", "rotation"):
        if key in model:
            result[key] = _vector(f"{path}.{key}", model[key], positive=key == "size")
    if "parts" in model:
        parts = model["parts"]
        if type(parts) not in (list, tuple) or not parts:
            raise ValueError(f"{path}.parts: требуется непустой список частей")
        result["parts"] = [
            parse_model(f"{path}.parts[{i}]", item, part=True) for i, item in enumerate(parts)
        ]
    return result
