"""Схема столбца SoA и единая проверка значений до записи."""

from dataclasses import dataclass, replace
from inspect import get_annotations
from math import isfinite
from typing import ClassVar, get_args, get_origin

import numpy as np


@dataclass(frozen=True)
class Field:
    default: object = None
    dtype: object = None
    min: int | float | None = None
    max: int | float | None = None
    unit: str = ""
    visible: bool = True

    def _bind(self, name: str, annotation: object) -> "Field":
        shape = ()
        if get_origin(annotation) is tuple:
            items = get_args(annotation)
            if not items or any(item is not items[0] for item in items):
                raise TypeError(f"{name}: нужен однородный вектор фиксированной длины")
            annotation = items[0]
            shape = (len(items),)
        if annotation not in (int, float, bool):
            raise TypeError(f"{name}: ожидается int, float, bool или вектор из них")
        dtype = np.dtype(annotation if self.dtype is None else self.dtype)
        if dtype.kind not in {int: "iu", float: "f", bool: "b"}[annotation]:
            raise TypeError(f"{name}: несовместимый dtype {dtype}")
        if not isinstance(self.unit, str) or type(self.visible) is not bool:
            raise TypeError(f"{name}: неверные unit или visible")
        for bound in (self.min, self.max):
            if bound is not None and (type(bound) not in (int, float) or not isfinite(bound)):
                raise ValueError(f"{name}: граница должна быть конечным числом")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"{name}: min больше max")
        field = replace(self, dtype=dtype)
        value = np.zeros(shape, dtype=dtype) if self.default is None else self.default
        default = field.convert(name, value, shape).copy()
        default.flags.writeable = False
        return replace(field, default=default)

    def convert(self, name: str, value: object, shape: tuple[int, ...]) -> np.ndarray:
        data = np.asarray(value)
        if data.shape != shape:
            raise ValueError(f"{name}: ожидается форма {shape}, получена {data.shape}")
        kind = self.dtype.kind
        if kind in "iu":
            if data.dtype.kind not in "iu":
                raise TypeError(f"{name}: ожидаются целые числа")
            limits = np.iinfo(self.dtype)
            if data.size and (int(data.min()) < limits.min or int(data.max()) > limits.max):
                raise ValueError(f"{name}: выход за диапазон {self.dtype}")
        elif kind == "b":
            if data.dtype.kind != "b":
                raise TypeError(f"{name}: ожидаются логические значения")
        elif data.dtype.kind not in "iuf":
            raise TypeError(f"{name}: ожидаются числа")
        if self.min is not None and (data < self.min).any():
            raise ValueError(f"{name}: значение ниже {self.min}")
        if self.max is not None and (data > self.max).any():
            raise ValueError(f"{name}: значение выше {self.max}")
        with np.errstate(over="ignore"):
            result = data.astype(self.dtype, copy=False)
        if kind == "f" and not np.isfinite(result).all():
            raise ValueError(f"{name}: ожидаются конечные числа {self.dtype}")
        return result


def declared_fields(kind: type) -> dict[str, Field]:
    fields = {}
    for name, annotation in get_annotations(kind, eval_str=True).items():
        if get_origin(annotation) is ClassVar:
            continue
        if name.startswith("_") or name in ("uid", "set"):
            raise ValueError(f"Зарезервированное имя поля: {name}")
        value = vars(kind).get(name)
        field = value if isinstance(value, Field) else Field(default=value)
        fields[name] = field._bind(name, annotation)
        # Значение в классе не должно затенять чтение строки через __getattr__.
        if name in vars(kind):
            delattr(kind, name)
    return fields
