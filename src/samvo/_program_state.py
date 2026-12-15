"""Память одного назначения. Код и служебные поля SDK из точки не загружаются."""

from collections.abc import Mapping
from types import FunctionType, MemberDescriptorType, ModuleType

from numpy.random import PCG64, Generator

from .player import _Controller

# Наблюдение и буферы заменяются до первого обработчика каждой активации.
_SDK = {
    "rng",
    "observation",
    "_command_limit",
    "_communication",
    "_output",
    "_intents",
    "_messages",
    "_failure",
}
_CLASS_METADATA = {
    "__module__",
    "__doc__",
    "__slots__",
    "__annotations__",
    "__abstractmethods__",
    "__firstlineno__",
    "__static_attributes__",
    "_abc_impl",
}
_MODULE_METADATA = {
    "__name__",
    "__builtins__",
    "__doc__",
    "__annotations__",
    "__loader__",
    "__file__",
    "__package__",
    "__spec__",
    "__cached__",
}


def _constant(value: object) -> bool:
    if type(value) is tuple:
        return all(_constant(v) for v in value)
    return value is None or type(value) in (str, bytes, int, float, bool)


def _check_function(func: FunctionType, name: str) -> None:
    if (
        func.__dict__
        or any(key != "__class__" for key in func.__code__.co_freevars)
        or not _constant(func.__defaults__)
        or not all(_constant(v) for v in (func.__kwdefaults__ or {}).values())
    ):
        raise ValueError(f"{name}: состояние функции не поддерживается")


def _data(namespace: Mapping, code: dict) -> dict:
    for name, value in code.items():
        if name not in namespace or namespace[name] is not value:
            raise ValueError(f"{name}: изменена структура программы")
        if type(value) is FunctionType:
            _check_function(value, name)
        elif type(value) in (staticmethod, classmethod):
            _check_function(value.__func__, name)
        elif type(value) is property:
            for method in (value.fget, value.fset, value.fdel):
                if method is not None:
                    _check_function(method, name)
    data = {name: value for name, value in namespace.items() if name not in code}
    _fields(data, code)
    return data


def _fields(data: dict, reserved: dict | set) -> None:
    if type(data) is not dict or any(type(k) is not str or k in reserved for k in data):
        raise ValueError("Недопустимое поле состояния программы")


class ProgramState:
    def __init__(self, namespace: dict, kind: type, base: type, *, fixture: bool):
        self.namespace = namespace
        # Включаем локальную копию базового класса, но не общие классы SDK.
        self.classes = kind.__mro__[: kind.__mro__.index(base)]
        self.module_code = {
            name: value
            for name, value in namespace.items()
            if name in _MODULE_METADATA
            or (type(value) is FunctionType and value.__name__ == name)
            or (isinstance(value, type) and value in self.classes)
            or (fixture and (isinstance(value, ModuleType) or callable(value)))
        }
        self.class_code = tuple(
            {
                name: value
                for name, value in vars(cls).items()
                if name in _CLASS_METADATA
                or (type(value) is FunctionType and value.__name__ != "<lambda>")
                or type(value) in (staticmethod, classmethod, property, MemberDescriptorType)
            }
            for cls in self.classes
        )
        self.instance: _Controller

    def _slots(self):
        for index, code in enumerate(self.class_code):
            for name, value in code.items():
                if type(value) is MemberDescriptorType and name not in _SDK:
                    yield (index, name), value

    def export(self) -> dict:
        instance = self.instance
        if type(instance) is not self.classes[0] or type(instance.rng) is not Generator:
            raise ValueError("Программа заменила класс или rng")
        if type(instance.rng.bit_generator) is not PCG64:
            raise ValueError("rng: неподдерживаемый генератор")
        attrs = {k: v for k, v in vars(instance).items() if k not in _SDK}
        _fields(attrs, _SDK)
        slots = {}
        for key, descriptor in self._slots():
            try:
                slots[key] = descriptor.__get__(instance)
            except AttributeError:  # Ещё не заполненный слот.
                continue
        return {
            "rng": instance.rng.bit_generator.state,
            "attrs": attrs,
            "slots": slots,
            "globals": _data(self.namespace, self.module_code),
            "classes": tuple(
                _data(vars(cls), code)
                for cls, code in zip(self.classes, self.class_code, strict=True)
            ),
        }

    def restore(self, state: dict) -> None:
        if (
            state.keys() != {"attrs", "slots", "globals", "classes", "rng"}
            or type(state["classes"]) is not tuple
            or type(state["slots"]) is not dict
            or type(state["rng"]) is not dict
        ):
            raise ValueError("Неверные поля состояния программы")
        _fields(state["attrs"], _SDK)
        _fields(state["globals"], self.module_code)
        for name in _data(self.namespace, self.module_code).keys() - state["globals"].keys():
            del self.namespace[name]
        self.namespace.update(state["globals"])
        for cls, code, saved in zip(self.classes, self.class_code, state["classes"], strict=True):
            _fields(saved, code)
            for name in _data(vars(cls), code).keys() - saved.keys():
                type.__delattr__(cls, name)
            for name, value in saved.items():
                type.__setattr__(cls, name, value)
        self.instance.rng.bit_generator.state = state["rng"]
        vars(self.instance).update(state["attrs"])
        slots = dict(self._slots())
        for key, value in state["slots"].items():
            slots[key].__set__(self.instance, value)
