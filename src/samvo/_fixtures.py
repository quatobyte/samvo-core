"""Встроенные сценарии проверки M06. Загружаются только внутри воркера."""

import os
from multiprocessing import get_start_method, parent_process

from .player import AgentController, GroupController, TeamController

if parent_process() is None or get_start_method() != "spawn":
    raise RuntimeError("Фикстуры требуют дочернего процесса spawn")


class Counter(AgentController):
    def on_start(self):
        self.counter = 0

    def on_tick(self):
        self.counter += 1
        self.command(self.uid, "record", self.counter)


class GroupCounter(GroupController):
    def on_start(self):
        self.counter = 0

    def on_tick(self):
        self.counter += 1
        for target in self.observation.targets:
            self.command(target.uid, "record", self.counter)


class TeamSize(TeamController):
    def on_tick(self):
        for target in self.observation.targets:
            self.command(target.uid, "record", len(self.observation.targets))


class Publisher(AgentController):
    def on_tick(self):
        if self.observation.header.step == 0:
            self.send("broadcast", b"go")


class Recorder(AgentController):
    def on_start(self):
        self.trace = 1

    def on_measurement(self, measurement):
        self.trace = self.trace * 10 + 2

    def on_message(self, message):
        if message.payload == b"go":
            self.trace = self.trace * 10 + 3

    def on_result(self, result):
        if result.reason == "completed":
            self.trace = self.trace * 10 + 4

    def on_collision(self, reading):
        self.trace = self.trace * 10 + 5

    def on_tick(self):
        self.command(self.uid, "record", self.trace * 10 + 9)
        self.trace = 0


class Failing(AgentController):
    def on_message(self, message):
        self.command(self.uid, "record", 99)
        raise RuntimeError("message failed")

    def on_tick(self):
        self.command(self.uid, "record", 7)


class Trespass(GroupController):
    def on_tick(self):
        self.command(2, "record", 42)


_instances = []


class Probe(AgentController):
    def on_start(self):
        _instances.append(self.uid)

    def on_tick(self):
        fields = dict(self.observation.targets[0].fields)
        if _instances != [self.uid] or "secret" in fields:
            raise RuntimeError("Чужая память или приватные данные")
        self.command(self.uid, "record", os.getpid())
