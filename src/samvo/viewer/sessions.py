"""Публичные данные вьюера: управление только между полными базовыми шагами."""

from collections import deque
from threading import Condition, Thread

from ..core import simulate
from ..profile import Profile
from ..project import Project
from ..records import Replay
from ..records.frames import FrameStream

_TRAIL = 64


class _History:
    def __init__(self):
        self.logs = deque(maxlen=150)
        self.results = {}
        self.positions = deque(maxlen=_TRAIL)

    def extend(self, events, logs):
        self.logs.extend(logs)
        for event in events:
            if event["kind"] == "action":
                self.results[event["action"]["target_uid"]] = event

    def remember(self, frame):
        self.positions.append(
            {
                item["uid"]: item["fields"]["position"]
                for item in frame["entities"]
                if "position" in item["fields"]
            }
        )

    def snapshot(self, frame, trails, done):
        paths = {}
        if trails:
            for positions in self.positions:
                for uid, point in positions.items():
                    paths.setdefault(uid, []).append(point)
        return {
            "frame": frame,
            "results": {
                e["uid"]: self.results[e["uid"]]
                for e in frame["entities"]
                if e["uid"] in self.results
            },
            "logs": list(self.logs),
            "trails": paths,
            "done": done,
        }


class Playback:
    def __init__(self, replay: Replay):
        if not replay.steps:
            raise ValueError("В записи нет завершённых кадров")
        self.replay = replay
        self.scene = replay.scene
        self.steps = replay.steps
        self.limit = self.steps[-1]
        self.history = _History()
        self.through = self.trail_index = -1

    def read(self, index: int, trails: bool) -> dict:
        if not 0 <= index < len(self.steps):
            raise ValueError("Нет такого кадра")
        frame = self.replay.frame(self.steps[index])
        through = frame["history_through"]
        if through < self.through:
            self.history = _History()
            self.through = self.trail_index = -1
        self.history.extend(
            self.replay.events(through, after=self.through),
            self.replay.logs(through, after=self.through),
        )
        self.through = through
        # Не читать предыдущие кадры при обычной перемотке, только по запросу следов.
        if trails:
            first = max(index - _TRAIL + 1, self.trail_index + 1)
            for i in range(first, index + 1):
                self.history.remember(frame if i == index else self.replay.frame(self.steps[i]))
                self.trail_index = i
        return self.history.snapshot(frame, trails, index == len(self.steps) - 1)


class _Closed(Exception):
    """Остановка на границе с обычным выходом из контекстов backend и воркеров."""


class Live(FrameStream):
    steps = None

    def __init__(self, project: Project):
        self.project = project
        self.limit = project.steps
        self.history = _History()
        self.frame = None
        self.target = 0
        self.closed = self.done = self.paused = False
        self.error = None
        self.condition = Condition()
        self.thread = Thread(target=self._run, name="samvo-session")

    def _run(self):
        spec = self.project
        try:
            simulate(
                spec.load_module()(),
                spec.backend,
                physics_hz=spec.physics_hz,
                steps=spec.steps,
                seed=spec.seed,
                entities=spec.entities,
                communication=spec.communication,
                profile=Profile(),
                replay=self,
            )
        except _Closed:
            pass
        except (Exception, SystemExit) as exc:
            self.error = f"{type(exc).__name__}: {exc}"
        finally:
            with self.condition:
                self.done = True
                self.condition.notify_all()

    def append(self, frame, events, logs):
        with self.condition:
            self.history.extend(events, logs)
            if frame is None:
                return
            self.frame = frame
            self.history.remember(frame)
            if frame["step"] >= self.limit or frame["finished"]:
                return  # дождаться shutdown и его записей перед публикацией
            if frame["step"] >= self.target:
                self.paused = True
                self.condition.notify_all()
                self.condition.wait_for(lambda: self.closed or not self.paused)
            if self.closed:
                raise _Closed

    def _ready(self):
        self.condition.wait_for(lambda: self.done or self.paused)
        if self.error:
            raise ValueError(self.error)

    def read(self, count: int, trails: bool) -> dict:
        if not 0 <= count <= 256:
            raise ValueError("Ожидается от 0 до 256 шагов")
        with self.condition:
            if count and not self.done:
                self.target = self.frame["step"] + count
                self.paused = False
                self.condition.notify_all()
            self._ready()
            return self.history.snapshot(self.frame, trails, self.done)

    def __enter__(self):
        self.thread.start()
        try:
            with self.condition:
                self._ready()
        except BaseException:
            self.close()
            raise
        return self

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.thread.join()

    def __exit__(self, *exc):
        self.close()
