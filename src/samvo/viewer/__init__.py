"""Локальная оболочка. Адрес случайный, пути и доверенный проект задаёт только CLI."""

import json
import os
import subprocess
import sys
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from secrets import token_urlsafe
from tempfile import TemporaryFile
from threading import Lock
from urllib.parse import unquote

from ..project import inspect_project
from ..records import Replay
from .sessions import Live, Playback

_STATIC = Path(__file__).with_name("static")
_TYPES = {
    "": "text/html; charset=utf-8",
    "app.css": "text/css",
    "app.js": "text/javascript",
    "scene.js": "text/javascript",
    "engine.js": "text/javascript",
    "three.LICENSE": "text/plain",
}
_EXPORTS = ("results.csv", "results.json", "aggregates.csv", "aggregates.json")


class _Series:
    def __init__(self, project, matrix, output):
        self.command = [
            sys.executable,
            "-m",
            "samvo",
            "experiment",
            project,
            matrix,
            "--output",
            output,
        ]
        self.name = matrix.name
        self.output = output
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.job = None

    def start(self):
        if self.job is not None and not self.job.done():
            raise ValueError("Серия уже запущена")
        self.job = self.executor.submit(self._run)

    def _run(self):
        # Координатор M10 меняет окружение для spawn. Не делать это в процессе вьюера.
        with TemporaryFile() as log:
            result = subprocess.run(
                self.command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            )
            log.seek(max(0, log.tell() - 4096))
            text = log.read().decode("utf-8", errors="replace").strip()
        if result.returncode in (0, 1) and text:
            with suppress(ValueError):
                counts = json.loads(text.splitlines()[-1])
                return {"state": "complete", "counts": counts, "exports": _EXPORTS}
        return {"state": "error", "error": text or f"Код выхода: {result.returncode}"}

    def poll(self):
        if self.job is None:
            return {"state": "ready", "name": self.name}
        return self.job.result() if self.job.done() else {"state": "running"}


def _model(root, resources, key):
    if root is None:
        raise ValueError("Для моделей реплея укажи --assets")
    uri = resources[key]["uri"]
    relative = Path(uri)
    if relative.anchor or relative.suffix.lower() != ".glb" or ".." in relative.parts:
        raise ValueError("Нужен относительный путь к GLB")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Модель недоступна")
    return path.read_bytes()


def _handler(session, assets, name, series, prefix):
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, data, mime, status=200):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; img-src 'self' blob: data:; connect-src 'self' blob: data:; "
                "frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
            )
            self.end_headers()
            self.wfile.write(data)

        def _json(self, data, status=200):
            self._send(json.dumps(data, allow_nan=False).encode(), "application/json", status)

        def _dispatch(self, post):
            host = f"127.0.0.1:{self.server.server_port}"
            if self.headers.get("Host") != host or not self.path.startswith(prefix):
                return self.send_error(404)
            if post and self.headers.get("X-Samvo") != "1":
                return self.send_error(403)
            route = self.path[len(prefix) :]
            if not post and route in _TYPES:
                return self._send((_STATIC / (route or "index.html")).read_bytes(), _TYPES[route])
            if not post and route.startswith("model/"):
                data = _model(assets, session.scene["resources"], unquote(route[6:]))
                return self._send(data, "model/gltf-binary")
            if not post and route == "session":
                return self._json(
                    {
                        "name": name,
                        "scene": session.scene,
                        "steps": session.steps,
                        "limit": session.limit,
                        "series": series is not None,
                    }
                )
            with lock:
                if post and route.startswith("frame/"):
                    _, value, trails = route.split("/")
                    return self._json(session.read(int(value), trails == "1"))
                if series and route == "series":
                    if post:
                        series.start()
                    return self._json(series.poll())
                if (
                    not post
                    and series
                    and route in _EXPORTS
                    and route in series.poll().get("exports", ())
                ):
                    data = (series.output / route).read_bytes()
                    return self._send(data, "application/octet-stream")
            self.send_error(404)

        def _handle(self, post):
            try:
                self._dispatch(post)
            except (BrokenPipeError, ConnectionResetError):
                return
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self._json({"error": str(exc)}, 400)

        def do_GET(self):
            self._handle(False)

        def do_POST(self):
            self._handle(True)

    return Handler


def serve(
    source: Path, assets: Path | None, matrix: Path | None, output: Path | None, launch: bool
) -> int:
    if (matrix is None) != (output is None):
        raise ValueError("Для серии нужны одновременно --matrix и --output")
    with ExitStack() as stack:
        series = None
        if source.is_dir():
            if assets is not None:
                raise ValueError("--assets только для реплея; корень проекта уже задан")
            assets = source.resolve()
            if matrix is not None:
                series = _Series(assets, matrix.resolve(), output.resolve())
                stack.callback(series.executor.shutdown)
            session = stack.enter_context(Live(inspect_project(source)))
        else:
            if matrix is not None:
                raise ValueError("Для запуска серии нужен доверенный проект, не запись")
            if assets is not None:
                assets = assets.resolve(strict=True)
            session = Playback(stack.enter_context(Replay(source)))
        prefix = f"/{token_urlsafe(24)}/"
        handler = _handler(session, assets, source.name, series, prefix)
        server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", 0), handler))
        url = f"http://127.0.0.1:{server.server_port}{prefix}"
        print(url, flush=True)
        if launch:
            webbrowser.open(url)
        with suppress(KeyboardInterrupt):
            server.serve_forever()
    return 0
