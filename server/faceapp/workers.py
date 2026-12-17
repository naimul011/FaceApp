"""Child processes that own the GPU work.

Each runs in the virtualenv its models need. Killing one is how a job is
cancelled and how idle GPU memory is returned.
"""
import json
import os
import subprocess
import threading
import time
from pathlib import Path

from .config import SERVER_DIR, settings


class Cancelled(Exception):
    pass


class JobError(Exception):
    """A failure whose message is meant for the person using the app."""


def cuda_env() -> dict:
    """onnxruntime-gpu finds CUDA through the NVIDIA wheels torch installed."""
    root = settings.diffusion_python.parent.parent
    libs = [str(p) for p in sorted(root.glob("lib/python3*/site-packages/nvidia/*/lib"))]
    current = os.environ.get("LD_LIBRARY_PATH")
    return {**os.environ, "LD_LIBRARY_PATH": ":".join(libs + ([current] if current else []))}


class Worker:
    def __init__(self, name: str, command):
        self.name, self.command = name, command
        self.process: subprocess.Popen | None = None
        self.lock = threading.Lock()
        self.last_used = time.monotonic()

    def _start(self):
        logs = settings.data_dir / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        with open(logs / f"{self.name}.log", "a") as log:
            self.process = subprocess.Popen([str(c) for c in self.command()], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=log, text=True, env=cuda_env())
        self._read(self.process)  # the "ready" event

    def _read(self, process) -> dict:
        line = process.stdout.readline()
        if not line:
            raise JobError(f"The {self.name} worker stopped. See server/data/logs/{self.name}.log")
        return json.loads(line)

    def call(self, on_event=None, cancelled=lambda: False, **request):
        with self.lock:
            try:
                if self.process is None or self.process.poll() is not None:
                    self._start()
                process = self.process  # kill() may clear the attribute meanwhile
                process.stdin.write(json.dumps(request) + "\n")
                process.stdin.flush()
                while True:
                    event = self._read(process)
                    if event["event"] == "result":
                        return event["result"]
                    if event["event"] == "error":
                        raise JobError(friendly(event["error"]))
                    if on_event:
                        on_event(event)
            except (JobError, OSError, ValueError, AttributeError) as exc:
                if cancelled():
                    raise Cancelled from None
                raise exc if isinstance(exc, JobError) else JobError(f"The {self.name} worker stopped.") from exc
            finally:
                self.last_used = time.monotonic()

    def kill(self):
        process, self.process = self.process, None
        if process and process.poll() is None:
            process.kill()
            process.wait()

    def reap_if_idle(self):
        if self.process and time.monotonic() - self.last_used > settings.worker_idle_seconds \
                and self.lock.acquire(blocking=False):
            try:
                self.kill()
            finally:
                self.lock.release()


def friendly(message: str) -> str:
    if "OutOfMemory" in message:
        return "The GPU ran out of memory. Lower the working size or close other GPU jobs."
    return message[:300]


WORKERS = Path(SERVER_DIR) / "workers"
vision = Worker("vision", lambda: [settings.ff_python, WORKERS / "vision_worker.py", settings.facefusion_dir])
diffusion = Worker("diffusion", lambda: [settings.diffusion_python, WORKERS / "diffusion_worker.py"])
