"""A single-worker queue. Each job is a folder with a job.json in it."""
import json
import logging
import queue
import shutil
import threading
import time
import uuid
from pathlib import Path

from . import workers
from .catalog import BY_ID
from .config import settings
from .engines import process
from .workers import Cancelled, JobError

log = logging.getLogger("faceapp")
FIELDS = ("id", "model", "mode", "params", "created", "status", "stage", "progress", "error", "results", "seconds")


class Job:
    def __init__(self, **values):
        self.id = values.get("id") or uuid.uuid4().hex
        self.model = values["model"]
        self.mode = values["mode"]
        self.params = values["params"]
        self.created = values.get("created") or time.time()
        self.status = values.get("status", "queued")  # queued running done error cancelled
        self.stage = values.get("stage", "Waiting")
        self.progress = values.get("progress", 0.0)
        self.error = values.get("error")
        self.results = values.get("results", [])
        self.seconds = values.get("seconds")
        self.sources: list[Path] = []
        self.target: Path | None = None
        self.is_video = False
        self.cancel_requested = False
        self.process = None

    @property
    def dir(self) -> Path:
        return settings.jobs_dir / self.id

    @property
    def active(self) -> bool:
        return self.status in ("queued", "running")

    def public(self) -> dict:
        data = {k: getattr(self, k) for k in FIELDS}
        data["model_label"] = BY_ID[self.model].label if self.model in BY_ID else self.model
        data["results"] = [{**r, "url": f"/api/jobs/{self.id}/files/{r['file']}"} for r in self.results]
        return data

    def save(self):
        if self.dir.exists():
            part = self.dir / "job.part"
            part.write_text(json.dumps({k: getattr(self, k) for k in FIELDS}))
            part.replace(self.dir / "job.json")

    def update(self, **values):
        self.check()
        for key, value in values.items():
            setattr(self, key, value)

    def check(self):
        if self.cancel_requested:
            raise Cancelled

    def log(self, text: str):
        log.warning("job %s: %s", self.id[:8], text[-2000:])


class Queue:
    def __init__(self):
        self.jobs: dict[str, Job] = {}
        self.pending: queue.Queue[str] = queue.Queue()
        settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        for path in settings.jobs_dir.iterdir():
            try:
                job = Job(**json.loads((path / "job.json").read_text()))
            except (OSError, ValueError, KeyError, TypeError):
                shutil.rmtree(path, ignore_errors=True)
                continue
            if job.active:
                job.status, job.error = "error", "The server restarted before this finished."
                self._drop_inputs(job)
                job.save()
            self.jobs[job.id] = job
        threading.Thread(target=self._work, daemon=True).start()
        threading.Thread(target=self._reap, daemon=True).start()

    def submit(self, job: Job):
        self.jobs[job.id] = job
        job.save()
        self.pending.put(job.id)

    def cancel(self, job: Job):
        job.cancel_requested = True
        if job.status == "queued":
            self._finish(job, "cancelled")
        elif job.status == "running":
            if job.process:
                job.process.kill()
            workers.diffusion.kill()
            workers.vision.kill()

    def delete(self, job: Job):
        if job.active:
            self.cancel(job)
            deadline = time.monotonic() + 15
            while job.active and time.monotonic() < deadline:
                time.sleep(0.05)
        self.jobs.pop(job.id, None)
        shutil.rmtree(job.dir, ignore_errors=True)

    def _work(self):
        while True:
            job = self.jobs.get(self.pending.get())
            if not job or job.status != "queued":
                continue
            job.status, started = "running", time.time()
            try:
                job.results = process(job, BY_ID[job.model], job.params, job.sources, job.target, job.is_video)
                job.seconds = round(time.time() - started, 1)
                self._finish(job, "done")
            except Cancelled:
                self._finish(job, "cancelled")
            except JobError as exc:
                self._finish(job, "cancelled" if job.cancel_requested else "error", str(exc))
            except Exception:  # noqa: BLE001 - the queue must survive any job
                log.exception("job %s failed", job.id[:8])
                self._finish(job, "cancelled" if job.cancel_requested else "error",
                             "Something went wrong on the server. Its log has the details.")

    def _finish(self, job: Job, status: str, error: str | None = None):
        job.error = error if status == "error" else None
        job.stage = {"done": "Done", "error": "Failed", "cancelled": "Cancelled"}[status]
        job.progress = 1.0 if status == "done" else job.progress
        if status != "done":
            job.results = []
        self._drop_inputs(job)
        job.status = status
        job.save()

    @staticmethod
    def _drop_inputs(job: Job):
        """Keep only the results: uploads and intermediates go right away."""
        keep = {"job.json", *(r["file"] for r in job.results)}
        for path in job.dir.iterdir() if job.dir.exists() else []:
            if path.name not in keep:
                shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)

    @staticmethod
    def _reap():
        while True:
            time.sleep(15)
            workers.diffusion.reap_if_idle()
            workers.vision.reap_if_idle()
