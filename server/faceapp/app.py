"""HTTP API. Everything except /api/ping needs the pairing token."""
import json
import logging
import secrets
import shutil
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

from . import __version__, catalog, workers
from .config import settings
from .jobs import Job, Queue

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
Image.MAX_IMAGE_PIXELS = 80_000_000
MAX_SIDE = 4096
jobs: Queue


@asynccontextmanager
async def lifespan(_app):
    global jobs
    jobs = Queue()
    yield
    for job in list(jobs.jobs.values()):
        if job.active:
            jobs.cancel(job)
    workers.diffusion.kill()
    workers.vision.kill()


def authorised(request: Request):
    given = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if not secrets.compare_digest(given.encode(), settings.token.encode()):
        raise HTTPException(401, "Pair the app with this computer again.")


app = FastAPI(title="FaceApp", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
private = [Depends(authorised)]


@app.get("/api/ping")
def ping():
    return {"app": "faceapp", "version": __version__}


@app.get("/api/catalog", dependencies=private)
def get_catalog():
    return catalog.public()


@app.get("/api/status", dependencies=private)
def status():
    gpu = None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        name, used, total = (v.strip() for v in out.split(","))
        gpu = {"name": name, "used_mb": int(used), "total_mb": int(total)}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return {"gpu": gpu, "queued": sum(j.active for j in jobs.jobs.values()),
            "free_disk_gb": round(free_disk(), 1), "version": __version__}


def free_disk() -> float:
    return shutil.disk_usage(settings.data_dir).free / 2**30


def save_upload(upload: UploadFile, path: Path, limit_mb: int):
    size = 0
    with open(path, "wb") as out:
        while chunk := upload.file.read(2**20):
            size += len(chunk)
            if size > limit_mb * 2**20:
                raise HTTPException(413, f"That file is larger than {limit_mb} MB.")
            out.write(chunk)


def save_image(upload: UploadFile, path: Path):
    raw = path.with_suffix(".upload")
    save_upload(upload, raw, settings.max_image_mb)
    try:
        image = ImageOps.exif_transpose(Image.open(raw)).convert("RGB")
        image.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        image.save(path)  # re-encoding also drops location and camera metadata
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise HTTPException(400, "One of the pictures could not be read.") from None
    finally:
        raw.unlink(missing_ok=True)


@app.post("/api/jobs", dependencies=private)
def create_job(model: str = Form(...), params: str = Form("{}"), consent: bool = Form(False),
               target: UploadFile = File(...), sources: list[UploadFile] = File(default=[])):
    spec = catalog.BY_ID.get(model)
    if not spec:
        raise HTTPException(400, "That model does not exist.")
    if not consent:
        raise HTTPException(400, "Confirm that you have permission to use these pictures.")
    if spec.mode in ("i2v", "edit") and sources:
        raise HTTPException(400, f"{spec.label} takes one photo and no source photos.")
    if spec.mode not in ("i2v", "edit") and not sources:
        raise HTTPException(400, "Add at least one source photo.")
    if len(sources) > min(spec.max_sources, settings.max_sources):
        raise HTTPException(400, f"{spec.label} takes at most {min(spec.max_sources, settings.max_sources)} photos.")
    is_video = (target.content_type or "").startswith("video/")
    if spec.mode in ("i2v", "edit") and is_video:
        raise HTTPException(400, f"{spec.label} needs a photo, not a video.")
    if is_video and "video" not in spec.media:
        raise HTTPException(400, f"{spec.label} works on photos only.")
    need, free = spec.pending_gb(), free_disk()
    if need and free - need < settings.min_free_disk_gb:
        raise HTTPException(507, f"{spec.label} still has to download about {need:.0f} GB, but only "
                                 f"{free:.0f} GB is free. Free up disk space or choose another model.")
    if free < settings.min_free_disk_gb:
        raise HTTPException(507, "The computer is almost out of disk space.")
    try:
        raw = json.loads(params)
        if not isinstance(raw, dict):
            raise ValueError("Options must be an object")
        checked = catalog.validate(spec, raw)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None

    job = Job(model=spec.id, mode=spec.mode, params=checked)
    job.dir.mkdir(parents=True)
    try:
        for n, source in enumerate(sources):
            path = job.dir / f"source{n}.png"
            save_image(source, path)
            job.sources.append(path)
        job.is_video = is_video
        job.target = job.dir / ("target.mp4" if is_video else "target.png")
        if is_video:
            save_upload(target, job.target, settings.max_video_mb)
        else:
            save_image(target, job.target)
    except BaseException:
        shutil.rmtree(job.dir, ignore_errors=True)
        raise
    jobs.submit(job)
    return job.public()


def find(job_id: str) -> Job:
    job = jobs.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "That result no longer exists.")
    return job


@app.get("/api/jobs", dependencies=private)
def list_jobs():
    return [j.public() for j in sorted(jobs.jobs.values(), key=lambda j: -j.created)]


@app.get("/api/jobs/{job_id}", dependencies=private)
def get_job(job_id: str):
    return find(job_id).public()


@app.post("/api/jobs/{job_id}/cancel", dependencies=private)
def cancel_job(job_id: str):
    job = find(job_id)
    jobs.cancel(job)
    return job.public()


@app.delete("/api/jobs/{job_id}", dependencies=private)
def delete_job(job_id: str):
    jobs.delete(find(job_id))
    return {"ok": True}


@app.delete("/api/jobs", dependencies=private)
def wipe():
    for job in list(jobs.jobs.values()):
        jobs.delete(job)
    return {"ok": True}


@app.get("/api/jobs/{job_id}/files/{name}", dependencies=private)
def get_file(job_id: str, name: str):
    job = find(job_id)
    if name not in [r["file"] for r in job.results]:
        raise HTTPException(404, "That result no longer exists.")
    return FileResponse(job.dir / name)
