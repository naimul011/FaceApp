"""What happens to a job: checks, then a face swap or a head swap."""
import math
import random
import re
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, PngImagePlugin

from .catalog import Model
from .config import settings
from .workers import JobError, cuda_env, diffusion, friendly, vision

LORA_REPO = "Alissonerdx/BFS-Best-Face-Swap"
MARK = "AI-generated: face or head swapped with FaceApp"
EDIT_MARK = "AI-generated: image edited with FaceApp"
I2V_MARK = "AI-generated: video made from an image with FaceApp"
HEAD_PROMPT = (
    "head_swap: start with Picture 1 as the base image, keeping its lighting, environment, and background. "
    "Remove the head from Picture 1 completely and replace it with the head from Picture 2, strictly preserving "
    "the hair, eye color, and nose structure of Picture 2. Copy the direction of the eye, head rotation, and "
    "micro-expressions from Picture 1. Keep the body, clothing, pose, framing, and background intact. "
    "High quality, sharp details."
)
NEGATIVE = ("blurry, low quality, jpeg artifacts, oversaturated, plastic skin, waxy skin, airbrushed, cgi, "
            "3d render, cartoon, deformed, disfigured, bad anatomy, watermark, text")
BLOCKED = "This looks like it contains nudity, so FaceApp will not process it."


def find_lora(name: str) -> Path | None:
    local = settings.lora_dir / name
    if local.is_file():
        return local
    from os import environ
    hub = Path(environ.get("HF_HUB_CACHE") or Path(environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub")
    return next(iter(hub.glob(f"models--{LORA_REPO.replace('/', '--')}/snapshots/*/{name}")), None)


def get_lora(name: str, job) -> Path:
    path = find_lora(name)
    if path:
        return path
    job.update(stage="Downloading the model")
    target = settings.lora_dir / name
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    url = f"https://huggingface.co/{LORA_REPO}/resolve/main/{name}"
    run(job, ["curl", "-fL", "--retry", "3", "-o", part, url], "The model download failed")
    part.rename(target)
    return target


# ------------------------------------------------------------------- utilities
def run(job, command, failure, on_line=None, **kwargs) -> str:
    """Run a child process that job.cancel() can stop. Returns its output."""
    process = subprocess.Popen([str(c) for c in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               text=True, errors="replace", **kwargs)
    job.process = process
    if job.cancel_requested:  # cancelled between the last check and the spawn
        process.kill()
    tail = ""
    for line in process.stdout:  # universal newlines split tqdm's \r updates too
        tail = (tail + line)[-4000:]
        if on_line:
            on_line(line)
    process.wait()
    job.process = None
    job.check()
    if process.returncode != 0:
        job.log(tail)
        raise JobError(friendly(tail) if "OutOfMemory" in tail else failure)
    return tail


def analyse(paths, job=None, **kwargs) -> list[dict]:
    return vision.call(op="analyse", paths=[str(p) for p in paths],
                       cancelled=lambda: bool(job and job.cancel_requested), **kwargs)


def largest(faces):
    return max(faces, key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]))


def pick_face(faces, which: str):
    """`faces` is sorted left to right; `which` is 'largest' or an index."""
    if not faces:
        raise JobError("No face was found in the target picture.")
    if which == "largest":
        return largest(faces)
    if int(which) >= len(faces):
        raise JobError(f"The target only has {len(faces)} face{'s' if len(faces) > 1 else ''}.")
    return faces[int(which)]


def mean_embedding(faces):
    total = [sum(v) for v in zip(*(f["embedding"] for f in faces))]
    norm = math.sqrt(sum(v * v for v in total)) or 1.0
    return [v / norm for v in total]


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


def video_frames(job, video: Path, count=16) -> list[Path]:
    folder = job.dir / "check"
    folder.mkdir(exist_ok=True)
    duration = video_duration(video)
    if not duration:
        raise JobError("That video could not be read.")
    run(job, ["ffmpeg", "-y", "-v", "error", "-i", video, "-vf", f"fps={count / duration:.6f},scale='min(1280,iw)':-2",
              "-frames:v", count, folder / "%03d.jpg"], "That video could not be read.")
    return sorted(folder.glob("*.jpg"))


def video_duration(video: Path) -> float:
    out = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(video)], capture_output=True, text=True).stderr
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", out)
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0


# ------------------------------------------------------------------- face swap
def facefusion(job, sources, target, output, args, processors, start=0.0, end=1.0):
    command = [settings.ff_python, "facefusion.py", "headless-run", "-t", target, "-o", output,
               "--processors", *processors, *args, "--execution-providers", "cuda",
               "--temp-path", job.dir, "--jobs-path", job.dir / "ff_jobs"]
    if sources:
        command += ["-s", *sources]

    def progress(line):
        m = re.search(r"processing:\s+(\d+)%", line)
        if m:
            job.update(progress=start + (end - start) * int(m[1]) / 100)

    run(job, command, "The swap failed. Try a clearer photo or another model.", progress,
        cwd=settings.facefusion_dir, env=cuda_env())
    if not Path(output).exists():
        raise JobError("No face could be swapped. Try a clearer photo or another model.")


def restore_args(params):
    """Enhancer and upscaler processors shared by both modes."""
    processors, args = [], []
    if params["enhancer"] != "none" and params["enhancer_blend"] > 0:
        processors.append("face_enhancer")
        args += ["--face-enhancer-model", params["enhancer"], "--face-enhancer-blend", params["enhancer_blend"]]
    if params["upscale"] != "none":
        processors.append("frame_enhancer")
        args += ["--frame-enhancer-model", params["upscale"],
                 "--output-image-scale" if params.get("_image", True) else "--output-video-scale",
                 "2.0" if "x2" in params["upscale"] else "4.0"]
    return processors, args


def face_selector(which: str, is_video=False) -> list:
    if which == "all":
        return ["--face-selector-mode", "many"]
    if which == "largest":
        return ["--face-selector-mode", "one", "--face-selector-order", "large-small"]
    # A still is its own reference, so only the very same face may match. A looser
    # limit also swaps lookalikes. In video the person changes from frame to frame.
    return ["--face-selector-mode", "reference", "--face-selector-order", "left-right",
            "--reference-face-position", which, "--reference-face-distance", "0.3" if is_video else "0.05"]


def face_swap(job, model: Model, params, sources, target, is_video):
    masks = {"box": ["box"], "occlusion": ["box", "occlusion"], "region": ["box", "region"],
             "full": ["box", "occlusion", "region"]}[params["mask"]]
    args = ["--face-swapper-model", model.id, "--face-swapper-pixel-boost", params["pixel_boost"],
            "--face-mask-types", *masks, "--face-mask-blur", params["mask_blur"],
            *face_selector(params["target_face"], is_video)]
    if "weight" in params:
        args += ["--face-swapper-weight", params["weight"]]
    processors = ["face_swapper"]
    if params["expression"] > 0:
        processors.append("expression_restorer")
        args += ["--expression-restorer-model", "live_portrait", "--expression-restorer-factor", params["expression"]]
    more, more_args = restore_args({**params, "_image": not is_video})
    args += more_args
    if is_video:
        args += ["--output-video-quality", params["video_quality"], "--output-audio-encoder", "aac"]
    else:
        args += ["--output-image-quality", 100]
    job.update(stage="Swapping faces", progress=0.1)
    output = job.dir / ("0.mp4" if is_video else "0.png")
    facefusion(job, sources, target, output, args, processors + more, 0.1, 0.95)
    return [output]


def image_to_video(job, model: Model, params, target):
    frame_dir = job.dir / "wan_frames"
    output = job.dir / "0.mp4"
    try:
        def on_event(event):
            if event["event"] == "stage":
                job.update(stage=event["stage"])
            elif event["event"] == "progress":
                job.update(progress=0.1 + 0.8 * event["done"] / event["total"])

        result = diffusion.call(
            on_event,
            lambda: job.cancel_requested,
            op="i2v",
            repo=model.repo,
            target=str(target),
            frames_dir=str(frame_dir),
            prompt=params["prompt"],
            frames=params["frames"],
            steps=params["steps"],
            seed=params["seed"],
        )
        frames = [Path(path) for path in result["frames"]]
        if not frames:
            raise JobError("Wan did not return any video frames.")
        checks = analyse(frames, job, faces=False)
        if len(checks) != len(frames):
            raise JobError("Could not check every generated video frame.")
        if any(info["blocked"] for info in checks):
            raise JobError(BLOCKED)
        job.check()
        run(job, [
            "ffmpeg", "-y", "-v", "error", "-framerate", str(result["fps"]),
            "-start_number", "1", "-i", frame_dir / "frame_%06d.png",
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", output,
        ], "The video could not be saved.")
        if not output.is_file() or output.stat().st_size == 0:
            raise JobError("The video could not be saved.")
        return output
    finally:
        shutil.rmtree(frame_dir, ignore_errors=True)


def image_edit(job, model: Model, params, target):
    output = job.dir / "0.png"

    def on_event(event):
        if event["event"] == "stage":
            job.update(stage=event["stage"])
        elif event["event"] == "progress":
            job.update(progress=0.1 + 0.8 * event["done"] / event["total"])

    result = diffusion.call(
        on_event,
        lambda: job.cancel_requested,
        op="edit",
        base=model.base,
        repo=model.repo,
        target=str(target),
        output=str(output),
        prompt=params["prompt"],
        steps=params["steps"],
        guidance=params["guidance"],
        megapixels=params["megapixels"],
        seed=params["seed"],
        keep_source_size=params["keep_source_size"],
    )
    if result.get("output") != str(output) or not output.is_file() or output.stat().st_size == 0:
        raise JobError("The edited photo could not be saved.")
    checks = analyse([output], job, faces=False)
    if len(checks) != 1:
        raise JobError("Could not check the edited photo.")
    if checks[0]["blocked"]:
        raise JobError(BLOCKED)
    return output


# ------------------------------------------------------------------- head swap
def head_region(size, face, others):
    """Box around one head with room for long hair, kept clear of neighbours."""
    width, height = size
    x1, y1, x2, y2 = face["box"]
    cx, cy, h = (x1 + x2) / 2, (y1 + y2) / 2, y2 - y1
    left, right, top, bottom = cx - 1.7 * h, cx + 1.7 * h, cy - 1.4 * h, cy + 2.0 * h
    for other in others:
        ox1, oy1, ox2, oy2 = other["box"]
        if oy2 < top or oy1 > bottom:
            continue
        if ox1 >= x2:
            right = min(right, max(x2, ox1 - 0.15 * (ox2 - ox1)))
        elif ox2 <= x1:
            left = max(left, min(x1, ox2 + 0.15 * (ox2 - ox1)))
    box = [max(0, int(left)), max(0, int(top)), min(width, int(right)), min(height, int(bottom))]
    covered = (box[2] - box[0]) * (box[3] - box[1]) / (width * height)
    return (0, 0, width, height) if covered > 0.8 else tuple(box)


def paste_region(original: Image.Image, patch: Image.Image, box) -> Image.Image:
    """Blend a redrawn region back, fading only at edges inside the photo."""
    w, h = box[2] - box[0], box[3] - box[1]
    patch = patch.resize((w, h), Image.LANCZOS)
    fade = max(4, int(min(w, h) * 0.06))
    mask = Image.new("L", (w + 2 * fade, h + 2 * fade), 0)
    ImageDraw.Draw(mask).rectangle([
        0 if box[0] == 0 else 2 * fade, 0 if box[1] == 0 else 2 * fade,
        w + 2 * fade if box[2] == original.width else w,
        h + 2 * fade if box[3] == original.height else h], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(fade / 2)).crop((fade, fade, fade + w, fade + h))
    out = original.copy()
    out.paste(patch, box[:2], mask)
    return out


def choose_references(strategy, sources, faces, target_face):
    """Lists of reference photos, one list per picture to generate."""
    def mismatch(i):
        box = faces[i]["box"]
        small = max(0.0, 1 - (box[3] - box[1]) / 256)  # penalise tiny faces
        return abs(faces[i]["yaw"] - target_face["yaw"]) + small - 0.3 * faces[i]["score"]

    order = sorted(range(len(sources)), key=mismatch)
    ranked = [sources[i] for i in order]
    if strategy == "all":
        return [ranked[:3]]
    if strategy == "each":
        return [[p] for p in ranked]
    return [ranked[:1]]


def head_prompt(references: int, extra: str) -> str:
    prompt = HEAD_PROMPT
    if references > 1:
        others = "Picture 3 shows" if references == 2 else "Pictures 3 and 4 show"
        prompt += (f" {others} the same person as Picture 2 from other angles; "
                   "use them only to match that person's identity.")
    return f"{prompt} {extra}".strip()


def head_swap(job, model: Model, params, sources, source_faces, target, target_faces):
    face = pick_face(target_faces, params["target_face"])
    original = Image.open(target).convert("RGB")
    box = (0, 0, *original.size)
    if params["area"] == "head":
        box = head_region(original.size, face, [f for f in target_faces if f is not face])
    crop = job.dir / "region.png"
    original.crop(box).save(crop)

    lora = get_lora(model.files[0], job)
    seed = int(params["seed"]) if params["seed"] else random.randrange(2**31)
    plans = [(refs, seed + n) for refs in choose_references(params["references"], sources, source_faces, face)
             for n in range(params["variations"])]
    outputs = []
    for index, (refs, plan_seed) in enumerate(plans):
        base, span = 0.1 + 0.85 * index / len(plans), 0.85 / len(plans)

        def on_event(event):
            if event["event"] == "stage":
                suffix = f" ({index + 1} of {len(plans)})" if len(plans) > 1 else ""
                job.update(stage=event["stage"] + suffix)
            else:
                job.update(progress=base + span * 0.8 * event["done"] / event["total"])

        job.check()
        raw = job.dir / f"raw{index}.png"
        diffusion.call(on_event, lambda: job.cancel_requested, op="swap", base=model.base,
                       repo=settings.qwen_repo if model.base == "qwen" else settings.flux_repo,
                       lora=str(lora), lora_scale=params["lora_scale"], target=str(crop), refs=[str(r) for r in refs],
                       prompt=head_prompt(len(refs), params["extra"]), negative=NEGATIVE, steps=params["steps"],
                       guidance=params.get("guidance", 1.0), megapixels=params["megapixels"], seed=plan_seed,
                       output=str(raw))
        if analyse([raw], job, faces=False)[0]["blocked"]:
            raise JobError(BLOCKED)
        merged = job.dir / f"merged{index}.png"
        paste_region(original, Image.open(raw).convert("RGB"), box).save(merged)

        output = job.dir / f"{index}.png"
        processors, args = restore_args(params)
        if params["identity_lock"]:
            processors = ["face_swapper", *processors]
            args += ["--face-swapper-model", "inswapper_128_fp16", "--face-swapper-pixel-boost", "512x512",
                     "--face-mask-types", "box", "occlusion"]
        if processors:
            job.update(stage="Refining the face")
            # The new head sits where the old one was, so the same person is selected.
            facefusion(job, sources if params["identity_lock"] else [], merged, output,
                       args + face_selector(params["target_face"]) + ["--output-image-quality", 100], processors,
                       base + span * 0.8, base + span)
        else:
            shutil.copy(merged, output)
        outputs.append(output)
    return outputs


# ------------------------------------------------------------------ entrypoint
def mark(path: Path, is_video: bool, job, note=MARK):
    """Record in the file's metadata that the picture is synthetic."""
    if is_video:
        tagged = path.with_name("tagged.mp4")
        run(job, ["ffmpeg", "-y", "-v", "error", "-i", path, "-map", "0", "-c", "copy", "-metadata", f"comment={note}",
                  "-movflags", "+faststart", tagged], "The video could not be saved.")
        tagged.replace(path)
    else:
        info = PngImagePlugin.PngInfo()
        info.add_text("Comment", note)
        Image.open(path).convert("RGB").save(path, pnginfo=info)


def process(job, model: Model, params, sources, target, is_video) -> list[dict]:
    if model.mode in ("i2v", "edit"):
        if is_video:
            raise JobError(f"{model.label} needs a photo, not a video.")
        job.update(stage="Checking the photo", progress=0.03)
        input_checks = analyse([target], job, faces=False)
        if len(input_checks) != 1:
            raise JobError("Could not check the source photo.")
        if input_checks[0]["blocked"]:
            raise JobError(BLOCKED)
        job.check()
        if model.mode == "i2v":
            output = image_to_video(job, model, params, target)
            is_output_video = True
        else:
            output = image_edit(job, model, params, target)
            is_output_video = False
        job.update(stage="Finishing", progress=0.97)
        mark(output, is_output_video, job, I2V_MARK if is_output_video else EDIT_MARK)
        size = None if is_output_video else Image.open(output).size
        return [{"file": output.name, "kind": "video" if is_output_video else "image", "likeness": None,
                 "width": size[0] if size else None, "height": size[1] if size else None}]

    job.update(stage="Checking the photos", progress=0.03)
    if is_video and params.get("max_seconds"):
        short = job.dir / "short.mp4"
        run(job, ["ffmpeg", "-y", "-v", "error", "-i", target, "-t", params["max_seconds"], "-c:v", "libx264",
                  "-crf", "14", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-c:a", "aac", short],
            "That video could not be read.")
        target = short
    target_views = video_frames(job, target) if is_video else [target]
    info = analyse([*sources, *target_views], job)
    job.check()
    source_info, target_info = info[:len(sources)], info[len(sources):]
    if any(i["blocked"] for i in info):
        raise JobError(BLOCKED)
    missing = [str(n + 1) for n, i in enumerate(source_info) if not i["faces"]]
    if missing:
        raise JobError(f"No face was found in photo {', '.join(missing)}.")
    if not any(i["faces"] for i in target_info):
        raise JobError("No face was found in the target.")
    source_faces = [largest(i["faces"]) for i in source_info]

    if model.mode == "head":
        outputs = head_swap(job, model, params, sources, source_faces, target, target_info[0]["faces"])
    else:
        if not is_video and params["target_face"] not in ("all", "largest"):
            pick_face(target_info[0]["faces"], params["target_face"])
        outputs = face_swap(job, model, params, sources, target, is_video)

    job.update(stage="Finishing", progress=0.97)
    identity = mean_embedding(source_faces)
    results = []
    for path in outputs:
        likeness = None
        if not is_video:
            checked = analyse([path], job)[0]
            if checked["blocked"]:
                raise JobError(BLOCKED)
            if checked["faces"]:
                likeness = round(max(cosine(identity, f["embedding"]) for f in checked["faces"]), 3)
        mark(path, is_video, job)
        size = Image.open(path).size if not is_video else None
        results.append({"file": path.name, "kind": "video" if is_video else "image", "likeness": likeness,
                        "width": size[0] if size else None, "height": size[1] if size else None})
    results.sort(key=lambda r: -(r["likeness"] or 0))
    return results
