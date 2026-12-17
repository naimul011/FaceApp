"""Every model and option the app can show.

The Android app renders its controls from this, so adding a model or an option
here needs no new APK. `validate` turns client input into trusted parameters.
"""
import os
from dataclasses import dataclass, field
from pathlib import Path

from .config import settings


# --------------------------------------------------------------------- options
def choice(id, label, default, choices, help="", **extra):
    return {"id": id, "type": "choice", "label": label, "default": default, "help": help,
            "choices": [{"value": v, "label": t} for v, t in choices], **extra}


def slider(id, label, default, lo, hi, step, help="", **extra):
    return {"id": id, "type": "slider", "label": label, "default": default,
            "min": lo, "max": hi, "step": step, "help": help, **extra}


def toggle(id, label, default, help="", **extra):
    return {"id": id, "type": "toggle", "label": label, "default": default, "help": help, **extra}


def text(id, label, default="", help="", **extra):
    return {"id": id, "type": "text", "label": label, "default": default, "help": help, **extra}


TARGET_FACE = [("largest", "Largest"), *[(str(i), f"#{i + 1} from left") for i in range(6)]]
ENHANCERS = [("none", "Off"), ("gfpgan_1.4", "GFPGAN 1.4"), ("codeformer", "CodeFormer"),
             ("gpen_bfr_512", "GPEN 512"), ("gpen_bfr_1024", "GPEN 1024"),
             ("restoreformer_plus_plus", "RestoreFormer++")]
UPSCALERS = [("none", "Off"), ("real_esrgan_x2_fp16", "Real-ESRGAN 2x"),
             ("real_esrgan_x4_fp16", "Real-ESRGAN 4x"), ("ultra_sharp_x4", "UltraSharp 4x")]

RESTORE = [
    choice("enhancer", "Face restoration", "gfpgan_1.4", ENHANCERS, "Sharpens skin, eyes and teeth after the swap."),
    slider("enhancer_blend", "Restoration strength", 70, 0, 100, 5, "Lower keeps more natural skin texture."),
]
UPSCALE = choice("upscale", "Upscale result", "none", UPSCALERS, "Enlarges the whole picture.", advanced=True)


def face_options(boosts, weight):
    return [
        choice("target_face", "Face to replace", "largest", [("all", "Everyone"), *TARGET_FACE],
               "Pick a person when there are several. In a video, count them in the first frame."),
        choice("pixel_boost", "Face detail", "512x512" if "512x512" in boosts else boosts[0],
               [(b, b.split("x")[0] + " px") for b in boosts], "Higher is sharper and slower."),
        *([slider("weight", "Likeness", 0.5, 0, 1, 0.05, "How strongly the new identity is applied.")] if weight else []),
        *RESTORE,
        choice("mask", "Blending mask", "occlusion",
               [("box", "Box"), ("occlusion", "Keep hands and hair in front"), ("region", "Face parts only"),
                ("full", "Both")], advanced=True),
        slider("mask_blur", "Edge softness", 0.3, 0, 1, 0.05, advanced=True),
        slider("expression", "Keep original expression", 0, 0, 100, 5,
               "Restores the target's expression with LivePortrait. 0 is off.", advanced=True),
        UPSCALE,
        slider("video_quality", "Video quality", 90, 50, 100, 5, media="video", advanced=True),
        slider("max_seconds", "Use the first seconds", 0, 0, 120, 5, "0 swaps the whole video.", media="video"),
    ]


def head_options(steps, guidance):
    return [
        choice("references", "How to use several photos", "best",
               [("best", "Best match"), ("all", "Combine all"), ("each", "One result per photo")],
               "Best match picks the photo whose angle fits. Combine all shows the model up to 3 photos at once.",
               min_sources=2),
        choice("target_face", "Head to replace", "largest", TARGET_FACE, "Pick a person when the picture has several."),
        slider("variations", "Variations", 1, 1, 4, 1, "Results are sorted by likeness."),
        choice("area", "Area to redraw", "head", [("head", "Around the head"), ("full", "Whole picture")],
               "Around the head leaves the rest of the photo untouched."),
        toggle("identity_lock", "Identity lock", True,
               "Adds a face swap pass using all your photos, for a closer likeness."),
        *RESTORE,
        text("extra", "Extra instruction", "", "Optional, for example: keep the hat from Picture 1."),
        slider("steps", "Steps", *steps, "More steps add detail and take longer.", advanced=True),
        *([slider("guidance", "Guidance", *guidance, advanced=True)] if guidance else []),
        slider("lora_scale", "Head swap strength", 1.0, 0.5, 1.5, 0.05, advanced=True),
        slider("megapixels", "Working size (MP)", 1.0, 0.5, 2.0, 0.25, advanced=True),
        UPSCALE,
        text("seed", "Seed", "", "Same seed, same result. Empty is random.", advanced=True),
    ]


def video_options():
    return [
        text("prompt", "Describe the motion", "", "Use a photo you have permission to animate. Keep prompts non-explicit."),
        slider("frames", "Video length", 49, 17, 81, 16, "About 1 to 5 seconds at 16 fps."),
        slider("steps", "Steps", 30, 10, 40, 1, "More steps add detail and take longer.", advanced=True),
        text("seed", "Seed", "", "Same seed, same result. Empty is random.", advanced=True),
    ]


def edit_options(base):
    qwen = base == "qwen"
    return [
        text("prompt", "Edit instruction", "", "Describe a non-explicit change to this photo."),
        toggle("keep_source_size", "Keep original dimensions", True, "Resize the result back to this photo's dimensions."),
        slider("megapixels", "Working size (MP)", 1.0, 0.5, 2.0, 0.25,
               "Higher detail takes more time and GPU memory.", advanced=True),
        slider("steps", "Steps", 40 if qwen else 28, 8 if qwen else 4, 50 if qwen else 40, 1,
               "More steps add detail and take longer.", advanced=True),
        slider("guidance", "Guidance", 4.0, 1.0, 8.0, 0.5, advanced=True),
        text("seed", "Seed", "", "Same seed, same result. Empty is random.", advanced=True),
    ]


# ---------------------------------------------------------------------- models
@dataclass(frozen=True)
class Model:
    id: str
    mode: str
    label: str
    blurb: str
    options: list = field(default_factory=list)
    speed: str = "Fast"
    media: tuple = ("image", "video")
    max_sources: int = 8
    files: tuple = ()  # FaceFusion weights, or the LoRA file name
    base: str = ""  # head and edit models: "qwen" or "flux"
    repo: str = ""  # the diffusers repo, for edit and image-to-video models
    download_gb: float = 0.0  # size of that repo on Hugging Face, before the first use

    def installed(self) -> bool:
        if self.mode == "face":
            return all((settings.ff_models / f"{name}.onnx").exists() for name in self.files)
        if self.mode in ("i2v", "edit"):
            return repo_cached(self.repo)
        from .engines import find_lora
        return find_lora(self.files[0]) is not None

    def pending_gb(self) -> float:
        """Gigabytes this model still has to download before it can run."""
        if self.mode == "head":
            base = self.repo_for_head()
            return (0.0 if repo_cached(base) else self.download_gb) + (0.0 if self.installed() else LORA_GB)
        return 0.0 if self.installed() else self.download_gb

    def repo_for_head(self) -> str:
        return settings.qwen_repo if self.base == "qwen" else settings.flux_repo

    def public(self) -> dict:
        return {"id": self.id, "mode": self.mode, "label": self.label, "blurb": self.blurb,
                "speed": self.speed, "media": list(self.media), "installed": self.installed(),
                "pending_gb": round(self.pending_gb(), 1),
                "max_sources": min(self.max_sources, settings.max_sources), "options": self.options}


LORA_GB = 1.5  # one BFS head LoRA


def repo_cached(repo: str) -> bool:
    """True when the repo's model files are already in the Hugging Face cache."""
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get(
        "HF_HOME", Path.home() / ".cache/huggingface")) / "hub")
    snapshots = hub / f"models--{repo.replace('/', '--')}" / "snapshots"
    return snapshots.exists() and any(snapshots.glob("*/model_index.json"))


B256 = ["256x256", "512x512", "768x768", "1024x1024"]


def face(id, label, blurb, boosts=B256, weight=True, cross=None, **kw):
    return Model(id, "face", label, blurb, face_options(boosts, weight), files=(id, *([cross] if cross else [])),
                 download_gb=1.0, **kw)


QWEN = dict(base="qwen", speed="Slow", media=("image",), options=head_options((20, 8, 50, 1), (3.0, 1.0, 8.0, 0.5)),
            download_gb=57.7)
FLUX = dict(base="flux", speed="Fast", media=("image",), options=head_options((8, 4, 28, 1), None), download_gb=23.7)

MODELS = [
    Model("edit_qwen", "edit", "Qwen Image Edit · 2511", "Detailed photo edits. Slower; needs more GPU memory.",
          speed="Slow", media=("image",), max_sources=0, options=edit_options("qwen"),
          base="qwen", repo=settings.qwen_repo, download_gb=57.7),
    Model("edit_flux", "edit", "FLUX.2 klein · 4B", "Faster photo edits with fewer steps.",
          speed="Fast", media=("image",), max_sources=0, options=edit_options("flux"),
          base="flux", repo=settings.flux_repo, download_gb=23.7),
    Model("edit_flux_9b", "edit", "FLUX.2 klein · 9B", "Higher-quality photo edits than the 4B model. Slower; needs more GPU memory.",
          speed="Medium", media=("image",), max_sources=0, options=edit_options("flux"),
          base="flux", repo="black-forest-labs/FLUX.2-klein-9B", download_gb=52.9),
    Model("wan_i2v_480p", "i2v", "Wan 2.1 I2V · 480p", "Image-to-video generation. Downloads on first use; GPU memory needs vary.",
          speed="Slow", media=("image",), max_sources=0, options=video_options(),
          repo="Wan-AI/Wan2.1-I2V-14B-480P-Diffusers", download_gb=90.1),
    Model("wan_i2v_720p", "i2v", "Wan 2.1 I2V · 720p", "Higher-resolution image-to-video. Downloads on first use; needs more GPU memory.",
          speed="Slow", media=("image",), max_sources=0, options=video_options(),
          repo="Wan-AI/Wan2.1-I2V-14B-720P-Diffusers", download_gb=90.1),
    Model("head_flux_v1.1", "head", "FLUX klein · BFS 1.1", "Quick head swap, hair included. Start here.",
          files=("bfs_head_v1.1_optional_flux-klein_4b.safetensors",), **FLUX),
    Model("head_flux_v1", "head", "FLUX klein · BFS 1", "The first release of the same head swap. Sometimes blends hair better.",
          files=("bfs_head_v1_flux-klein_4b.safetensors",), **FLUX),
    Model("head_qwen_v5", "head", "Qwen Edit 2511 · BFS 5", "Most realistic, best at difficult light and angles.",
          files=("bfs_head_v5_2511_merged_version_rank_16_fp16.safetensors",), **QWEN),
    Model("head_qwen_v5_original", "head", "Qwen Edit 2511 · BFS 5 original", "Unmerged version of BFS 5.",
          files=("bfs_head_v5_2511_original.safetensors",), **QWEN),
    face("inswapper_128_fp16", "InSwapper 128", "Dependable all-rounder. Start here.",
         ["128x128", "256x256", "384x384", "512x512", "768x768", "1024x1024"]),
    face("hyperswap_1a_256", "HyperSwap 1A", "Sharp, modern swapper."),
    face("hyperswap_1b_256", "HyperSwap 1B", "Like 1A with a stronger likeness."),
    face("hyperswap_1c_256", "HyperSwap 1C", "Like 1A with softer blending."),
    face("ghost_1_256", "Ghost 1", "Light and natural.", weight=False, cross="crossface_ghost"),
    face("ghost_2_256", "Ghost 2", "Balanced Ghost model.", weight=False, cross="crossface_ghost"),
    face("ghost_3_256", "Ghost 3", "Largest Ghost model.", weight=False, cross="crossface_ghost"),
    face("simswap_256", "SimSwap 256", "Keeps the target's expression well.", weight=False, cross="crossface_simswap"),
    face("simswap_unofficial_512", "SimSwap 512", "SimSwap at a higher resolution.",
         ["512x512", "768x768", "1024x1024"], weight=False, cross="crossface_simswap"),
    face("hififace_unofficial_256", "HifiFace", "Also transfers face shape.", weight=False, cross="crossface_hififace"),
    face("uniface_256", "UniFace", "Smooth blending from one photo.", weight=False, max_sources=1),
    face("blendswap_256", "BlendSwap", "Soft, subtle swap from one photo.",
         ["256x256", "384x384", "512x512", "768x768", "1024x1024"], weight=False, max_sources=1),
]
BY_ID = {m.id: m for m in MODELS}


def public() -> dict:
    return {"models": [m.public() for m in MODELS],
            "limits": {"max_sources": settings.max_sources, "max_image_mb": settings.max_image_mb,
                       "max_video_mb": settings.max_video_mb}}


def validate(model: Model, raw: dict) -> dict:
    """Defaults plus checked client values. Raises ValueError on bad input."""
    params = {}
    for opt in model.options:
        value = raw.get(opt["id"], opt["default"])
        if opt["type"] == "choice":
            if value not in [c["value"] for c in opt["choices"]]:
                raise ValueError(f"'{opt['label']}' has no choice '{value}'")
        elif opt["type"] == "slider":
            try:
                value = float(value)
                if value != value:  # NaN
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError(f"'{opt['label']}' must be a number") from None
            value = min(opt["max"], max(opt["min"], value))
            value = round(round((value - opt["min"]) / opt["step"]) * opt["step"] + opt["min"], 4)
            if float(opt["step"]).is_integer():
                value = int(value)
        elif opt["type"] == "toggle":
            if not isinstance(value, bool):
                raise ValueError(f"'{opt['label']}' must be on or off")
        else:
            value = str(value).strip()[:500]
        params[opt["id"]] = value
    if params.get("seed"):
        if not params["seed"].isdigit():
            raise ValueError("Seed must be a whole number")
        params["seed"] = str(int(params["seed"]) % 2**31)
    if model.mode in ("i2v", "edit") and not params["prompt"]:
        raise ValueError(f"'{next(o['label'] for o in model.options if o['id'] == 'prompt')}' cannot be empty")
    return params
