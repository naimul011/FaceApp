"""Head swap with an instruction-driven image editor plus a BFS head LoRA.

Runs in a virtualenv that has torch + diffusers. One model stays loaded between
requests; the server kills this process when idle, which frees all of its VRAM.
"""
import gc
import math
import os
import sys
import time
from contextlib import contextmanager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _protocol import serve  # noqa: E402

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

# Free VRAM (MiB) needed per placement, fastest first.
PLACEMENTS = {
    "qwen": (("full_gpu", 64_000), ("model_cpu", 47_000), ("sequential", 0)),
    "flux": (("full_gpu", 27_000), ("model_cpu", 13_000), ("sequential", 0)),
}
state = {"pipe": None, "key": None}


# ---------------------------------------------------------------- LoRA loading
def read_lora(path):
    """Load a LoRA and normalise community key styles to what diffusers expects."""
    from safetensors.torch import load_file

    sd = load_file(path)
    if any(".double_blocks." in k or ".single_blocks." in k for k in sd):
        return sd, {}  # native Flux keys: diffusers converts these itself
    if any(k.endswith((".lora_down.weight", ".diff", ".diff_b")) for k in sd):
        sd = {k.replace(".lora_down.weight", ".lora_A.weight").replace(".lora_up.weight", ".lora_B.weight"): v
              for k, v in sd.items() if not k.endswith(".alpha")}
    if any(k.startswith("diffusion_model.") for k in sd):
        sd = {k.replace("diffusion_model.", "transformer.", 1): v for k, v in sd.items()}
    elif not any(k.startswith("transformer.") for k in sd):
        sd = {f"transformer.{k}": v for k, v in sd.items()}
    pairs, deltas = {}, {}
    for k, v in sd.items():
        if k.endswith(".diff_b"):
            deltas[k[:-len(".diff_b")] + ".bias"] = v
        elif k.endswith(".diff"):
            deltas[k[:-len(".diff")] + ".weight"] = v
        else:
            pairs[k] = v
    return pairs, deltas


@contextmanager
def without_torchao():
    """peft raises on torchao < 0.16 for every Linear it adapts, quantised or
    not. Nothing here is quantised, so reporting it absent is accurate."""
    patched = []
    try:
        import peft.import_utils as a
        import peft.tuners.lora.torchao as b
        for mod in (a, b):
            if hasattr(mod, "is_torchao_available"):
                patched.append((mod, mod.is_torchao_available))
                mod.is_torchao_available = lambda: False
    except ImportError:
        pass
    try:
        yield
    finally:
        for mod, original in patched:
            mod.is_torchao_available = original


def fuse_lora(pipe, path, scale):
    pairs, deltas = read_lora(path)
    params = dict(pipe.transformer.named_parameters())
    with torch.no_grad():
        for key, delta in deltas.items():
            p = params.get(key.split(".", 1)[1])
            if p is None or p.shape != delta.shape:
                raise RuntimeError(f"LoRA tensor '{key}' does not fit this model")
            p.add_(delta.to(p.device, p.dtype), alpha=scale)
    with without_torchao():
        pipe.load_lora_weights(pairs, adapter_name="head")
        pipe.set_adapters(["head"], [scale])
        pipe.fuse_lora()
        pipe.unload_lora_weights()


# --------------------------------------------------------------- model loading
def fp32_vae(vae):
    """Run the VAE in fp32 inside a bf16 pipeline: bf16 decoding bands skin."""
    encode, decode = vae.encode, vae.decode

    def safe_encode(x, *args, **kwargs):
        out = encode(x.to(torch.float32), *args, **kwargs)
        dist = getattr(out, "latent_dist", None)
        for attr in ("parameters", "mean", "logvar", "std", "var"):
            t = getattr(dist, attr, None)
            if torch.is_tensor(t):
                setattr(dist, attr, t.to(x.dtype))
        return out

    vae.encode = safe_encode
    vae.decode = lambda z, *args, **kwargs: decode(z.to(torch.float32), *args, **kwargs)


def load(request, emit):
    key = (request["base"], request["repo"], request["lora"], request["lora_scale"])
    if state["key"] == key:
        return state["pipe"]
    state.update(pipe=None, key=None)
    gc.collect()
    torch.cuda.empty_cache()

    family = request["base"]
    free_mb = torch.cuda.mem_get_info()[0] // 2**20 - 1500
    mode = next(name for name, need in PLACEMENTS[family] if free_mb >= need)
    emit(event="stage", stage="Loading the model")
    started = time.time()
    if family == "flux":
        from diffusers import AutoencoderKLFlux2 as Vae, Flux2KleinPipeline as Pipeline
    else:
        from diffusers import AutoencoderKLQwenImage as Vae, QwenImageEditPlusPipeline as Pipeline
    vae = Vae.from_pretrained(request["repo"], subfolder="vae", torch_dtype=torch.float32)
    pipe = Pipeline.from_pretrained(request["repo"], vae=vae, torch_dtype=torch.bfloat16)
    pipe.set_progress_bar_config(disable=True)
    fuse_lora(pipe, request["lora"], request["lora_scale"])
    if mode == "full_gpu":
        pipe.to("cuda")
    elif mode == "model_cpu":
        pipe.enable_model_cpu_offload()
    else:
        pipe.enable_sequential_cpu_offload()
    pipe.vae.enable_tiling()
    fp32_vae(pipe.vae)
    state.update(pipe=pipe, key=key)
    print(f"loaded {family} in {mode} mode, {time.time() - started:.0f}s", file=sys.stderr)
    return pipe


# ------------------------------------------------------------------- inference
def fit(image, megapixels, upscale=False, multiple=32):
    scale = math.sqrt(megapixels * 1e6 / (image.width * image.height))
    if not upscale:
        scale = min(1.0, scale)
    size = tuple(max(multiple, round(v * scale / multiple) * multiple) for v in image.size)
    return image if size == image.size else image.resize(size, Image.LANCZOS)


def swap(request, emit):
    pipe = load(request, emit)
    target = fit(Image.open(request["target"]).convert("RGB"), request["megapixels"], upscale=True)
    refs = [fit(Image.open(p).convert("RGB"), min(1.0, request["megapixels"])) for p in request["refs"]]
    steps = request["steps"]

    def on_step(_pipe, step, _timestep, kwargs):
        emit(event="progress", done=step + 1, total=steps)
        return kwargs

    kwargs = dict(
        image=[target, *refs], prompt=request["prompt"], num_inference_steps=steps,
        generator=torch.Generator("cpu").manual_seed(request["seed"]),
        callback_on_step_end=on_step, width=target.width, height=target.height,
    )
    if request["base"] == "flux":
        kwargs["guidance_scale"] = request["guidance"]
    else:
        kwargs.update(true_cfg_scale=request["guidance"], negative_prompt=request["negative"] or " ")
    emit(event="stage", stage="Swapping the head")
    pipe(**kwargs).images[0].save(request["output"])
    return {"output": request["output"]}


serve({"swap": swap})
