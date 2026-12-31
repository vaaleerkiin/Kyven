"""Kyven's video-only LTX worker. Invoked with the configured inference Python."""
from __future__ import annotations

import gc
import hashlib
import importlib
import io
import json
import logging
import os
import sys
import traceback
import types
import uuid
from pathlib import Path

SIGMAS = (1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0)


def progress(fraction: float, message: str) -> None:
    print("KYVEN " + json.dumps({"progress": fraction, "message": message}), flush=True)


def initialize(core: Path) -> None:
    sys.path.insert(0, str(core))
    import comfy.options

    # Configure the compute libraries without importing the application entry point.
    sys.argv = [sys.argv[0], "--offline", "--disable-pinned-memory"]
    comfy.options.enable_args_parsing()
    import comfy_aimdo.control as aimdo
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The LTX worker requires an NVIDIA CUDA GPU.")
    aimdo.init(simple_vram_headroom=None, nvml_pressure=True)
    import comfy.memory_management
    import comfy.model_management as mm
    import comfy.model_patcher

    devices = mm.get_all_torch_devices()
    if not aimdo.init_devices((device.index, 0) for device in devices):
        raise RuntimeError("LTX could not initialize dynamic VRAM offload in the local runtime.")
    comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
    comfy.memory_management.aimdo_enabled = True
    # Import the two inference modules and their relative dependencies only.
    package = types.ModuleType("kyven_ltx_library")
    package.__path__ = [str(core / "custom_nodes" / "ComfyUI-LTXVideo")]
    sys.modules[package.__name__] = package


def empty_conditioning(encoder: str, cache: Path) -> list:
    import comfy.model_management as mm
    import comfy.sd
    import torch
    from safetensors import SafetensorError, safe_open
    from safetensors.torch import save_file

    try:
        with safe_open(str(cache), framework="pt", device="cpu") as saved:
            data = json.loads(saved.metadata()["values"])
            data.update({key: saved.get_tensor(key) for key in saved.keys()})  # noqa: SIM118 (safe_open)
            return [[data.pop("cond"), data]]
    except (OSError, ValueError, TypeError, KeyError, SafetensorError):
        pass
    progress(0.10, "Encoding the empty Alpha Gen prompt")
    clip = comfy.sd.load_clip([encoder], clip_type=comfy.sd.CLIPType.LTXV)
    data = clip.encode_from_tokens(clip.tokenize(""), return_dict=True)
    tensors = {k: v.detach().cpu().contiguous() for k, v in data.items() if torch.is_tensor(v)}
    values = {k: v for k, v in data.items() if k not in tensors}
    cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache.with_name(f".conditioning-{uuid.uuid4().hex}")
    try:
        save_file(tensors, str(temporary), metadata={"values": json.dumps(values)})
        os.replace(temporary, cache)
    finally:
        temporary.unlink(missing_ok=True)
    del data, clip
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    return [[tensors.pop("cond"), {**values, **tensors}]]


def guide_pixels(image, roi, content, canvas):
    """Keep the original pixel grid until the selected working limit requires a reduction."""
    import numpy as np
    from PIL import Image

    frame = image.crop(roi) if roi != (0, 0, *image.size) else image
    if frame.mode != "RGB":
        frame = frame.convert("RGB")
    if frame.size != content:
        frame = frame.resize(content, Image.Resampling.LANCZOS)
    pixels = np.asarray(frame)
    if content != canvas:
        pixels = np.pad(pixels, ((0, canvas[1] - content[1]), (0, canvas[0] - content[0]), (0, 0)), mode="edge")
    return pixels


def source_matte(red, roi, content, source_size):
    import numpy as np
    from PIL import Image

    left, top, right, bottom = roi
    coverage = red[:content[1], :content[0]]
    if not np.isfinite(coverage).all():
        raise ValueError("Non-finite decoded alpha")
    region_size = (right - left, bottom - top)
    if content != region_size:
        coverage = np.asarray(Image.fromarray(coverage).resize(region_size, Image.Resampling.BICUBIC))
    coverage = coverage.clip(0, 1).astype(np.float16)
    if region_size == source_size:
        return coverage
    matte = np.zeros((source_size[1], source_size[0]), dtype=np.float16)
    matte[top:bottom, left:right] = coverage
    return matte


def retained_indices(first: int, last: int, hold: int) -> range:
    """Keep A, then the last decode from each group of identical RGB inputs."""
    return range(0, (last - first) * hold + 1, hold)


def fill_guide(pixels, source_pattern, first, kept_indices, roi, content, canvas, source_hashes):
    """Each source owns the run ending at its retained decode index."""
    import numpy as np
    from PIL import Image

    from kyven.atomic_io import native_path

    start = 0
    for frame_number, end in enumerate(kept_indices, first):
        # A local frame may have been replaced after preflight. Decode the
        # verified bytes so a crash cannot leave latents under the wrong key.
        data = native_path(Path(source_pattern % frame_number)).read_bytes()
        if hashlib.sha256(data).hexdigest() != source_hashes[frame_number - first]:
            raise ValueError(f"Alpha Gen input frame {frame_number} changed before sampling")
        with Image.open(io.BytesIO(data)) as image:
            frame = guide_pixels(image, roi, content, canvas)
            np.divide(frame, 255.0, out=pixels[end], dtype=np.float32)
        del data
        pixels[start:end] = pixels[end]
        start = end + 1
    pixels[start:] = pixels[start - 1]


def _load_vae(path: str):
    import comfy.sd
    import comfy.utils

    weights, metadata = comfy.utils.load_torch_file(path, return_metadata=True)
    vae = comfy.sd.VAE(sd=weights, metadata=metadata)
    vae.throw_exception_if_invalid()
    if not getattr(vae.first_stage_model, "comfy_has_chunked_io", False) or not hasattr(vae, "prepare_decode"):
        raise RuntimeError("Update the linked LTX runtime in Model Manager for native streaming VAE decode.")
    return vae


def _sample(job: dict, vae, kept_indices: range, padded: int):
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import numpy as np
    import torch
    from comfy_extras.nodes_lt import EmptyLTXVLatentVideo, LTXVConditioning

    guide = importlib.import_module("kyven_ltx_library.iclora").LTXAddVideoICLoRAGuide
    fusion = importlib.import_module("kyven_ltx_library.tiled_fusion_sampler").LTXVTiledFusionSampler
    files = job["models"]
    width, height = job["canvas"]
    content = tuple(job["content_size"])
    roi = tuple(job["processing_roi"])
    first = job["first_frame"]
    cond = empty_conditioning(files["encoder"], Path(job["conditioning_cache"]))
    positive, negative = LTXVConditioning.execute(cond, cond, job["fps"]).result
    empty = EmptyLTXVLatentVideo.execute(width, height, padded)[0]
    # A file-backed guide lets the OS reclaim frames outside the current window.
    guide_file = Path(job["scratch"]) / "guide.bin"
    with guide_file.open("w+b") as backing:
        pixels = np.memmap(backing, dtype=np.float32, mode="w+", shape=(padded, height, width, 3))
        fill_guide(pixels, job["source_pattern"], first, kept_indices, roi, content, (width, height),
                   job["source_hashes"])
        progress(0.24, "Encoding temporal guides")
        positive, negative, latent = guide.execute(
            positive, negative, vae, empty, torch.from_numpy(pixels), frame_idx=0,
            strength=1.0, latent_downscale_factor=1, crop="disabled", use_tiled_encode=False,
            tile_size=256, tile_overlap=64, use_streaming=True, tile_frames=job["window"],
        ).result
        del pixels
    guide_file.unlink()
    progress(0.34, "Loading the transformer and Alpha Gen adapter")
    model = comfy.sd.load_diffusion_model(files["transformer"])
    lora = comfy.utils.load_torch_file(files["adapter"], safe_load=True)
    model, _ = comfy.sd.load_lora_for_models(model, None, lora, 1.0, 0)
    del lora
    progress(0.40, "Sampling Alpha Gen")

    def step(value: int, total: int, preview: object, **kwargs: object) -> None:
        progress(0.4 + 0.42 * value / max(1, total), f"Temporal fusion step {value}/{total}")

    comfy.utils.set_progress_bar_global_hook(step)
    try:
        samples = fusion().sample(
            model, positive, negative, latent, torch.tensor(SIGMAS),
            comfy.samplers.sampler_object("euler"), seed=job["seed"], cfg=1.0,
            tile_width=width, tile_height=height, overlap_frac=0.5, blend_var=0.05,
            grid_cycle=1, tile_frames=job["window"], vae=vae, canvas_device="auto",
        )[0]["samples"]
    finally:
        comfy.utils.set_progress_bar_global_hook(None)
    return samples.detach().cpu().contiguous()


def _decode(job: dict, vae, samples, kept: range, padded: int) -> None:
    import comfy.model_management as mm
    import comfy.model_prefetch
    import OpenEXR

    from kyven.ltx_alpha.streaming_decode import stream_alpha

    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    stage = Path(job["stage"])
    roi, content, source_size = (tuple(job[key]) for key in ("processing_roi", "content_size", "source_size"))

    def write(index: int, red) -> None:
        frame = job["first_frame"] + index
        matte = source_matte(red, roi, content, source_size)
        OpenEXR.File({}, {"A": matte}).write(str(stage / f"alpha.{frame:04d}.exr"))
        progress(0.86 + 0.10 * (index + 1) / len(kept),
                 f"Decoding alpha {index + 1}/{len(kept)} (frame {frame})")

    # Use the same placement and precision as comfy.sd.VAE.decode, replacing
    # only its full-shot output allocation. Never restart convolutions at a seam.
    with mm.cuda_device_context(vae.device):
        with comfy.model_prefetch.pause_malloc_graph():
            vae.prepare_decode(samples.shape)
        stream_alpha(vae, samples, kept, padded, tuple(job["canvas"]), write)


def _render(job: dict) -> None:
    from kyven.ltx_alpha.decode_checkpoint import (
        InvalidCheckpoint,
        load_checkpoint,
        save_checkpoint,
    )

    kept = retained_indices(job["first_frame"], job["last_frame"], job.get("frame_hold", 1))
    padded = max(9, ((kept[-1] + 7) // 8) * 8 + 1)
    try:
        samples = load_checkpoint(job)
    except InvalidCheckpoint:
        print('KYVEN {"invalid_checkpoint": true}', flush=True)
        raise
    resumed = samples is not None
    if resumed:
        progress(0.84, "Restored saved samples. Loading the video VAE for decode only")
    else:
        progress(0.08, "Loading the video VAE")
    vae = _load_vae(job["models"]["vae"])
    if not resumed:
        samples = _sample(job, vae, kept, padded)
        progress(0.84, "Saving Alpha Gen samples before decode")
        save_checkpoint(job, samples)
    print("KYVEN " + json.dumps({"resumed_decode": resumed}), flush=True)
    progress(0.86, f"Decoding alpha 0/{len(kept)}")
    _decode(job, vae, samples, kept, padded)


def run(job: dict) -> None:
    if "decode_checkpoint" not in job:
        raise RuntimeError("Kyven Server is still running the previous Alpha Gen code. "
                           "Stop the queue and restart Kyven Server before retrying.")
    initialize(Path(job["core"]))
    import torch

    with torch.inference_mode():
        _render(job)
    print("KYVEN " + json.dumps({"peak_torch_vram_mb": torch.cuda.max_memory_reserved() // 2**20}),
          flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    try:
        request = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
        run(request)
    except Exception:  # noqa: BLE001 - retain worker diagnostics for the server
        traceback.print_exc()
        sys.exit(1)
