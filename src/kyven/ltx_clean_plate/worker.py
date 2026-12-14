"""Offline video-only Clean Plate IC-LoRA inference in the linked Python."""
from __future__ import annotations

import gc
import importlib
import json
import logging
import os
import sys
import uuid
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kyven.ltx_alpha.worker import SIGMAS, initialize, progress
from kyven.ltx_clean_plate.images import guide_rgb, read_exr


def conditioning(encoder, prompt, path):
    import comfy.model_management as mm
    import comfy.sd
    import torch
    from safetensors import SafetensorError, safe_open
    from safetensors.torch import save_file

    try:
        with safe_open(str(path), framework="pt", device="cpu") as store:
            data = json.loads(store.metadata()["values"])
            data.update({k: store.get_tensor(k) for k in store.keys()})  # noqa: SIM118
            return [[data.pop("cond"), data]]
    except (OSError, ValueError, KeyError, TypeError, SafetensorError):
        pass
    progress(.11, "Encoding the prompt")
    clip = comfy.sd.load_clip([encoder], clip_type=comfy.sd.CLIPType.LTXV)
    encoded = clip.encode_from_tokens(clip.tokenize(prompt), return_dict=True)
    tensors = {k: v.detach().cpu().contiguous() for k, v in encoded.items() if torch.is_tensor(v)}
    values = {k: v for k, v in encoded.items() if k not in tensors}
    tmp = path.with_name(f".prompt-{uuid.uuid4().hex}")
    try:
        save_file(tensors, str(tmp), metadata={"values": json.dumps(values)})
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    del encoded, clip
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    return [[tensors.pop("cond"), {**values, **tensors}]]


def _plate_reference(job, frame, header, source, content, canvas):
    return guide_rgb(source, job["processing_roi"], content, canvas)


def run(job, *, reference=_plate_reference, task="Clean Plate"):
    initialize(Path(job["core"]))
    import comfy.model_management as mm
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import numpy as np
    import torch
    from comfy_extras.nodes_lt import EmptyLTXVLatentVideo, LTXVConditioning

    guide = importlib.import_module("kyven_ltx_library.iclora").LTXAddVideoICLoRAGuide
    fusion = importlib.import_module("kyven_ltx_library.tiled_fusion_sampler").LTXVTiledFusionSampler
    files = job["models"]
    first, last = job["first_frame"], job["last_frame"]
    count = last - first + 1
    padded = max(9, ((count - 1 + 7) // 8) * 8 + 1)
    width, height = job["canvas"]
    cw, ch = job["content_size"]
    with torch.inference_mode():
        cond = conditioning(files["encoder"], job["prompt"], Path(job["conditioning_cache"]))
        positive, negative = LTXVConditioning.execute(cond, cond, job["fps"]).result
        progress(.18, "Loading the video VAE")
        weights, metadata = comfy.utils.load_torch_file(files["vae"], return_metadata=True)
        vae = comfy.sd.VAE(sd=weights, metadata=metadata)
        vae.throw_exception_if_invalid()
        del weights
        empty = EmptyLTXVLatentVideo.execute(width, height, padded)[0]
        guide_file = Path(job["scratch"]) / "guide.bin"
        with guide_file.open("w+b") as backing:
            video = np.memmap(backing, dtype=np.float32, mode="w+", shape=(padded, height, width, 3))
            for i in range(count):
                frame = first + i
                header, source = read_exr(job["source_pattern"] % frame)
                video[i] = reference(job, frame, header, source, (cw, ch), (width, height))
            del source
            video[count:] = video[count-1]
            progress(.25, "Encoding the reference video")
            positive, negative, latent = guide.execute(
                positive, negative, vae, empty, torch.from_numpy(video), frame_idx=0, strength=1.0,
                latent_downscale_factor=1, crop="disabled", use_tiled_encode=False, tile_size=256,
                tile_overlap=64, use_streaming=job["window"] > 0, tile_frames=job["window"]).result
            del video
        guide_file.unlink()
        progress(.34, f"Loading the {task} adapter and transformer")
        model = comfy.sd.load_diffusion_model(files["transformer"])
        lora = comfy.utils.load_torch_file(files["adapter"], safe_load=True)
        model, _ = comfy.sd.load_lora_for_models(model, None, lora, 1.0, 0)
        del lora

        def step(value, total, preview, **kwargs):
            progress(.4 + .42 * value / max(1, total), f"{task} step {value}/{total}")

        comfy.utils.set_progress_bar_global_hook(step)
        try:
            samples = fusion().sample(
                model, positive, negative, latent, torch.tensor(SIGMAS), comfy.samplers.sampler_object("euler"),
                seed=job["seed"], cfg=1.0, tile_width=width, tile_height=height, overlap_frac=.5, blend_var=.05,
                grid_cycle=1, tile_frames=job["window"], vae=vae, canvas_device="auto")[0]["samples"]
        finally:
            comfy.utils.set_progress_bar_global_hook(None)
        del model, latent, positive, negative
        mm.unload_all_models()
        gc.collect()
        mm.soft_empty_cache()
        progress(.85, "Decoding the generated RGB")
        decoded = vae.decode(samples).reshape(-1, height, width, 3)
        if len(decoded) != padded:
            raise ValueError(f"VAE returned {len(decoded)} frames for {padded} inputs")
        for i in range(count):
            path = Path(job["stage"]) / f"rgb.{first+i:04d}.npy"
            np.save(path, decoded[i, :ch, :cw].float().cpu().numpy(), allow_pickle=False)
        print("KYVEN " + json.dumps({"peak_torch_vram_mb": torch.cuda.max_memory_reserved() // 2**20}), flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
