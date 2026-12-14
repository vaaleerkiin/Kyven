# SPDX-License-Identifier: GPL-3.0-only
# Canvas and sampler adapted from MOSS AnyPaint by DeepMachine contributors.
# See ANYPAINT_NOTICE and ANYPAINT_LICENSE. Changes include Roto-only input,
# staged CPU/GPU placement, compact weights and prompt handling.
"""Local MOSS AnyPaint worker. All model files are verified by the provider."""
from __future__ import annotations

import argparse
import contextlib
import gc
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from kyven.generative_fill.canvas import (
    ANYPAINT_REFERENCE_MAX_SIDE,
    fill_canvases,
    resize_mask_coverage,
)
from kyven.generative_fill.prompts import mage_edit_operation
from kyven.resources.generative_fill.worker import Runtime as TextRuntime
from kyven.resources.generative_fill.worker import emit

EMPTY_BACKGROUND = (
    "A continuous unobstructed background, natural surrounding textures, consistent lighting and perspective."
)
CAPTION_CONTRACT = (
    "Output only a short English caption of the finished image. Describe visible content in the present "
    "tense. Omit the old object, editing commands and references to masks. Preserve the requested new "
    "subject, color, placement and style. Do not invent details about the scene."
)


def canvas_inputs(source, mask, content, canvas, operation="modify", *, guide=None):
    """Prepare a registered reference and a separate, exact sampling selection."""
    if source.size != mask.size:
        raise ValueError("Source and Mask dimensions must match.")
    padding = ((0, canvas[1] - content[1]), (0, canvas[0] - content[0]))
    pixels = np.asarray(source.resize(content, Image.Resampling.LANCZOS))
    rgb = np.pad(pixels, (*padding, (0, 0)), mode="edge")
    selected = np.pad(resize_mask_coverage(mask, content), padding, mode="edge")
    if not selected.any():
        raise ValueError("The AnyPaint mask is empty.")
    erase = selected
    if guide is not None:
        # The guide is already missing the subject. Use it as scene context
        # while still passing the entire original selection to AnyPaint.
        draft = np.asarray(guide.resize(content, Image.Resampling.LANCZOS))
        draft = np.pad(draft, (*padding, (0, 0)), mode="edge")
        rgb[selected] = draft[selected]
        erase = None
    elif operation in {"remove", "replace"} and not selected.all():
        import cv2

        # A tight silhouette survives both the VAE receptive field and the
        # shape of the hole in the reference. Hide it in these inputs only.
        # Neither the sampling permission nor the final Roto matte is grown.
        brush = selected.astype(np.uint8)
        rgb = cv2.inpaint(rgb, brush, 3, cv2.INPAINT_NS)
        erase = selected.copy()
        _, _, components, _ = cv2.connectedComponentsWithStats(brush)
        for x, y, width, height, area in components[1:]:
            if area >= 256 and area >= width * height * .25:
                erase[y:y + height, x:x + width] = True
    condition = rgb.copy()
    if erase is not None:
        condition[erase] = np.median(rgb[~erase], axis=0).round() if not erase.all() else 127
    scale = min(1.0, ANYPAINT_REFERENCE_MAX_SIDE / max(canvas))
    size = tuple(max(16, round(side * scale) // 16 * 16) for side in canvas)
    reference = Image.fromarray(condition).resize(size, Image.Resampling.LANCZOS)
    return rgb, np.array(reference), selected


def removal_guide(source, mask, models_dir, work_dir):
    from kyven.generative_fill.anypaint_provider import removal_guide_available
    from kyven.generative_fill.background import background_guide

    if not removal_guide_available(models_dir) or mask.getextrema()[0] > 0:
        return None
    emit("progress", progress=0.16, message="Reconstructing the background with Big-LaMa on CPU")
    plate = source.copy()
    plate.thumbnail((768, 768), Image.Resampling.LANCZOS)
    width, height = plate.size
    selected = resize_mask_coverage(mask, plate.size)
    # Give LaMa context beyond a cut-off object. Reflect the selection too
    # so none of the object becomes visible in the padded area.
    pad = min(160, min(width, height) // 3)
    top, bottom, left, right = (
        pad if edge.any() else 0 for edge in (selected[0], selected[-1], selected[:, 0], selected[:, -1])
    )
    if top or bottom or left or right:
        padding = ((top, bottom), (left, right))
        plate = Image.fromarray(np.pad(np.asarray(plate), (*padding, (0, 0)), mode="reflect"))
        selected = np.pad(selected, padding, mode="reflect")
    result = background_guide(plate, selected, models_dir, work_dir)
    if result is None:
        return None
    return result[0].crop((left, top, left + width, top + height))


def edit_operation(settings):
    operation = settings.get("operation", "auto")
    if operation == "auto":
        operation = mage_edit_operation(settings["prompt"])
    return "modify" if operation in {"edit", "recolor"} else operation


def encode_image(vae, rgb, device):
    import torch

    image = torch.from_numpy(rgb).permute(2, 0, 1)[None].to(device, torch.float32) / 127.5 - 1
    latent = torch.nn.functional.pixel_unshuffle(vae.encode(image).latent_dist.mode(), 2)
    mean = vae.bn.running_mean.view(1, -1, 1, 1)
    std = (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1)
    return (latent - mean) / std


def decode_image(vae, latent):
    import torch

    mean = vae.bn.running_mean.view(1, -1, 1, 1)
    std = (vae.bn.running_var + vae.config.batch_norm_eps).sqrt().view(1, -1, 1, 1)
    unscaled = torch.nn.functional.pixel_shuffle(latent * std + mean, 2)
    decoded = vae.decode(unscaled, return_dict=False)[0][0]
    if not torch.isfinite(decoded).all():
        raise RuntimeError("AnyPaint returned non-finite pixels.")
    pixels = ((decoded.float().clamp(-1, 1) + 1) * 127.5).round().byte()
    return Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())


def prepare_text_encoder(model, tokenizer, device):
    """Gather requested tokens in RAM and stage one compact projection at a time."""
    import torch
    from comfy_kitchen.tensor import TensorWiseINT8Layout

    # Base's text config stops on <|endoftext|>, which the English-only
    # logits processor suppresses. Its chat template ends with <|im_end|>.
    model.generation_config.eos_token_id = tokenizer.eos_token_id

    class TokenEmbedding(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.weight = layer.weight

        def forward(self, token_ids):
            # A regular embedding lookup dequantizes all 248,320 rows on
            # every generated token, including when generating on CPU.
            return TensorWiseINT8Layout.dequantize_embedding(
                self.weight._qdata, self.weight._params, token_ids,
            )

    embedding = model.get_input_embeddings()
    if isinstance(getattr(embedding.weight, "_params", None), TensorWiseINT8Layout.Params):
        model.set_input_embeddings(TokenEmbedding(embedding))

    if device.type != "cuda" or torch.cuda.mem_get_info(device)[0] < 2 * 1024**3:
        return

    class StreamedLinear(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.weight = layer.weight
            self.bias = layer.bias

        def forward(self, x):
            try:
                bias = self.bias.to(device) if self.bias is not None else None
                result = torch.nn.functional.linear(x.to(device), self.weight.to(device), bias)
                return result.to(x.device)
            except torch.cuda.OutOfMemoryError:
                pass
            torch.cuda.empty_cache()
            return torch.nn.functional.linear(x, self.weight, self.bias)

    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Linear) and hasattr(child.weight, "_qdata"):
                setattr(parent, name, StreamedLinear(child))


class Runtime:
    enhance = TextRuntime.enhance
    language_label = "MOSS Qwen3.5-9B W4A8"
    text_progress = 0.12
    pipe = None

    def __init__(self, models: Path, device: str):
        from kyven.server.bootstrap import reset_inherited_dll_directory
        reset_inherited_dll_directory()
        import torch

        self.torch = torch
        torch.set_num_threads(min(8, torch.get_num_threads()))
        self.models = models
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "cpu"
        self.device = torch.device(device)
        self.lm = self.tokenizer = self.english_mask = None
        self.conditions = {}

    def cleanup(self):
        gc.collect()
        if self.device.type == "cuda":
            self.torch.cuda.empty_cache()

    def language_model(self):
        if self.lm is None:
            from kyven.resources.generative_fill.moss_quantized import load_language_model
            emit("progress", progress=0.03, message="Loading the MOSS text encoder on CPU")
            self.lm, self.tokenizer = load_language_model(self.models)
            prepare_text_encoder(self.lm, self.tokenizer, self.device)

    def caption(self, prompt, operation, seed):
        # AnyPaint is trained on captions of the finished image. Direct captions
        # stay verbatim. Convert instructions and non-English text locally.
        if not prompt or (operation == "remove" and re.fullmatch(
            r"(?:remove|erase|delete|убери|убрать|удали|удалить)[.!]?", prompt, re.IGNORECASE,
        )):
            return EMPTY_BACKGROUND
        if (mage_edit_operation(prompt) == "edit" and prompt.isascii()
                and not re.match(r"^(?:please\s+)?(?:make|change|modify|turn|transform)\b", prompt, re.IGNORECASE)):
            return prompt
        result = self.enhance({
            "prompt": prompt, "system_prompt": f"The selected operation is {operation}. {CAPTION_CONTRACT}",
            "seed": seed, "max_new_tokens": 128, "temperature": 0.0, "top_p": .9,
        }, output_contract=CAPTION_CONTRACT)
        if not result["prompt"].strip():
            raise ValueError("Describe the finished image in the prompt.")
        return result["prompt"]

    def encode_text(self, settings, operation):
        prompt = settings["prompt"].strip()
        key = (operation, prompt)
        if key in self.conditions:
            return self.conditions[key]
        caption = self.caption(prompt, operation, settings["seed"])
        self.language_model()
        emit("progress", progress=0.12, message="Encoding the finished image description")
        template = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": caption}], tokenize=False,
            add_generation_prompt=True, enable_thinking=True,
        )
        tokens = self.tokenizer(template, return_tensors="pt")
        if tokens.input_ids.shape[1] > 4096:
            raise ValueError("Shorten the AnyPaint caption to 4096 tokens or fewer.")
        with self.torch.inference_mode():
            output = self.lm.model(input_ids=tokens.input_ids, attention_mask=tokens.attention_mask,
                                   use_cache=False, return_dict=True)
        if len(self.conditions) >= 4:
            self.conditions.pop(next(iter(self.conditions)))
        self.conditions[key] = (caption, output.last_hidden_state.bfloat16())
        return self.conditions[key]

    def denoise(self, known, reference, selected, text, settings, low_memory):
        from accelerate import init_empty_weights

        from kyven.resources.generative_fill.anypaint_model import (
            AnyPaintDiT,
            attach_adapters,
            sample,
        )
        from kyven.resources.generative_fill.moss_quantized import (
            load_checkpoint,
            place_transformer,
        )

        config = json.loads((self.models / "transformer/config.json").read_text(encoding="utf-8"))
        emit("progress", progress=0.24, message="Loading MOSS Base INT8, AnyPaint and DMD2")
        with init_empty_weights():
            model = AnyPaintDiT(**{k: v for k, v in config.items() if not k.startswith("_")})
        load_checkpoint(model, self.models / "transformer/moss_base_int8.safetensors")
        attach_adapters(model, self.models)
        model.eval().requires_grad_(False)
        cache_bytes = 4 * len(model.layers) * config["dim"] * reference.shape[-2] * reference.shape[-1]
        reserve = (3 if low_memory else 2) * 1024**3 + cache_bytes
        placement = place_transformer(model, self.device, reserve_bytes=reserve)
        emit("progress", progress=0.3, message="Encoding masked AnyPaint reference")

        def progress(index, count):
            emit("progress", progress=0.35 + .52 * index / count,
                 message=f"MOSS AnyPaint step {index + 1}/{count}")

        latent = sample(model, known, reference, text.to(self.device), selected,
                        settings["steps"], settings["seed"], progress,
                        guide_background=settings["guide_background"])
        return latent, placement

    def render(self, rgb, condition, selected, text, settings, low_memory):
        from diffusers import AutoencoderKLFlux2

        torch = self.torch
        emit("progress", progress=0.18, message="Encoding source and masked reference")
        vae = AutoencoderKLFlux2.from_pretrained(
            self.models / "vae", torch_dtype=torch.float32, local_files_only=True,
        ).requires_grad_(False).eval()
        vae.enable_tiling()
        vae_device = self.device
        if self.device.type == "cuda" and (low_memory or torch.cuda.mem_get_info(self.device)[0] < 2 * 1024**3):
            vae_device = torch.device("cpu")
        vae.to(vae_device)
        known = encode_image(vae, rgb, vae_device).to(self.device)
        reference = encode_image(vae, condition, vae_device).to(self.device, torch.bfloat16)
        vae.cpu()
        self.cleanup()
        selection = torch.from_numpy(selected)[None, None].to(self.device)
        latent, placement = self.denoise(known, reference, selection, text, settings, low_memory)
        self.cleanup()
        emit("progress", progress=0.9, message="Decoding AnyPaint patch")
        patch = decode_image(vae.to(vae_device), latent.to(vae_device))
        return patch, placement

    def fill(self, payload):
        torch = self.torch
        started = time.monotonic()
        settings = payload["settings"]
        operation = edit_operation(settings)
        with Image.open(payload["source"]) as frame:
            source = frame.convert("RGB")
        with Image.open(payload["mask"]) as matte:
            mask = matte.convert("L")
        low_memory = payload.get("low_memory", False)
        maximum = min(512 if low_memory else 1024, settings["working_size"])
        attempts = list(fill_canvases(
            source.size, maximum, settings["oom_retry"],
            focused_addition=operation == "add" and settings.get("focus_small_additions", False),
        ))
        try:
            caption, text = self.encode_text(settings, operation)
        finally:
            # Release the 9B encoder before loading the image transformer.
            self.lm = self.tokenizer = None
            self.cleanup()
        guide = None
        if operation == "remove" and source.size == mask.size:
            guide = removal_guide(source, mask, self.models.parent, Path(payload["output"]).parent)
        settings = {**settings, "guide_background": operation == "remove" and mask.getextrema()[0] == 0}
        for attempt, (content, canvas) in enumerate(attempts):
            self.cleanup()
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            try:
                rgb, reference, selected = canvas_inputs(source, mask, content, canvas, operation, guide=guide)
                with torch.inference_mode():
                    patch, placement = self.render(rgb, reference, selected, text, settings,
                                                   low_memory or bool(attempt))
            except torch.cuda.OutOfMemoryError:
                if attempt + 1 == len(attempts):
                    raise RuntimeError("Insufficient GPU memory. Select CPU or a smaller ROI.") from None
                emit("progress", progress=0.16, message="Retrying AnyPaint with a smaller canvas and CPU offload")
                continue
            patch.crop((0, 0, *content)).resize(source.size, Image.Resampling.LANCZOS).save(payload["output"])
            peak = torch.cuda.max_memory_allocated() if self.device.type == "cuda" else 0
            self.cleanup()
            return {"metadata": {
                "model": "MOSS AnyPaint INT8", "edit_operation": operation,
                "background_guide": ("big-lama-native" if guide is not None else
                                     "opencv" if settings["guide_background"] else None),
                "quantization": "int8_convrot", "text_quantization": "w4a8_gptq",
                "distillation": "DMD2 FP32 unmerged", "reference_max_side": max(reference.shape[:2]),
                "sampling_mask": "nonzero_alpha", "mask_during_sampling": True,
                "raw_output_before_rgb_composite": True, "seed": settings["seed"],
                "steps": settings["steps"], "working_size": list(canvas), "device": str(self.device),
                "peak_vram_bytes": peak, "oom_retried": bool(attempt), "seconds": time.monotonic() - started,
                "original_prompt": settings["prompt"], "effective_prompt": caption,
                "auto_translated": not settings["prompt"].isascii(), **placement,
            }}
        raise RuntimeError("No generation attempt completed.")


def main():
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    runtime = None
    for line in sys.stdin:
        try:
            with contextlib.redirect_stdout(sys.stderr):
                payload = json.loads(line)
                if runtime is None:
                    runtime = Runtime(args.models, args.device)
                if payload["action"] == "fill":
                    result = runtime.fill(payload)
                elif payload["action"] == "enhance":
                    result = runtime.enhance(payload["settings"])
                else:
                    raise ValueError("Unsupported MOSS AnyPaint action.")
            emit("result", **result)
        except Exception as exc:  # noqa: BLE001 - reply through the IPC error channel
            traceback.print_exc(file=sys.stderr)
            emit("error", message=str(exc), detail=type(exc).__name__)


if __name__ == "__main__":
    main()
