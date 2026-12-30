"""Offline Qwen-Image-2512 worker for the Generative Fill IPC protocol."""

import argparse
import contextlib
import json
import sys
import traceback
from pathlib import Path


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


class Runtime:
    def __init__(self, models, device):
        import torch
        from diffusers import (
            GGUFQuantizationConfig,
            QwenImageInpaintPipeline,
            QwenImagePipeline,
            QwenImageTransformer2DModel,
        )

        self.torch = torch
        self.device = "cuda" if device == "auto" and torch.cuda.is_available() else device
        if self.device == "auto":
            self.device = "cpu"
        dtype = torch.bfloat16
        snapshot = models / "pipeline"
        transformer = QwenImageTransformer2DModel.from_single_file(
            str(models / "qwen-image-2512-Q4_K_M.gguf"),
            config=str(snapshot),
            subfolder="transformer",
            local_files_only=True,
            quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
            torch_dtype=dtype,
        )
        self.pipeline = QwenImageInpaintPipeline.from_pretrained(
            str(snapshot), transformer=transformer, torch_dtype=dtype, local_files_only=True,
        )
        components = self.pipeline.components
        scheduler = components["scheduler"]
        components["scheduler"] = type(scheduler).from_config(scheduler.config)
        self.generator_pipeline = QwenImagePipeline(**components)
        self.generator_pipeline.set_progress_bar_config(disable=True)
        self.pipeline.set_progress_bar_config(disable=True)
        self.pipeline.vae.enable_tiling()
        if self.device == "cuda":
            from accelerate import cpu_offload

            cuda = torch.device("cuda:0")
            cpu_offload(self.pipeline.text_encoder, cuda)
            cpu_offload(self.pipeline.vae, cuda)
            # Keep GGUF parameter metadata intact when moving transformer blocks.
            transformer.enable_group_offload(
                onload_device=cuda, offload_device=torch.device("cpu"),
                offload_type="block_level", num_blocks_per_group=1,
            )

    def generate(self, payload, progress):
        settings = payload["settings"]
        width, height = (int(payload[key]) for key in ("width", "height"))
        if any(side < 16 or side > 1024 or side % 16 for side in (width, height)):
            raise ValueError("Generation dimensions must be multiples of 16 up to 1024.")
        image = self.generator_pipeline(
            prompt=settings["prompt"],
            negative_prompt=" ",
            width=width,
            height=height,
            num_inference_steps=settings["steps"],
            generator=self.torch.Generator(device="cpu").manual_seed(settings["seed"]),
            callback_on_step_end=progress,
        ).images[0]
        image.save(payload["output"])
        return {"metadata": {"quantization": "Q4_K_M", "working_size": [width, height]}}

    def fill(self, payload, progress):
        from PIL import Image

        with Image.open(payload["source"]) as image:
            source = image.convert("RGB")
        with Image.open(payload["mask"]) as image:
            mask = image.convert("L")
        if mask.size != source.size:
            raise ValueError("Source and mask dimensions must match.")
        settings = payload["settings"]
        width, height = source.size
        scale = min(1.0, settings["working_size"] / max(width, height))
        size = tuple(max(16, round(side * scale / 16) * 16) for side in source.size)
        generated = self.pipeline(
            prompt=settings["prompt"],
            negative_prompt=" ",
            image=source.resize(size, Image.Resampling.LANCZOS),
            mask_image=mask.resize(size, Image.Resampling.NEAREST),
            width=size[0],
            height=size[1],
            strength=1.0,
            num_inference_steps=settings["steps"],
            generator=self.torch.Generator(device="cpu").manual_seed(settings["seed"]),
            callback_on_step_end=progress,
        ).images[0]
        generated.resize(source.size, Image.Resampling.LANCZOS).save(payload["output"])
        return {"metadata": {"quantization": "Q4_K_M", "working_size": list(size)}}


def main():
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()
    runtime = None
    for line in sys.stdin:
        try:
            payload = json.loads(line)

            def progress(_pipeline, step, _timestep, tensors, *, steps=payload["settings"]["steps"], output=sys.stdout):
                print(json.dumps({
                    "event": "progress",
                    "progress": (step + 1) / steps,
                    "message": f"Qwen sampling step {step + 1}",
                }), file=output, flush=True)
                return tensors

            with contextlib.redirect_stdout(sys.stderr):
                if payload["action"] not in ("fill", "generate"):
                    raise ValueError("Unsupported Qwen worker action.")
                if runtime is None:
                    runtime = Runtime(args.models, args.device)
                action = runtime.fill if payload["action"] == "fill" else runtime.generate
                result = action(payload, progress)
            emit("result", **result)
        except Exception as exc:  # noqa: BLE001 - reply through the IPC error channel
            traceback.print_exc(file=sys.stderr)
            emit("error", message=str(exc))


if __name__ == "__main__":
    main()
