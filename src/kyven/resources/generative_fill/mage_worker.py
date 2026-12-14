# SPDX-License-Identifier: MIT
"""JSON-lines worker for the native Mage image editor."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def emit(event, **values):
    print(json.dumps(dict(event=event, **values), ensure_ascii=False), flush=True)


def is_memory_error(error):
    """Recognize managed host/device budgets as well as allocator failures."""
    return bool(re.search(
        r"out of memory|cudaMalloc|(?:RAM|VRAM) (?:graph|weight) capacity exceeded|"
        r"cannot (?:make enough memory available|allocate memory)|not enough memory|"
        r"paging file is too small|"
        r"allocat[^\n]*(?:fail|unable)|(?:fail|unable)[^\n]*allocat|"
        r"cannot fit (?:params|graph|buffer)", str(error), re.IGNORECASE))


class Runtime:
    label = "Mage"
    family = "mage_flow"
    diffusion_weights = "mage-flow-edit-turbo-Q6_K.gguf"
    text_weights = "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
    vision_weights = "mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"
    vae_weights = "mage_flow_vae_bf16.safetensors"

    def __init__(self, models, device):
        self.models = Path(models)
        self.device = "cuda" if device == "auto" else device
        self.bin = self.models / "runtime/bin"
        self.bin.mkdir(parents=True, exist_ok=True)
        for archive in sorted((self.models / "runtime").glob("*.zip")):
            if not archive.name.startswith("llama-"):
                self.unpack_runtime(archive, self.bin / "sd")
        self.cli = next((self.bin / "sd").rglob("sd-cli.exe"))
        self.llama = next((self.bin / "llama").rglob("llama-completion.exe"), None)
        self.environment = dict(
            os.environ, PATH=str(self.bin) + os.pathsep + os.environ.get("PATH", "")
        )

    @staticmethod
    def unpack_runtime(archive, destination, *, repair=False):
        destination.mkdir(exist_ok=True)
        marker = destination / (archive.name + ".ready")
        if marker.exists() and not repair:
            return
        with zipfile.ZipFile(archive) as bundle:
            for info in bundle.infolist():
                target = (destination / info.filename).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError("Runtime archive contains an unsafe path")
            bundle.extractall(destination)
        marker.write_text(str(archive.stat().st_size))

    def command(self, source, mask, output, prompt, seed, steps, strength=1.0, *, reference=None,
                soft_mask=False):
        from PIL import Image

        from kyven.generative_fill.canvas import MAGE_REFERENCE_MAX_SIDE

        with Image.open(source) as image:
            width, height = image.size
        reference = source if reference is None else reference
        # Bound reference tokens independently from the full-size sampling image.
        with Image.open(reference) as image:
            if max(image.size) > MAGE_REFERENCE_MAX_SIDE:
                reference = Path(output).with_name(Path(output).stem + "-reference.png")
                image = image.convert("RGB")
                image.thumbnail((MAGE_REFERENCE_MAX_SIDE,) * 2, Image.Resampling.LANCZOS)
                image.save(reference)
        if soft_mask:
            paths = {
                "model_path": self.models / self.diffusion_weights,
                "text_path": self.models / self.text_weights,
                "vision_path": self.models / self.vision_weights,
                "vae_path": self.models / self.vae_weights,
                "source_path": source, "mask_path": mask, "reference_path": reference,
                "output_path": output,
            }
            values = {key: Path(path).resolve().as_posix() for key, path in paths.items()}
            values.update(prompt=prompt, seed=seed, steps=steps, strength=strength,
                          family=self.family, model_args="", flow_shift=0.0,
                          width=width, height=height, compute_device="cpu" if self.device == "cpu" else "cuda0")
            variables = "\n".join(f"    {key} = {json.dumps(value, ensure_ascii=False)}"
                                  for key, value in values.items())
            graph = Path(__file__).with_name("native_alpha.dgl").read_text(encoding="utf-8")
            script = Path(output).with_suffix(".dgl")
            script.write_text("# version: 0.0.0\nvar {\n" + variables + "\n}\n" + graph, encoding="utf-8")
            return [str(self.cli), "-M", "dgl", "--script", str(script), "--disable-prefetch", "-t", "8"]
        memory_options = ["--mmap"] if self.device == "cpu" else ["--offload-to-cpu"]
        return [
            str(self.cli),
            "--diffusion-model",
            str(self.models / self.diffusion_weights),
            "--llm",
            str(self.models / self.text_weights),
            "--llm_vision",
            str(self.models / self.vision_weights),
            "--vae",
            str(self.models / self.vae_weights),
            "--backend",
            "cpu" if self.device == "cpu" else "te=cpu,vae=cuda0,diffusion=cuda0",
            *memory_options,
            "--disable-prefetch",
            "--diffusion-fa",
            "-t",
            "8",
            "-i",
            str(source),
            "-r",
            str(reference),
            "--mask",
            str(mask),
            "-W",
            str(width),
            "-H",
            str(height),
            "--steps",
            str(steps),
            "--strength",
            str(strength),
            "--cfg-scale",
            "1",
            "--sampling-method",
            "euler",
            "-s",
            str(seed),
            "-p",
            prompt,
            "-o",
            str(output),
        ]

    def run(self, command, timeout=1800, text_only=False):
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE if text_only else subprocess.STDOUT,
            env=dict(
                self.environment,
                PATH=str(Path(command[0]).parent) + os.pathsep + self.environment["PATH"],
            ),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            output, errors = process.communicate(timeout=timeout)
        except BaseException:
            process.kill()
            process.wait()
            raise
        text = output.decode("utf-8", errors="replace")
        diagnostic = errors.decode("utf-8", errors="replace") if errors else ""
        if diagnostic:
            print(diagnostic, file=sys.stderr, flush=True)
        print(text, file=sys.stderr, flush=True)
        if process.returncode:
            stage = f"{self.label} text encoder" if text_only else f"{self.label} image runtime"
            detail = (text + "\n" + diagnostic).strip()[-3000:]
            raise RuntimeError(f"{stage} failed ({process.returncode}): {detail}")
        return text

    def enhance(self, settings, context_image=None, work_dir=None):
        from kyven.generative_fill.prompts import removal_with_addition

        if self.llama is None:
            for archive in sorted((self.models / "runtime").glob("llama-*.zip")):
                self.unpack_runtime(archive, self.bin / "llama", repair=True)
            self.llama = next((self.bin / "llama").rglob("llama-completion.exe"), None)
        if self.llama is None:
            raise RuntimeError(
                "The prompt helper was not found. Use Install / Repair Model to restore llama-completion."
            )
        system = settings.get(
            "system_prompt", "Translate the editing instruction to English. Preserve its meaning."
        )
        if removal_with_addition(settings["prompt"]):
            system += " This is a replacement. Preserve every requested new object and its placement."
        deadline = time.monotonic() + settings.get("timeout_seconds", 600)
        if context_image is not None:
            try:
                text = self.enhance_from_image(settings, system, context_image,
                                               min(75, (deadline - time.monotonic()) * 0.65))
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                print(f"{self.label} visual prompt helper unavailable: {exc}", file=sys.stderr)
            else:
                if text:
                    return {"prompt": text, "metadata": {"text_encoder_device": "cpu",
                                                          "image_context_used": True}}
        prompt = (
            "<|im_start|>system\n" + system
            + "\nReturn only the English editing instruction.<|im_end|>\n<|im_start|>user\n"
            + settings["prompt"] + "<|im_end|>\n<|im_start|>assistant\n"
        )
        with tempfile.TemporaryDirectory(prefix="kyven-mage-text-", dir=work_dir) as directory:
            path = Path(directory) / "prompt.txt"
            path.write_text(prompt, encoding="utf-8")
            command = [
                str(self.llama), "-m", str(self.models / self.text_weights),
                "-f", str(path), "-n", str(settings.get("max_new_tokens", 192)),
                "-ngl", "0", "-t", "8", "--no-display-prompt", "--simple-io",
                "--no-conversation", "--seed", str(settings.get("seed", 42)),
                "--top-p", str(settings.get("top_p", 0.9)), "--reasoning", "off", "-c", "8192",
            ]
            requested_temperature = settings.get("temperature", 0.6)
            for temperature in (requested_temperature, 0 if requested_temperature else 0.2):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                text = self.run([*command, "--temp", str(temperature)], remaining, text_only=True)
                text = self.edit_instruction(text)
                if text:
                    return {"prompt": text, "metadata": {"text_encoder_device": "cpu",
                                                          "image_context_fallback": context_image is not None}}
        raise RuntimeError(
            "The prompt helper returned no editing instruction. Try a shorter prompt or reset its system prompt."
        )

    @staticmethod
    def edit_instruction(text):
        if "<|im_start|>assistant" in text:
            text = text.rsplit("<|im_start|>assistant", 1)[-1]
        text = re.sub(r"<think>.*?(?:</think>|\Z)", "", text, flags=re.DOTALL)
        return re.split(r"<\|(?:im_end|endoftext)\|>|\[end of text\]", text, maxsplit=1)[0].strip()

    def enhance_from_image(self, settings, system, context_image, timeout):
        from kyven.generative_fill.prompts import mage_edit_operation

        executable = self.llama.with_name("llama-mtmd-cli.exe")
        if not executable.is_file():
            return ""
        operation = mage_edit_operation(settings["prompt"])
        system = system.replace("You cannot see the source image; do not claim to know its contents. ", "")
        system += (
            "\nUse the attached crop as visual context. A yellow outline indicates the selected area; "
            "it is a guide drawn over the crop. Never include the outline or guide in your output. "
            "The user instruction defines the edit. Start with Remove, Add, Replace "
            "or Recolor when applicable. Keep the English output under 35 words. "
            "Name at most one useful nearby detail to continue or preserve if clearly visible. "
            "Leave any unspecified color, material, shape or design of the edited object open. "
            "For additions, use the image only for placement and lighting. Do not copy incidental text, "
            "add another edit, or guess hidden details."
        )
        if operation in {"add", "replace"}:
            system += (
                "\nFor this edit output exactly two lines. On line 1, translate the user's request literally "
                "into a short English imperative. Ignore the image for line 1. On line 2, give a separate "
                "short imperative to match the visible lighting or contact surface. For example, "
                "'Match the soft shadows on the dark surface.' Never describe the requested object on line 2."
            )
        else:
            system += " Return a single editing instruction."
        text = self.edit_instruction(self.run([
            str(executable), "-m", str(self.models / self.text_weights),
            "--mmproj", str(self.models / self.vision_weights),
            "--image", str(context_image), "-sys", system, "-p", settings["prompt"],
            "-n", str(min(settings.get("max_new_tokens", 192), 88)), "-ngl", "0",
            "--no-mmproj-offload", "-t", "8", "-c", "8192",
            "--temp", str(settings.get("temperature", 0.6)), "--top-p", str(settings.get("top_p", 0.9)),
            "--seed", str(settings.get("seed", 42)),
        ], timeout, text_only=True))
        if operation in {"add", "replace"}:
            lines = text.splitlines()
            if not lines:
                return ""
            text = lines[0].strip()
            if len(lines) == 2 and re.match(r"(?:match|preserve|keep)\b", lines[1].strip(), re.IGNORECASE):
                text = text.rstrip(".") + ". " + lines[1].strip()
        overlay = r"\b(?:yellow\s+(?:outline|guide)|(?:outline|selection|mask)\s+guide)\b"
        if re.search(overlay, text, re.IGNORECASE) and not re.search(overlay, settings["prompt"], re.IGNORECASE):
            return ""
        if operation != "edit" and operation != mage_edit_operation(text):
            return ""
        return text

    def render_crop(self, root, source, mask, content, canvas, settings, prompt, remaining, draft=None):
        import numpy as np
        from PIL import Image

        from kyven.generative_fill.canvas import resize_mask_alpha

        if remaining <= 0:
            raise RuntimeError(f"The {self.label} generation time limit expired before rendering the crop.")
        source = source.resize(content, Image.Resampling.LANCZOS)
        soft_mask = settings.get("mask_mode") == "alpha"
        samples = resize_mask_alpha(mask, content)
        selected = Image.fromarray(samples if soft_mask else (samples > 0).astype(np.uint8) * 255)
        reference = None
        if draft is not None:
            reference = root / "detail-source-reference.png"
            source.save(reference)
            source = Image.composite(draft.resize(content, Image.Resampling.LANCZOS), source, selected)
        padded = np.pad(
            np.asarray(source),
            ((0, canvas[1] - content[1]), (0, canvas[0] - content[0]), (0, 0)),
            mode="edge",
        )
        Image.fromarray(padded).save(root / "source.png")
        model_mask = Image.new("L", canvas, 255 if settings.get("mask_mode") == "full_frame" else 0)
        model_mask.paste(selected)
        model_mask.save(root / "mask.png")
        output = root / "raw.png"
        output.unlink(missing_ok=True)
        strength = settings.get("mage_detail_strength", .35) if draft is not None else 1.0
        self.run(self.command(root / "source.png", root / "mask.png", output, prompt,
                              settings["seed"], settings["steps"], strength, reference=reference,
                              soft_mask=soft_mask),
                 remaining)
        with Image.open(output) as raw:
            if raw.size != canvas:
                raise RuntimeError(f"{self.label} returned size {raw.size}; expected {canvas}.")
            return raw.convert("RGB").crop((0, 0, *content))

    def fill(self, payload):
        from PIL import Image

        from kyven.generative_fill.canvas import (
            MAGE_DRAFT_SIZE,
            MAGE_REFERENCE_MAX_SIDE,
            fill_canvases,
            mage_detail_region,
            mage_uses_draft,
        )
        from kyven.generative_fill.prompts import mage_edit_operation
        from kyven.generative_fill.texture import refine_texture

        settings = payload["settings"]
        started = time.monotonic()
        deadline = started + settings["timeout_seconds"]
        prompt = settings["prompt"]
        translation_failed = False
        if re.search(r"[\u0400-\u04ff]", prompt):
            emit("progress", progress=0.15, message=f"Preparing {self.label} prompt on CPU")
            try:
                prompt = self.enhance({
                    "prompt": prompt, "temperature": 0, "seed": settings["seed"],
                    "timeout_seconds": min(90, settings["timeout_seconds"] / 2),
                }, work_dir=Path(payload["output"]).parent)["prompt"]
            except (RuntimeError, OSError, ValueError, zipfile.BadZipFile, subprocess.TimeoutExpired) as exc:
                translation_failed = True
                print(f"{self.label} translation unavailable; using original instruction: {exc}", file=sys.stderr)
        with Image.open(payload["source"]) as image:
            original = image.convert("RGB")
        with Image.open(payload["mask"]) as image:
            mask = image.convert("L")
        maximum = min(settings["working_size"], 512) if payload.get("low_memory") else settings["working_size"]
        attempts = list(fill_canvases(original.size, maximum, settings["oom_retry"],
                                      focused_addition=settings.get("mage_focus_small_additions", False)))
        operation = mage_edit_operation(settings["prompt"])
        with tempfile.TemporaryDirectory(prefix="kyven-mage-fill-", dir=Path(payload["output"]).parent) as directory:
            root = Path(directory)
            for attempt, (content, canvas) in enumerate(attempts):
                draft = None
                draft_size = None
                detail_roi = None
                render_source, render_mask, guide = original, mask, None
                detail_fallback = False
                try:
                    if mage_uses_draft(mask, canvas, operation, settings.get("mage_detail_pass", True)):
                        draft_content, draft_size = next(fill_canvases(original.size, MAGE_DRAFT_SIZE, False))
                        emit("progress", progress=0.25, message="Mage is establishing the edit at draft resolution")
                        draft = self.render_crop(root, original, mask, draft_content, draft_size,
                                                 settings, prompt, deadline - time.monotonic())
                        guide = draft
                        detail_roi = mage_detail_region(mask)
                        if detail_roi is not None:
                            render_source, render_mask = original.crop(detail_roi), mask.crop(detail_roi)
                            guide_bounds = tuple(
                                value * draft.size[index % 2] / original.size[index % 2]
                                for index, value in enumerate(detail_roi)
                            )
                            content, canvas = next(fill_canvases(render_source.size, max(canvas), False))
                            guide = draft.transform(content, Image.Transform.EXTENT, guide_bounds,
                                                    Image.Resampling.BICUBIC)
                    emit("progress", progress=0.55 if draft is not None else 0.25,
                         message=("Mage is refining texture at processing resolution" if draft is not None
                                  else f"{self.label} is sampling the edit"))
                    patch = self.render_crop(root, render_source, render_mask, content, canvas, settings,
                                             prompt, deadline - time.monotonic(), guide)
                    if guide is not None:
                        patch = refine_texture(guide, patch)
                    if detail_roi is not None:
                        expanded = original.copy()
                        expanded.paste(patch.resize(render_source.size, Image.Resampling.LANCZOS), detail_roi[:2])
                        patch = expanded
                except (RuntimeError, OSError) as exc:
                    if not is_memory_error(exc):
                        raise
                    if draft is not None and settings["oom_retry"]:
                        patch, canvas = draft, draft_size
                        detail_roi = None
                        detail_fallback = True
                        emit("progress", progress=0.9, message="Memory limit reached; keeping the completed draft")
                    elif attempt + 1 == len(attempts):
                        raise MemoryError(
                            f"{self.label} ran out of RAM or VRAM at {canvas[0]} x {canvas[1]} px. "
                            "Use a smaller Processing Resolution or enable automatic retry. "
                            "See worker.log in this render's cache."
                        ) from exc
                    else:
                        emit("progress", progress=0.3,
                             message=f"RAM/VRAM limit reached; retrying at {max(attempts[attempt + 1][1])} px")
                        continue
                patch = patch.resize(original.size, Image.Resampling.LANCZOS)
                pattern_score = None
                if operation == "recolor":
                    from kyven.generative_fill.texture import preserve_recolor_texture
                    protect_markings = bool(re.search(
                        r"\b(?:preserve|keep|retain|сохрани\w*)\b[^.!?]*"
                        r"(?:markings|lettering|stitch|text\b|logo|надпис|текст|шв|логотип)", prompt, re.IGNORECASE,
                    ))
                    patch = preserve_recolor_texture(original, patch, mask, protect_markings=protect_markings)
                elif operation == "remove":
                    from kyven.generative_fill.texture import restore_repeating_texture
                    matched = restore_repeating_texture(original, mask)
                    if matched is not None:
                        patch, pattern_score = matched
                patch.save(payload["output"])
                return {"metadata": {
                    "working_size": list(canvas), "reference_max_side": min(MAGE_REFERENCE_MAX_SIDE, max(canvas)),
                    "draft_size": list(draft_size) if draft is not None else None,
                    "detail_roi": list(detail_roi) if detail_roi is not None else None,
                    "detail_strength": settings.get("mage_detail_strength", .35)
                    if draft is not None and not detail_fallback else None,
                    "detail_fallback": detail_fallback,
                    "preserved_recolor_texture": operation == "recolor",
                    "source_pattern_score": pattern_score,
                    "seed": settings["seed"], "steps": settings["steps"], "device": self.device,
                    "quantization": "Q6_K", "mask_during_sampling": True, "effective_prompt": prompt,
                    "sampling_mask": settings.get("mask_mode", "binary"),
                    "model": self.label,
                    "original_prompt": settings["prompt"], "auto_translated": prompt != settings["prompt"],
                    "translation_failed": translation_failed, "oom_retried": bool(attempt) or detail_fallback,
                    "seconds": time.monotonic() - started, "edit_operation": operation,
                    "runtime": "stable-diffusion.cpp",
                }}

    def stitch(self, payload):
        import cv2
        import numpy as np
        from PIL import Image

        from kyven.generative_fill.boundary import repair_boundary

        settings = payload.get("settings", {})
        source = np.array(Image.open(payload["source"]).convert("RGB"))
        generated = np.array(Image.open(payload["generated"]).convert("RGB"))
        selected = np.array(Image.open(payload["mask"]).convert("L")) > 0
        width = settings.get("seam_width", 24)
        mode = settings.get("seam_repair", "auto")
        if mode == "off":
            Image.fromarray(generated).save(payload["output"])
            return {"metadata": {"applied": False}}
        neural = mode == "neural" and selected.any() and not selected.all()
        if neural:
            emit("progress", progress=0.94, message=f"Repairing the mask boundary with {self.label}")
            composite = np.where(selected[..., None], generated, source).astype(np.uint8)
            distance = cv2.distanceTransform(selected.astype(np.uint8), cv2.DIST_L2, 5)
            ring = selected & (distance <= width)
            with tempfile.TemporaryDirectory(prefix="kyven-mage-seam-", dir=Path(payload["output"]).parent) as directory:
                root = Path(directory)
                height, wide = selected.shape
                scale = min(1, settings.get("working_size", 512) / max(height, wide))
                content = (max(1, round(wide * scale)), max(1, round(height * scale)))
                canvas = tuple(math.ceil(v / 16) * 16 for v in content)
                image = Image.fromarray(composite).resize(content, Image.Resampling.LANCZOS)
                padded = Image.fromarray(
                    np.pad(
                        np.array(image),
                        ((0, canvas[1] - content[1]), (0, canvas[0] - content[0]), (0, 0)),
                        mode="edge",
                    )
                )
                padded.save(root / "source.png")
                mask = Image.new("L", canvas)
                mask.paste(
                    Image.fromarray((ring * 255).astype(np.uint8)).resize(
                        content, Image.Resampling.NEAREST
                    )
                )
                mask.save(root / "mask.png")
                self.run(
                    self.command(
                        root / "source.png",
                        root / "mask.png",
                        root / "repaired.png",
                        "Repair visible seams. Align architectural edges and surface lines across the selected boundary. Match surrounding light, texture and color. Preserve the current scene and objects.",
                        settings.get("seed", 42),
                        12,
                        0.3,
                    ),
                    settings.get("timeout_seconds", 1800),
                )
                with Image.open(root / "repaired.png") as image:
                    repaired = np.array(
                        image.crop((0, 0, *content)).resize(
                            (wide, height), Image.Resampling.LANCZOS
                        )
                    )
                # The second neural pass may touch only the inward boundary ring.
                generated[ring] = repaired[ring]
        result, metadata = repair_boundary(generated, source, selected, width)
        metadata.update(neural_pass=neural, mode=mode, preserve_edge_softness=True)
        Image.fromarray(result).save(payload["output"])
        return {"metadata": metadata}


def main():
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    runtime = None
    for line in sys.stdin:
        try:
            payload = json.loads(line)
            if runtime is None:
                runtime = Runtime(args.models, args.device)
            if payload["action"] == "enhance":
                result = runtime.enhance(payload.get("settings", {}), payload.get("context_image"), payload.get("work_dir"))
            else:
                result = getattr(runtime, payload["action"])(payload)
            emit("result", **result)
        except Exception as exc:  # noqa: BLE001 - structured IPC error boundary
            import traceback

            traceback.print_exc(file=sys.stderr)
            emit("error", message=str(exc), detail=type(exc).__name__)


if __name__ == "__main__":
    main()
