"""Cache and atomically publish a complete source-aligned alpha sequence."""
from __future__ import annotations

import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

from PIL import Image

from kyven.atomic_io import ensure_directory, error_detail, retry_share_io
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import cached_file_sha256
from kyven.ltx_alpha.network_cache import snapshot
from kyven.ltx_alpha.provider import WORKER
from kyven.ltx_alpha.request import AlphaRequest
from kyven.ltx_alpha.runtime import (
    PROVIDER_ID,
    bytecode_directory,
    conditioning_target,
    configuration,
    directory,
    weight_paths,
)
from kyven.ltx_alpha.sequence_cache import SequenceCache, validate_sequence_outputs
from kyven.refine.regions import full_region, with_context
from kyven.segment.providers.registry import ProviderRegistry
from kyven.segment.roi import ResolvedRegion

PATTERN = "alpha.%04d.exr"


def _digest(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _input_hashes(request: AlphaRequest, token: CancellationToken) -> list[str]:
    hashes = []
    for path in request.inputs():
        token.raise_if_cancelled()
        try:
            hashes.append(cached_file_sha256(path))
        except OSError as exc:
            raise KyvenError(ErrorCode.INVALID_REQUEST, f"Could not read {request.task_name} input {path.name}.",
                             error_detail(exc), True, "Refresh the source frames and check their format.") from exc
    return hashes


def _alpha_bounds(image: Image.Image, external: bool) -> tuple[int, int, int, int] | None:
    if "transparency" in image.info and "A" not in image.getbands():
        image = image.convert("RGBA")
    if "A" in image.getbands():
        return image.getchannel("A").getbbox()
    if not external:
        return None
    if image.mode in {"1", "L"}:
        return image.getbbox()
    if image.mode == "P":
        return image.convert("L").getbbox()
    if image.mode == "RGB":
        return image.getchannel("R").getbbox()
    if image.mode in {"F", "I"} or image.mode.startswith("I;16"):
        import numpy as np

        return Image.fromarray(np.asarray(image) > 0).getbbox()
    raise ValueError("Supply a grayscale guide or an image with an alpha channel")


def processing_region(request, size, bounds):
    width, height = size
    if request.crop_mode == "manual":
        l, t, r, b = request.roi
        bounds = max(0, l), max(0, t), min(width, r), min(height, b)
        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Manual ROI does not intersect the source frame.")
    if request.crop_mode == "full" or bounds is None:
        return full_region(width, height)
    return with_context(ResolvedRegion(*bounds, width, height), request.context_padding)


def _geometry(request: AlphaRequest, token: CancellationToken) -> dict:
    size = None
    bounds = None
    for frame, path in enumerate(request.sources(), request.first_frame):
        token.raise_if_cancelled()
        try:
            with Image.open(path) as image:
                if size is not None and size != image.size:
                    raise ValueError(f"Expected a {size} source, found {image.size}")
                size = image.size
                if request.crop_mode != "auto":
                    continue
                external = request.mask_pattern is not None
                if external:
                    path = Path(str(request.mask_pattern) % frame)
                guide = Image.open(path) if external else nullcontext(image)
                with guide as mask:
                    if mask.size != size:
                        raise ValueError(f"Expected a {size} mask in source coordinates, found {mask.size}")
                    if bounds == (0, 0, *size):
                        continue
                    box = _alpha_bounds(mask, external=external)
            if box:
                bounds = box if bounds is None else (
                    min(bounds[0], box[0]), min(bounds[1], box[1]),
                    max(bounds[2], box[2]), max(bounds[3], box[3]))
        except (OSError, ValueError) as exc:
            raise KyvenError(ErrorCode.INVALID_REQUEST, f"Could not use Alpha Gen input {path.name}.",
                             str(exc), True, "Check the Source and Mask frame formats.") from exc
    if size is None:
        raise KyvenError(ErrorCode.INVALID_REQUEST, "The shot has no source frames.")
    region = processing_region(request, size, bounds)
    content, canvas = request.working_sizes((region.width, region.height))
    return {"source_size": list(size), "processing_roi": [region.x0, region.y0, region.x1, region.y1],
            "content_size": list(content), "canvas": list(canvas),
            "empty_guide": request.crop_mode == "auto" and bounds is None}


def _outputs(folder: Path, request: AlphaRequest, token: CancellationToken) -> list[str]:
    hashes = []
    for frame in range(request.first_frame, request.last_frame + 1):
        token.raise_if_cancelled()
        path = folder / (PATTERN % frame)
        if not retry_share_io(path.stat).st_size:
            raise ValueError(f"Empty matte at frame {frame}")
        hashes.append(cached_file_sha256(path))
    return hashes


class AlphaService:
    def __init__(self, registry: ProviderRegistry, models_dir: Path) -> None:
        self.registry = registry
        self.models_dir = models_dir

    def run(self, request: AlphaRequest, token: CancellationToken) -> dict:
        with token.cache_io():
            return self._run(request, token)

    def _run(self, request: AlphaRequest, token: CancellationToken) -> dict:
        token.raise_if_cancelled()
        validate_sequence_outputs(request, PATTERN)
        token.report_progress(0.01, "Checking local LTX assets and source frames")
        config = configuration(self.models_dir)
        hashes = _input_hashes(request, token)
        worker_key = cached_file_sha256(WORKER)
        folder = directory(self.models_dir)
        legacy_key = _digest([config["assets"]["encoder"]["sha256"], config["library_key"], worker_key])
        encoder_key = config.get("conditioning_key", legacy_key)
        prompt = folder / f"empty-{encoder_key}.safetensors"
        prompt_hash = config.get("conditioning_sha256")
        overlap, windows = request.temporal_plan(request.overlap_percent)
        key_parts = [worker_key, config["library_key"], {k: v["sha256"] for k, v in config["assets"].items()},
                     hashes, request.first_frame, request.last_frame, float(request.fps), request.long_edge,
                     request.window, request.seed, request.crop_mode,
                     request.context_padding if request.crop_mode == "auto" else None,
                     request.crop_mode == "auto" and request.mask_pattern is not None]
        if request.crop_mode == "manual":
            key_parts.extend([request.roi, request.context_padding])
        if request.frame_hold > 1 and request.first_frame != request.last_frame:
            key_parts.append(["frame_hold", request.frame_hold])
        # For a fixed range and window size the count determines every origin.
        # Keep the existing cache key whenever the reference grid is used.
        if request.overlap_percent != 50 and windows != request.temporal_plan(50)[1]:
            key_parts.append(["temporal_windows", windows])
        key = _digest(key_parts)
        cache = SequenceCache(request, key)
        result = {"cache_key": key, "first_frame": request.first_frame, "last_frame": request.last_frame,
                  "output_count": request.last_frame - request.first_frame + 1, "temporal_windows": windows}
        try:
            destination, manifest = cache.read()
            saved_hash = manifest.get("conditioning_sha256")
            if prompt_hash and not saved_hash:
                # Older results used the worker-specific embedding. Reuse them if its bytes match.
                saved_hash = cached_file_sha256(folder / f"empty-{legacy_key}.safetensors")
            if (saved_hash == prompt_hash
                    and _outputs(destination, request, token) == manifest["hashes"]):
                token.report_progress(1, "Reused the complete cached matte")
                return {**result, **manifest["geometry"], "output_pattern": str(destination / PATTERN), "cached": True}
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            pass
        with cache.workspace() as work:
            inputs = snapshot(request, work, hashes, token)
            geometry = _geometry(inputs, token)
            width, height = geometry["content_size"]
            canvas_width, canvas_height = geometry["canvas"]
            token.report_progress(0.05, f"Preparing {width}×{height} image on {canvas_width}×{canvas_height} model canvas"
                                  f" ({windows} temporal window{'s' if windows != 1 else ''})")
            destination = cache.resume([PATTERN], token, geometry=geometry, conditioning_sha256=prompt_hash)
            if destination is not None:
                token.report_progress(1, "Recovered and published the complete matte")
                return {**result, **geometry, "output_pattern": str(destination / PATTERN), "cached": True}
            stage = work / "matte"
            ensure_directory(stage)
            job = {"source_pattern": str(inputs.source_pattern), "first_frame": request.first_frame,
                   "last_frame": request.last_frame, "window": request.window, "seed": request.seed,
                   "temporal_overlap": overlap, "frame_hold": request.frame_hold,
                   "fps": request.fps, **geometry, "core": config["core"],
                   "bytecode": str(bytecode_directory(folder, config)) if "conditioning_key" in config else None,
                   "models": {k: str(path) for k, path in weight_paths(config).items()},
                   "scratch": str(work), "stage": str(stage)}
            provider = self.registry.activate(PROVIDER_ID)
            prompt = cache.conditioning_path(prompt, work)
            with conditioning_target(prompt, prompt_hash) as target:
                job["conditioning_cache"] = str(target)
                metrics = provider.generate(config["python"], job, token)
            token.report_progress(0.97, "Verifying the complete matte")
            try:
                output_hashes = _outputs(stage, request, token)
            except (OSError, ValueError) as exc:
                raise KyvenError(ErrorCode.OUTPUT_FAILED, "The worker returned an incomplete matte.",
                                 str(exc), True, "Check the cache folder and retry the range.") from exc

            def validate() -> None:
                if hashes != _input_hashes(request, token):
                    raise KyvenError(ErrorCode.INVALID_REQUEST, "Input frames changed during Alpha Gen.",
                                     recoverable=True, suggested_action="Run the shot again with stable inputs.")
                if configuration(self.models_dir) != config:
                    raise KyvenError(ErrorCode.INVALID_REQUEST, "LTX assets changed during Alpha Gen.",
                                     recoverable=True, suggested_action="Retry with the linked runtime and weights.")

            destination = cache.publish(stage, [PATTERN], output_hashes, token, validate=validate, geometry=geometry,
                                        conditioning_sha256=cached_file_sha256(prompt) if prompt_hash else None)
        token.report_progress(1, "Alpha Gen matte ready")
        return {**result, **geometry, "output_pattern": str(destination / PATTERN), "cached": False, **metrics}
