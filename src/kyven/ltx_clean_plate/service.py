"""Generate and publish full-frame Clean Plate RGB through the shared queue."""
from __future__ import annotations

import json
import re
import shutil
import tempfile
import uuid
from pathlib import Path

import numpy as np

from kyven.atomic_io import replace_with_retry
from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import cached_file_sha256
from kyven.ltx_alpha import runtime
from kyven.ltx_alpha.provider import WORKER as ALPHA_WORKER
from kyven.ltx_alpha.service import _digest, _input_hashes, processing_region
from kyven.ltx_clean_plate import images
from kyven.ltx_clean_plate.provider import CleanPlateProvider

RESULT = "clean.%04d.exr"
SUPPORT = "support.%04d.exr"


def _frame(request, number):
    try:
        path = Path(str(request.source_pattern) % number)
        header, channels = images.read_exr(path)
        images.color(channels)
        mask = None
        if request.uses_mask or (request.crop_mode == "auto" and (request.mask_pattern or "A" in channels)):
            mask = images.mask_frame(str(request.mask_pattern) % number if request.mask_pattern else None, header, channels)
            if request.crop_mode == "manual":
                height, width = mask.shape
                area = processing_region(request, (width, height), None)
                mask[:area.y0] = mask[area.y1:] = 0
                mask[:, :area.x0] = mask[:, area.x1:] = 0
        return header, channels, mask
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        raise KyvenError(ErrorCode.INVALID_REQUEST, f"Could not use {request.task_name} frame {number}.",
                         str(exc), True, "Check the linear Source EXR sequence and its frame format.") from exc


def _geometry(request, token):
    window = None
    bounds = None
    for frame in range(request.first_frame, request.last_frame+1):
        token.raise_if_cancelled()
        header, channels, mask = _frame(request, frame)
        if window is not None and not np.array_equal(window, header["dataWindow"]):
            raise KyvenError(ErrorCode.INVALID_REQUEST, f"Source format or origin changed at frame {frame}.")
        window = header["dataWindow"]
        if mask is None:
            continue
        rows = np.flatnonzero(mask.any(axis=1))
        if rows.size:
            cols = np.flatnonzero(mask.any(axis=0))
            box = (int(cols[0]), int(rows[0]), int(cols[-1])+1, int(rows[-1])+1)
            bounds = box if bounds is None else (min(box[0], bounds[0]), min(box[1], bounds[1]),
                                                 max(box[2], bounds[2]), max(box[3], bounds[3]))
    height, width = channels["R"].shape
    region = processing_region(request, (width, height), bounds)
    content, canvas = request.working_sizes((region.width, region.height))
    return {"source_size": [width, height], "processing_roi": [region.x0, region.y0, region.x1, region.y1],
            "content_size": list(content), "canvas": list(canvas),
            "empty_mask": request.uses_mask and bounds is None}


def _output_hashes(folder, request, token, output_pattern):
    hashes = []
    for frame in range(request.first_frame, request.last_frame+1):
        token.raise_if_cancelled()
        hashes.append(cached_file_sha256(folder / (output_pattern % frame)))
        if request.uses_mask:
            hashes.append(cached_file_sha256(folder / (SUPPORT % frame)))
    return hashes


def _cached_version(root, request, token, pattern):
    try:
        saved = json.loads((root / "current.json").read_text(encoding="utf-8"))
        version = saved["version"]
        if re.fullmatch("[0-9a-f]{32}", version):
            folder = root / version
            hashes = _output_hashes(folder, request, token, pattern)
            if hashes == saved["hashes"]:
                return folder
    except (ValueError, KeyError, TypeError, OSError):
        pass
    return None


class CleanPlateService:
    model_id = runtime.CLEAN_ID
    result_pattern = RESULT
    recipe_files = (CleanPlateProvider.worker, ALPHA_WORKER)
    color_match = None

    def __init__(self, registry, models_dir):
        self.registry = registry
        self.models_dir = models_dir

    def run(self, request, token):
        if not request.uses_mask or request.plate_match <= 0:
            return self._generate(request, token)
        from kyven.ltx_clean_plate import plate_match

        input_hashes = _input_hashes(request, token)
        base = self._generate(request, token, ready=.91, input_hashes=input_hashes)
        if base["empty_mask"]:
            token.report_progress(1, "The original plate is ready")
            return base
        cv = plate_match.opencv()
        recipe = [base["cache_key"], "source-plate-match", request.plate_match,
                  cached_file_sha256(Path(plate_match.__file__)), None if cv is None else cv.__version__]
        key = _digest(recipe)
        root = request.output_dir / key
        result = {**base, "cache_key": key, "generation_cache_key": base["cache_key"],
                  "generation_cached": base["cached"], "generation_output_pattern": base["output_pattern"],
                  "plate_match": request.plate_match}
        folder = _cached_version(root, request, token, self.result_pattern)
        cached = folder is not None
        if not cached:
            root.mkdir(parents=True, exist_ok=True)
            version = uuid.uuid4().hex
            with tempfile.TemporaryDirectory(dir=root, prefix=".match-") as work:
                scratch = Path(work)
                stage = scratch / "final"
                stage.mkdir()
                token.report_progress(.92, "Registering exposed background in the source footage")

                def read(number):
                    return _frame(request, number)

                matcher = plate_match.PlateMatcher(read, request.first_frame, request.last_frame, base["source_size"], token)
                for frame in range(request.first_frame, request.last_frame + 1):
                    token.raise_if_cancelled()
                    header, source, mask = read(frame)
                    original = Path(base["output_pattern"] % frame)
                    if mask.any():
                        _, rgb = images.read_exr(original)
                        matcher.apply(frame, source, rgb, mask, request.plate_match)
                        images.write_result(stage / (self.result_pattern % frame), header, rgb)
                    else:
                        shutil.copyfile(original, stage / (self.result_pattern % frame))
                    shutil.copyfile(base["support_pattern"] % frame, stage / (SUPPORT % frame))
                    done = (frame-request.first_frame+1) / base["output_count"]
                    token.report_progress(.93 + .065 * done, f"Matching the original plate at frame {frame}")
                hashes = _output_hashes(stage, request, token, self.result_pattern)
                if _input_hashes(request, token) != input_hashes:
                    raise KyvenError(ErrorCode.INVALID_REQUEST, "The source or mask changed during plate matching.")
                temporary = scratch / "current.json"
                temporary.write_text(json.dumps({"version": version, "hashes": hashes}), encoding="utf-8")
                token.raise_if_cancelled()
                folder = root / version
                stage.rename(folder)
                replace_with_retry(temporary, root / "current.json")
        token.report_progress(1, f"Matched {request.task_name} ready")
        return {**result, "cached": cached, "output_pattern": str(folder / self.result_pattern),
                "support_pattern": str(folder / SUPPORT)}

    def _generate(self, request, token, ready=1., input_hashes=None):
        token.report_progress(.01, "Checking the Source sequence")
        if input_hashes is None:
            input_hashes = _input_hashes(request, token)
        geom = _geometry(request, token)
        overlap, windows = request.temporal_plan(request.overlap_percent)
        config = None
        recipe = [1, self.model_id, input_hashes, request.first_frame, request.last_frame,
                  cached_file_sha256(Path(images.__file__)), request.mask_pattern is not None]
        cv = None
        if not request.uses_mask:
            from kyven.ltx_clean_plate import alignment, plate_match

            cv = plate_match.opencv()
            recipe.extend(("full-frame-rgb", request.color_match))
            if cv is not None:
                from kyven.ltx_clean_plate import stabilize
                from kyven.tracking import solve

                recipe.extend(("source-alignment", cv.__version__,
                               cached_file_sha256(Path(alignment.__file__)),
                               cached_file_sha256(Path(solve.__file__))))
                if request.last_frame > request.first_frame:
                    recipe.append(cached_file_sha256(Path(stabilize.__file__)))
            if request.color_match:
                from kyven.ltx_clean_plate import color_match
                recipe.append(cached_file_sha256(Path(color_match.__file__)))
        if not geom["empty_mask"]:
            config = runtime.configuration(self.models_dir, model_id=self.model_id)
            recipe.extend([config["library_key"], {k: v["sha256"] for k, v in config["assets"].items()},
                           config["conditioning_key"], [cached_file_sha256(p) for p in self.recipe_files],
                           request.prompt, request.guide_options(), request.seed, request.fps, request.window, windows,
                           overlap if windows > 1 else None, geom["processing_roi"], geom["content_size"], geom["canvas"]])
            if self.color_match is not None:
                recipe.append(request.edge_color_match)
        key = _digest(recipe)
        root = request.output_dir / key
        current = root / "current.json"
        result = {**geom, "model_id": self.model_id, "cache_key": key,
                  "first_frame": request.first_frame, "last_frame": request.last_frame,
                  "output_count": request.last_frame-request.first_frame+1, "temporal_windows": windows if config else 0}
        folder = _cached_version(root, request, token, self.result_pattern)
        def output(folder):
            paths = {"output_pattern": str(folder / self.result_pattern)}
            if request.uses_mask:
                paths["support_pattern"] = str(folder / SUPPORT)
            return paths

        if folder:
            token.report_progress(ready, f"Reused the complete {request.task_name} result")
            return {**result, "cached": True, **output(folder)}
        root.mkdir(parents=True, exist_ok=True)
        version = uuid.uuid4().hex
        metrics = {}
        with tempfile.TemporaryDirectory(dir=root, prefix=".job-") as work:
            scratch = Path(work)
            stage = scratch / "final"
            stage.mkdir()
            if config:
                cache = runtime.directory(self.models_dir)
                if request.prompt:
                    text_key = _digest([1, config["conditioning_key"], request.prompt])
                    prompt_path = cache / f"scene-{text_key}.safetensors"
                else:
                    prompt_path = cache / f"empty-{config['conditioning_key']}.safetensors"
                job = {**geom, **request.guide_options(), "core": config["core"],
                       "models": {k: str(v) for k, v in runtime.weight_paths(config).items()},
                       "bytecode": str(runtime.bytecode_directory(cache, config)), "scratch": work, "stage": work,
                       "first_frame": request.first_frame, "last_frame": request.last_frame, "fps": request.fps,
                       "source_pattern": str(request.source_pattern), "prompt": request.prompt, "seed": request.seed,
                       "window": request.window, "temporal_overlap": overlap}
                if request.uses_mask:
                    job["mask_pattern"] = str(request.mask_pattern) if request.mask_pattern else None
                token.report_progress(.05, f"Preparing the {request.task_name} reference video")
                expected = None if request.prompt else config.get("conditioning_sha256")
                with runtime.conditioning_target(prompt_path, expected) as target:
                    job["conditioning_cache"] = str(target)
                    metrics = self.registry.activate(self.model_id).generate(config["python"], job, token)
            grades = None
            if not request.uses_mask and request.color_match:
                token.report_progress(.90, "Matching the full-frame colors to Source")
                coefficients = []
                for frame in range(request.first_frame, request.last_frame + 1):
                    token.raise_if_cancelled()
                    _, channels, _ = _frame(request, frame)
                    content = geom["content_size"]
                    reference = images.guide_rgb(channels, geom["processing_roi"], content, content)
                    prediction = np.load(scratch / f"rgb.{frame:04d}.npy", allow_pickle=False)
                    coefficients.append(color_match.estimate(reference, prediction))
                grades = color_match.smooth(coefficients)
            frames = range(request.first_frame, request.last_frame + 1)
            token.report_progress(.94, "Writing the clean plate EXRs")
            if not request.uses_mask:
                roi = geom["processing_roi"]
                l, t, r, b = roi
                temporal = cv is not None and len(frames) > 1

                def full_frames():
                    for frame in frames:
                        token.raise_if_cancelled()
                        header, channels, _ = _frame(request, frame)
                        prediction = np.load(scratch / f"rgb.{frame:04d}.npy", allow_pickle=False)
                        grade = None if grades is None else grades[frame - request.first_frame]
                        rgb = images.full_rgb(prediction, geom["content_size"], (r-l, b-t), grade)
                        if cv is not None:
                            rgb = alignment.align(cv, channels, rgb, roi)
                        guide = alignment.source_gray(cv, channels, roi) if temporal else None
                        x, y = map(int, header["dataWindow"][0])
                        header["dataWindow"] = ((x+l, y+t), (x+r-1, y+b-1))
                        yield frame, header, guide, rgb

                original = full_frames()
                output_frames = (stabilize.sequence(cv, original) if temporal else
                                 ((frame, header, rgb) for frame, header, _, rgb in original))
                for frame, header, rgb in output_frames:
                    token.raise_if_cancelled()
                    images.write_result(stage / (self.result_pattern % frame), header, rgb)
            else:
                for frame in frames:
                    token.raise_if_cancelled()
                    header, channels, mask = _frame(request, frame)
                    if mask.any():
                        prediction = np.load(scratch / f"rgb.{frame:04d}.npy", allow_pickle=False)
                        images.composite(channels, mask, prediction, geom["processing_roi"], geom["content_size"],
                                         color_match=self.color_match, strength=request.edge_color_match)
                        images.write_result(stage / (self.result_pattern % frame), header, channels)
                    else:
                        shutil.copyfile(str(request.source_pattern) % frame, stage / (self.result_pattern % frame))
                    images.write_result(stage / (SUPPORT % frame), header, {"A": (mask > 0).astype(np.float16)})
            hashes = _output_hashes(stage, request, token, self.result_pattern)
            if _input_hashes(request, token) != input_hashes or (config and config != runtime.configuration(
                    self.models_dir, model_id=self.model_id)):
                raise KyvenError(ErrorCode.INVALID_REQUEST, f"{request.task_name} inputs or weights changed during processing.")
            temporary = scratch / "current.json"
            temporary.write_text(json.dumps({"version": version, "hashes": hashes}), encoding="utf-8")
            token.raise_if_cancelled()
            stage.rename(root/version)
            replace_with_retry(temporary, current)
        token.report_progress(ready, f"{request.task_name} ready")
        return {**result, **metrics, "cached": False, **output(root / version)}
