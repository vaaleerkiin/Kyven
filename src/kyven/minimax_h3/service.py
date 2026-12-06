"""Masked H3 inference and lossless native-resolution shot publication."""
from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from kyven.atomic_io import replace_with_retry
from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import cached_file_sha256
from kyven.ltx_alpha.service import _digest, _input_hashes
from kyven.ltx_clean_plate import images
from kyven.ltx_clean_plate.service import (
    SUPPORT,
    _cached_version,
    _frame,
    _geometry,
    _output_hashes,
)
from kyven.minimax_h3 import graph
from kyven.minimax_h3.runtime import MiniMaxRuntime

MODEL_ID = "minimax-h3-compact"
RESULT = "minimax.%04d.exr"
RECIPE = tuple(Path(__file__).with_name(name) for name in
               ("service.py", "graph.py", "request.py", "runtime.py", "tensors.py", "bootstrap.py"))


def _grow(mask, radius):
    if not radius:
        return mask
    for axis in (0, 1):
        padding = [(0, 0), (0, 0)]
        padding[axis] = (radius, radius)
        samples = np.pad(mask, padding)
        mask = np.lib.stride_tricks.sliding_window_view(samples, 2 * radius + 1, axis=axis).max(-1)
    return mask


def _prepare(request, start, end, geom, token):
    x, y, right, bottom = geom["processing_roi"]
    width, height = geom["content_size"]
    canvas_w, canvas_h = geom["canvas"]
    frames, masks = [], []
    for frame in range(start, end + 1):
        token.raise_if_cancelled()
        _, channels, mask = _frame(request, frame)
        if not all(np.isfinite(channel).all() for channel in images.color(channels)):
            raise KyvenError(ErrorCode.INVALID_REQUEST, f"Source RGB contains nonfinite values at frame {frame}.")
        rgb = images.guide_rgb(channels, (x, y, right, bottom), (width, height), (canvas_w, canvas_h))
        frames.append(np.rint(rgb * 255).astype(np.uint8))
        mask = _grow(mask[y:bottom, x:right] > 0, request.guide_padding)
        # Resize the mask before padding; BOX retains thin positive support when downsampling.
        mask = Image.fromarray(mask.astype(np.float32)).resize((width, height), Image.Resampling.BOX)
        binary = (np.asarray(mask) > 0).astype(np.uint8) * 255
        masks.append(np.pad(binary, ((0, canvas_h-height), (0, canvas_w-width)), mode="edge"))
    return np.stack(frames), np.stack(masks)


def _windows(request, geom, runtime, scratch, token):
    windows = list(request.windows())
    width, height = geom["content_size"]
    canvas_w, canvas_h = geom["canvas"]
    pending = {}
    with runtime.launch(scratch, token) as worker:
        for index, (start, end) in enumerate(windows):
            frames, masks = _prepare(request, start, end, geom, token)
            count = len(frames)
            padded = 5 + max(0, (count - 5 + 16) // 17) * 17
            if masks.any():
                name = f"window-{index:04d}"
                src = scratch / "input" / f"{name}.npz"
                out = scratch / "output" / f"{name}.npy"
                pads = [(0, padded - count), (0, 0), (0, 0)]
                np.savez(src, rgb=np.pad(frames, [*pads, (0, 0)], mode="edge"),
                         mask=np.pad(masks, pads, mode="edge"))
                token.report_progress(.07 + .8 * index / len(windows),
                                      f"MiniMax H3 window {index+1}/{len(windows)} · frames {start}–{end}")
                worker.generate(graph.workflow(request, geom["canvas"], padded, src.name, out.name), token)
                prediction = np.load(out, mmap_mode="r", allow_pickle=False)
                if prediction.shape != (padded, canvas_h, canvas_w, 3) or prediction.dtype.kind != "f":
                    raise KyvenError(ErrorCode.INFERENCE_FAILED, "MiniMax H3 returned the wrong frame count or format.")
                for offset in range(count):
                    token.raise_if_cancelled()
                    if not masks[offset].any():
                        continue
                    rgb = np.array(prediction[offset, :height, :width], dtype=np.float32)
                    if not np.isfinite(rgb).all():
                        raise KyvenError(ErrorCode.INFERENCE_FAILED, "MiniMax H3 returned nonfinite pixels.")
                    # Favor the center of each overlapping context window.
                    weight = min(offset + 1, count - offset)
                    frame = start + offset
                    if frame in pending:
                        total, coverage = pending[frame]
                        total += rgb * weight
                        pending[frame] = total, coverage + weight
                    else:
                        pending[frame] = rgb * weight, weight
                del prediction
                src.unlink()
                out.unlink()
            next_start = windows[index + 1][0] if index + 1 < len(windows) else end + 1
            for frame in sorted(f for f in pending if f < next_start):
                total, coverage = pending.pop(frame)
                np.save(scratch / f"rgb.{frame:04d}.npy", total / coverage, allow_pickle=False)
class MiniMaxService:
    def __init__(self, device="auto", runtime_factory=MiniMaxRuntime.resolve, release_gpu=None):
        self.device = device
        self.runtime_factory = runtime_factory
        self.release_gpu = release_gpu

    def run(self, request, token):
        token.report_progress(.01, "Checking the Source and Mask sequences")
        source_hashes = _input_hashes(request, token)
        geom = _geometry(request, token)
        if not geom["empty_mask"] and self.device == "cpu":
            raise KyvenError(ErrorCode.PROVIDER_UNAVAILABLE, "MiniMax H3 needs CUDA.",
                             recoverable=True, suggested_action="Start Kyven Server with auto or cuda.")
        runtime = None if geom["empty_mask"] else self.runtime_factory()
        signature = runtime.signature() if runtime else None
        settings = {k: v for k, v in vars(request).items()
                    if k not in ("source_pattern", "mask_pattern", "output_dir")}
        key = _digest([MODEL_ID, settings, geom, source_hashes, request.mask_pattern is not None, signature,
                       [cached_file_sha256(path) for path in (*RECIPE, Path(images.__file__))]])
        root = request.output_dir / key
        folder = _cached_version(root, request, token, RESULT)
        cached = folder is not None
        count = sum(1 for _ in request.windows()) if runtime else 0
        if not cached:
            root.mkdir(parents=True, exist_ok=True)
            version = uuid.uuid4().hex
            with tempfile.TemporaryDirectory(dir=root, prefix=".h3-") as work:
                scratch = Path(work)
                stage = scratch / "final"
                stage.mkdir()
                if runtime:
                    if self.release_gpu is not None:
                        self.release_gpu()
                    _windows(request, geom, runtime, scratch, token)
                token.report_progress(.93, "Compositing only inside the original alpha")
                for frame in range(request.first_frame, request.last_frame + 1):
                    token.raise_if_cancelled()
                    header, channels, alpha = _frame(request, frame)
                    destination = stage / (RESULT % frame)
                    if alpha.any():
                        patch = np.load(scratch / f"rgb.{frame:04d}.npy", allow_pickle=False)
                        images.composite(channels, alpha, patch, geom["processing_roi"], geom["content_size"])
                        images.write_result(destination, header, channels)
                    else:
                        shutil.copyfile(str(request.source_pattern) % frame, destination)
                    images.write_result(stage / (SUPPORT % frame), header, {"A": (alpha > 0).astype(np.float16)})
                hashes = _output_hashes(stage, request, token, RESULT)
                if _input_hashes(request, token) != source_hashes or (runtime and runtime.signature() != signature):
                    raise KyvenError(ErrorCode.INVALID_REQUEST, "MiniMax H3 inputs or weights changed mid-render.")
                index = scratch / "current.json"
                index.write_text(json.dumps({"version": version, "hashes": hashes}), encoding="utf-8")
                token.raise_if_cancelled()
                folder = root / version
                stage.rename(folder)
                replace_with_retry(index, root / "current.json")
        token.report_progress(1, "MiniMax H3 Inpaint ready")
        return {**geom, "model_id": MODEL_ID, "cache_key": key, "cached": cached,
                "first_frame": request.first_frame, "last_frame": request.last_frame,
                "output_count": request.last_frame - request.first_frame + 1, "temporal_windows": count,
                "output_pattern": str(folder / RESULT), "support_pattern": str(folder / SUPPORT)}
