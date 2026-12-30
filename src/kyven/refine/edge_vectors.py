"""Bounded neighbour window and vector channel conventions for Smart Edge Extend."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from kyven.cache_layout import local_input
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import cached_file_sha256
from kyven.ltx_clean_plate.images import color, read_exr


@dataclass(frozen=True)
class VectorWindow:
    # Each entry is (straight plate with supplied A, raw vector pass) in time order.
    frames: tuple[tuple[Path, Path], ...]
    center: int
    strength: float
    preserve_core: float
    inner_band: int

    @classmethod
    def parse(cls, obj: dict[str, Any]) -> VectorWindow:
        if (
            not isinstance(obj, dict)
            or not isinstance(obj.get("frames"), list)
            or len(obj["frames"]) > 9
            or any(not isinstance(pair, list) or len(pair) != 2 for pair in obj["frames"])
        ):
            raise ValueError("Invalid temporal window")
        frames = tuple((Path(src), Path(uv)) for src, uv in obj["frames"])
        return cls(frames, obj["center"], obj["strength"], obj["preserve_core"], obj["inner_band"])

    def validate(self, source: Path) -> None:
        if (
            type(self.center) is not int
            or type(self.inner_band) is not int
            or type(self.strength) not in (int, float)
            or type(self.preserve_core) not in (int, float)
            or not 0 <= self.inner_band <= 24
            or not 0 <= self.strength <= 1
            or not 0.9 <= self.preserve_core <= 1
            or not 0 <= self.center <= 4
            or len(self.frames) - self.center > 5
            or (not self.frames and self.center != 0)
            or (
                self.frames
                and (self.center >= len(self.frames) or self.frames[self.center][0] != source)
            )
            or any(p.suffix.lower() != ".exr" for p in self.inputs())
        ):
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Invalid temporal window or core settings.")

    def inputs(self) -> tuple[Path, ...]:
        return tuple(path for pair in self.frames for path in pair)

    def identity(self) -> dict:
        return {
            "center": self.center,
            "strength": self.strength,
            "preserve_core": self.preserve_core,
            "inner_band": self.inner_band,
            "files": [cached_file_sha256(p) for p in self.inputs()],
        }


def flow(channels: dict[str, np.ndarray], direction: int, roi: tuple) -> np.ndarray:
    """Convert native motion or the existing WAFT gizmo's pull vectors to array dx,dy."""
    prefix = "smartvector_f01_v01."
    try:
        if prefix + "n_u" in channels:
            # The gizmo negates X on both pairs. TimeOffset +1 feeds n, -1 feeds p.
            layer = prefix + ("p_" if direction == 1 else "n_")
            u, v = -channels[layer + "u"][roi], channels[layer + "v"][roi]
        else:
            layer = "forward." if direction == 1 else "backward."
            u, v = channels[layer + "u"][roi], -channels[layer + "v"][roi]
    except KeyError as exc:
        raise ValueError(
            "Vectors requires both WAFT Smart Vectors or forward/backward motion."
        ) from exc
    xy = np.stack((u, v), axis=-1, dtype=np.float32)
    if not np.isfinite(xy).all():
        raise ValueError("Non-finite motion vectors.")
    return xy


def read_edge_exr(path: Path, reference: dict | None = None) -> tuple[dict, dict]:
    """Align Nuke's changing EXR data windows in absolute pixels, without resampling."""
    with local_input(path) as local:
        header, planes = read_exr(local, allow_data_window=True)
    if reference is not None and (
        not np.array_equal(header["displayWindow"], reference["displayWindow"])
        or header["pixelAspectRatio"] != reference["pixelAspectRatio"]
    ):
        raise ValueError(f"{path.name} has a different display format or pixel aspect.")

    # Keep the current frame's overscan. For a cropped matte, leave enough
    # canvas to extend straight RGB into the rest of the display window.
    lo, hi = header["dataWindow"]
    if reference is None:
        start, end = header["displayWindow"]
        target = (np.minimum(lo, start), np.maximum(hi, end))
    else:
        target = reference["dataWindow"]
    if np.array_equal(header["dataWindow"], target):
        return header, planes

    # OpenEXR coordinates are top-left and both window endpoints are inclusive.
    # Missing pixels represent transparent black or unavailable WAFT vectors.
    x, y = map(int, target[0])
    w, h = int(target[1][0]) - x + 1, int(target[1][1]) - y + 1
    dx, dy = int(lo[0]) - x, int(lo[1]) - y
    x0, y0 = max(0, dx), max(0, dy)
    x1, y1 = min(w, int(hi[0]) - x + 1), min(h, int(hi[1]) - y + 1)
    for key, pixels in planes.items():
        canvas = np.zeros((h, w), pixels.dtype)
        if x1 > x0 and y1 > y0:
            canvas[y0:y1, x0:x1] = pixels[y0 - dy : y1 - dy, x0 - dx : x1 - dx]
        planes[key] = canvas
    header["dataWindow"] = target
    return header, planes


def _bounds(mattes: list[np.ndarray], radius: int) -> tuple[slice, slice]:
    """Crop work arrays only. Leave very faint, isolated matte noise on the original plate."""
    h, w = mattes[0].shape
    active = np.zeros((h, w), bool)
    for a in mattes:
        active |= a >= 0.005
    rows = np.flatnonzero(active.any(axis=1))
    cols = np.flatnonzero(active.any(axis=0))
    if not len(rows):
        return slice(None), slice(None)
    pad = max(64, radius + 16)
    return (
        slice(max(0, rows[0] - pad), min(h, rows[-1] + 1 + pad)),
        slice(max(0, cols[0] - pad), min(w, cols[-1] + 1 + pad)),
    )


def solve(
    window: VectorWindow,
    radius: int,
    header: dict,
    rgb: np.ndarray,
    a: np.ndarray,
    token: CancellationToken,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct one frame with at most four neighbours on each side."""
    try:
        from kyven.refine.temporal_edge import Settings, prepare, recover, repair

        first = -window.center
        last = len(window.frames) - 1 + first
        cfg = Settings(
            radius, max(0, -first, last), window.strength, window.preserve_core, window.inner_band
        )
        images = {0: (rgb, a)}
        for i, (src, _) in enumerate(window.frames, first):
            token.raise_if_cancelled()
            if i:
                _, channels = read_edge_exr(src, header)
                paint = np.stack(color(channels), axis=-1, dtype=np.float32)
                matte = channels["A"].astype(np.float32)
                if not np.isfinite(paint).all() or not np.isfinite(matte).all():
                    raise ValueError("Non-finite neighbour plate or matte.")
                images[i] = (paint, matte)
                del channels
        roi = _bounds([m for _, m in images.values()], radius)
        frames = {}
        for i in list(images):
            token.raise_if_cancelled()
            plate, matte = images.pop(i)
            # Filtering can overshoot 0..1. Bound only the solver weights, never output A.
            frames[i] = prepare(plate[roi].copy(), np.clip(matte[roi], 0, 1), cfg, token)
        token.report_progress(0.5, "Checking forward and backward vectors")
        flows, validity = {}, {}
        previous = None
        for i, (_, path) in enumerate(window.frames, first):
            token.raise_if_cancelled()
            _, channels = read_edge_exr(path, header)
            backward, forward = (flow(channels, d, roi) for d in (-1, 1))
            del channels
            # WAFT clears both vector pairs outside the animated ROI. Never let
            # a repaired field pull colours across that boundary.
            validity[i] = np.any((forward != 0) | (backward != 0), axis=-1).astype(np.float32)
            if previous is not None:
                flows[i - 1, i] = repair(frames[i - 1], frames[i], previous, backward)
                flows[i, i - 1] = repair(frames[i], frames[i - 1], backward, previous)
            previous = forward
        token.report_progress(0.75, "Sampling clean foreground and extending RGB")
        estimate, _ = recover(0, frames, flows, cfg, token, validity or None)
        result = np.where(a[..., None] > 0, rgb, 0)
        result[roi] = estimate
        core = (a > 0).astype(np.float32)
        core[roi] = frames[0].core
        return result, core
    except ImportError as exc:
        raise KyvenError(
            ErrorCode.DEPENDENCY_MISSING, "Install the Kyven OpenCV and EXR runtime.", str(exc)
        ) from exc
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        raise KyvenError(
            ErrorCode.INVALID_REQUEST,
            f"Could not recover vector edges. {exc}",
            str(exc),
            True,
            "Check the sequence, vector channels and frame dimensions, then refresh frames.",
        ) from exc
