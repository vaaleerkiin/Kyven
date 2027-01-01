"""A contiguous shot and its temporal inference settings."""
from __future__ import annotations

import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

from kyven.errors import ErrorCode, KyvenError

TEMPORAL_WINDOWS = range(9, 1000, 8)  # Both streaming guide and sampler accept up to 1000.
WINDOW_PRESETS = (9, 17, 25, 33, 41, 49, 57, 65, 73, 81, 89, 97, 105, 121, 145, 193, 257)
FRAME_HOLDS = (1, 2, 3, 4, 8)
SHORT_EDGE_LIMIT = 1088


@dataclass(frozen=True)
class TemporalWorkload:
    held_frames: int
    padded_frames: int
    overlap_fraction: float
    windows: int
    frames_per_window: int

    @property
    def frames_per_step(self) -> int:
        return self.windows * self.frames_per_window


def temporal_workload(source_frames: int, hold: int, window: int, percent: int) -> TemporalWorkload:
    """Count RGB-equivalent frame slots across the sampler windows for one denoising step."""
    if source_frames < 1:
        raise ValueError("Last frame precedes first frame.")
    held = 1 + (source_frames - 1) * hold
    padded = max(9, 1 + 8 * ((held - 1 + 7) // 8))
    window_latents = (window - 1) // 8 + 1
    # Streaming guides share at least the first latent position of the next window.
    fraction = max(percent / 100, 1 / window_latents)
    stride = (window_latents - int(window_latents * fraction)) * 8
    windows = 1 + (max(0, padded - window) + stride - 1) // stride
    return TemporalWorkload(held, padded, fraction, windows, min(padded, window))


def working_content(size: tuple[int, int], long_edge: int) -> tuple[int, int]:
    limit = long_edge // 32 * 32
    scale = min(1.0, limit / max(size), SHORT_EDGE_LIMIT / min(size))
    return tuple(max(1, round(axis * scale)) for axis in size)


def _sequence(value: str | Path, suffixes: set[str]) -> Path:
    path = Path(value)
    if (not path.is_absolute() or "%" in str(path.parent)
            or not re.fullmatch(r"[^%]*%(?:0[1-9])?d[^%]*", path.name)
            or path.suffix.lower() not in suffixes):
        raise ValueError(f"Expected an absolute numbered sequence path, got {path}")
    return path


@dataclass(frozen=True)
class AlphaRequest:
    source_suffixes: ClassVar = {".png", ".tif", ".tiff", ".jpg", ".jpeg"}
    mask_suffixes: ClassVar = {".png", ".tif", ".tiff"}
    task_name: ClassVar = "Alpha Gen"
    crop_modes: ClassVar = ("full", "auto", "manual")
    temporal_windows: ClassVar = TEMPORAL_WINDOWS
    window_error: ClassVar[str] = "Choose a temporal window from 9 to 993 in steps of 8"
    source_pattern: Path
    output_dir: Path
    first_frame: int
    last_frame: int
    fps: float = 24.0
    long_edge: int = 1920
    window: int = 57
    seed: int = 42
    crop_mode: str = "full"
    mask_pattern: Path | None = None
    context_padding: int = 128
    overlap_percent: int = 50
    roi: tuple[int, int, int, int] | None = None
    frame_hold: int = 1
    artist_sequence: bool = False

    @classmethod
    def from_payload(cls, payload: dict) -> AlphaRequest:
        try:
            masks = payload.get("mask_pattern")
            request = cls(**{**payload, "source_pattern": _sequence(payload["source_pattern"], cls.source_suffixes),
                             "mask_pattern": _sequence(masks, cls.mask_suffixes) if masks is not None else None,
                             "output_dir": Path(payload["output_dir"])})
            if not request.output_dir.is_absolute():
                raise ValueError("Use an absolute output path")
            if type(request.artist_sequence) is not bool:
                raise ValueError("artist_sequence must be a boolean")
            if request.crop_mode not in cls.crop_modes:
                raise ValueError("Crop mode must be one of " + ", ".join(cls.crop_modes))
            if request.crop_mode == "manual":
                roi = request.roi
                if (not isinstance(roi, (tuple, list)) or len(roi) != 4
                        or any(type(value) is not int for value in roi)
                        or roi[0] >= roi[2] or roi[1] >= roi[3]):
                    raise ValueError("Manual ROI needs four integer bounds with a positive area")
                request = replace(request, roi=tuple(roi))
            if type(request.context_padding) is not int or request.context_padding < 0:
                raise ValueError("Context padding must be a nonnegative number of source pixels")
            for value in (request.first_frame, request.last_frame, request.window, request.long_edge, request.seed):
                if type(value) is not int:
                    raise ValueError("Frame bounds, window, working size and seed must be integers")
            if request.last_frame < request.first_frame:
                raise ValueError("Last frame precedes first frame")
            if type(request.fps) not in (int, float) or not math.isfinite(request.fps) or not 0 < request.fps <= 1000:
                raise ValueError("FPS must be positive and at most 1000")
            if request.window not in cls.temporal_windows:
                raise ValueError(cls.window_error)
            if type(request.frame_hold) is not int or request.frame_hold not in FRAME_HOLDS:
                raise ValueError("Choose a Frame Hold of 1, 2, 3, 4 or 8")
            if type(request.overlap_percent) is not int or request.overlap_percent not in (25, 50):
                raise ValueError("Choose a temporal overlap of 25 or 50 percent")
            if not 64 <= request.long_edge <= 1920 or not 0 <= request.seed < 2**63:
                raise ValueError("Working size must be 64–1920 pixels and seed must be a nonnegative 63-bit integer")
            return request
        except (TypeError, KeyError, ValueError) as exc:
            raise KyvenError(ErrorCode.INVALID_REQUEST, f"Invalid {cls.task_name} request.", str(exc), True,
                             "Check the frame range, sequence path and inference settings.") from exc

    def sources(self, pattern: Path | None = None) -> Iterator[Path]:
        for frame in range(self.first_frame, self.last_frame + 1):
            yield Path(str(pattern or self.source_pattern) % frame)

    def inputs(self) -> Iterator[Path]:
        yield from self.sources()
        if self.crop_mode == "auto" and self.mask_pattern is not None:
            yield from self.sources(self.mask_pattern)

    def temporal_plan(self, percent: int) -> tuple[float, int]:
        """Return the sampler overlap fraction and its evenly spaced window count."""
        plan = temporal_workload(self.last_frame - self.first_frame + 1, self.frame_hold, self.window, percent)
        return plan.overlap_fraction, plan.windows

    def working_sizes(self, size: tuple[int, int]) -> tuple[tuple[int, int], tuple[int, int]]:
        """Fit once to the pixel budget. Grid alignment adds only removable border."""
        width, height = working_content(size, self.long_edge)
        return (width, height), (max(64, (width + 31) // 32 * 32), max(64, (height + 31) // 32 * 32))

    def canvas(self, size: tuple[int, int]) -> tuple[int, int]:
        return self.working_sizes(size)[1]
