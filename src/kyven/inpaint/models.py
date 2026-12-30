"""Host-neutral models for image inpainting jobs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import cached_file_sha256 as file_sha256
from kyven.media import validate_image_file, validate_output_paths
from kyven.segment.models import BoxPrompt, ExecutionProfile

DEFAULT_MASK_GROW = 0
DEFAULT_MASK_THRESHOLD = 0.0


@dataclass(frozen=True, slots=True)
class InpaintRequest:
    source: Path
    mask: Path
    output: Path
    model_mask: Path | None = None
    mask_output: Path | None = None
    patch_output: Path | None = None
    provider_id: str = "lama-2025jan-onnx"
    profile: ExecutionProfile = ExecutionProfile.BALANCED
    crop_mode: str = "auto"
    roi: BoxPrompt | None = None
    context_padding: int = 128
    mask_grow: int = DEFAULT_MASK_GROW
    edge_color_match: float = 0.0
    edge_softness: float = 0.0
    mask_threshold: float = DEFAULT_MASK_THRESHOLD
    invert_mask: bool = False
    mask_channel: str = "luminance"
    processing_size: int = 0
    preprocess_mask: bool = True
    quality_mode: str = "standard"
    refinement_steps: int = 15
    refinement_strength: float = 1.0
    refinement_scales: int = 3

    def validate(self) -> None:
        validate_output_paths(
            (self.source, self.mask, self.model_mask),
            (self.output, self.mask_output, self.patch_output),
        )
        for label, path in (("Source", self.source), ("Mask", self.mask)):
            validate_image_file(path, label)
        if self.model_mask is not None:
            validate_image_file(self.model_mask, "Model mask")
        if self.crop_mode not in {"auto", "manual", "full"}:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Inpaint crop mode must be auto, manual, or full.")
        if self.crop_mode == "manual" and self.roi is None:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Manual inpaint crop mode requires an ROI.")
        if self.context_padding < 0:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Padding cannot be negative.")
        if not -128 <= self.mask_grow <= 128:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Model mask grow must be between -128 and 128 pixels.")
        if not 0.0 <= self.mask_threshold <= 1.0:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Mask threshold must be between 0 and 1.")
        if not 0.0 <= self.edge_color_match <= 1.0:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Edge color match must be between 0 and 1.")
        if not 0.0 <= self.edge_softness <= 32.0:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Result edge softness must be between 0 and 32 pixels.")
        if self.mask_channel not in {"luminance", "alpha"}:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Mask channel must be luminance or alpha.")
        if self.processing_size and self.processing_size < 128:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Processing size must be zero or at least 128 pixels.")
        if self.quality_mode not in {"standard", "refined"}:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Inpaint quality mode must be standard or refined.")
        if not 1 <= self.refinement_steps <= 30:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Refinement steps must be between 1 and 30.")
        if not 0.1 <= self.refinement_strength <= 2.0:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Refinement strength must be between 0.1 and 2.0.")
        if not 2 <= self.refinement_scales <= 4:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Refinement scales must be between 2 and 4.")

    def canonical(self) -> dict[str, Any]:
        return {
            "provider_id": self.provider_id,
            "profile": self.profile.value,
            "crop_mode": self.crop_mode,
            "roi": self.roi.canonical() if self.roi else None,
            "context_padding": self.context_padding,
            "mask_grow": self.mask_grow,
            "edge_color_match": self.edge_color_match,
            "edge_softness": self.edge_softness,
            "mask_threshold": self.mask_threshold,
            "invert_mask": self.invert_mask,
            "mask_channel": self.mask_channel,
            "processing_size": self.processing_size,
            "preprocess_mask": self.preprocess_mask,
            "quality_mode": self.quality_mode,
            "refinement_steps": self.refinement_steps,
            "refinement_strength": self.refinement_strength,
            "refinement_scales": self.refinement_scales,
        }

    def cache_key(self, provider_version: str, model_checksum: str) -> str:
        payload = {
            "source_sha256": file_sha256(self.source),
            "mask_sha256": file_sha256(self.mask),
            "model_mask_sha256": file_sha256(self.model_mask) if self.model_mask else None,
            "request": self.canonical(),
            "provider_version": provider_version,
            "model_checksum": model_checksum,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class InpaintCapabilities:
    provider_id: str
    display_name: str
    provider_version: str
    model_checksum: str
    license_name: str
    license_url: str
    supports_cpu: bool
    minimum_vram_mb: int | None


@dataclass(slots=True)
class InpaintPrediction:
    rgb: NDArray[np.uint8]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class InpaintResult:
    output: Path
    mask_output: Path | None
    patch_output: Path | None
    cache_key: str
    metadata: dict[str, Any]
