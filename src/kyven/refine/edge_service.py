"""One-frame Smart Edge Extend jobs for the local server and CLI."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from kyven.cache_layout import local_input
from kyven.cache_manifest import read_valid_manifest, staged_result
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import cached_file_sha256
from kyven.ltx_clean_plate.images import color, mask_frame, read_exr, write_result
from kyven.media import validate_output_paths
from kyven.refine.edge_vectors import VectorWindow, read_edge_exr
from kyven.refine.providers.background_matting import MODEL_ID
from kyven.segment.providers.registry import ProviderRegistry


@dataclass(frozen=True, slots=True)
class EdgeRequest:
    source: Path
    output: Path
    mask: Path | None = None
    background: Path | None = None
    radius: int = 12
    ai_assist: bool = True
    temporal: VectorWindow | None = None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> EdgeRequest:
        try:
            request = cls(
                Path(payload["source"]),
                Path(payload["output"]),
                Path(payload["mask"]) if payload.get("mask") else None,
                Path(payload["background"]) if payload.get("background") else None,
                payload.get("radius", 12),
                payload.get("ai_assist", True),
                VectorWindow.parse(payload["temporal"]) if "temporal" in payload else None,
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise KyvenError(
                ErrorCode.INVALID_REQUEST, "Invalid Edge Extend paths.", str(exc)
            ) from exc
        if any(not p.is_absolute() for p in (*request.inputs(), request.output)):
            raise KyvenError(
                ErrorCode.INVALID_REQUEST, "Edge Extend server paths must be absolute."
            )
        request.validate()
        return request

    def inputs(self) -> tuple[Path, ...]:
        paths = [path for path in (self.source, self.mask, self.background) if path is not None]
        if self.temporal:
            paths.extend(self.temporal.inputs())
        return tuple(dict.fromkeys(paths))

    def validate(self) -> None:
        if self.temporal:
            self.temporal.validate(self.source)
            if self.mask or self.background:
                raise KyvenError(
                    ErrorCode.INVALID_REQUEST, "Temporal input requires packed Source RGBA."
                )
        if (
            type(self.radius) is not int
            or not 0 <= self.radius <= 256
            or type(self.ai_assist) is not bool
        ):
            raise KyvenError(
                ErrorCode.INVALID_REQUEST,
                "Use a whole radius of 0–256 px and a boolean AI setting.",
            )
        for path in (self.source, self.background, self.output):
            if path and path.suffix.lower() != ".exr":
                raise KyvenError(
                    ErrorCode.INVALID_REQUEST, "Source, CleanPlate and output must use linear EXR."
                )
        for path in self.inputs():
            if not path.is_file():
                raise KyvenError(ErrorCode.INVALID_REQUEST, f"Missing Edge Extend input: {path}")
        validate_output_paths(self.inputs(), (self.output,))

    def cache_key(self, model: str) -> str:
        data = {
            "algorithm": "smart-edge-1",
            "model": model,
            "radius": self.radius,
            "source": cached_file_sha256(self.source),
            "background": cached_file_sha256(self.background) if self.background else None,
            "alpha": cached_file_sha256(self.mask) if self.mask else None,
        }
        if self.temporal:
            data.update(algorithm="smart-edge-vectors-3", temporal=self.temporal.identity())
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _read_inputs(request: EdgeRequest) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray | None]:
    try:
        if request.temporal:
            header, channels = read_edge_exr(request.source)
        else:
            with local_input(request.source) as source:
                header, channels = read_exr(source)
        rgb = np.stack(color(channels), axis=-1, dtype=np.float32)
        if request.mask is not None:
            with local_input(request.mask) as path:
                alpha = mask_frame(path, header, channels)
        else:
            if "A" not in channels:
                raise ValueError("Supply the LTX alpha or an RGBA Source.")
            alpha = channels["A"].astype(np.float32)
        background = None
        if request.background is not None:
            with local_input(request.background) as path:
                other, bg = read_exr(path)
            if (
                not np.array_equal(other["dataWindow"], header["dataWindow"])
                or other["pixelAspectRatio"] != header["pixelAspectRatio"]
            ):
                raise ValueError(
                    "CleanPlate and Source must have matching windows and pixel aspect."
                )
            background = np.stack(color(bg), axis=-1, dtype=np.float32)
        for values in (rgb, alpha, background):
            if values is not None and not np.isfinite(values).all():
                raise ValueError("The inputs contain non-finite pixels.")
        return header, rgb, alpha, background
    except ImportError as exc:
        raise KyvenError(
            ErrorCode.DEPENDENCY_MISSING, "Install the Kyven OpenEXR runtime."
        ) from exc
    except (KeyError, ValueError, OSError, RuntimeError) as exc:
        raise KyvenError(
            ErrorCode.INVALID_REQUEST,
            f"Invalid Smart Edge Extend inputs. {exc}",
            str(exc),
            True,
            "Check the full-frame RGB and Alpha inputs, then refresh frames."
            if request.temporal
            else "Check the full-frame Source, Alpha and aligned CleanPlate, then refresh frames.",
        ) from exc


class EdgeService:
    def __init__(self, registry: ProviderRegistry) -> None:
        self.registry = registry

    def run(
        self, request: EdgeRequest, cancellation: CancellationToken | None = None
    ) -> dict[str, Any]:
        from kyven.refine.edge_extend import extend_rgb

        token = cancellation or CancellationToken()
        token.raise_if_cancelled()
        request.validate()
        assisted = request.ai_assist and request.background is not None
        model = ""
        if assisted:
            caps = self.registry.capabilities(MODEL_ID)
            model = f"{caps.provider_id}/{caps.provider_version}/{caps.model_checksum}"
        key = request.cache_key(model)
        output = request.output
        result = {"output": str(output), "cache_key": key}
        cached = read_valid_manifest(
            output, key, (output,), check_cancelled=token.raise_if_cancelled
        )
        if cached is not None:
            token.report_progress(1, "Reused Smart Edge Extend")
            return {**result, "metadata": {**cached["metadata"], "cache_hit": True}}
        token.report_progress(0.1, "Reading linear plates and matte")
        header, rgb, alpha, bg = _read_inputs(request)
        token.raise_if_cancelled()
        prior = None
        metadata = {
            "cache_hit": False,
            "radius": request.radius,
            "device": "cpu",
            "method": "linear" if bg is not None else "propagate",
        }
        if assisted and np.any((alpha > 0) & (alpha < 1)):
            token.report_progress(0.25, "Estimating foreground colour with BackgroundMattingV2")
            provider = self.registry.activate(MODEL_ID)
            prior = provider.predict(rgb, bg, token)
            metadata.update(method=MODEL_ID, device=provider.device)
        core = None
        if request.temporal:
            from kyven.refine.edge_vectors import solve

            straight, core = solve(request.temporal, request.radius, header, rgb, alpha, token)
            metadata["method"] = "vectors" if len(request.temporal.frames) > 1 else "spatial"
        else:
            token.report_progress(0.6, "Recovering edge colour and extending straight RGB")
            straight = extend_rgb(
                rgb, alpha, request.radius, token, background=bg, prediction=prior
            )
        if not np.isfinite(straight).all():
            raise KyvenError(
                ErrorCode.INFERENCE_FAILED, "Non-finite edge colours. Check Source exposure."
            )
        token.raise_if_cancelled()
        token.report_progress(0.9, "Writing straight RGBA")
        channels = {c: np.ascontiguousarray(straight[..., i]) for i, c in enumerate("RGB")}
        channels["A"] = np.ascontiguousarray(alpha)
        if core is not None:
            channels["kyvenCore.A"] = core
        with staged_result(
            output, key, metadata, (output,), check_cancelled=token.raise_if_cancelled
        ) as files:
            write_result(files[output], header, channels)
        token.report_progress(1, "Smart Edge Extend complete")
        return {**result, "metadata": metadata}
