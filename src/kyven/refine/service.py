"""Refinement service with trimap generation, ROI reconstruction, and atomic output."""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

from kyven.cache_layout import local_input, scratch_root
from kyven.cache_manifest import read_valid_manifest, staged_result
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.refine.models import RefineRequest, RefineResult
from kyven.refine.regions import full_region, refine_region
from kyven.refine.trimap import generate_trimap, normalize_trimap
from kyven.segment.output import write_mask_png_atomic
from kyven.segment.providers.registry import ProviderRegistry


class RefineService:
    def __init__(self, registry: ProviderRegistry) -> None:
        self._registry = registry

    def run(
        self,
        request: RefineRequest,
        cancellation: CancellationToken | None = None,
    ) -> RefineResult:
        request.validate()
        token = cancellation or CancellationToken()
        token.raise_if_cancelled()
        capabilities = self._registry.capabilities(request.provider_id)
        cache_key = request.cache_key(
            capabilities.provider_version,
            capabilities.model_checksum,
        )
        cached = read_valid_manifest(
            request.output,
            cache_key,
            (request.output, request.trimap_output),
            check_cancelled=token.raise_if_cancelled,
        )
        if cached is not None:
            metadata = dict(cached.get("metadata") or {})
            metadata["cache_hit"] = True
            token.report_progress(1.0, "Reused cached refinement")
            return RefineResult(
                output=request.output,
                trimap_output=request.trimap_output,
                cache_key=cache_key,
                metadata=metadata,
            )
        token.report_progress(0.03, "Reading Source and mask")
        with local_input(request.source) as source_file_path, local_input(request.mask) as mask_file_path:
            with Image.open(source_file_path) as source_file, Image.open(mask_file_path) as mask_file:
                source = source_file.convert("RGB")
                mask = mask_file.convert("L")
                # Nuke snapshots carry prepared guidance in RGB and original coarse alpha
                # separately, so guidance preparation never alters pixels outside the model ROI.
                coarse_alpha = mask_file.getchannel("A") if "A" in mask_file.getbands() else mask.copy()
            if source.size != mask.size:
                raise KyvenError(
                    code=ErrorCode.INVALID_REQUEST,
                    message="Source and mask/trimap dimensions must match.",
                )
            full_mask_pixels = np.asarray(mask)
            full_trimap = (
                generate_trimap(
                    full_mask_pixels,
                    request.foreground_radius,
                    request.background_radius,
                )
                if request.generate_trimap
                else normalize_trimap(full_mask_pixels)
            )
            effective_crop_mode = (
                "manual"
                if request.crop_mode == "full" and request.roi is not None
                else request.crop_mode
            )
            region = refine_region(full_trimap, effective_crop_mode, request.roi, request.context_padding)
            crop_box = (region.x0, region.y0, region.x1, region.y1)
            source_crop = source.crop(crop_box)
            trimap_pixels = full_trimap[crop_box[1] : crop_box[3], crop_box[0] : crop_box[2]]
            token.report_progress(0.10, "Prepared ViTMatte trimap")
            trimap_output = request.trimap_output
            token.report_progress(0.15, "Preparing refinement inputs")
            with tempfile.TemporaryDirectory(prefix="kyven-refine-", dir=scratch_root(request.output)) as directory:
                root = Path(directory)
                source_path = source_file_path
                trimap_path = root / "trimap.png"
                if region != full_region(source.width, source.height):
                    source_path = root / "source.png"
                    source_crop.save(source_path)
                Image.fromarray(trimap_pixels, mode="L").save(trimap_path)
                prepared = replace(
                    request,
                    source=source_path,
                    mask=trimap_path,
                    crop_mode="full",
                    roi=None,
                )
                prediction = self._registry.activate(request.provider_id).predict(prepared, token)
        token.raise_if_cancelled()
        token.report_progress(0.93, "Writing refined alpha")
        refined = np.asarray(prediction.alpha, dtype=np.float32)
        expected = (source_crop.height, source_crop.width)
        if refined.shape != expected:
            raise KyvenError(
                code=ErrorCode.INFERENCE_FAILED,
                message="The refinement provider returned an invalid alpha size.",
                technical_detail=f"Expected {expected}, received {refined.shape}.",
            )
        if not np.isfinite(refined).all():
            raise KyvenError(ErrorCode.INFERENCE_FAILED,
                             "The refinement provider returned nonfinite alpha values.")
        full = np.asarray(coarse_alpha, dtype=np.float32) / 255.0
        full[region.y0 : region.y1, region.x0 : region.x1] = refined
        metadata = dict(prediction.metadata)
        metadata["trimap"] = {
            "generated": request.generate_trimap,
            "foreground_radius": request.foreground_radius,
            "background_radius": request.background_radius,
        }
        metadata["crop_mode"] = effective_crop_mode
        metadata["context_padding"] = request.context_padding
        metadata["processing_roi"] = region.metadata()
        metadata["cache_hit"] = False
        with staged_result(request.output, cache_key, metadata, (request.output, trimap_output),
                           check_cancelled=token.raise_if_cancelled) as files:
            if trimap_output is not None:
                guidance = np.zeros_like(full_trimap)
                guidance[region.y0 : region.y1, region.x0 : region.x1] = trimap_pixels
                write_mask_png_atomic(files[trimap_output], guidance)
            write_mask_png_atomic(files[request.output], full)
        token.report_progress(1.0, "Refinement complete")
        return RefineResult(
            output=request.output,
            trimap_output=trimap_output,
            cache_key=cache_key,
            metadata=metadata,
        )
