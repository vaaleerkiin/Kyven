"""ROI-aware inpainting with source-safe masked compositing."""

from __future__ import annotations

import os
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image, ImageFilter

from kyven.atomic_io import replace_with_retry
from kyven.cache_manifest import read_valid_manifest, write_manifest_atomic
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.inpaint.masks import expand_binary_mask, mask_filter_size, prepare_inpaint_masks
from kyven.inpaint.models import InpaintRequest, InpaintResult
from kyven.segment.output import write_mask_png_atomic
from kyven.segment.providers.registry import ProviderRegistry
from kyven.segment.roi import ResolvedRegion, resolve_region

if TYPE_CHECKING:
    from kyven.generative_fill.models import EnhancePromptRequest


def _write_rgb_atomic(path: Path, pixels: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        descriptor, name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=path.suffix, dir=path.parent)
        os.close(descriptor)
        temporary = Path(name)
        image = Image.fromarray(np.asarray(pixels, dtype=np.uint8))
        image.save(temporary)
        replace_with_retry(temporary, path)
    except Exception as exc:
        if temporary:
            temporary.unlink(missing_ok=True)
        raise KyvenError(ErrorCode.OUTPUT_FAILED, f"Could not write inpaint output: {path}", technical_detail=str(exc)) from exc


def _write_empty_result(
    request: InpaintRequest,
    source: np.ndarray,
    mask: np.ndarray,
    lab_output: Path | None,
    cache_key: str,
) -> InpaintResult:
    if request.patch_output is not None:
        patch = source
        if lab_output is not None:
            # With no generated pixels, the native compositor must see zero coverage.
            patch = np.concatenate((source, np.zeros_like(mask)[..., None]), axis=-1)
            _write_rgb_atomic(lab_output, patch)
        _write_rgb_atomic(request.patch_output, patch)
    if request.mask_output is not None:
        write_mask_png_atomic(request.mask_output, np.zeros_like(mask))
    _write_rgb_atomic(request.output, source)
    return InpaintResult(
        request.output, request.mask_output, request.patch_output, cache_key, {"empty_mask": True},
    )


def _auto_region(mask: np.ndarray, padding: int) -> ResolvedRegion | None:
    ys, xs = np.nonzero(mask >= 128)
    if not len(xs):
        return None
    height, width = mask.shape
    return ResolvedRegion(
        max(0, int(xs.min()) - padding),
        max(0, int(ys.min()) - padding),
        min(width, int(xs.max()) + 1 + padding),
        min(height, int(ys.max()) + 1 + padding),
        width,
        height,
    )


def _match_patch_color(
    predicted: np.ndarray,
    original: np.ndarray,
    inference_mask: np.ndarray,
    strength: float,
    match_boundary: bool = False,
) -> tuple[np.ndarray, list[float]]:
    """Remove a local RGB offset measured in the clean ring around the generated area."""

    if strength <= 0:
        return predicted, [0.0, 0.0, 0.0]
    mask_image = Image.fromarray(inference_mask, mode="L")
    ring_radius = 16
    expanded = np.asarray(
        mask_image.filter(ImageFilter.MaxFilter(mask_filter_size(ring_radius))),
        dtype=np.uint8,
    )
    ring = (expanded >= 128) & (inference_mask < 128)
    if int(np.count_nonzero(ring)) < 32:
        return predicted, [0.0, 0.0, 0.0]
    differences = original[ring].astype(np.float32) - predicted[ring].astype(np.float32)
    offset = np.median(differences, axis=0)
    if match_boundary and float(np.max(np.abs(offset))) < 0.5:
        eroded = np.asarray(
            mask_image.filter(ImageFilter.MinFilter(mask_filter_size(ring_radius))),
            dtype=np.uint8,
        )
        inner_ring = (inference_mask >= 128) & (eroded < 128)
        if int(np.count_nonzero(inner_ring)) >= 32:
            outer_color = np.median(original[ring].astype(np.float32), axis=0)
            inner_color = np.median(predicted[inner_ring].astype(np.float32), axis=0)
            offset = outer_color - inner_color
    offset = np.clip(offset, -32.0, 32.0) * float(strength)
    matched = np.clip(predicted.astype(np.float32) + offset, 0, 255).astype(np.uint8)
    return matched, [round(float(value), 3) for value in offset]


def _inward_feather_alpha(mask: np.ndarray, radius: float) -> np.ndarray:
    """Feather inward while keeping Source on the mask boundary.

    Clipping a Gaussian to the binary mask leaves the first inside pixel about
    half opaque. Any model/source colour difference then becomes a bright or
    dark outline. Insetting before the blur moves the transition fully inside
    the generated region and anchors the visible boundary to Source.
    """

    binary = (np.asarray(mask, dtype=np.uint8) >= 128).astype(np.float32)
    if radius <= 0:
        return binary[..., None]
    inset = max(1, round(radius / 2.0))
    protected = np.asarray(
        Image.fromarray((binary * 255).astype(np.uint8), mode="L").filter(
            ImageFilter.MinFilter(mask_filter_size(inset))
        ),
        dtype=np.uint8,
    )
    blurred = np.asarray(
        Image.fromarray(protected, mode="L").filter(
            ImageFilter.GaussianBlur(radius=max(0.5, radius / 4.0))
        ),
        dtype=np.float32,
    ) / 255.0
    inward = blurred * binary
    return inward[..., None]


class InpaintService:
    def __init__(self, registry: ProviderRegistry) -> None:
        self._registry = registry

    def enhance_prompt(self, request: EnhancePromptRequest,
                       cancellation: CancellationToken) -> dict[str, Any]:
        """Use the same scheduled provider as Generative Fill, without loading it in the host."""
        cancellation.raise_if_cancelled()
        return self._registry.activate(request.provider_id).enhance(request, cancellation)

    def run(self, request: InpaintRequest, cancellation: CancellationToken | None = None) -> InpaintResult:
        request.validate()
        token = cancellation or CancellationToken()
        token.raise_if_cancelled()
        token.report_progress(0.03, "Reading Source and mask")
        with Image.open(request.source) as source_file, Image.open(request.mask) as mask_file:
            source = source_file.convert("RGB")
            if request.mask_channel == "alpha" and "A" in mask_file.getbands():
                mask = mask_file.getchannel("A")
            else:
                mask = mask_file.convert("L")
        if source.size != mask.size:
            raise KyvenError(ErrorCode.INVALID_REQUEST, "Source and inpaint mask dimensions must match.")
        source_pixels = np.asarray(source, dtype=np.uint8)
        mask_pixels = np.asarray(mask, dtype=np.uint8)
        strict_mask = bool(getattr(request, "preserve_input_mask", False))
        native_post = strict_mask and request.fill.native_postprocess
        lab_output = request.lab_output if native_post else None
        if request.model_mask is not None:
            with Image.open(request.model_mask) as model_mask_file:
                model_mask = model_mask_file.convert("L")
            if model_mask.size != source.size:
                raise KyvenError(
                    ErrorCode.INVALID_REQUEST,
                    "Source and exported model mask dimensions must match.",
                )
            inference_full = np.where(
                np.asarray(model_mask, dtype=np.uint8) >= 128,
                255,
                0,
            ).astype(np.uint8)
            merge_full = (
                inference_full.copy()
                if request.preprocess_mask
                else mask_pixels.copy()
            )
        else:
            inference_full, merge_full = prepare_inpaint_masks(
                mask_pixels,
                preprocess=True if native_post else request.preprocess_mask,
                invert=request.invert_mask,
                threshold=0 if native_post else request.mask_threshold,
                model_grow=0 if native_post else request.mask_grow,
            )
            if request.preprocess_mask:
                merge_full = inference_full.copy()
        if strict_mask:
            # Generative Fill may grow the inference mask to improve context,
            # but the artist's mask remains the only permission to change RGB.
            interpreted = 255 - mask_pixels if request.invert_mask else mask_pixels.copy()
            cutoff = 0 if native_post else round(request.mask_threshold * 255.0)
            merge_full = np.where(interpreted >= max(1, cutoff), interpreted, 0).astype(np.uint8)
            if request.fill.blend_margin and not request.fill.native_postprocess:
                # Explicit opt-in: give a tight subject matte a clean transition
                # zone outside its silhouette. Zero keeps exact artist alpha.
                merge_full = expand_binary_mask(merge_full, request.fill.blend_margin)
            if not request.fill.native_postprocess:
                inference_full = np.maximum(
                    inference_full, np.where(merge_full > 0, 255, 0).astype(np.uint8))
            if request.fill.mask_overlap and not request.fill.native_postprocess:
                # Generate beyond the permission edge so the model's transition
                # and VAE fringe do not land on the final compositing boundary.
                inference_full = expand_binary_mask(inference_full, request.fill.mask_overlap)
        if not np.any(inference_full):
            token.raise_if_cancelled()
            result = _write_empty_result(request, source_pixels, mask_pixels, lab_output, "empty-mask")
            token.report_progress(1.0, "Mask is empty; Source copied unchanged")
            return result

        if request.crop_mode == "manual":
            region = resolve_region(request.roi, source.width, source.height)  # type: ignore[arg-type]
        elif request.crop_mode == "full":
            region = ResolvedRegion(0, 0, source.width, source.height, source.width, source.height)
        else:
            mask_coverage = np.maximum(
                inference_full,
                np.where(merge_full > 0, 255, 0).astype(np.uint8),
            )
            region = _auto_region(
                mask_coverage,
                request.context_padding,
            )
            assert region is not None
        crop_box = (region.x0, region.y0, region.x1, region.y1)
        source_crop = source.crop(crop_box)
        if request.model_mask is not None or strict_mask:
            inference_mask = inference_full[region.y0 : region.y1, region.x0 : region.x1]
            merge_crop_pixels = merge_full[region.y0 : region.y1, region.x0 : region.x1]
        else:
            raw_crop = np.asarray(Image.fromarray(mask_pixels, mode="L").crop(crop_box))
            inference_mask, merge_crop_pixels = prepare_inpaint_masks(
                raw_crop,
                preprocess=True if native_post else request.preprocess_mask,
                invert=request.invert_mask,
                threshold=0 if native_post else request.mask_threshold,
                model_grow=0 if native_post else request.mask_grow,
            )
            if request.preprocess_mask:
                merge_crop_pixels = inference_mask.copy()
        if not np.any(inference_mask):
            token.raise_if_cancelled()
            result = _write_empty_result(request, source_pixels, mask_pixels, lab_output, "empty-roi-mask")
            token.report_progress(1.0, "Mask is empty inside the ROI; Source copied unchanged")
            return result

        provider = self._registry.activate(request.provider_id)
        capabilities = provider.capabilities
        required_outputs = (request.output, request.mask_output, request.patch_output, lab_output)
        cache_key = request.cache_key(capabilities.provider_version, capabilities.model_checksum)
        cached = read_valid_manifest(
            request.output,
            cache_key,
            required_outputs,
        )
        if cached is not None:
            metadata = dict(cached.get("metadata") or {})
            metadata["cache_hit"] = True
            token.report_progress(1.0, "Reused cached inpaint result")
            return InpaintResult(
                request.output,
                request.mask_output,
                request.patch_output,
                cache_key,
                metadata,
            )
        if request.quality_mode == "refined" and capabilities.provider_id != "big-lama-native":
            raise KyvenError(
                ErrorCode.INVALID_REQUEST,
                "Big-LaMa Refined requires the Big-LaMa Native model.",
                suggested_action="Select Big-LaMa Native or switch Quality Mode to Standard.",
            )
        token.report_progress(0.12, "Preparing inpaint crop")
        with tempfile.TemporaryDirectory(prefix="kyven-inpaint-") as directory:
            root = Path(directory)
            crop_source_path = root / "source.png"
            crop_mask_path = root / "mask.png"
            source_crop.save(crop_source_path)
            Image.fromarray(inference_mask, mode="L").save(crop_mask_path)
            prediction = provider.predict(
                replace(request, source=crop_source_path, mask=crop_mask_path, roi=None, crop_mode="full"),
                token,
            )
        predicted = np.asarray(prediction.rgb)
        token.raise_if_cancelled()
        expected = (region.height, region.width, 3)
        if predicted.shape != expected:
            raise KyvenError(ErrorCode.INFERENCE_FAILED, "The inpaint provider returned an invalid image size.", technical_detail=f"Expected {expected}, received {predicted.shape}.")
        if not np.isfinite(predicted).all():
            raise KyvenError(ErrorCode.INFERENCE_FAILED,
                             "The inpaint provider returned nonfinite RGB values.")
        predicted = np.clip(predicted, 0, 255).astype(np.uint8)

        original_crop = source_pixels[region.y0 : region.y1, region.x0 : region.x1]
        raw_prediction = predicted.copy() if native_post else None
        color_matching = {}
        seamless = {"applied": False}
        if native_post:
            from kyven.generative_fill.lab import match_lab_context
            predicted, color_matching = match_lab_context(predicted, original_crop, inference_mask)
            color_matching.update(mode="lab", strength=1.0)
        elif strict_mask:
            from kyven.generative_fill.color_match import match_context
            mode = request.fill.color_match_mode
            strength = request.fill.color_match if mode != "off" else 0.0
            background = (mode == "background" or (mode == "auto" and
                          prediction.metadata.get("edit_operation") == "remove"))
            predicted, color_matching = match_context(
                predicted, original_crop, inference_mask,
                strength=strength, background=background,
                permission_mask=merge_crop_pixels,
                local_radius=request.fill.color_match_radius)
            color_matching.update(mode=mode, strength=strength)
            blend_mode = request.fill.seamless_blend
            if (blend_mode == "on" or (blend_mode == "auto" and
                    (prediction.metadata.get("edit_operation") == "remove"
                     or getattr(provider, "auto_stitch_all_edits", False)))) and hasattr(provider, "stitch"):
                token.report_progress(0.92, "Matching the patch to the original boundary")
                predicted, seamless = provider.stitch(predicted, original_crop,
                    np.where(merge_crop_pixels > 0, 255, 0).astype(np.uint8), token)
        predicted, color_offset = _match_patch_color(
            predicted,
            original_crop,
            inference_mask,
            request.edge_color_match if not strict_mask else 0.0,
            match_boundary=not strict_mask,
        )
        if strict_mask:
            support = np.where(merge_crop_pixels > 0, 255, 0).astype(np.uint8)
            alpha = ((merge_crop_pixels.astype(np.float32) / 255.0)[..., None]
                     * (1.0 if seamless.get("applied") and not seamless.get("preserve_edge_softness") else
                        _inward_feather_alpha(support, request.edge_softness)))
        elif not request.preprocess_mask:
            alpha = (merge_crop_pixels.astype(np.float32) / 255.0)[..., None]
        else:
            alpha = _inward_feather_alpha(merge_crop_pixels, request.edge_softness)
        full_merge_mask = np.zeros_like(mask_pixels, dtype=np.float32)
        full_merge_mask[region.y0 : region.y1, region.x0 : region.x1] = alpha[..., 0]
        if request.mask_output is not None:
            write_mask_png_atomic(request.mask_output, full_merge_mask)
        # LaMa predicts the complete rectangular ROI and may slightly alter
        # otherwise clean pixels outside its binary mask. A public Generated
        # Patch must not expose that model-wide color drift as a visible box.
        # Keep Source bit-exact outside the model mask and copy only generated
        # pixels into the full-format patch.
        full_patch = source_pixels.copy()
        patch_crop = full_patch[region.y0 : region.y1, region.x0 : region.x1]
        generated_pixels = merge_crop_pixels > 0 if strict_mask else inference_mask >= 128
        patch_crop[generated_pixels] = predicted[generated_pixels]
        if request.patch_output is not None:
            if native_post:
                # Private straight-RGBA patches retain generated crop context.
                # Alpha records actual coverage; Nuke clips the live permission
                # and feathers it without inference or file rewrites.
                coverage = np.zeros((*mask_pixels.shape, 1), dtype=np.uint8)
                coverage[region.y0:region.y1, region.x0:region.x1] = 255
                raw_full = source_pixels.copy()
                raw_full[region.y0:region.y1, region.x0:region.x1] = raw_prediction
                matched_full = source_pixels.copy()
                matched_full[region.y0:region.y1, region.x0:region.x1] = predicted
                _write_rgb_atomic(request.patch_output, np.concatenate((raw_full, coverage), -1))
                _write_rgb_atomic(lab_output, np.concatenate((matched_full, coverage), -1))
            else:
                _write_rgb_atomic(request.patch_output, full_patch)
        merged_crop = np.clip(original_crop * (1.0 - alpha) + predicted * alpha, 0, 255).astype(np.uint8)
        output = source_pixels.copy()
        output[region.y0 : region.y1, region.x0 : region.x1] = merged_crop
        token.report_progress(0.95, "Writing inpaint result")
        _write_rgb_atomic(request.output, output)
        token.report_progress(1.0, "Inpaint complete")
        metadata = dict(prediction.metadata)
        if strict_mask:
            metadata["color_matching"] = color_matching
            metadata["seamless_blend"] = seamless
            metadata["blend_margin"] = request.fill.blend_margin
            metadata["permission"] = "expanded" if request.fill.blend_margin else "artist_alpha"
            metadata["native_postprocess"] = bool(native_post)
        metadata.update({
            "processing_roi": region.metadata(),
            "crop_mode": request.crop_mode,
            "edge_color_offset": color_offset,
            "edge_softness": request.edge_softness,
            "patch_source_preserved_outside_model_mask": not native_post,
            "cache_hit": False,
        })
        write_manifest_atomic(request.output, cache_key, metadata,
                              required_outputs=required_outputs)
        return InpaintResult(
            request.output,
            request.mask_output,
            request.patch_output,
            cache_key,
            metadata,
        )
