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
from kyven.cache_layout import scratch_root
from kyven.cache_manifest import read_valid_manifest, write_manifest_atomic
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.inpaint.masks import expand_binary_mask, mask_filter_size, prepare_inpaint_masks
from kyven.inpaint.models import InpaintRequest, InpaintResult
from kyven.segment.providers.registry import ProviderRegistry
from kyven.segment.roi import ResolvedRegion, resolve_region

if TYPE_CHECKING:
    from kyven.generative_fill.models import EnhancePromptRequest, GenerativeFillRequest


def _write_image_atomic(path: Path, image: Image.Image) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        descriptor, name = tempfile.mkstemp(prefix=f".{path.stem}-", suffix=path.suffix, dir=path.parent)
        os.close(descriptor)
        temporary = Path(name)
        image.save(temporary)
        replace_with_retry(temporary, path)
    except Exception as exc:
        if temporary:
            temporary.unlink(missing_ok=True)
        raise KyvenError(
            ErrorCode.OUTPUT_FAILED, f"Could not write inpaint output: {path}",
            technical_detail=str(exc), recoverable=True,
            suggested_action="Check available RAM and disk space, then retry.",
        ) from exc


def _read_mask(image: Image.Image, channel: str) -> Image.Image:
    if channel == "alpha" and "A" in image.getbands():
        return image.getchannel("A")
    return image.convert("L")


def _write_empty_result(
    request: InpaintRequest,
    source: Image.Image,
    lab_output: Path | None,
    cache_key: str,
) -> InpaintResult:
    if request.patch_output is not None:
        patch = source
        if lab_output is not None:
            # With no generated pixels, the native compositor must see zero coverage.
            patch = source.copy()
            patch.putalpha(0)
            _write_image_atomic(lab_output, patch)
        _write_image_atomic(request.patch_output, patch)
    if request.mask_output is not None:
        _write_image_atomic(request.mask_output, Image.new("L", source.size))
    _write_image_atomic(request.output, source)
    return InpaintResult(
        request.output, request.mask_output, request.patch_output, cache_key, {"empty_mask": True},
    )


def _auto_region(mask: np.ndarray, padding: int) -> ResolvedRegion | None:
    selected = mask >= 128
    rows = np.flatnonzero(np.any(selected, axis=1))
    if not rows.size:
        return None
    columns = np.flatnonzero(np.any(selected, axis=0))
    height, width = mask.shape
    return ResolvedRegion(
        max(0, int(columns[0]) - padding),
        max(0, int(rows[0]) - padding),
        min(width, int(columns[-1]) + 1 + padding),
        min(height, int(rows[-1]) + 1 + padding),
        width,
        height,
    )


def _fill_auto_region(
    mask: Image.Image, model_mask: Image.Image | None, request: GenerativeFillRequest,
    cancellation: CancellationToken,
) -> tuple[ResolvedRegion | None, bool]:
    """Find the exact mask union bounds before allocating morphology buffers."""
    from kyven.generative_fill.canvas import small_addition_crop
    from kyven.generative_fill.models import NATIVE_FILL_PROVIDERS

    width, height = mask.size
    native = request.fill.native_postprocess
    direct_mask = request.provider_id in NATIVE_FILL_PROVIDERS and (native or request.fill.mask_mode == "alpha")
    cutoff = 1 if direct_mask else max(1, round(request.mask_threshold * 255))
    table = [255 if (255 - v if request.invert_mask else v) >= cutoff else 0
             for v in range(256)]
    overlap = 0 if direct_mask else request.fill.mask_overlap
    grow = 0 if direct_mask or model_mask is not None else request.mask_grow
    blend = 0 if native else request.fill.blend_margin
    crops = []
    for image, lookup, padding in (
        (mask, table, overlap + max(blend, grow)),
        (model_mask, ([0] + [255] * 255 if request.fill.mask_mode == "alpha"
                      else [0] * 128 + [255] * 128), overlap),
    ):
        if image is None:
            continue
        for top in range(0, height, 256):
            cancellation.raise_if_cancelled()
            bounds = image.crop((0, top, width, min(height, top + 256))).point(lookup).getbbox()
            if bounds:
                x0, y0, x1, y1 = bounds
                crops.append((x0 - padding, y0 + top - padding,
                              x1 + padding, y1 + top + padding))
    if not crops:
        return None, False
    x0, y0 = max(0, min(b[0] for b in crops)), max(0, min(b[1] for b in crops))
    x1, y1 = min(width, max(b[2] for b in crops)), min(height, max(b[3] for b in crops))
    padding = request.context_padding
    region = ResolvedRegion(max(0, x0 - padding), max(0, y0 - padding),
                            min(width, x1 + padding), min(height, y1 + padding), width, height)
    if request.can_focus_addition:
        bounds = (x0 - region.x0, y0 - region.y0, x1 - region.x0, y1 - region.y0)
        focus = small_addition_crop((region.width, region.height), bounds)
        if focus is not None:
            left, top, right, bottom = focus
            return ResolvedRegion(region.x0 + left, region.y0 + top,
                                  region.x0 + right, region.y0 + bottom, width, height), True
    return region, False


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


def _prepare_inputs(
    request: InpaintRequest, token: CancellationToken, *, load_source: bool = True,
) -> tuple[Image.Image | None, ResolvedRegion | None, np.ndarray | None, np.ndarray | None, bool]:
    """Use one crop contract for generation and the context preview."""
    from kyven.generative_fill.models import NATIVE_FILL_PROVIDERS

    token.report_progress(0.03, "Reading Source and mask")
    with Image.open(request.source) as source_file:
        width, height = source_file.size
        source = source_file.convert("RGB") if load_source else None
        if getattr(request, "preserve_input_mask", False) and request.fill.mask_mode == "full_frame":
            alpha = np.full((height, width), 255, dtype=np.uint8)
            return source, ResolvedRegion(0, 0, width, height, width, height), alpha, alpha, False
        mask = _read_mask(source_file, request.mask_channel) if request.mask == request.source else None
    if mask is None:
        with Image.open(request.mask) as mask_file:
            mask = _read_mask(mask_file, request.mask_channel)
    if (width, height) != mask.size:
        raise KyvenError(ErrorCode.INVALID_REQUEST, "Source and inpaint mask dimensions must match.")
    strict_mask = bool(getattr(request, "preserve_input_mask", False))
    native_post = strict_mask and request.fill.native_postprocess
    soft_sampling = strict_mask and request.fill.mask_mode == "alpha"
    direct_mask = soft_sampling or (native_post and request.provider_id in NATIVE_FILL_PROVIDERS)
    model_mask = None
    if request.model_mask is not None:
        with Image.open(request.model_mask) as model_mask_file:
            model_mask = model_mask_file.convert("L")
        if model_mask.size != (width, height):
            raise KyvenError(
                ErrorCode.INVALID_REQUEST,
                "Source and exported model mask dimensions must match.",
            )
    auto_fill_region = None
    focused_addition = False
    if strict_mask and request.crop_mode == "auto":
        auto_fill_region, focused_addition = _fill_auto_region(mask, model_mask, request, token)
        if auto_fill_region is not None:
            box = (auto_fill_region.x0, auto_fill_region.y0,
                   auto_fill_region.x1, auto_fill_region.y1)
            mask = mask.crop(box)
            if model_mask is not None:
                model_mask = model_mask.crop(box)
        else:
            return source, None, None, None, False
    mask_pixels = np.asarray(mask, dtype=np.uint8)
    if model_mask is not None:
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
            threshold=0 if direct_mask else request.mask_threshold,
            model_grow=0 if strict_mask else request.mask_grow,
        )
        if strict_mask and not direct_mask and request.mask_grow:
            inference_full = expand_binary_mask(inference_full, request.mask_grow)
        if request.preprocess_mask:
            merge_full = inference_full.copy()
    if strict_mask:
        # Generative Fill may grow the inference mask to improve context,
        # but the artist's mask remains the only permission to change RGB.
        interpreted = 255 - mask_pixels if request.invert_mask else mask_pixels.copy()
        cutoff = 0 if direct_mask else round(request.mask_threshold * 255.0)
        merge_full = np.where(interpreted >= max(1, cutoff), interpreted, 0).astype(np.uint8)
        if soft_sampling:
            # The exported model mask already includes inversion. CLI alpha is raw.
            inference_full = (np.asarray(model_mask, dtype=np.uint8) if model_mask is not None
                              else merge_full)
        if request.fill.blend_margin and not request.fill.native_postprocess:
            # Explicit opt-in: give a tight subject matte a clean transition
            # zone outside its silhouette. Zero keeps exact artist alpha.
            merge_full = expand_binary_mask(merge_full, request.fill.blend_margin)
        if not direct_mask:
            inference_full = np.maximum(
                inference_full, np.where(merge_full > 0, 255, 0).astype(np.uint8))
        if request.fill.mask_overlap and not direct_mask:
            # Generate beyond the permission edge so the model's transition
            # and VAE fringe do not land on the final compositing boundary.
            inference_full = expand_binary_mask(inference_full, request.fill.mask_overlap)
    if not np.any(inference_full):
        token.raise_if_cancelled()
        return source, None, None, None, False

    if auto_fill_region is not None:
        region = auto_fill_region
    elif request.crop_mode == "manual":
        region = resolve_region(request.roi, width, height)  # type: ignore[arg-type]
    elif request.crop_mode == "full":
        region = ResolvedRegion(0, 0, width, height, width, height)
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
    if auto_fill_region is not None:
        inference_mask, merge_crop_pixels = inference_full, merge_full
    elif request.model_mask is not None or strict_mask:
        inference_mask = inference_full[region.y0 : region.y1, region.x0 : region.x1]
        merge_crop_pixels = merge_full[region.y0 : region.y1, region.x0 : region.x1]
    else:
        raw_crop = mask_pixels[region.y0:region.y1, region.x0:region.x1]
        inference_mask, merge_crop_pixels = prepare_inpaint_masks(
            raw_crop,
            preprocess=True if native_post else request.preprocess_mask,
            invert=request.invert_mask,
            threshold=0 if direct_mask else request.mask_threshold,
            model_grow=0 if direct_mask else request.mask_grow,
        )
        if request.preprocess_mask:
            merge_crop_pixels = inference_mask.copy()
    del mask_pixels, inference_full, merge_full
    mask.close()
    if model_mask is not None:
        model_mask.close()
    if not np.any(inference_mask):
        token.raise_if_cancelled()
        return source, region, None, None, False

    return source, region, inference_mask, merge_crop_pixels, focused_addition


def preview_fill_context(request: GenerativeFillRequest) -> dict[str, Any]:
    """Describe the exact model crop and first-attempt resolution without inference."""
    from kyven.generative_fill.canvas import (
        ANYPAINT_REFERENCE_MAX_SIDE,
        FLUX_DRAFT_SIZE,
        MAGE_DRAFT_SIZE,
        MAGE_REFERENCE_MAX_SIDE,
        fill_canvases,
        mage_detail_region,
        mage_uses_draft,
    )
    from kyven.generative_fill.models import (
        ANYPAINT_PROVIDER_ID,
        MAGE_PROVIDER_ID,
    )
    from kyven.generative_fill.prompts import mage_edit_operation

    request.validate()
    _, region, inference_mask, _, focused = _prepare_inputs(request, CancellationToken(), load_source=False)
    if region is None or inference_mask is None:
        return {"processing_roi": None}
    size = region.width, region.height
    maximum = request.fill.working_size
    if request.profile.value == "low_memory":
        maximum = min(maximum, 512)
    content, canvas = next(fill_canvases(size, maximum, False, focused_addition=focused))
    result = {"processing_roi": region.metadata(), "working_size": list(canvas),
              "content_size": list(content)}
    if focused:
        result["focused_addition"] = True
    if request.provider_id == ANYPAINT_PROVIDER_ID:
        result["reference_max_side"] = min(ANYPAINT_REFERENCE_MAX_SIDE, max(canvas))
        return result
    mage = request.provider_id == MAGE_PROVIDER_ID
    edit = mage_edit_operation(request.fill.prompt)
    mask = Image.fromarray(inference_mask)
    uses_draft = (mage_uses_draft(mask, canvas, edit, request.fill.mage_detail_pass) if mage
                  else mage_uses_draft(mask, canvas, edit, request.fill.flux_detail_pass,
                                       threshold=FLUX_DRAFT_SIZE))
    if uses_draft:
        draft_limit = MAGE_DRAFT_SIZE if mage else FLUX_DRAFT_SIZE
        result["draft_size"] = list(next(fill_canvases(size, draft_limit, False))[1])
        if detail := mage_detail_region(mask):
            x0, y0, x1, y1 = detail
            content, canvas = next(fill_canvases((x1 - x0, y1 - y0), max(canvas), False))
            result.update(detail_roi=list(detail), working_size=list(canvas), content_size=list(content))
    if mage:
        result["reference_max_side"] = min(MAGE_REFERENCE_MAX_SIDE, max(canvas))
    return result


def _prompt_context_preview(
    context: GenerativeFillRequest, cancellation: CancellationToken,
) -> Image.Image | None:
    from kyven.generative_fill.canvas import resize_mask_coverage

    _, region, selection, _, _ = _prepare_inputs(context, cancellation, load_source=False)
    if region is None or selection is None:
        return None
    with Image.open(context.source) as source:
        preview = source.crop((region.x0, region.y0, region.x1, region.y1)).convert("RGB")
    preview.thumbnail((512, 512), Image.Resampling.LANCZOS)
    scaled = resize_mask_coverage(Image.fromarray(selection), preview.size)
    mask = Image.fromarray(scaled.astype(np.uint8) * 255)
    border = Image.fromarray(np.asarray(mask.filter(ImageFilter.MaxFilter(5))) - np.asarray(mask))
    preview.paste((255, 215, 30), (0, 0, *preview.size), border)
    return preview


class InpaintService:
    def __init__(self, registry: ProviderRegistry) -> None:
        self._registry = registry

    def enhance_prompt(self, request: EnhancePromptRequest,
                       cancellation: CancellationToken) -> dict[str, Any]:
        """Use the same scheduled provider as Generative Fill, without loading it in the host."""
        from kyven.generative_fill.models import MAGE_PROVIDER_ID

        cancellation.raise_if_cancelled()
        request.validate()
        if request.context is None:
            return self._registry.activate(request.provider_id).enhance(request, cancellation)
        text_request = replace(request, context=None)
        try:
            own_vision = request.provider_id == MAGE_PROVIDER_ID
            use_vision = own_vision or (
                request.provider_id in self._registry.registered_ids
                and self._registry.is_available(MAGE_PROVIDER_ID)
            )
            preview = _prompt_context_preview(request.context, cancellation) if use_vision else None
            if preview is not None:
                with tempfile.TemporaryDirectory(prefix="kyven-prompt-context-", dir=scratch_root(request.context.output)) as directory:
                    path = Path(directory) / "selection.png"
                    preview.save(path)
                    cancellation.raise_if_cancelled()
                    helper_id = request.provider_id if own_vision else MAGE_PROVIDER_ID
                    vision = self._registry.activate(helper_id)
                    return vision.enhance_with_context(
                        replace(text_request, provider_id=helper_id), cancellation, path)
        except (OSError, ValueError, KyvenError) as exc:
            cancellation.raise_if_cancelled()
            # A context preparation failure leaves the ordinary helper available.
            if isinstance(exc, KyvenError) and (
                exc.code == ErrorCode.CANCELLED
                or (request.provider_id == MAGE_PROVIDER_ID and exc.code != ErrorCode.INVALID_REQUEST)
            ):
                raise
        cancellation.raise_if_cancelled()
        provider = self._registry.activate(request.provider_id)
        result = provider.enhance(text_request, cancellation)
        result.setdefault("metadata", {})["image_context_fallback"] = True
        return result

    def run(self, request: InpaintRequest, cancellation: CancellationToken | None = None) -> InpaintResult:
        try:
            return self._run(request, cancellation or CancellationToken())
        except MemoryError as exc:
            raise KyvenError(
                ErrorCode.INFERENCE_FAILED, "Inpaint ran out of system memory.",
                technical_detail=str(exc), recoverable=True,
                suggested_action="Use Auto or a smaller ROI and close memory-heavy applications.",
            ) from exc

    def _run(self, request: InpaintRequest, token: CancellationToken) -> InpaintResult:
        from kyven.generative_fill.models import (
            ANYPAINT_PROVIDER_ID,
            MAGE_PROVIDER_ID,
            NATIVE_FILL_PROVIDERS,
        )

        request.validate()
        token.raise_if_cancelled()
        source, region, inference_mask, merge_crop_pixels, focused = _prepare_inputs(request, token)
        assert source is not None
        strict_mask = bool(getattr(request, "preserve_input_mask", False))
        native_post = strict_mask and request.fill.native_postprocess
        lab_output = request.lab_output if native_post else None
        if region is None or inference_mask is None:
            token.raise_if_cancelled()
            empty_reason = "empty-mask" if region is None else "empty-roi-mask"
            result = _write_empty_result(request, source, lab_output, empty_reason)
            token.report_progress(1.0, "Mask is empty in the processing region; Source copied unchanged")
            return result
        assert inference_mask is not None and merge_crop_pixels is not None
        crop_box = (region.x0, region.y0, region.x1, region.y1)
        source_crop = source.crop(crop_box)

        capabilities = self._registry.capabilities(request.provider_id)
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
        provider = self._registry.activate(request.provider_id)
        with tempfile.TemporaryDirectory(prefix="kyven-inpaint-", dir=scratch_root(request.output)) as directory:
            root = Path(directory)
            crop_source_path = root / "source.png"
            crop_mask_path = root / "mask.png"
            source_crop.save(crop_source_path)
            Image.fromarray(inference_mask, mode="L").save(crop_mask_path)
            cropped = replace(request, source=crop_source_path, mask=crop_mask_path, roi=None, crop_mode="full")
            # Only enlarge the crop if Auto actually focused a small addition.
            if strict_mask and request.provider_id == ANYPAINT_PROVIDER_ID:
                cropped = replace(cropped, fill=replace(request.fill, focus_small_additions=focused))
            elif strict_mask and request.fill.mage_focus_small_additions:
                cropped = replace(cropped, fill=replace(request.fill, mage_focus_small_additions=focused))
            prediction = provider.predict(cropped, token)
        predicted = np.asarray(prediction.rgb)
        token.raise_if_cancelled()
        expected = (region.height, region.width, 3)
        if predicted.shape != expected:
            raise KyvenError(ErrorCode.INFERENCE_FAILED, "The inpaint provider returned an invalid image size.", technical_detail=f"Expected {expected}, received {predicted.shape}.")
        if predicted.dtype != np.uint8:
            if not np.isfinite(predicted).all():
                raise KyvenError(ErrorCode.INFERENCE_FAILED,
                                 "The inpaint provider returned nonfinite RGB values.")
            predicted = np.clip(predicted, 0, 255).astype(np.uint8)

        original_crop = np.asarray(source_crop)
        raw_prediction = predicted if native_post else None
        color_matching = {}
        seamless = {"applied": False}
        full_edit = strict_mask and request.fill.mask_mode == "full_frame"
        if full_edit:
            color_matching = {"mode": "off", "applied": False, "reason": "full_frame"}
        elif native_post:
            from kyven.generative_fill.lab import match_lab_context
            predicted, color_matching = match_lab_context(predicted, original_crop, inference_mask)
            color_matching.update(mode="lab", strength=1.0)
            if prediction.metadata.get("edit_operation") == "remove" and not prediction.metadata.get("source_pattern_score"):
                from kyven.generative_fill.boundary import match_local_boundary, stitch_removal_edge

                # FLUX's sampling overlap can be wider than the local fit.
                # Reference the clean Source just beyond artist permission.
                boundary_mask = inference_mask if request.provider_id in NATIVE_FILL_PROVIDERS else merge_crop_pixels
                predicted, local_boundary = match_local_boundary(
                    predicted, original_crop, merge_crop_pixels, boundary_mask,
                )
                color_matching["local_boundary"] = local_boundary
                # Anchor the inward removal seam before either Nuke color option.
                if request.provider_id != MAGE_PROVIDER_ID:
                    predicted, seamless = stitch_removal_edge(predicted, original_crop, merge_crop_pixels)
                    if seamless["applied"]:
                        raw_prediction, _ = stitch_removal_edge(raw_prediction, original_crop, merge_crop_pixels)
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
        if native_post:
            alpha = (merge_crop_pixels.astype(np.float32) / 255.0)[..., None]
        elif strict_mask:
            support = np.where(merge_crop_pixels > 0, 255, 0).astype(np.uint8)
            alpha = ((merge_crop_pixels.astype(np.float32) / 255.0)[..., None]
                     * (1.0 if seamless.get("applied") and not seamless.get("preserve_edge_softness") else
                        _inward_feather_alpha(support, request.edge_softness)))
        elif not request.preprocess_mask:
            alpha = (merge_crop_pixels.astype(np.float32) / 255.0)[..., None]
        else:
            alpha = _inward_feather_alpha(merge_crop_pixels, request.edge_softness)
        token.raise_if_cancelled()
        token.report_progress(0.95, "Writing inpaint result")
        origin = crop_box[:2]
        if request.mask_output is not None:
            merge_mask = Image.new("L", source.size)
            merge_mask.paste(Image.fromarray((alpha[..., 0] * 255).astype(np.uint8)), origin)
            _write_image_atomic(request.mask_output, merge_mask)
            merge_mask.close()
        if request.patch_output is not None:
            if native_post:
                # FLUX decodes the whole crop, including pixels it was asked
                # to preserve. Only its sampled region is eligible for blending.
                coverage = (None if full_edit or request.provider_id in NATIVE_FILL_PROVIDERS
                            else Image.fromarray(inference_mask))
                with source.copy() as patch:
                    patch.putalpha(0)
                    for path, pixels in ((lab_output, predicted), (request.patch_output, raw_prediction)):
                        decoded = Image.fromarray(pixels).convert("RGBA")
                        if coverage is not None:
                            decoded.putalpha(coverage)
                        patch.paste(decoded, origin)
                        _write_image_atomic(path, patch)
            else:
                # The public patch exposes generated RGB only within the mask.
                selected = merge_crop_pixels > 0 if strict_mask else inference_mask >= 128
                source.paste(Image.fromarray(predicted), origin, Image.fromarray(selected))
                _write_image_atomic(request.patch_output, source)
        for top in range(0, region.height, 256):
            token.raise_if_cancelled()
            strip = slice(top, top + 256)
            weight = alpha[strip]
            merged = np.clip(
                original_crop[strip] * (1.0 - weight) + predicted[strip] * weight, 0, 255,
            ).astype(np.uint8)
            source.paste(Image.fromarray(merged), (region.x0, region.y0 + top))
        _write_image_atomic(request.output, source)
        token.report_progress(1.0, "Inpaint complete")
        metadata = dict(prediction.metadata)
        if focused:
            metadata["focused_addition"] = True
        if strict_mask:
            metadata["color_matching"] = color_matching
            metadata["seamless_blend"] = seamless
            metadata["blend_margin"] = 0 if native_post else request.fill.blend_margin
            metadata["permission"] = "expanded" if metadata["blend_margin"] else "artist_alpha"
            if request.fill.mask_mode == "full_frame":
                metadata["permission"] = "full_frame"
            metadata["native_postprocess"] = bool(native_post)
        metadata.update({
            "processing_roi": region.metadata(),
            "crop_mode": request.crop_mode,
            "edge_color_offset": color_offset,
            "edge_softness": 0 if native_post else request.edge_softness,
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
