"""Pure helpers for translating Nuke coordinates into Kyven requests."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from kyven.segment_resolution import DEFAULT_RESOLUTION

MODEL_IDS = (
    "sam2.1-tiny",
    "sam2.1-small",
    "sam2.1-base-plus",
    "sam2.1-large",
    "hq-sam2.1-large",
)

MODEL_LABELS = (
    "SAM 2.1 Tiny (4 GB)",
    "SAM 2.1 Small (6 GB, recommended for 8 GB)",
    "SAM 2.1 Base+ (8 GB, may require fallback)",
    "SAM 2.1 Large (12 GB+)",
    "HQ-SAM 2.1 Large Beta (12 GB+, fine detail)",
)

REFINE_MODEL_IDS = (
    "vitmatte-small-composition-1k",
    "vitmatte-base-distinctions-646",
    "mematte-vits-aim500",
    "mematte-vitb-composition-1k",
)
REFINE_MODEL_LABELS = (
    "ViTMatte Small (4 GB+, recommended for 8 GB)",
    "ViTMatte Base (8 GB+, use tiling)",
    "MEMatte ViT-S (AIM-500, high resolution / 4 GB+)",
    "MEMatte ViT-B (Composition-1k, quality / 8 GB+)",
)
INPAINT_MODEL_IDS = ("lama-2025jan-onnx", "big-lama-native")
INPAINT_MODEL_LABELS = (
    "LaMa ONNX Fast (CPU / Live)",
    "Big-LaMa Native (best detail / 4 GB+)",
)


def point(x: float, nuke_y: float, image_height: int, label: str) -> dict[str, Any]:
    """Convert Nuke's bottom-left Y coordinate to image top-left coordinates."""

    return {
        "x": float(x),
        "y": float(image_height) - float(nuke_y),
        "label": label,
    }

def roi_box(
    box: tuple[float, float, float, float],
    image_height: int,
    image_width: int | None = None,
) -> dict[str, float]:
    """Normalize, clamp, and convert a Nuke BBox into a top-left Processing ROI."""

    left, right = sorted((float(box[0]), float(box[2])))
    bottom, top = sorted((float(box[1]), float(box[3])))
    if image_width is not None:
        finite = all(math.isfinite(value) for value in (left, bottom, right, top))
        left = max(0.0, min(float(image_width), left)) if finite else 0.0
        right = max(0.0, min(float(image_width), right)) if finite else 0.0
        bottom = max(0.0, min(float(image_height), bottom)) if finite else 0.0
        top = max(0.0, min(float(image_height), top)) if finite else 0.0
        if right <= left or top <= bottom:
            left, bottom = 0.0, 0.0
            right, top = float(image_width), float(image_height)
    return {
        "x0": left,
        "y0": float(image_height) - top,
        "x1": right,
        "y1": float(image_height) - bottom,
    }


def segment_payload(
    *,
    source: str,
    output: str,
    raw_output: str | None = None,
    logits_output: str | None = None,
    trimap_output: str | None = None,
    confidence_width: float = 1.0,
    model_index: int,
    profile: str,
    process_resolution: int = DEFAULT_RESOLUTION,
    image_width: int,
    image_height: int,
    positive_points: Sequence[tuple[float, float]],
    negative_points: Sequence[tuple[float, float]],
    box_enabled: bool,
    box: tuple[float, float, float, float],
    fill_holes: bool = True,
    max_hole_area: int = 2_048,
) -> dict[str, Any]:
    points = [point(*xy, image_height, "positive") for xy in positive_points]
    points.extend(point(*xy, image_height, "negative") for xy in negative_points)
    roi_payload = None
    if box_enabled:
        roi_payload = roi_box(box, image_height, image_width)
    return {
        "source": source,
        "output": output,
        "raw_output": raw_output,
        "logits_output": logits_output,
        "trimap_output": trimap_output,
        "confidence_width": float(confidence_width),
        "model_id": MODEL_IDS[model_index],
        "profile": profile,
        "process_resolution": process_resolution,
        "points": points,
        "box": None,
        "roi": roi_payload,
        "multimask_output": True,
        "fill_holes": bool(fill_holes),
        "max_hole_area": int(max_hole_area),
    }


def segment_video_payload(
    *,
    frames_dir: str,
    output_pattern: str,
    raw_output_pattern: str | None = None,
    model_index: int,
    profile: str,
    process_resolution: int = DEFAULT_RESOLUTION,
    image_width: int,
    image_height: int,
    positive_points: Sequence[tuple[float, float]],
    negative_points: Sequence[tuple[float, float]],
    box_enabled: bool,
    box: tuple[float, float, float, float],
    first_frame: int,
    last_frame: int,
    key_frame: int,
    direction: str,
    polish_key_frame: bool = False,
    fill_holes: bool = True,
    max_hole_area: int = 2_048,
    animated_rois: Sequence[tuple[int, tuple[float, float, float, float]]] = (),
    corrections: Sequence[dict[str, Any]] = (),
    logits_output_pattern: str | None = None,
    trimap_output_pattern: str | None = None,
    confidence_width: float = 1.0,
) -> dict[str, Any]:
    image_payload = segment_payload(
        source="unused",
        output="unused",
        raw_output=None,
        model_index=model_index,
        profile=profile,
        process_resolution=process_resolution,
        image_width=image_width,
        image_height=image_height,
        positive_points=positive_points,
        negative_points=negative_points,
        box_enabled=box_enabled,
        box=box,
        fill_holes=fill_holes,
        max_hole_area=max_hole_area,
    )
    correction_payload = []
    for correction in corrections:
        correction_points = [
            point(*xy, image_height, "positive")
            for xy in correction.get("positive_points", ())
        ]
        correction_points.extend(
            point(*xy, image_height, "negative")
            for xy in correction.get("negative_points", ())
        )
        correction_payload.append({
            "frame": int(correction["frame"]),
            "points": correction_points,
            "box": None,
        })
    return {
        "frames_dir": frames_dir,
        "output_pattern": output_pattern,
        "raw_output_pattern": raw_output_pattern,
        "model_id": image_payload["model_id"],
        "profile": profile,
        "process_resolution": image_payload["process_resolution"],
        "points": image_payload["points"],
        "box": None,
        "roi": None if animated_rois else image_payload["roi"],
        "rois": [
            {"frame": int(frame), **roi_box(frame_box, image_height, image_width)}
            for frame, frame_box in animated_rois
        ],
        "first_frame": int(first_frame),
        "last_frame": int(last_frame),
        "key_frame": int(key_frame),
        "corrections": correction_payload,
        "logits_output_pattern": logits_output_pattern,
        "trimap_output_pattern": trimap_output_pattern,
        "confidence_width": float(confidence_width),
        "direction": direction,
        "polish_key_frame": bool(polish_key_frame),
        "offload_video_to_cpu": True,
        "offload_state_to_cpu": True,
        "fill_holes": image_payload["fill_holes"],
        "max_hole_area": image_payload["max_hole_area"],
    }


def refine_payload(
    *,
    source: str,
    mask: str,
    output: str,
    trimap_output: str | None,
    model_index: int,
    profile: str,
    image_width: int,
    image_height: int,
    roi_enabled: bool,
    roi: tuple[float, float, float, float],
    generate_trimap: bool,
    foreground_radius: int,
    background_radius: int,
    tile_size: int = 0,
    tile_overlap: int = 64,
    crop_mode: str | None = None,
    context_padding: int = 128,
    skip_known_tiles: bool = True,
) -> dict[str, Any]:
    effective_crop_mode = crop_mode or ("manual" if roi_enabled else "full")
    roi_payload = None
    if effective_crop_mode == "manual":
        roi_payload = roi_box(roi, image_height, image_width)
    return {
        "source": source,
        "mask": mask,
        "output": output,
        "trimap_output": trimap_output,
        "model_id": REFINE_MODEL_IDS[model_index],
        "profile": profile,
        "crop_mode": effective_crop_mode,
        "roi": roi_payload,
        "context_padding": int(context_padding),
        "generate_trimap": bool(generate_trimap),
        "foreground_radius": int(foreground_radius),
        "background_radius": int(background_radius),
        "tile_size": int(tile_size),
        "tile_overlap": int(tile_overlap),
        "skip_known_tiles": bool(skip_known_tiles),
    }


def inpaint_payload(
    *, source: str, mask: str, model_mask: str, output: str, mask_output: str, patch_output: str,
    model_index: int, profile: str,
    image_width: int, image_height: int, crop_mode: str,
    roi: tuple[float, float, float, float], context_padding: int,
    mask_grow: int, edge_color_match: float, edge_softness: float,
    mask_threshold: float,
    invert_mask: bool, mask_channel: str,
    processing_size: int,
    preprocess_mask: bool = True,
    quality_mode: str = "standard",
    refinement_steps: int = 15,
    refinement_strength: float = 1.0,
    refinement_scales: int = 3,
    model_id: str | None = None,
) -> dict[str, Any]:
    return {
        "source": source,
        "mask": mask,
        "model_mask": model_mask,
        "output": output,
        "mask_output": mask_output,
        "patch_output": patch_output,
        "model_id": model_id if model_id is not None else INPAINT_MODEL_IDS[model_index],
        "profile": profile,
        "crop_mode": crop_mode,
        "roi": roi_box(roi, image_height, image_width) if crop_mode == "manual" else None,
        "context_padding": int(context_padding),
        "mask_grow": int(mask_grow),
        "edge_color_match": float(edge_color_match),
        "edge_softness": float(edge_softness),
        "mask_threshold": float(mask_threshold),
        "invert_mask": bool(invert_mask),
        "mask_channel": mask_channel,
        "processing_size": int(processing_size),
        "preprocess_mask": bool(preprocess_mask),
        "quality_mode": quality_mode,
        "refinement_steps": int(refinement_steps),
        "refinement_strength": float(refinement_strength),
        "refinement_scales": int(refinement_scales),
    }
