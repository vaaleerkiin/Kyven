"""Preserve Source texture where the requested edit and image support it."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def refine_texture(draft: Image.Image, refined: Image.Image, amount: float = 1.0) -> Image.Image:
    """Keep the draft's broad tones and geometry while borrowing fine detail."""
    import cv2

    base = draft.resize(refined.size, Image.Resampling.LANCZOS)
    blur = ImageFilter.GaussianBlur(2.5)
    smooth_refined = refined.filter(blur)
    smooth_base = base.filter(blur)
    detail = np.array(refined, dtype=np.int16)
    detail -= np.asarray(smooth_refined)
    detail -= np.asarray(base)
    detail += np.asarray(smooth_base)
    np.clip(detail, -24, 24, out=detail)
    delta = (np.asarray(smooth_refined.convert("L"), dtype=np.float32)
             - np.asarray(smooth_base.convert("L"), dtype=np.float32))
    # Suppress the residual around contours that moved in the detail pass.
    disagreement = np.abs(delta - cv2.GaussianBlur(delta, (0, 0), 10))
    weight = 1 - np.clip((disagreement - 3) / 10, 0, 1)
    weight = cv2.erode(weight, np.ones((3, 3), dtype=np.uint8))
    detail = np.rint(detail * (amount * weight[..., None])).astype(np.int16)
    detail += np.asarray(base)
    return Image.fromarray(np.clip(detail, 0, 255).astype(np.uint8))


def restore_repeating_texture(source: Image.Image, mask: Image.Image) -> tuple[Image.Image, float] | None:
    """Copy a clean repeat only when the Source matches around the entire hole."""
    import cv2

    bounds = mask.getbbox()
    if bounds is None:
        return None
    x0, y0, x1, y1 = bounds
    width, height = x1 - x0, y1 - y0
    border = 24
    if (min(width, height) < 24 or max(width, height) > 512
            or min(x0, y0, source.width - x1, source.height - y1) < border):
        return None
    margin = max(256, width, height) + 64
    left, top = max(0, x0 - margin), max(0, y0 - margin)
    window = (left, top, min(source.width, x1 + margin), min(source.height, y1 + margin))
    template = (slice(y0 - top - border, y1 - top + border),
                slice(x0 - left - border, x1 - left + border))
    affected = np.asarray(mask.crop(window)) > 0
    if affected[template].mean() < 0.35:
        return None
    guard = 12
    forbidden = cv2.dilate(affected.astype(np.uint8), np.ones((2 * guard + 1, 2 * guard + 1), np.uint8))
    known = 1 - forbidden[template]
    original = np.asarray(source.crop(window))
    gray = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY).astype(np.float32)
    signal = cv2.GaussianBlur(gray, (0, 0), 1) - cv2.GaussianBlur(gray, (0, 0), 5)
    target = signal[template]
    if np.std(target[known > 0]) < 1.6:
        return None
    scores = cv2.matchTemplate(signal, target, cv2.TM_CCORR_NORMED, mask=known)
    contaminated = cv2.matchTemplate(forbidden.astype(np.float32), np.ones_like(target), cv2.TM_CCORR)
    scores[(contaminated > 0.5) | ~np.isfinite(scores)] = -1
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score < 0.94:
        return None
    patch_height, patch_width = target.shape
    donor = original[y:y + patch_height, x:x + patch_width].astype(np.float32)
    differences = original[template] - donor
    delta = np.median(differences[known > 0], axis=0)
    if np.max(np.abs(delta)) > 24:
        return None
    residual = np.abs(differences - delta).mean(axis=-1)
    rim = border - guard
    edges = residual[:rim], residual[-rim:], residual[:, :rim], residual[:, -rim:]
    pattern = signal[y:y + patch_height, x:x + patch_width]
    residual_signal = np.abs(target - pattern)
    if any(edge.mean() > 11 for edge in edges) or residual_signal[known > 0].mean() > 3:
        return None
    filled = Image.fromarray(np.uint8(np.clip(np.round(donor + delta), 0, 255)))
    output = source.copy()
    output.paste(filled, (x0 - border, y0 - border),
                 Image.fromarray(affected[template].astype(np.uint8) * 255))
    return output, score


def preserve_recolor_texture(
    source: Image.Image, edited: Image.Image, mask: Image.Image, *, protect_markings: bool = False,
) -> Image.Image:
    """Treat the predicted Lab change as a smooth grade over the original pixels."""
    import cv2

    bounds = mask.getbbox()
    if bounds is None:
        return source.copy()
    x0, y0, x1, y1 = bounds
    box = (max(0, x0 - 20), max(0, y0 - 20), min(source.width, x1 + 20), min(source.height, y1 + 20))
    original = np.asarray(source.crop(box), dtype=np.float32) / 255
    target = np.asarray(edited.crop(box), dtype=np.float32) / 255
    selected = (np.asarray(mask.crop(box)) > 0).astype(np.float32)
    original_lab = cv2.cvtColor(original, cv2.COLOR_RGB2LAB)
    target_lab = cv2.cvtColor(target, cv2.COLOR_RGB2LAB)
    delta = (target_lab - original_lab) * selected[..., None]
    weights = cv2.GaussianBlur(selected, (0, 0), 5)
    delta = cv2.GaussianBlur(delta, (0, 0), 5) / np.maximum(weights[..., None], 1e-4)
    if protect_markings:
        chroma = np.linalg.norm(original_lab[..., 1:], axis=-1)
        highlight = np.clip((original_lab[..., 0] - 68) / 22, 0, 1)
        neutral = 1 - np.clip((chroma - 4) / 13, 0, 1)
        delta *= (1 - highlight * neutral)[..., None]
    rgb = cv2.cvtColor(original_lab + delta, cv2.COLOR_LAB2RGB)
    result = source.copy()
    area = Image.fromarray(np.uint8(np.clip(rgb * 255 + 0.5, 0, 255)))
    result.paste(area, box[:2], Image.fromarray(np.uint8(selected * 255)))
    return result
