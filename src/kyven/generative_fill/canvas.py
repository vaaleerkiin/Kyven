"""Fit inference crops to the latent grid and keep thin mask features."""

from collections.abc import Iterator

import numpy as np
from PIL import Image

MAGE_DETAIL_THRESHOLD = 1024
MAGE_DRAFT_SIZE = 768
MAGE_REFERENCE_MAX_SIDE = 768
FLUX_DRAFT_SIZE = 768


def fill_canvases(
    size: tuple[int, int], maximum: int, retry: bool,
) -> Iterator[tuple[tuple[int, int], tuple[int, int]]]:
    maximum = maximum // 16 * 16
    longest = max(size)
    retry_size = max(256, min(512, min(longest, maximum) // 2 // 16 * 16))
    limits = (maximum, retry_size) if retry and retry_size < min(longest, maximum) else (maximum,)
    for limit in limits:
        scale = min(1.0, limit / longest)
        width, height = (max(1, round(axis * scale)) for axis in size)
        yield (width, height), ((width + 15) // 16 * 16, (height + 15) // 16 * 16)


def mage_uses_draft(mask: Image.Image, canvas: tuple[int, int], operation: str,
                    enabled: bool, *, threshold: int = MAGE_DETAIL_THRESHOLD) -> bool:
    """Drafts help broad removals. Thin or scattered edits need native sampling."""
    if not enabled or operation != "remove" or max(canvas) <= threshold:
        return False
    bounds = mask.getbbox()
    if bounds is None:
        return False
    x0, y0, x1, y1 = bounds
    width, height = x1 - x0, y1 - y0
    scale = min(1.0, max(canvas) / max(mask.size))
    if min(width, height) * scale < 96:
        return False
    coverage = np.count_nonzero(np.asarray(mask.crop(bounds))) / (width * height)
    return coverage >= 0.4


def mage_detail_region(mask: Image.Image) -> tuple[int, int, int, int] | None:
    """Keep enough nearby pixels to resolve the draft with higher detail per pixel."""
    bounds = mask.getbbox()
    if bounds is None:
        return None
    x0, y0, x1, y1 = bounds
    padding = max(96, round(max(x1 - x0, y1 - y0) * 0.35))
    width, height = mask.size
    left, top = max(0, x0 - padding), max(0, y0 - padding)
    right, bottom = min(width, x1 + padding), min(height, y1 + padding)
    if (right - left) * (bottom - top) >= width * height * 0.75:
        return None
    return left, top, right, bottom


def resize_mask_coverage(mask: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Pool mask coverage so even a single selected pixel survives reduction."""
    pixels = np.asarray(mask)
    for axis, target in ((1, size[0]), (0, size[1])):
        source = pixels.shape[axis]
        if target != source:
            boundaries = (np.arange(target) * source + target // 2) // target
            pixels = np.maximum.reduceat(pixels, boundaries, axis=axis)
    return pixels > 0
