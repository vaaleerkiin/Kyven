"""Fit inference crops to the latent grid and keep thin mask features."""

from collections.abc import Iterator

import numpy as np
from PIL import Image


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


def resize_mask_coverage(mask: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Pool mask coverage so even a single selected pixel survives reduction."""
    pixels = np.asarray(mask)
    for axis, target in ((1, size[0]), (0, size[1])):
        source = pixels.shape[axis]
        if target != source:
            boundaries = (np.arange(target) * source + target // 2) // target
            pixels = np.maximum.reduceat(pixels, boundaries, axis=axis)
    return pixels > 0
