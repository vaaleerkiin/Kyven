"""Fit a temporally smoothed display-RGB grade for a generated full plate."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter1d


def _sample(rgb):
    height, width = rgb.shape[:2]
    scale = min(1.0, 320 / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    image = Image.fromarray(np.uint8(np.rint(rgb.clip(0, 1) * 255)))
    image = image.resize(size, Image.Resampling.BOX).filter(ImageFilter.GaussianBlur(1))
    return np.asarray(image, dtype=np.float32).reshape(-1, 3) / 255


def estimate(source, prediction):
    reference = _sample(source)
    generated = _sample(prediction)
    # Avoid fitting the grade to a subject that was removed, clipped pixels,
    # or structures the generator displaced.
    error = np.max(np.abs(generated - reference), axis=1)
    use = (error < .18) & (reference.max(axis=1) < .99) & (generated.max(axis=1) < .99)
    coefficients = np.array([[1., 0.]] * 3, np.float32)
    if use.sum() < max(64, len(error) // 5):
        return coefficients
    for channel, (x, y) in enumerate(zip(generated[use].T, reference[use].T)):
        if np.ptp(x) < .04:
            coefficients[channel, 1] = np.clip(np.median(y - x), -.10, .10)
            continue
        design = np.column_stack((x, np.ones_like(x)))
        weight = np.ones_like(x)
        for _ in range(5):
            gain, lift = np.linalg.lstsq(design * weight[:, None], y * weight, rcond=None)[0]
            weight = np.sqrt(np.minimum(1, .025 / np.maximum(np.abs(y - design @ (gain, lift)), 1e-6)))
        coefficients[channel] = np.clip((gain, lift), (.65, -.10), (1.45, .10))
    return coefficients


def smooth(coefficients):
    return gaussian_filter1d(np.asarray(coefficients), sigma=3, axis=0, mode="nearest")
