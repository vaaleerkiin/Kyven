"""Recover straight foreground colour using the artist's matte in scene-linear light."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError


def _recover(
    source: np.ndarray, alpha: np.ndarray, seed: np.ndarray, background: np.ndarray | None,
    prediction: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """Regularize the inverse composite at low coverage and inconsistent plate pixels."""
    a = alpha[:, None]
    if background is None:
        # Near opaque pixels retain their texture, especially on thin disconnected objects.
        return seed + (source - seed) * (a ** 4)
    if prediction is not None:
        foreground, predicted_alpha = prediction
        # A generated plate can miss strands or include unrelated scene changes.
        agree = np.clip(1 - np.abs(predicted_alpha - alpha) * 3, 0, 1)
        weight = agree * np.clip(predicted_alpha * 8, 0, 1)
        # The network works in SDR. Never let a clipped prediction flatten HDR highlights.
        weight[(seed.max(axis=1) > 1) | (source.max(axis=1) > 1)] = 0
        seed = seed + (foreground - seed) * weight[:, None]

    # C = a F + (1-a) B. Limit the inverse gain when B is uncertain. With a good
    # plate the residual restores fine detail lost by the neural pass.
    residual = source - (a*seed + (1-a)*background)
    contrast = np.maximum(1, np.maximum(np.abs(seed), np.abs(background)))
    mismatch = np.max(np.abs(residual) / contrast, axis=1, keepdims=True)
    penalty = ((1-a) * (.04 + mismatch)) ** 2
    return seed + residual * a / (a*a + penalty)


def extend_rgb(
    source: np.ndarray, alpha: np.ndarray, radius: int, token: CancellationToken,
    *, background: np.ndarray | None = None,
    prediction: tuple[np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Return straight RGB. Do not erode, threshold or rewrite the output matte."""
    token.raise_if_cancelled()
    if (source.shape != (*alpha.shape, 3) or alpha.ndim != 2
            or (background is not None and background.shape != source.shape)
            or (prediction is not None and (prediction[0].shape != source.shape
                                            or prediction[1].shape != alpha.shape))):
        raise KyvenError(ErrorCode.INVALID_REQUEST, "Edge Extend inputs must share one pixel grid.")
    if alpha.max() <= 0:
        return np.zeros_like(source)
    if alpha.min() >= 1:
        return source.copy()
    result = source.copy()
    soft = (alpha > 0) & (alpha < 1)
    if soft.any():
        # Nearest opaque colour is a local prior. Avoid dragging another object's
        # colour across a large gap if a strand has no opaque centre.
        core = alpha >= .98
        nearest = (distance_transform_edt(~core, return_distances=False, return_indices=True)
                   if core.any() else None)
        for start in range(0, len(alpha), 256):
            token.raise_if_cancelled()
            y, x = np.nonzero(soft[start:start + 256])
            if not len(y):
                continue
            y += start
            pixels = source[y, x]
            seed = pixels
            if nearest is not None:
                sy, sx = nearest[:, y, x]
                close = (sy-y)**2 + (sx-x)**2 <= 64**2
                seed = np.where(close[:, None], source[sy, sx], pixels)
            result[y, x] = _recover(
                pixels, alpha[y, x], seed, None if background is None else background[y, x],
                None if prediction is None else (prediction[0][y, x], prediction[1][y, x]),
            )
        del nearest
    token.raise_if_cancelled()
    outside = alpha <= 0
    result[outside] = 0
    if radius and outside.any():
        # Ignore near-zero LTX noise as an extension seed. Keep all fractional
        # coverage in the image itself, including isolated transparent elements.
        seeds = alpha >= min(.02, float(alpha.max()))
        distance, indices = distance_transform_edt(~seeds, return_indices=True)
        token.raise_if_cancelled()
        band = outside & (distance <= radius)
        result[band] = result[indices[0][band], indices[1][band]]
    return result
