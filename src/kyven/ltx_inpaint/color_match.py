"""Fit the generated patch to clean, scene-linear RGB around the edit matte."""
from __future__ import annotations

import numpy as np
from PIL import Image


def _plane_at_size(plane: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    plane = np.asarray(plane, dtype=np.float32)
    if plane.shape[::-1] == size:
        return plane
    return np.asarray(Image.fromarray(plane).resize(size, Image.Resampling.BOX))


def match_edge_color(patch: np.ndarray, channels: dict, coverage: np.ndarray,
                     roi: tuple[int, int, int, int], strength: float) -> np.ndarray:
    """Extend a smooth RGB offset inward. Source under positive coverage never enters the fit."""
    size = (patch.shape[1], patch.shape[0])
    selected = _plane_at_size(coverage > 0, size) > 0
    if not selected.any() or selected.all():
        return patch
    from scipy import ndimage

    def blur(plane: np.ndarray, sigma: float) -> np.ndarray:
        return ndimage.gaussian_filter(plane, sigma, mode="nearest", truncate=3)

    # Work on the model grid, including when a very large native plate was reduced.
    # Keep just the edit and enough surrounding context for the widest blur.
    rows = np.flatnonzero(selected.any(axis=1))
    cols = np.flatnonzero(selected.any(axis=0))
    window = np.s_[max(0, rows[0]-32):rows[-1]+33, max(0, cols[0]-32):cols[-1]+33]
    edited = selected[window]
    left, top, right, bottom = roi
    plate = [_plane_at_size(channels[c][top:bottom, left:right], size)[window] for c in "RGB"]
    # A BOX sample touching the edit is already marked selected with the same resampling kernel.
    known = ~edited
    for channel in plate:
        known &= np.isfinite(channel)
    outer_mass = blur(known.astype(np.float32), 2.5)
    anchors = edited & ndimage.binary_dilation(known, iterations=2) & (outer_mass > .05)
    if not anchors.any():
        return patch

    distance, nearest = ndimage.distance_transform_edt(~anchors, return_indices=True)
    nearest = tuple(nearest)
    mix = np.clip(distance / 24, 0, 1).astype(np.float32)
    fade = np.clip((96 - distance) / 64, 0, 1).astype(np.float32)
    weight = strength * fade**2 * (3 - 2*fade)
    outer_mass = np.maximum(outer_mass, 1e-6)
    inner_mass = np.maximum(blur(edited.astype(np.float32), 2.5), 1e-6)
    result = patch.copy()
    for index, original in enumerate(plate):
        prediction = patch[window][:, :, index]
        residual = np.subtract(original, prediction, out=np.zeros_like(prediction), where=known)
        paired = blur(residual, 2.5) / outer_mass
        # A corresponding exterior pixel gives an unbiased offset on a true edge or ramp.
        # Allow a cross-contour estimate only within the observed variation of those pairs.
        deviation = blur(np.where(known, np.abs(residual - paired), 0), 2.5) / outer_mass
        outside = blur(np.where(known, prediction, 0), 2.5) / outer_mass
        inside = blur(np.where(edited, prediction, 0), 2.5) / inner_mass
        offset = paired + np.clip(outside - inside, -2*deviation, 2*deviation)
        field = offset[nearest]
        near = blur(field, 3)
        smooth = near + mix * (blur(field, 10) - near)
        result[window][:, :, index] += weight * smooth
    return result
