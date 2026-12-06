"""Suppress short-period changes in generated textures along the source camera motion."""
from __future__ import annotations

import numpy as np

from kyven.ltx_clean_plate import alignment


def sequence(cv, frames):
    """Keep only the previous, current, and next plate in memory."""
    previous = None
    before = None
    for current in frames:
        if previous is not None:
            number, header, guide, rgb = previous
            forward = alignment.estimate(cv, guide, current[2]) if min(guide.shape) >= 48 else None
            neighbors = [(current[2], current[3], forward)]
            if before is not None:
                neighbors.append(before)
            yield number, header, frame(cv, guide, rgb, neighbors)
            reverse = None if forward is None else cv.invertAffineTransform(forward)
            before = (guide, rgb, reverse)
        previous = current
    if previous is not None:
        number, header, guide, rgb = previous
        yield number, header, rgb if before is None else frame(cv, guide, rgb, [before])


def _tone(channel):
    return np.arcsinh(channel * 6)


def frame(cv, reference, current, neighbors):
    """Average corresponding texture while rejecting changes in scene content."""
    height, width = current["R"].shape
    size = reference.shape[::-1]
    if min(size) < 48:
        return current
    numerator = {key: current[key].copy() for key in "RGB"}
    total = np.ones((height, width), np.float32)
    current_tone = {key: _tone(current[key]) for key in "RGB"}
    for guide, sample, affine in neighbors:
        if affine is None:
            continue
        flags = cv.WARP_INVERSE_MAP | cv.INTER_LINEAR
        native = alignment.native_transform(affine, size, width, height)
        coverage = cv.warpAffine(np.ones((height, width), np.float32), native,
                                 (width, height), flags=flags)
        moved = {key: cv.warpAffine(sample[key], native, (width, height),
                                    flags=cv.WARP_INVERSE_MAP | cv.INTER_CUBIC)
                 for key in "RGB"}
        # Compare blurred structure so that natural changes in grain do not block
        # averaging. Reduce support at independently moving source edges.
        difference = np.maximum.reduce([
            np.abs(cv.GaussianBlur(_tone(moved[key]) - current_tone[key], (0, 0), 2))
            for key in "RGB"
        ])
        tracked = cv.warpAffine(guide, affine, size, flags=flags)
        source_error = np.abs(reference.astype(np.float32) - tracked)
        # The removed foreground can move freely. An edge that also moved in the
        # generated plate should get less temporal averaging.
        source_motion = cv.resize(cv.blur(source_error, (5, 5)), (width, height))
        structure = cv.blur(difference, (5, 5))
        weight = .85 * np.clip(1 - structure * (8 + .35 * source_motion), 0, 1)
        weight *= coverage > .999
        total += weight
        for key in "RGB":
            numerator[key] += moved[key] * weight
    return {key: numerator[key] / total for key in "RGB"}
