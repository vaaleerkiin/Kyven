"""Register generated RGB to the visible source background before publication."""
from __future__ import annotations

import numpy as np


def _gray(cv, channels, size):
    luma = sum(weight * cv.resize(channels[key].astype(np.float32, copy=False), size,
                                 interpolation=cv.INTER_AREA)
               for key, weight in zip("RGB", (.2126, .7152, .0722)))
    display = 1.055 * np.maximum(np.nan_to_num(luma), .0002) ** (1 / 2.4) - .055
    return np.rint(display.clip(0, 1) * 255).astype(np.uint8)


def estimate(cv, reference, prediction):
    """Measure an inverse affine warp between two grayscale tracking images."""
    from kyven.tracking.solve import lk

    size = reference.shape[::-1]
    corners = cv.goodFeaturesToTrack(reference, 1200, .006, max(5, max(size) // 90))
    if corners is None:
        return None
    starts = corners.reshape(-1, 2)
    ends, tracked = lk(reference, prediction, starts, starts, levels=2)
    offsets = np.linalg.norm(ends - starts, axis=1)
    limit = min(20., max(8., max(size) * .025))
    keep = tracked & (offsets <= limit)
    points, targets = starts[keep], ends[keep]
    required = max(16, int(.25 * len(starts)))
    if len(points) < required:
        return None
    affine, inliers = cv.estimateAffine2D(points, targets, ransacReprojThreshold=.95)
    if affine is None or not np.isfinite(affine).all():
        return None
    consensus = inliers.ravel().astype(bool)
    support = points[consensus]
    if (len(support) < max(required, .6 * len(points))
            or cv.contourArea(cv.convexHull(support)) < .12 * size[0] * size[1]):
        return None
    frame_corners = np.float32([[0, 0], [size[0]-1, 0], [0, size[1]-1], np.subtract(size, 1)])
    movement = np.linalg.norm(cv.transform(frame_corners[None], affine)[0] - frame_corners, axis=1)
    residual = np.linalg.norm(cv.transform(support[None], affine)[0] - targets[consensus], axis=1)
    gain = np.median(offsets[keep][consensus]) - np.median(residual)
    if movement.max() > limit:
        return None
    return affine if gain >= .06 else np.eye(2, 3)


def tracking_size(width, height):
    scale = min(1., 1024 / max(width, height))
    return round(width * scale), round(height * scale)


def native_transform(affine, size, width, height):
    # Convert the tracking pixel centers back to the EXR's local pixel grid.
    sx, sy = size[0] / width, size[1] / height
    grid = np.array([[sx, 0., (sx - 1) / 2], [0., sy, (sy - 1) / 2], [0., 0., 1.]])
    return (np.linalg.inv(grid) @ np.vstack((affine, [0., 0., 1.])) @ grid)[:2]


def source_gray(cv, source, roi):
    left, top, right, bottom = roi
    size = tracking_size(right - left, bottom - top)
    return _gray(cv, {key: source[key][top:bottom, left:right] for key in "RGB"}, size)


def align(cv, source, generated, roi):
    """Apply a small inverse affine warp when shared features support it."""
    left, top, right, bottom = roi
    width, height = right - left, bottom - top
    size = tracking_size(width, height)
    if min(size) < 48:
        return generated
    reference = source_gray(cv, source, roi)
    affine = estimate(cv, reference, _gray(cv, generated, size))
    if affine is None or np.array_equal(affine, np.eye(2, 3)):
        return generated
    native = native_transform(affine, size, width, height)
    return {key: cv.warpAffine(channel, native, (width, height),
                               flags=cv.WARP_INVERSE_MAP | cv.INTER_CUBIC,
                               borderMode=cv.BORDER_REFLECT_101)
            for key, channel in generated.items()}
