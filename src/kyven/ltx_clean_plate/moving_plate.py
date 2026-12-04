"""Recover a moving background layer from independently tracked, uncovered photography."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kyven.ltx_clean_plate.plate_match import _gray, _tone


@dataclass
class MotionFrame:
    gray: np.ndarray
    clear: np.ndarray
    moving: np.ndarray
    labels: np.ndarray
    stats: np.ndarray
    offset: np.ndarray
    trust: np.ndarray


def describe(cv, image, clear, reference, valid):
    clear = clear & valid
    offset = np.median((image - reference)[clear], axis=0) if clear.any() else np.zeros(3, np.float32)
    error = np.max(np.abs(_tone(image) - _tone(reference + offset)), axis=2)
    moving = (clear & (cv.GaussianBlur(error, (0, 0), 1) > .065)).astype(np.uint8)
    closed = cv.morphologyEx(moving, cv.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    _, labels, stats, _ = cv.connectedComponentsWithStats(closed)
    # Carry evidence of independent motion into the occlusion. Soften the transition
    # as a moving object approaches the matte between consecutive frames.
    mismatch = cv.blur(moving.astype(np.float32), (9, 9)) > .35
    trust = valid.astype(np.float32)
    if mismatch.any():
        to_motion = cv.distanceTransform((~mismatch).astype(np.uint8), cv.DIST_L2, 5)
        to_clear = cv.distanceTransform((~clear).astype(np.uint8), cv.DIST_L2, 5)
        trust *= np.clip((to_motion - 1.6 * to_clear - 8) / 12, 0, 1)
    return MotionFrame(_gray(image), clear, moving, labels, stats, offset, trust)


def _flow_shift(cv, current, other, points, last_step, *, matched_patch=False):
    # A good translation already resolves the large motion. At coarse levels a thin
    # moving layer merges with its stationary surroundings and loses that alignment.
    opts = {"winSize": (23, 23), "maxLevel": 4 if last_step is None else 1}
    if matched_patch:
        opts = {"winSize": (17, 17), "maxLevel": 0}
    initial = None if last_step is None else (points + last_step).astype(np.float32)
    flags = 0 if initial is None else cv.OPTFLOW_USE_INITIAL_FLOW
    dest, forward, _ = cv.calcOpticalFlowPyrLK(current.gray, other.gray, points, initial, flags=flags, **opts)
    back, reverse, _ = cv.calcOpticalFlowPyrLK(other.gray, current.gray, dest, points.copy(),
                                                flags=cv.OPTFLOW_USE_INITIAL_FLOW, **opts)
    xy = np.rint(dest[:, 0]).astype(int)
    h, w = other.gray.shape
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    keep = inside & (forward.ravel() > 0) & (reverse.ravel() > 0) & (np.linalg.norm(back - points, axis=2)[:, 0] < 1.4)
    keep[inside] &= other.moving[xy[inside, 1], xy[inside, 0]] > 0
    if keep.sum() < 5:
        return None
    displacement = (dest - points)[keep, 0]
    median = last_step if matched_patch else np.median(displacement, axis=0)
    inliers = np.linalg.norm(displacement - median, axis=1) < 2.2
    if (inliers.sum() < max(5, .55 * len(displacement)) or np.linalg.norm(median) < 1.6
            or np.ptp(points[keep, 0][inliers], axis=0).max() < 10):
        return None
    return np.median(displacement[inliers], axis=0)


def _patch_seed(cv, current, other, region):
    # Fast motion on a nearly isoluminant object can leave LK in a local minimum.
    # Pick a patch wholly inside the exposed moving surface for a second starting point.
    distance = cv.distanceTransform(region, cv.DIST_L2, 5)
    radius = min(12, int(distance.max() / np.sqrt(2)) - 1)
    if radius < 4:
        return None
    gray = current.gray.astype(np.float32)
    k = (2 * radius + 1,) * 2
    variance = cv.blur(gray * gray, k) - cv.blur(gray, k) ** 2
    variance[distance < radius * np.sqrt(2) + 1] = 0
    variance[:radius] = variance[-radius:] = 0
    variance[:, :radius] = variance[:, -radius:] = 0
    y, x = np.unravel_index(variance.argmax(), variance.shape)
    h, w = gray.shape
    if variance[y, x] < 9:
        return None
    search = min(128, max(24, max(h, w) // 4))
    l, t = max(0, x-search-radius), max(0, y-search-radius)
    r, b = min(w, x+search+radius+1), min(h, y+search+radius+1)
    pattern = current.gray[y-radius:y+radius+1, x-radius:x+radius+1]
    score = cv.matchTemplate(other.gray[t:b, l:r], pattern, cv.TM_CCOEFF_NORMED)
    score[other.moving[t+radius:b-radius, l+radius:r-radius] == 0] = -1
    iy, ix = np.unravel_index(score.argmax(), score.shape)
    peak = score[iy, ix]
    score[max(0, iy-4):iy+5, max(0, ix-4):ix+5] = -1
    if peak < .82 or peak - score.max() < .06:
        return None
    return np.float32([ix+l+radius-x, iy+t+radius-y])


def _translation(cv, current, other, region, last_step):
    points = cv.goodFeaturesToTrack(current.gray, 120, .001, 4, mask=region)
    if points is None or len(points) < 5:
        return None
    step = _flow_shift(cv, current, other, points, last_step)
    if step is None:
        seed = _patch_seed(cv, current, other, region)
        if seed is not None:
            step = _flow_shift(cv, current, other, points, seed, matched_patch=True)
    return step


def _track(cv, frame, component, direction, frames, get_motion):
    current = get_motion(frame)
    region = (current.labels == component).astype(np.uint8) & current.moving
    total = np.zeros(2, np.float32)
    step = None
    for distance in range(1, 5):
        number = frame + direction * distance
        if number not in frames:
            break
        other = get_motion(number)
        step = _translation(cv, current, other, region, step)
        if step is None:
            break
        y, x = np.nonzero(region)
        xy = np.rint(np.column_stack((x, y)) + step).astype(int)
        h, w = region.shape
        inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        votes = np.bincount(other.labels[xy[inside, 1], xy[inside, 0]], minlength=len(other.stats))
        votes[0] = 0
        label = int(np.argmax(votes))
        if votes[label] < .25 * len(x):
            break
        total = total + step
        layer = (other.labels == label).astype(np.uint8)
        region = layer & other.moving
        contours, _ = cv.findContours(layer, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        cv.drawContours(layer, contours, -1, 1, cv.FILLED)
        yield number, total, layer
        current = other


def moving_layers(cv, frame, frames, get_motion, edit):
    current = get_motion(frame)
    near_edit = cv.dilate(edit.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    for component, stat in enumerate(current.stats[1:], 1):
        if stat[cv.CC_STAT_AREA] < 90 or not np.any(near_edit & (current.labels == component)):
            continue
        observations = [sample for direction in (-1, 1)
                        for sample in _track(cv, frame, component, direction, frames, get_motion)]
        if len(observations) >= 2:
            yield sorted(observations, key=lambda row: abs(row[0] - frame))


def match_boundary(cv, donor, source, exposed, valid):
    """Continue the observed plate-to-donor residual across the edge at several scales."""
    known = exposed & valid & np.isfinite(source).all(axis=2)
    if not known.any():
        return donor
    fields = [np.where(known[..., None], source - donor, 0).astype(np.float32)]
    weights = [known.astype(np.float32)]
    for _ in range(5):
        if min(weights[-1].shape) < 4:
            break
        fields.append(cv.pyrDown(fields[-1]))
        weights.append(cv.pyrDown(weights[-1]))
    correction = np.zeros_like(fields[-1])
    for field, weight in zip(reversed(fields), reversed(weights)):
        if correction.shape != field.shape:
            correction = cv.pyrUp(correction, dstsize=field.shape[1::-1])
        # Fine detail travels only a few pixels. Low-frequency illumination can
        # extend farther, while unsupported interiors keep their photographed color.
        blend = np.minimum(weight * 4, 1)
        correction += blend[..., None] * (field / np.maximum(weight[..., None], .001) - correction)
    return donor + correction


def align_detail(cv, donor, source, known, valid):
    """Extend measured local motion from exposed detail just inside the occlusion."""
    if not known.any():
        return donor
    gray = _gray(donor)
    target = np.where(known, _gray(source), gray)
    flow = cv.calcOpticalFlowFarneback(target, gray, None, .5, 3, 21, 4, 7, 1.5, 0)
    y, x = np.indices(gray.shape, dtype=np.float32)
    def warp(plane, shift):
        return cv.remap(plane, x + shift[..., 0], y + shift[..., 1], cv.INTER_LINEAR)
    aligned = warp(gray, flow).astype(np.float32)
    improvement = np.abs(target.astype(np.float32) - gray) - np.abs(target - aligned)
    weight = known.astype(np.float32) * np.clip(cv.blur(improvement, (9, 9)) / 2, 0, 1)
    weight *= np.linalg.norm(flow, axis=2) < 16
    density = cv.GaussianBlur(weight, (0, 0), 9)
    extended = cv.GaussianBlur(flow * weight[..., None], (0, 0), 9) / np.maximum(density[..., None], .035)
    aligned = warp(donor, extended)
    return np.where((warp(valid.astype(np.float32), extended) > .999)[..., None], aligned, donor)


def join_detail(cv, output, mask, confidence):
    """Interpolate a narrow exposed-to-recovered join on independently moving detail."""
    inside = mask > 0
    dist = cv.distanceTransform(inside.astype(np.uint8), cv.DIST_L2, 5)
    band = inside & (dist < 18) & (confidence > .25)
    if not band.any():
        return
    rows, cols = np.nonzero(band)
    dx = cv.Sobel(dist, cv.CV_32F, 1, 0)[band]
    dy = cv.Sobel(dist, cv.CV_32F, 0, 1)[band]
    norm = np.maximum(np.hypot(dx, dy), .001)
    dx, dy = dx / norm, dy / norm
    depth = dist[band]
    # Sample two exposed pixels along the matte normal. Continue their slope
    # only a few pixels, then hand over to the tracked detail on the inside.
    def exterior(step):
        xx = np.rint(cols - dx * (depth + step)).astype(int).clip(0, mask.shape[1]-1)
        yy = np.rint(rows - dy * (depth + step)).astype(int).clip(0, mask.shape[0]-1)
        return output[yy, xx], ~inside[yy, xx]

    near, safe_near = exterior(1)
    far, safe_far = exterior(5)
    safe = safe_near & safe_far & np.isfinite(near).all(axis=1) & np.isfinite(far).all(axis=1)
    original = output[band]
    gradient = (near - far) / 4
    continuation = near + gradient * np.minimum(depth + 1, 4)[:, None]
    continuation = np.clip(continuation, np.minimum(near, original), np.maximum(near, original))
    fade = np.clip(depth / 18, 0, 1)
    fade = 1 - fade * fade * (3 - 2*fade)
    weight = mask[band] * confidence[band] * fade
    output[rows[safe], cols[safe]] += weight[safe, None] * (continuation[safe] - original[safe])


def shadow_observation(cv, projected, background, reference, moving, bg_valid):
    ratio = np.sum(projected * background, axis=2) / np.maximum(np.sum(background**2, axis=2), 1e-6)
    # Estimate illumination separately from the opaque moving surface.
    # Taper each observation at its own matte before combining the donors.
    illumination = np.clip(projected / np.maximum(background, .01), .04, 1)
    # Shade under skylight can be appreciably bluer than the sunlit
    # receiver. Keep this smooth tint in the attenuation estimate.
    neutral = illumination.max(axis=2) < 1.85 * illumination.min(axis=2)
    smooth = np.abs(ratio - cv.GaussianBlur(ratio, (0, 0), 3)) < .07
    receiver = np.max(np.abs(_tone(background) - _tone(reference)), axis=2) < .065
    shadow = moving & bg_valid & receiver & neutral & smooth & (ratio < 1.02) & (ratio > .04)
    weight = shadow * np.minimum(cv.distanceTransform(moving.astype(np.uint8), cv.DIST_L2, 5) / 16, 1)
    return illumination, weight


def penumbra_kernel(cv, transform, shift, shape):
    """Blend coverage along measured travel without spreading a narrow shadow sideways."""
    center = np.float32(shape[::-1]) * .5
    pair = cv.perspectiveTransform(np.float32([[center, center + shift]]), transform)[0]
    step = pair[1] - pair[0]
    length = max(float(np.linalg.norm(step)), .001)
    dx, dy = step / length
    sigma = np.clip(length / 3, 4, 28)
    radius = int(np.ceil(sigma * 2.5))
    y, x = np.mgrid[-radius:radius+1, -radius:radius+1]
    kernel = np.exp(-.5 * (((x*dx+y*dy)/sigma)**2 + ((y*dx-x*dy)/3)**2)).astype(np.float32)
    return kernel / kernel.sum()
