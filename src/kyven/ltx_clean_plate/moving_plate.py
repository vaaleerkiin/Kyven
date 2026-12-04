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
