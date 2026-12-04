"""Match a generated clean plate to observed footage in native, scene-linear coordinates."""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
from scipy import ndimage


def opencv():
    try:
        import cv2
    except (ImportError, OSError):
        return None
    return cv2


def _tone(rgb):
    # Signed HDR samples retain their order. This encoding is used only for matching.
    return np.arcsinh(6 * rgb) * .38


def _gray(rgb):
    luma = rgb[..., 0] * .2126 + rgb[..., 1] * .7152 + rgb[..., 2] * .0722
    return np.rint(np.clip(_tone(np.nan_to_num(luma)), 0, 1) * 255).astype(np.uint8)


def _shoulder(source, generated, mask):
    """Correct a color offset at the seam where the two local color ranges are disjoint."""
    known = (mask == 0) & np.isfinite(source).all(axis=2)
    core = (mask > .98) & np.isfinite(generated).all(axis=2)
    window = 19
    anchors = (mask > 0) & ndimage.maximum_filter(known, window) & ndimage.maximum_filter(core, window)
    if not anchors.any():
        return generated.copy()
    distance, nearest = ndimage.distance_transform_edt(~anchors, return_indices=True)
    fade = np.clip(1 - distance / 56, 0, 1).astype(np.float32)

    def local_range(values, valid):
        low = ndimage.minimum_filter(np.where(valid, values, np.inf), window)[anchors]
        high = ndimage.maximum_filter(np.where(valid, values, -np.inf), window)[anchors]
        return low, high

    # A door frame or a shadow crossing the matte can have different means on
    # either side even when it lines up perfectly. Move only the gap between
    # the observed and generated ranges. Overlapping ranges need no correction.
    shift = np.zeros(mask.shape, dtype=np.float32)
    out = generated.copy()
    for i in range(3):
        outer_low, outer_high = local_range(source[..., i], known)
        inner_low, inner_high = local_range(generated[..., i], core)
        shift[anchors] = np.maximum(outer_low - inner_high, 0) - np.maximum(inner_low - outer_high, 0)
        out[..., i] += mask * fade * ndimage.gaussian_filter(shift[tuple(nearest)], 5)
    return out


def _camera_step(cv, prev, curr, prev_clear, curr_clear):
    points = cv.goodFeaturesToTrack(prev, 1000, .009, 5, mask=prev_clear)
    if points is not None and len(points) >= 24:
        opts = {"winSize": (25, 25), "maxLevel": 3}
        dest, st, _ = cv.calcOpticalFlowPyrLK(prev, curr, points, None, **opts)
        back, sb, _ = cv.calcOpticalFlowPyrLK(curr, prev, dest, None, **opts)
        px = np.rint(dest[:, 0]).astype(int)
        h, w = curr.shape
        inside = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
        good = inside & st.ravel().astype(bool) & sb.ravel().astype(bool)
        good[inside] &= curr_clear[px[inside, 1], px[inside, 0]] > 0
        good &= np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < .75
        if int(good.sum()) >= 20:
            H, inliers = cv.findHomography(points[good], dest[good], cv.RANSAC, 1.4)
            if H is not None and np.isfinite(H).all() and int(inliers.sum()) >= max(18, .48 * good.sum()):
                hull = cv.convexHull(points[good][inliers.ravel() > 0])
                corners = np.float64([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]])
                scales = corners @ H[2]
                if (cv.contourArea(hull) > .035 * h * w and np.linalg.cond(H[:2, :2]) < 3
                        and np.min(scales) > .5 and np.max(scales) < 2 and abs(np.linalg.det(H)) > 1e-6):
                    return H
    clear = (prev_clear > 0) & (curr_clear > 0)
    # Locked-off plates can have too little texture for a homography.
    if clear.sum() >= 48 and np.percentile(np.abs(prev[clear].astype(np.int16) - curr[clear]), 90) < 3:
        return np.eye(3)
    return None


def _refine_warp(cv, source_gray, warped, valid, outside, feature_valid=None):
    """Fit residual parallax near the edit from unmasked features, in target coordinates."""
    from scipy.spatial import cKDTree

    donor_gray = _gray(warped)
    clear = (outside & valid).astype(np.uint8) * 255
    if feature_valid is not None:
        clear[~feature_valid] = 0
    if min(clear.shape) < 16:
        return warped, valid
    points = cv.goodFeaturesToTrack(source_gray, 260, .008, 5, mask=clear)
    if points is None or len(points) < 12:
        return warped, valid
    opts = {"winSize": (19, 19), "maxLevel": 2}
    dest, st, _ = cv.calcOpticalFlowPyrLK(source_gray, donor_gray, points, None, **opts)
    back, sb, _ = cv.calcOpticalFlowPyrLK(donor_gray, source_gray, dest, None, **opts)
    delta = (dest - points)[:, 0]
    use = (st.ravel() > 0) & (sb.ravel() > 0) & (np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < .65)
    use &= np.linalg.norm(delta, axis=1) < 13
    h, w = clear.shape
    xy = np.rint(dest[:, 0]).astype(int)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    use &= inside
    use[inside] &= clear[xy[inside, 1], xy[inside, 0]] > 0
    if use.sum() < 10:
        return warped, valid
    grid_y, grid_x = np.mgrid[0:h+12:12, 0:w+12:12]
    locations = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    distance, ids = cKDTree(points[use, 0]).query(locations, k=min(7, int(use.sum())))
    weights = 1 / (distance + 8) ** 2
    offsets = delta[use][ids]
    median = np.median(offsets, axis=1, keepdims=True)
    weights /= 1 + np.sum((offsets - median) ** 2, axis=2)
    shift = np.sum(offsets * weights[:, :, None], axis=1) / weights.sum(axis=1, keepdims=True)
    field = shift.reshape((*grid_x.shape, 2)).astype(np.float32)
    y, x = np.indices((h, w), dtype=np.float32)
    field = cv.remap(field, x/12, y/12, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    corrected = cv.remap(warped, x + field[:, :, 0], y + field[:, :, 1], cv.INTER_LINEAR)
    coverage = cv.remap(valid.astype(np.float32), x + field[:, :, 0], y + field[:, :, 1], cv.INTER_LINEAR)
    return corrected, coverage > .999


def _locally_aligned(cv, source, donor, known, valid):
    """Keep a donor where the nearby exposed footage supports its camera motion."""
    stride = 4
    clear = known[::stride, ::stride]
    difference = np.max(np.abs(_tone(source[::stride, ::stride]) - _tone(donor[::stride, ::stride])), axis=2)
    # Ignore isolated differences in grain. A passing vehicle disagrees over a patch.
    mismatch = cv.blur((clear & (difference > .075)).astype(np.float32), (5, 5)) > .4
    if not mismatch.any():
        return valid
    to_mismatch = cv.distanceTransform((~mismatch).astype(np.uint8), cv.DIST_L2, 5)
    to_exposed = cv.distanceTransform((~clear).astype(np.uint8), cv.DIST_L2, 5)
    # Deeper in an occlusion, the closest shared background is farther away.
    # A distant static wall cannot validate a sample next to a moving vehicle.
    aligned = to_mismatch > 1.5 * to_exposed + 6
    return valid & aligned.repeat(stride, axis=0).repeat(stride, axis=1)[:valid.shape[0], :valid.shape[1]]


class PlateMatcher:
    def __init__(self, read, first, last, size, token):
        self.read, self.first, self.last, self.token = read, first, last, token
        self.cv = opencv()
        self.cache = OrderedDict()
        self.cache_limit = max(1, min(8, (130 * 1024**2) // (13 * size[0] * size[1])))
        self.poses = {}
        self.groups = {}
        self.clear_frames = {}
        if self.cv is None or last == first or min(size) < 16:
            return
        cv = self.cv
        scale = min(1., 895 / max(size))
        small = tuple(max(8, round(value * scale)) for value in size)
        S = np.diag([small[0]/size[0], small[1]/size[1], 1.])
        previous = prev_clear = None
        segment = first
        pose = np.eye(3)
        for f in range(first, last + 1):
            token.raise_if_cancelled()
            _, channels, mask = read(f)
            reduced = np.stack([cv.resize(channels[c].astype(np.float32), small, interpolation=cv.INTER_AREA) for c in 'RGB'], axis=2)
            current = _gray(reduced)
            safe = cv.resize((mask > 0).astype(np.float32), small, interpolation=cv.INTER_AREA) == 0
            clear = cv.erode(safe.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
            if previous is not None:
                step = _camera_step(cv, previous, current, prev_clear, clear)
                candidate = None if step is None else np.linalg.solve(S, step @ S) @ pose
                if candidate is None or abs(candidate[2, 2]) < 1e-6 or np.linalg.cond(candidate) > 1e10:
                    segment, pose = f, np.eye(3)
                else:
                    pose = candidate / candidate[2, 2]
            self.poses[f], self.groups[f] = pose, segment
            if not mask.any():
                self.clear_frames.setdefault(segment, []).append(f)
            previous, prev_clear = current, clear

    def _donor(self, f):
        if f in self.cache:
            self.cache.move_to_end(f)
            return self.cache[f]
        _, channels, mask = self.read(f)
        rgb = np.stack([channels[c].astype(np.float32) for c in 'RGB'], axis=2)
        safe = (mask == 0) & np.isfinite(rgb).all(axis=2)
        rgb[~np.isfinite(rgb)] = 0
        safe = self.cv.erode(safe.astype(np.uint8) * 255, np.ones((5, 5), np.uint8))
        if len(self.cache) >= self.cache_limit:
            self.cache.popitem(last=False)
        self.cache[f] = (rgb, safe)
        return rgb, safe

    def _samples(self, f, bounds, source, mask):
        if f not in self.poses:
            return [], []
        cv = self.cv
        l, t, r, b = bounds
        crop = np.float64([[1, 0, -l], [0, 1, -t], [0, 0, 1]])
        outside = (mask == 0) & np.isfinite(source).all(axis=2)
        gray = _gray(source)
        candidates, validity = [], []
        offsets = (3, -3, 7, -7, 13, -13, 22, -22, 32, -32, 42, -42)
        if self.last - self.first < 6:
            offsets = (1, -1, 2, -2, 3, -3)
        nearby_clear = self.nearest_clear(f)
        for donor in dict.fromkeys([*(f+offset for offset in offsets), *nearby_clear]):
            if self.groups.get(donor) != self.groups[f]:
                continue
            self.token.raise_if_cancelled()
            rgb, safe = self._donor(donor)
            H = crop @ self.poses[f] @ np.linalg.inv(self.poses[donor])
            warped = cv.warpPerspective(rgb, H, (r-l, b-t), flags=cv.INTER_LINEAR)
            valid = cv.warpPerspective(safe, H, (r-l, b-t), flags=cv.INTER_LINEAR) == 255
            if not (valid & (mask > 0)).any():
                continue
            warped, valid = _refine_warp(cv, gray, warped, valid, outside)
            known = valid & outside
            if known.sum() < min(80, max(12, outside.size // 12)):
                continue
            # Correct modest exposure drift using paired, genuinely visible background.
            samples = (source[known] - warped[known])[::4]
            bias = np.median(samples, axis=0)
            if np.median(np.max(np.abs(_tone(source[known][::4]) - _tone(warped[known][::4] + bias)), axis=1)) > .055:
                continue
            aligned = warped + bias.astype(np.float32)
            valid = _locally_aligned(cv, source, aligned, known, valid)
            candidates.append(aligned)
            validity.append(valid)
        return candidates, validity

    def nearest_clear(self, frame):
        from bisect import bisect_left

        candidates = self.clear_frames.get(self.groups.get(frame), ())
        index = bisect_left(candidates, frame)
        return sorted(candidates[max(0, index-2):index+2], key=lambda other: abs(other-frame))[:2]

    def _region(self, f, bounds, source, generated, mask, match_edges):
        matched = _shoulder(source, generated, mask) if match_edges else generated
        candidates, validity = self._samples(f, bounds, source, mask)
        if len(candidates) < 2:
            return matched
        stack = np.stack(candidates)
        valid = np.stack(validity)
        sorted_rgb = np.sort(np.where(valid[:, :, :, None], stack, np.inf), axis=0)
        count = valid.sum(axis=0)
        middle = np.maximum(0, (count - 1) // 2)[None, :, :, None]
        reference = np.take_along_axis(sorted_rgb, middle, axis=0)[0]
        reference[count == 0] = 0
        discrepancy = np.max(np.abs(_tone(stack) - _tone(reference)), axis=3)
        agreement = valid & (discrepancy < .055)
        # Pick an actual observed sample. A color-channel median alone softens texture.
        ranks = np.arange(len(candidates), dtype=np.float32)[:, None, None] * .001
        best = np.argmin(np.where(valid, discrepancy + ranks, np.inf), axis=0)
        observed = np.take_along_axis(stack, best[None, :, :, None], axis=0)[0]
        observed[count == 0] = 0
        confidence = (agreement.sum(axis=0) >= 2).astype(np.float32)
        confidence *= ndimage.gaussian_filter(confidence, 2)
        # Keep native grain where the current plate already agrees with uncovered footage.
        difference = np.max(np.abs(_tone(source) - _tone(observed)), axis=2)
        close = np.clip(1 - (difference - .010) / .025, 0, 1)
        close *= np.clip(1 - (ndimage.gaussian_filter(difference, 1.3) - .014) / .028, 0, 1)
        # Faint cast shadows can pass a per-pixel color test. A spatially coherent loss of
        # light still needs correction. Restore that low-frequency difference with native grain.
        weight = confidence * np.clip(1 - difference / .065, 0, 1)
        support = ndimage.gaussian_filter(weight, 5)
        lift = ndimage.gaussian_filter((observed - source) * weight[:, :, None], (5, 5, 0))
        lift /= np.maximum(support[:, :, None], .01)
        dimming = np.mean(_tone(source + lift) - _tone(source), axis=2)
        shadow = np.clip((dimming - .0025) / .008, 0, 1) * np.clip(support / .35, 0, 1)
        observed += close[:, :, None] * (source + shadow[:, :, None] * lift - observed)
        alternative = source + mask[:, :, None] * (observed - source)
        return matched + confidence[:, :, None] * (alternative - matched)

    def apply(self, frame, source, generated, mask, strength, *, match_edges=True):
        ys, xs = np.nonzero(mask > 0)
        if not len(xs) or strength == 0:
            return
        h, w = mask.shape
        left, top, right, bottom = int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)
        pending = []
        for y in range(top, bottom, 480):
            for x in range(left, right, 480):
                self.token.raise_if_cancelled()
                r, b = min(x+480, right), min(y+480, bottom)
                if not mask[y:b, x:r].any():
                    continue
                l0, t0, r0, b0 = max(0, x-72), max(0, y-72), min(w, r+72), min(h, b+72)
                area = np.s_[t0:b0, l0:r0]
                plate = np.stack([source[c][area] for c in 'RGB'], axis=2).astype(np.float32)
                base = np.stack([generated[c][area] for c in 'RGB'], axis=2).astype(np.float32)
                result = self._region(frame, (l0, t0, r0, b0), plate, base, mask[area], match_edges)
                core = np.s_[y-t0:b-t0, x-l0:r-l0]
                selected = mask[y:b, x:r] > 0
                initial = base[core][selected]
                blended = initial + strength * (result[core][selected] - initial)
                pending.append((np.s_[y:b, x:r], selected, blended))
        # Every tile must read the same immutable generation in its overlap.
        for area, selected, blended in pending:
            for i, c in enumerate('RGB'):
                generated[c][area][selected] = blended[:, i]
