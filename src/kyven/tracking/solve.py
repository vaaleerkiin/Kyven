"""Reference-based tracking in top-left pixel-center coordinates."""
from __future__ import annotations

from itertools import pairwise

import cv2
import numpy as np

from .planar_border import ChromaBorder, PlanarBorder


def read_frame(path, *, color=False):
    from pathlib import Path

    from kyven.atomic_io import retry_share_io

    source = Path(path)
    data = np.frombuffer(retry_share_io(source.read_bytes, action="read tracking input"), dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE)
    if frame is None:
        raise ValueError(f"Cannot read tracking input {path}")
    return frame


def inside(points, shape, margin=0):
    height, width = shape[:2]
    return np.isfinite(points).all(axis=1) & (
        (points[:, 0] >= margin) & (points[:, 0] <= width - 1 - margin)
        & (points[:, 1] >= margin) & (points[:, 1] <= height - 1 - margin)
    )


def allowed(points, shape, holdout):
    good = inside(points, shape)
    if holdout is not None:
        x, y = np.rint(points[good]).astype(int).T
        good[good] = holdout[y, x] < 128
    return good


def patch_holdout(holdout, window):
    """Exclude centers whose sampling window intersects an occluder."""
    if holdout is None:
        return None
    return cv2.dilate(holdout, np.ones(window[::-1], np.uint8))


def visible_windows(points, shape, holdout, windows):
    visible = inside(points, shape)
    if holdout is not None:
        for window in set(windows):
            rows = [i for i, size in enumerate(windows) if size == window]
            visible[rows] = allowed(points[rows], shape, patch_holdout(holdout, window))
    return visible


def lk(source, target, points, guesses, *, levels, window=(21, 21)):
    """Refine the supplied guesses and reject ambiguous or inconsistent patches."""
    result = guesses.copy()
    valid = inside(points, source.shape, 6) & inside(guesses, target.shape, 6)
    if not valid.any():
        return result, valid
    start = points[valid].astype(np.float32).reshape(-1, 1, 2)
    estimate = guesses[valid].astype(np.float32).reshape(-1, 1, 2)
    settings = {"winSize": window, "maxLevel": levels,
                    "criteria": (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 35, .005),
                    "flags": cv2.OPTFLOW_USE_INITIAL_FLOW}
    end, ok, error = cv2.calcOpticalFlowPyrLK(source, target, start, estimate, **settings)
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(target, source, end, start.copy(), **settings)
    end = end.reshape(-1, 2)
    consistent = np.linalg.norm(back.reshape(-1, 2) - start.reshape(-1, 2), axis=1) < .8
    accepted = (ok[:, 0] != 0) & (reverse[:, 0] != 0) & consistent & (error[:, 0] < 24)
    result[valid] = end
    valid[valid] = accepted
    return result, valid


def _windows(values, default, count, limit):
    return [tuple((max(5, min(limit, round(value or fallback))) // 2) * 2 + 1
                  for value, fallback in zip(pair, default))
            for pair in (values or [default] * count)]


def _lk_windows(source, target, points, guesses, patterns, *, levels):
    result = guesses.copy()
    valid = np.zeros(len(points), dtype=bool)
    for window in set(patterns):
        indexes = [index for index, pattern in enumerate(patterns) if pattern == window]
        result[indexes], valid[indexes] = lk(
            source, target, points[indexes], guesses[indexes], levels=levels, window=window)
    return result, valid


def recover_points(reference, current, seeds, guesses, missing, holdout, patterns, searches):
    """Redetect an unambiguous reference patch inside a local search region."""
    recovered = guesses.copy()
    accepted = np.zeros(len(seeds), dtype=bool)
    height, width = current.shape
    exclusions = {}
    for index in np.flatnonzero(missing):
        size = patterns[index]
        half_x, half_y = (side // 2 for side in size)
        if not inside(seeds[index:index + 1], reference.shape, max(half_x, half_y))[0]:
            continue
        radius_x, radius_y = (side // 2 for side in searches[index])
        x, y = guesses[index]
        if not np.isfinite((x, y)).all():
            continue
        left, right = max(0, int(x) - radius_x), min(width, int(x) + radius_x + 1)
        top, bottom = max(0, int(y) - radius_y), min(height, int(y) + radius_y + 1)
        if right - left < size[0] or bottom - top < size[1]:
            continue
        patch = cv2.getRectSubPix(reference, size, tuple(seeds[index]))
        if patch.std() < 5:
            continue
        scores = cv2.matchTemplate(current[top:bottom, left:right], patch, cv2.TM_CCOEFF_NORMED)
        if holdout is not None:
            if size not in exclusions:
                exclusions[size] = cv2.dilate(holdout, np.ones(size[::-1], np.uint8))
            excluded = exclusions[size]
            blocked = excluded[top + half_y:bottom - half_y, left + half_x:right - half_x] >= 128
            scores[blocked] = -1
        _, score, _, (px, py) = cv2.minMaxLoc(scores)
        scores[max(0, py - 4):py + 5, max(0, px - 4):px + 5] = -1
        if score >= .8 and score - scores.max() >= .12:
            recovered[index] = (left + px + half_x, top + py + half_y)
            accepted[index] = True
    return recovered, accepted


def project(matrix, points):
    if matrix is None:
        return points.copy()
    return cv2.perspectiveTransform(points.astype(np.float64)[None], matrix)[0]


def fit_plane(source, target, corners, motion):
    if len(source) < 4:
        return None
    if motion == "Perspective":
        matrix, inliers = cv2.findHomography(source, target, cv2.USAC_MAGSAC, 2.0)
    elif motion == "Translation":
        offsets = target - source
        center = np.median(offsets, axis=0)
        inliers = np.linalg.norm(offsets - center, axis=1) <= 2.
        if not inliers.any():
            return None
        matrix = np.eye(3)
        matrix[:2, 2] = np.median(offsets[inliers], axis=0)
    elif motion in ("Similarity", "Affine"):
        estimate = cv2.estimateAffinePartial2D if motion == "Similarity" else cv2.estimateAffine2D
        affine, inliers = estimate(source, target, method=cv2.RANSAC, ransacReprojThreshold=2.)
        matrix = None if affine is None else np.vstack((affine, [0., 0., 1.]))
    else:
        raise ValueError(f"Unknown planar motion model: {motion}")
    if matrix is None or inliers is None:
        return None
    good = inliers.ravel().astype(bool)
    if good.sum() < max(4, .45 * len(source)):
        return None
    hull = cv2.convexHull(source[good].astype(np.float32))
    area = abs(cv2.contourArea(corners.astype(np.float32)))
    if cv2.contourArea(hull) < max(5, .012 * area):
        return None
    quad = project(matrix, corners).astype(np.float32)
    ratio = cv2.contourArea(quad, oriented=True) / cv2.contourArea(
        corners.astype(np.float32), oriented=True)
    if not np.isfinite(quad).all() or not cv2.isContourConvex(quad) or not .03 < ratio < 35:
        return None
    return matrix


def refine_plane(reference, current, seeds, corners, matrix, holdout, window, motion):
    """Measure residual subpixel motion after removing the candidate perspective."""
    height, width = reference.shape
    normalized = cv2.warpPerspective(current, matrix, (width, height),
                                     flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    refined, good = lk(reference, normalized, seeds, seeds, levels=0, window=window)
    target = project(matrix, refined)
    good &= allowed(target, current.shape, holdout)
    good &= np.linalg.norm(refined - seeds, axis=1) < 3.
    return fit_plane(seeds[good], target[good], corners, motion)


class ReferenceMatcher:
    def __init__(self, image, mask):
        self.detector = cv2.SIFT_create(nfeatures=2200)
        self.matcher = cv2.BFMatcher()
        self.points, self.descriptors = self.describe(image, mask)

    def describe(self, image, mask=None):
        keys, descriptors = self.detector.detectAndCompute(image, mask)
        points = np.array([key.pt for key in keys], dtype=np.float32).reshape(-1, 2)
        if descriptors is not None:
            descriptors = np.sqrt(descriptors / np.maximum(descriptors.sum(1, keepdims=True), 1))
        return points, descriptors

    def find(self, current, holdout, corners, motion):
        target, descriptors = self.describe(
            current, None if holdout is None else np.uint8(holdout < 128) * 255)
        if self.descriptors is None or descriptors is None or len(descriptors) < 2:
            return None
        pairs = self.matcher.knnMatch(self.descriptors, descriptors, k=2)
        good = [pair[0] for pair in pairs if len(pair) == 2
                and pair[0].distance < .76 * pair[1].distance]
        unique = {match.trainIdx: match for match in sorted(
            good, key=lambda match: match.distance, reverse=True)}
        if len(unique) < 8:
            return None
        query = [match.queryIdx for match in unique.values()]
        return fit_plane(self.points[query], target[list(unique)], corners, motion)


def repair(samples, measured, coast, support=None):
    """Bridge measurements and limit extrapolation at either end of the range."""
    result = samples.copy()
    for point in range(samples.shape[1]):
        keys = np.flatnonzero(measured[:, point])
        if not len(keys):
            continue
        channel = samples[:, point]
        correction = np.zeros_like(channel)
        if support is not None:
            correction = support[:, point]
        residual = channel[keys] - correction[keys]
        time = np.arange(len(channel))
        result[:, point] = np.column_stack(
            [np.interp(time, keys, values) for values in residual.T]) + correction
        for direction, key in ((-1, keys[0]), (1, keys[-1])):
            neighbors = keys[1:4] if direction < 0 else keys[-4:-1]
            if len(neighbors):
                velocity = np.median((channel[neighbors] - channel[key])
                                     / (neighbors - key)[:, None], axis=0)
            else:
                velocity = np.zeros(2)
            steps = (time - key) * direction
            outside = steps > 0
            result[outside, point] = channel[key] + (
                np.minimum(steps[outside], coast) * direction)[:, None] * velocity
            if support is not None:
                followed = outside & (np.linalg.norm(correction - correction[key], axis=1) > 0)
                result[followed, point] = channel[key] + correction[followed] - correction[key]
    return result


def group_motion(samples, measured):
    support = np.zeros_like(samples)
    for frame in range(1, len(samples)):
        common = measured[frame] & measured[frame - 1]
        step = np.median(samples[frame, common] - samples[frame - 1, common], axis=0
                         ) if common.any() else np.zeros(2)
        support[frame] = support[frame - 1] + step
    return support


def nearby_features(reference, seeds, patterns, searches, holdout, roi):
    """Reference landmarks near each point, outside the patch that can disappear."""
    groups = []
    height, width = reference.shape
    bounds = (0, 0, width, height) if roi is None else roi
    for (x, y), pattern, search in zip(seeds, patterns, searches):
        radius = min(256, max(48, max(pattern), max(search) // 2))
        l, b, r, t = (max(bounds[0], int(x) - radius), max(bounds[1], int(y) - radius),
                      min(bounds[2], int(x) + radius + 1), min(bounds[3], int(y) + radius + 1))
        if r - l < 5 or t - b < 5:
            groups.append(np.empty((0, 2), np.float32))
            continue
        patch = reference[b:t, l:r]
        mask = np.full(patch.shape, 255, np.uint8)
        if holdout is not None:
            mask[holdout[b:t, l:r] >= 128] = 0
        cv2.rectangle(mask, (int(x-l-pattern[0]/2), int(y-b-pattern[1]/2)),
                      (int(x-l+pattern[0]/2), int(y-b+pattern[1]/2)), 0, -1)
        corners = cv2.goodFeaturesToTrack(patch, 32, .015, 6, mask=mask)
        groups.append(corners.reshape(-1, 2) + np.float32([l, b]) if corners is not None
                      else np.empty((0, 2), np.float32))
    return groups


def context_position(reference, current, landmarks, seed, guess, holdout):
    if len(landmarks) < 5:
        return None
    found, good = lk(reference, current, landmarks, landmarks + (guess - seed), levels=2)
    good &= allowed(found, current.shape, holdout)
    if good.sum() < 5:
        return None
    matrix, inliers = cv2.estimateAffinePartial2D(
        landmarks[good], found[good], ransacReprojThreshold=1.5)
    if matrix is None or inliers.sum() < max(5, .65 * good.sum()):
        return None
    hull = cv2.convexHull(landmarks[good][inliers.ravel().astype(bool)])
    if cv2.pointPolygonTest(hull, tuple(map(float, seed)), True) < -6:
        return None
    return (matrix[:, :2] @ seed + matrix[:, 2]).astype(np.float32)


def bridge_point_gaps(solved, measured, request, read, patterns, searches, roi):
    """Track visible surroundings from both measured ends of an interior gap."""
    from functools import lru_cache

    @lru_cache(maxsize=3)
    def frame(index):
        image = read(request["source"][index])
        mask = read(request["holdout"][index]) if request.get("holdout") else None
        # context_position uses a 21-pixel LK window for its landmarks.
        return image, patch_holdout(mask, (21, 21))

    for row in range(measured.shape[1]):
        keys = np.flatnonzero(measured[:, row])
        for left, right in pairwise(keys):
            if right == left + 1:
                continue
            anchors = []
            for start, end in ((left, right), (right, left)):
                image, mask = frame(start)
                seed = solved[start, row].astype(np.float32)
                if not inside(seed[None], image.shape)[0]:
                    continue
                landmarks = nearby_features(image, [seed], [patterns[row]], [searches[row]],
                                            mask, roi)[0]
                other, other_mask = frame(end)
                target = solved[end, row].astype(np.float32)
                estimate = context_position(image, other, landmarks, seed, target, other_mask)
                if estimate is not None and np.linalg.norm(estimate - target) < 2:
                    anchors.append((image, seed, landmarks))
            if len(anchors) != 2:
                continue
            for index in range(left + 1, right):
                image, mask = frame(index)
                guess = solved[index, row].astype(np.float32)
                estimates = [context_position(source, image, landmarks, seed, guess, mask)
                             for source, seed, landmarks in anchors]
                first, last = estimates
                if first is None or last is None or np.linalg.norm(first - last) > 3:
                    continue
                weight = (index - left) / (right - left)
                solved[index, row] = (1 - weight) * first + weight * last


def mask_surface_corners(matte):
    """Four silhouette vertices in Nuke coordinates, winding from the lower left."""
    height = matte.shape[0]
    contours, _ = cv2.findContours(np.uint8(matte >= 128), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("The reference mask is empty.")
    hull = cv2.convexHull(max(contours, key=cv2.contourArea)).reshape(-1, 2).astype(float)
    if len(hull) < 3:
        raise ValueError("Draw a closed mask with a visible area on the reference frame.")
    if len(hull) == 3:
        # Trim one tip so a triangular matte also yields a non-degenerate CornerPin.
        a, b, c = hull
        hull = np.array([a + .2 * (c - a), a + .2 * (b - a), b, c])
    # Drop the vertex losing the least hull area until four actual boundary points remain.
    while len(hull) > 4:
        before = hull - np.roll(hull, 1, axis=0)
        after = np.roll(hull, -1, axis=0) - hull
        cost = np.abs(before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0])
        hull = np.delete(hull, cost.argmin(), axis=0)
    hull[:, 0] += .5
    hull[:, 1] = height - .5 - hull[:, 1]
    if cv2.contourArea(hull.astype(np.float32), oriented=True) < 0:
        hull = hull[::-1]
    start = np.argmin(hull.sum(axis=1))
    return np.roll(hull, -start, axis=0).tolist()


def feature_points(image, mask, limit, spacing, holdout=None):
    if mask.shape != image.shape or (holdout is not None and holdout.shape != image.shape):
        raise ValueError("Track Area and Occlusion must match the Source format.")
    selected = mask >= 128
    if holdout is not None:
        selected &= holdout < 128
    mask = selected.astype(np.uint8) * 255
    features = cv2.goodFeaturesToTrack(image, limit, .008, spacing, mask=mask)
    if features is None:
        return np.empty((0, 2), dtype=np.float32), mask
    return features.reshape(-1, 2), mask


def distributed_features(image, mask, strongest, limit, spacing):
    """Reserve support across the matte, including low-contrast surface detail."""
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < spacing * 4 or limit < 16:
        return strongest
    available = mask.copy()
    chosen = []
    for row in range(4):
        for col in range(4):
            left, right = x + w * col // 4, x + w * (col + 1) // 4
            top, bottom = y + h * row // 4, y + h * (row + 1) // 4
            tile = np.s_[top:bottom, left:right]
            local = cv2.goodFeaturesToTrack(image[tile], limit // 16, .01, spacing,
                                            mask=available[tile])
            if local is None:
                continue
            for point in local.reshape(-1, 2) + (left, top):
                chosen.append(point)
                cv2.circle(available, tuple(point.astype(int)), spacing - 1, 0, -1)
    for point in strongest:
        if len(chosen) == limit:
            break
        px, py = point.astype(int)
        if available[py, px]:
            chosen.append(point)
            cv2.circle(available, (px, py), spacing - 1, 0, -1)
    return np.float32(chosen).reshape(-1, 2)


def _edge_motion(previous, current, point, velocity, previous_mask, current_mask, radius):
    """Follow a nearby visible surface between frames even when its point is outside."""
    h, w = previous.shape
    bounds = np.clip(np.rint([point[0]-radius, point[1]-radius, point[0]+radius,
                              point[1]+radius]).astype(int), 0, [w, h, w, h])
    x, y, r, b = bounds
    if r-x < 32 or b-y < 32:
        return None
    previous_mask = patch_holdout(previous_mask, (21, 21))
    mask = None if previous_mask is None else (previous_mask[y:b, x:r] < 128).astype(np.uint8)
    features = cv2.goodFeaturesToTrack(previous[y:b, x:r], 96, .008, 8, mask=mask)
    if features is None or len(features) < 6:
        return None
    source = features.reshape(-1, 2) + np.float32([x, y])
    found, good = lk(previous, current, source, source + velocity, levels=3)
    good &= allowed(found, current.shape, patch_holdout(current_mask, (21, 21)))
    if good.sum() < 6:
        return None
    src, dst = source[good], found[good]
    matrix, flags = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=1.5)
    if matrix is None or flags.sum() < max(6, .75 * len(src)):
        return None
    hull = cv2.convexHull(src[flags.ravel().astype(bool)])
    area = cv2.contourArea(hull)
    distance = cv2.pointPolygonTest(hull, tuple(map(float, point)), True)
    if area < 200 or distance < -2 * np.sqrt(area):
        return None
    return (matrix[:, :2] @ point + matrix[:, 2]).astype(np.float32)


def reference_mask(shape, roi, mask):
    if mask is not None and mask.shape != shape:
        raise ValueError("Track Area must match the Source format.")
    if roi is None:
        return mask if mask is not None else np.full(shape, 255, np.uint8)
    x, y, r, t = roi
    result = np.zeros(shape, np.uint8)
    result[y:t, x:r] = 255 if mask is None else mask[y:t, x:r]
    return result


def track(request, ai=None):
    resolution = request.get("process_resolution")
    if ai is not None or not resolution:
        return _track(request, ai, read_frame)
    if resolution not in (128, 256, 384, 512):
        raise ValueError("Unsupported tracking process resolution.")
    source_shape = read_frame(request["source"][0]).shape
    h, w = source_shape
    size = tuple(max(1, round(edge * resolution / max(source_shape))) for edge in (w, h))
    scale = np.array(size) / (w, h)
    holdout_paths = set(request.get("holdout") or [])
    masks = holdout_paths.copy()
    masks.add(request.get("region"))

    def read_scaled(path):
        image = read_frame(path)
        if image.shape != source_shape:
            raise ValueError("Source and mattes must keep the reference format.")
        if path in holdout_paths and max(source_shape) > resolution:
            # Even a subpixel-width cable must survive downsampling.
            coverage = cv2.resize((image >= 128).astype(np.float32), size, interpolation=cv2.INTER_AREA)
            return np.uint8(coverage > 0) * 255
        interpolation = cv2.INTER_NEAREST if path in masks else (
            cv2.INTER_AREA if max(source_shape) > resolution else cv2.INTER_LINEAR)
        return cv2.resize(image, size, interpolation=interpolation)

    scaled = dict(request, points=(np.asarray(request["points"]) + .5) * scale - .5)
    for key, default in (("pattern_size", (21, 21)), ("search_size", (129, 129))):
        scaled[key] = np.asarray(request.get(key, default)) * scale
    for key in ("pattern_windows", "search_windows"):
        if request.get(key):
            scaled[key] = (np.asarray(request[key]) * scale).tolist()
    if request.get("roi"):
        scaled["roi"] = np.rint(np.asarray(request["roi"]) * np.tile(scale, 2)).astype(int)
    result = _track(scaled, None, read_scaled)
    result["shape"] = list(source_shape)
    result["points"] = ((np.asarray(result["points"]) + .5) / scale - .5).tolist()
    return result


def _track(request, ai, read_gray):
    frames = request["frames"]
    anchor = frames.index(request["reference"])
    reference = read_gray(request["source"][anchor])
    shape = reference.shape
    def color_frame(index):
        image = read_frame(request["source"][index], color=True)
        if image.shape[:2] != shape:
            image = cv2.resize(image, shape[::-1], interpolation=cv2.INTER_AREA)
        return image
    seeds = np.asarray(request["points"], dtype=np.float32)
    motion = request.get("planar_motion", "Perspective")
    planar = request["planar"]
    roi = request.get("roi")
    corners = seeds.copy()
    if not np.isfinite(seeds).all():
        raise ValueError("Tracking points must contain finite coordinates.")
    reference_holdout = read_gray(request["holdout"][anchor]) if request.get("holdout") else None
    if reference_holdout is not None and reference_holdout.shape != shape:
        raise ValueError("Occlusion must match the Source format.")
    if planar:
        plane_window = _windows(None, request.get("pattern_size", (21, 21)), 1, 255)[0]
        reference_holdout = patch_holdout(reference_holdout, plane_window)
        if not cv2.isContourConvex(corners) or cv2.contourArea(corners) < 64:
            raise ValueError("Set the four surface corners to a convex quadrilateral.")
        if request.get("region"):
            mask = read_gray(request["region"])
            if mask.shape != shape:
                raise ValueError("Track Area must match the Source format.")
        else:
            mask = np.zeros(shape, np.uint8)
            cv2.fillConvexPoly(mask, corners.round().astype(np.int32), 255)
        mask = reference_mask(shape, roi, mask)
        seeds, mask = feature_points(reference, mask, request.get("feature_count", 120), 12,
                                     reference_holdout)
        border = (PlanarBorder.from_reference(reference, mask, reference_holdout)
                  if motion == "Perspective" and request.get("region") else None)
        chroma = (ChromaBorder.from_reference(color_frame(anchor), mask, reference_holdout, border)
                  if border is not None else None)
        if border is None:
            seeds = distributed_features(reference, mask, seeds, request.get("feature_count", 120), 12)
        if len(seeds) < 4:
            raise ValueError("The reference needs four or more well-spread visible features.")
        matcher = ReferenceMatcher(reference, mask)
    if not allowed(seeds, shape, reference_holdout).all():
        raise ValueError("Tracking points must start visible inside the Source.")
    if roi is not None and not planar:
        x, y, r, t = roi
        if not ((seeds >= (x, y)) & (seeds < (r, t))).all():
            raise ValueError("Place all reference points inside the Manual ROI.")

    pattern = request.get("pattern_size", (21, 21))
    patterns = _windows(request.get("pattern_windows"), pattern, len(seeds), 255)
    template = _windows(request.get("pattern_windows"),
                        request.get("pattern_size", (17, 17)), len(seeds), 255)
    searches = _windows(request.get("search_windows"), request.get("search_size", (129, 129)),
                        len(seeds), 4095)
    search_limits = np.asarray(searches, dtype=np.float32) * .5

    if not planar and not visible_windows(seeds, shape, reference_holdout, patterns).all():
        raise ValueError("A reference pattern overlaps the Occlusion matte. Choose a visible reference frame or a smaller pattern.")

    count = 4 if planar else len(seeds)
    samples = np.zeros((len(frames), count, 2), dtype=np.float64)
    measured = np.zeros((len(frames), count), dtype=bool)
    contextual = np.zeros_like(measured)
    edge_support = {}
    neighbors = nearby_features(reference, seeds, patterns, searches, patch_holdout(reference_holdout, (21, 21)), roi
                                ) if ai is not None and not planar else []
    samples[anchor] = corners
    measured[anchor] = True
    if ai is not None:
        print("Stage Initializing reference features", flush=True)
        ai.initialize(request["source"][anchor], seeds, shape)
    print(f"Frame {frames[anchor]} | Reference | {len(seeds)} features", flush=True)

    for direction in (1, -1):
        previous = reference
        previous_holdout = reference_holdout
        previous_points = seeds.copy()
        velocity = np.zeros_like(seeds)
        previous_good = np.ones(len(seeds), dtype=bool)
        consistent_context = np.zeros(len(seeds), dtype=int)
        previous_matrix = np.eye(3)
        if ai is not None:
            ai.reset()
        for index in range(anchor + direction, len(frames) if direction > 0 else -1, direction):
            current = read_gray(request["source"][index])
            holdout = read_gray(request["holdout"][index]) if request.get("holdout") else None
            if current.shape != shape or (holdout is not None and holdout.shape != shape):
                raise ValueError("Source and Occlusion must keep the reference format.")
            if planar:
                holdout = patch_holdout(holdout, plane_window)
            guesses = project(previous_matrix, seeds) if planar else previous_points + velocity
            predicted = guesses.copy()
            found, local = _lk_windows(previous, current, previous_points, guesses, patterns,
                                       levels=2)
            local &= previous_good & allowed(found, shape, holdout)
            if not planar:
                local &= (np.abs(found - predicted) <= search_limits).all(axis=1)
            guesses[local] = found[local]
            use = np.zeros(len(seeds), dtype=bool)
            if ai is not None:
                proposed, confidence = ai.predict(request["source"][index])
                use = ~local & (confidence >= .5) & allowed(proposed, shape, holdout)
            if planar:
                border_frame = chroma.matte(color_frame(index)) if chroma else current
                active_border = chroma.border if chroma else border
                border_matrix = (active_border.transform(border_frame, holdout, previous_matrix)
                                 if active_border else None)
                matrix = border_matrix
                if matrix is None:
                    matrix = fit_plane(seeds[local], found[local], corners, motion)
                if matrix is None and use.any():
                    ai_points = guesses.copy()
                    ai_points[use] = proposed[use]
                    aligned, reliable = lk(reference, current, seeds, ai_points, levels=0,
                                           window=patterns[0])
                    reliable &= (local | use) & allowed(aligned, shape, holdout)
                    matrix = fit_plane(seeds[reliable], aligned[reliable], corners, motion)
                if matrix is None:
                    matrix = matcher.find(current, holdout, corners, motion)
                if matrix is None:
                    refined, good = lk(reference, current, seeds, guesses, levels=0,
                                       window=patterns[0])
                    good &= allowed(refined, shape, holdout)
                    matrix = fit_plane(seeds[good], refined[good], corners, motion)
                if matrix is not None and border_matrix is None:
                    fitted = refine_plane(reference, current, seeds, corners, matrix, holdout,
                                          patterns[0], motion)
                    if fitted is not None:
                        matrix = fitted
                if border is not None and border_matrix is None and matrix is not None:
                    # Features on one visible rim can fit a homography while the
                    # opposite rim swings freely. Confirm reacquisition before
                    # letting that extrapolation become the next search origin.
                    matrix = active_border.transform(border_frame, holdout, matrix)
                if matrix is not None:
                    samples[index] = project(matrix, corners)
                    measured[index] = True
                    previous_matrix = matrix
                    previous_points = project(matrix, seeds)
                    previous_good = allowed(previous_points, shape, holdout)
                else:
                    previous_good[:] = False
            else:
                refined, good = _lk_windows(reference, current, seeds, guesses, patterns, levels=1)
                good &= allowed(refined, shape, holdout)
                good &= (np.abs(refined - predicted) <= search_limits).all(axis=1)
                if (use & ~good).any():
                    ai_points = guesses.copy()
                    ai_points[use] = proposed[use]
                    aligned, reliable = _lk_windows(reference, current, seeds, ai_points,
                                                    patterns, levels=0)
                    reliable &= use & ~good & allowed(aligned, shape, holdout)
                    refined[reliable] = aligned[reliable]
                    good |= reliable
                keep = local & ~good
                refined[keep] = found[keep]
                good |= keep
                if holdout is not None:
                    good &= visible_windows(refined, shape, holdout, patterns)
                    good &= ~inside(predicted, shape) | allowed(predicted, shape, holdout)
                if not good.all():
                    # The target can reappear beside a still-covered prediction.
                    # Require a unique reference patch at its new visible location.
                    recovered, candidates = recover_points(
                        reference, current, seeds, predicted, ~good, holdout, template, searches)
                    aligned, reliable = _lk_windows(reference, current, seeds, recovered,
                                                    patterns, levels=0)
                    reliable &= candidates & visible_windows(aligned, shape, holdout, patterns)
                    reliable &= np.linalg.norm(aligned - recovered, axis=1) < 2
                    refined[reliable] = aligned[reliable]
                    good |= reliable
                if holdout is not None:
                    guesses[~good] = predicted[~good]
                measured[index] = good
                velocity[good & previous_good] = (refined - previous_points)[good & previous_good]
                velocity[good & ~previous_good] = 0
                refined[~good] = guesses[~good]
                context_mask = patch_holdout(holdout, (21, 21)) if neighbors else None
                for row, landmarks in enumerate(neighbors):
                    estimate = context_position(reference, current, landmarks, seeds[row],
                                                refined[row], context_mask)
                    if good[row]:
                        consistent = estimate is not None and np.linalg.norm(estimate - refined[row]) < 2
                        consistent_context[row] = consistent_context[row] + 1 if consistent else 0
                    elif consistent_context[row] >= 2 and estimate is not None:
                        refined[row] = estimate
                        contextual[index, row] = True
                for row in np.flatnonzero(~(good | contextual[index])):
                    radius = max(192, min(768, max(shape) // 3))
                    x, y = guesses[row]
                    if min(x, y, shape[1]-1-x, shape[0]-1-y) > max(patterns[row]):
                        continue
                    estimate = _edge_motion(previous, current, previous_points[row], velocity[row],
                                            previous_holdout, holdout, radius)
                    if estimate is not None:
                        refined[row] = estimate
                        velocity[row] = estimate - previous_points[row]
                        contextual[index, row] = True
                        edge_support.setdefault(str(frames[index]), []).append(int(row))
                samples[index] = refined
                previous_points = refined
                previous_good = good
            previous = current
            previous_holdout = holdout
            travel = "Forward" if direction > 0 else "Backward"
            if planar:
                quality = "plane measured" if measured[index, 0] else "plane unmeasured"
            else:
                quality = f"{measured[index].sum()}/{count} points measured"
                if contextual[index].any():
                    quality += f" | {contextual[index].sum()} inferred from nearby features"
            print(f"Frame {frames[index]} | {travel} | {quality}", flush=True)

    print("Stage Resolving trajectories", flush=True)
    support = group_motion(samples, measured) if not planar and count > 1 else None
    solved = repair(samples, measured | contextual, request["coast"], support)
    if not planar and not measured.all():
        bridge_point_gaps(solved, measured, request, read_gray, patterns, searches, roi)
    if planar:
        keys = np.flatnonzero(measured[:, 0])
        for index in np.flatnonzero(~measured[:, 0]):
            quad = solved[index].astype(np.float32)
            if not cv2.isContourConvex(quad) or cv2.contourArea(quad) < 1:
                nearest = keys[np.argmin(np.abs(keys - index))]
                nearest_quad = solved[nearest]
                solved[index] = nearest_quad + (quad.mean(axis=0) - nearest_quad.mean(axis=0))
    return {"frames": frames, "shape": list(shape), "points": solved.tolist(),
            "measured": measured.tolist(), "edge_support": edge_support}
