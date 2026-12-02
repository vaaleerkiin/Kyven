"""Verify residual point motion in native-pixel crops following an existing solve."""
import cv2
import numpy as np

from .solve import allowed, lk, patch_holdout, read_frame


def _crop(image, center, size):
    height, width = image.shape[:2]
    origin = np.rint(center - size / 2).astype(int)
    x, y = origin
    left, top = max(x, 0), max(y, 0)
    right, bottom = min(x + size, width), min(y + size, height)
    patch = np.zeros((size, size, 3), dtype=image.dtype)
    if right > left and bottom > top:
        patch[top-y:bottom-y, left-x:right-x] = image[top:bottom, left:right]
    return patch, origin


def _chroma(image):
    b, g, r = cv2.split(image.astype(np.float32))
    return np.stack((g - r, b - r), axis=-1)


def _marker_reference(image, seed, window):
    # Enable the circle fit only for an isolated, round, distinctly coloured reference.
    side = max(window)
    if side < 9:
        return None
    patch = cv2.getRectSubPix(image, (side * 2 + 1,) * 2, tuple(seed))
    channels = _chroma(patch)
    background = np.median(channels[[0, -1]], axis=(0, 1))
    direction = np.median(channels[side-1:side+2, side-1:side+2], axis=(0, 1)) - background
    contrast = np.linalg.norm(direction)
    if contrast < 24:
        return None
    direction /= contrast
    threshold = background @ direction + .32 * contrast
    binary = ((channels @ direction) > threshold).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for contour in contours:
        if cv2.pointPolygonTest(contour, (side, side), False) < 0 or len(contour) < 12:
            continue
        (x, y), (minor, major), _ = cv2.fitEllipse(contour)
        radius = (minor + major) / 4
        if (min(minor, major) < .78 * max(minor, major) or not 3 <= radius <= min(24, .65 * side)
                or np.linalg.norm([x-side, y-side]) > .45 * radius
                or cv2.contourArea(contour) < .85 * np.pi * radius ** 2):
            continue
        return direction, threshold, radius, np.array([side-x, side-y])
    return None


def _marker_position(crop, guess, model):
    direction, threshold, radius, offset = model
    extent = int(np.ceil(3 * radius + 5))
    origin = np.rint(guess).astype(int) - extent
    x, y = origin
    patch = crop[y:y+2*extent+1, x:x+2*extent+1]
    if patch.shape[:2] != (2*extent+1, 2*extent+1):
        return None
    binary = ((_chroma(patch) @ direction) > threshold).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour) / (np.pi * radius ** 2)
        if not .25 <= area <= 1.4:
            continue
        boundary = contour[:, 0].astype(np.float32)
        # Occlusion introduces an interior chord. Fit the surviving outer arc.
        centroid = boundary.mean(axis=0)
        axis = np.arange(-np.ceil(radius), np.ceil(radius)+.1, .5)
        grid = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2) + centroid
        distances = np.linalg.norm(grid[:, None] - boundary, axis=-1)
        errors = distances - radius
        costs = (np.minimum(errors ** 2, 2.25).mean(axis=1)
                 + np.maximum(errors - .6, 0).mean(axis=1) * 2)
        best = costs.argmin()
        support = np.abs(errors[best]) < 1.1
        if support.sum() < max(10, 2.25 * radius) or costs[best] > 1.45:
            continue
        center = grid[best]
        # Subpixel fit using only the accepted arc.
        arc = boundary[support] - center
        lengths = np.linalg.norm(arc, axis=1)
        correction = np.linalg.lstsq(arc / lengths[:, None], lengths - radius, rcond=None)[0]
        position = origin + center + correction + offset
        if np.linalg.norm(position - guess) <= 2 * radius:
            candidates.append(position)
    return candidates[0] if len(candidates) == 1 else None


def refine(request, ai):
    frames = request["frames"]
    anchor = frames.index(request["reference"])
    guide = np.asarray(request["guide"], dtype=np.float32)
    size = request.get("process_resolution") or request.get("crop_size") or (384 if request.get("tracking_model") == "BootsTAPIR" else 256)
    if not isinstance(size, int) or not 32 <= size <= 2048:
        raise ValueError("Refine crop size must be between 32 and 2048 source pixels.")
    window = tuple(max(5, min(size // 2 - 1, round(v))) // 2 * 2 + 1 for v in request["pattern"])
    image = read_frame(request["source"][anchor], color=True)
    if list(image.shape[:2]) != request["shape"]:
        raise ValueError("Source format has changed since tracking.")
    reference, origin = _crop(image, guide[anchor], size)
    seed = (guide[anchor] - origin).astype(np.float32)[None]
    holdouts = request.get("holdout") or []
    if holdouts:
        mask = read_frame(holdouts[anchor])
        if mask.shape != image.shape[:2]:
            raise ValueError("Occlusion must match the Source format.")
        if not allowed(guide[anchor:anchor+1], mask.shape, patch_holdout(mask, window))[0]:
            raise ValueError("The reference pattern overlaps the Occlusion matte.")
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    template = cv2.getRectSubPix(reference_gray, window, tuple(seed[0]))
    inner_window = tuple(max(7, (v // 2) | 1) for v in window)
    inner_template = cv2.getRectSubPix(reference_gray, inner_window, tuple(seed[0]))
    patterns = [(window, template, .65)]
    if min(window) >= 15 and inner_template.std() >= 5:
        patterns.append((inner_window, inner_template, .9))
    marker = _marker_reference(reference, seed[0], window)
    if ((template.std() < 2 and marker is None)
            or not allowed(guide[anchor:anchor+1], image.shape[:2], None)[0]):
        raise ValueError("The reference point needs visible texture inside the source.")
    if ai is not None:
        ai.initialize(reference, seed, (size, size))
    positions = guide.copy()
    accepted = [False] * len(frames)
    for direction in (1, -1):
        indexes = range(anchor + direction, len(frames) if direction > 0 else -1, direction)
        if not indexes:
            continue
        if ai is not None:
            ai.reset()
        for i in indexes:
            image = read_frame(request["source"][i], color=True)
            if list(image.shape[:2]) != request["shape"]:
                raise ValueError("Source format changed inside the tracking range.")
            crop, origin = _crop(image, guide[i], size)
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            guess = (guide[i] - origin).astype(np.float32)[None]
            starts = [guess]
            if ai is not None:
                proposal, visible = ai.predict(crop)
                if visible[0] >= .5 and np.isfinite(proposal).all():
                    starts.append(proposal.astype(np.float32))
            mask = read_frame(holdouts[i]) if holdouts else None
            if mask is not None:
                if mask.shape != image.shape[:2]:
                    raise ValueError("Occlusion must match the Source format.")
                if not allowed(guide[i:i+1], mask.shape, mask)[0]:
                    continue
            # Try the visible centre if an occluding edge spoils the full pattern.
            for patch_size, target, threshold in patterns:
                excluded = patch_holdout(mask, patch_size)
                radius = np.array(patch_size) // 2
                best = threshold
                for start in starts:
                    point, ok = lk(reference_gray, gray, seed, start, levels=1, window=patch_size)
                    absolute = point + origin
                    if (not ok[0] or not allowed(absolute, image.shape[:2], excluded)[0]
                            or np.any(point[0] < radius) or np.any(point[0] >= size - radius)
                            or np.any(absolute[0] < radius)
                            or np.any(absolute[0] >= np.array(image.shape[1::-1]) - radius)):
                        continue
                    patch = cv2.getRectSubPix(gray, patch_size, tuple(point[0]))
                    score = cv2.matchTemplate(patch, target, cv2.TM_CCOEFF_NORMED)[0, 0]
                    if score > best:
                        best = score
                        positions[i] = absolute[0]
                        accepted[i] = True
                if accepted[i]:
                    break
            if marker is not None:
                marker_point = _marker_position(crop, guess[0], marker)
                if marker_point is not None:
                    absolute = (marker_point + origin)[None]
                    if allowed(absolute, image.shape[:2], patch_holdout(mask, window))[0]:
                        positions[i] = absolute[0]
                        accepted[i] = True
            print(f"Frame {frames[i]} | {'Refined' if accepted[i] else 'Kept guide'}", flush=True)
    return {"points": positions.tolist(), "accepted": accepted, "crop_size": size}
