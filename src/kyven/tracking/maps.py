"""Rasterized reference meshes and subpixel point recovery from Nuke UV maps."""
from __future__ import annotations

import cv2
import numpy as np


def mesh_triangles(reference):
    minimum = np.floor(reference.min(axis=0)).astype(int) - 2
    maximum = np.ceil(reference.max(axis=0)).astype(int) + 2
    subdiv = cv2.Subdiv2D((*minimum, *(maximum - minimum)))
    for point in np.unique(reference.astype(np.float32), axis=0):
        subdiv.insert(tuple(point))
    result = []
    for vertices in subdiv.getTriangleList().reshape(-1, 3, 2):
        distances = np.linalg.norm(vertices[:, None] - reference[None], axis=-1)
        nearest = np.argmin(distances, axis=1)
        if distances[np.arange(3), nearest].max() < .01:
            result.append(nearest)
    if not result:
        raise ValueError("A deformable map needs at least three non-collinear reference tracks.")
    return result


def mesh_warp(shape, reference, current, triangles, enabled, stabilize):
    source, target = (reference, current) if stabilize else (current, reference)
    height, width = shape
    result = np.zeros((height, width, 2), dtype=np.float32)
    coverage = np.zeros((height, width), dtype=bool)
    crossed = coverage.copy()
    for triangle in triangles:
        if not enabled[triangle].all():
            continue
        src, dst = source[triangle], target[triangle]
        area = cv2.contourArea(src.astype(np.float32), oriented=True)
        other = cv2.contourArea(dst.astype(np.float32), oriented=True)
        if abs(area) < .001 or area * other <= 0:
            continue
        x1, y1 = np.maximum(0, np.ceil(src.min(axis=0) - 1e-5)).astype(int)
        x2, y2 = np.minimum((width - 1, height - 1), np.floor(src.max(axis=0) + 1e-5)).astype(int)
        if x1 > x2 or y1 > y2:
            continue
        y, x = np.ogrid[y1:y2 + 1, x1:x2 + 1]
        inverse = np.linalg.inv((src[1:] - src[0]).T)
        u = inverse[0, 0] * (x - src[0, 0]) + inverse[0, 1] * (y - src[0, 1])
        v = inverse[1, 0] * (x - src[0, 0]) + inverse[1, 1] * (y - src[0, 1])
        inside = (u >= -1e-5) & (v >= -1e-5) & (u + v <= 1 + 1e-5)
        uv = dst[0] + u[..., None] * (dst[1] - dst[0]) + v[..., None] * (dst[2] - dst[0])
        box = np.s_[y1:y2 + 1, x1:x2 + 1]
        overlaps = coverage[box] & inside
        crossed[box] |= overlaps & (np.linalg.norm(result[box] - uv, axis=-1) > .25)
        result[box][inside] = uv[inside]
        coverage[box] |= inside
    return result, coverage & ~crossed


def read_uv(path, alpha):
    import OpenEXR

    with OpenEXR.File(path, separate_channels=True) as image:
        channels = image.channels()
        rgb = [channels[name].pixels for name in ("R", "G")]
        valid = np.isfinite(rgb).all(axis=0)
        if alpha and "A" in channels:
            valid &= channels["A"].pixels > .5
    return np.stack(rgb, axis=-1), valid


def write_uv(path, uv, valid, pixel_aspect, domain=None):
    import OpenEXR

    domain = valid if domain is None else domain
    fields = {"R": np.where(domain, uv[..., 0], 0).astype(np.float32),
              "G": np.where(domain, uv[..., 1], 0).astype(np.float32),
              "B": np.zeros(valid.shape, dtype=np.float32), "A": valid.astype(np.float32)}
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "pixelAspectRatio": float(pixel_aspect)}
    with OpenEXR.File(header, fields) as image:
        image.write(str(path))


def read_flow(path):
    import OpenEXR

    with OpenEXR.File(path, separate_channels=True) as image:
        channels = image.channels()
        return [np.stack((channels[f"{name}.u"].pixels, -channels[f"{name}.v"].pixels), axis=-1)
                for name in ("forward", "backward")]


def compose_vectors(request):
    from pathlib import Path

    from .solve import read_frame

    frames, paths, holdout = request["frames"], request["paths"], request["holdout"]
    anchor = frames.index(request["reference"])
    reference = read_flow(paths[anchor])
    height, width = reference[0].shape[:2]
    y, x = np.indices((height, width), dtype=np.float32)
    xy = np.stack((x, y), axis=-1)
    identity = np.stack(((x + .5) / width, 1 - (y + .5) / height), axis=-1)
    coverage = np.ones((height, width), bool)
    if holdout:
        coverage &= read_frame(holdout[anchor]) < 128
    directory = Path(request["output"])
    directory.mkdir(exist_ok=True, parents=True)
    aspect = request["pixel_aspect"]
    write_uv(directory / f"uv.{frames[anchor]:04d}.exr", identity, coverage, aspect)
    for direction in (1, -1):
        current_uv, valid, previous = identity, coverage, reference
        outgoing = int(direction > 0)
        for index in range(anchor + direction, len(frames) if direction > 0 else -1, direction):
            flows = read_flow(paths[index])
            if flows[0].shape[:2] != (height, width):
                raise ValueError("Vector format changes within the sequence.")
            flow = flows[outgoing]
            where = xy + flow
            finite = np.isfinite(where).all(axis=-1)
            where[~finite] = -1
            reverse = cv2.remap(previous[1 - outgoing], where, None, cv2.INTER_LINEAR)
            threshold = request["consistency"]
            consistent = np.isfinite(reverse).all(axis=-1)
            if threshold > 0:
                consistent &= np.linalg.norm(flow + reverse, axis=-1) <= threshold
            transported = cv2.remap(valid.astype(np.float32), where, None, cv2.INTER_LINEAR)
            current_uv = cv2.remap(current_uv, where, None, cv2.INTER_LINEAR)
            valid = (transported >= .999) & finite & consistent
            if holdout:
                valid &= read_frame(holdout[index]) < 128
            write_uv(directory / f"uv.{frames[index]:04d}.exr", current_uv, valid, aspect)
            previous = flows
            print(f"Frame {frames[index]}", flush=True)
    return {}


def invert_uv(uv, valid, tear):
    """Invert locally one-to-one UV by splatting seeds and refining their source pixels."""
    height, width = valid.shape
    y, x = np.indices((height, width), dtype=np.float32)
    target = np.stack((x, y), axis=-1)
    mapped = np.stack((uv[..., 0] * width - .5, (1 - uv[..., 1]) * height - .5), axis=-1)
    derivative_x = np.gradient(mapped, axis=1)
    derivative_y = np.gradient(mapped, axis=0)
    jacobian = np.concatenate((derivative_x, derivative_y), axis=-1)
    a, b, c, d = np.moveaxis(jacobian, -1, 0)
    accepted = valid & (np.abs(a * d - b * c) > 1e-4)
    if tear > 0:
        accepted &= (np.linalg.norm(derivative_x, axis=-1) <= tear)
        accepted &= (np.linalg.norm(derivative_y, axis=-1) <= tear)
    accepted &= ((mapped[..., 0] >= -.5) & (mapped[..., 0] < width - .5)
                 & (mapped[..., 1] >= -.5) & (mapped[..., 1] < height - .5))
    sources = np.flatnonzero(accepted)
    if not len(sources):
        return np.zeros_like(uv), np.zeros_like(valid)
    destination = mapped.reshape(-1, 2)[sources]
    rounded = np.rint(destination).astype(np.int32)
    pixel = rounded[:, 1] * width + rounded[:, 0]
    error = np.square(destination - rounded).sum(axis=-1)
    order = np.argsort(error, kind="stable")[::-1]
    seeds = np.full(height * width, -1, dtype=np.int32)
    seeds[pixel[order]] = sources[order]
    holes = (seeds.reshape(height, width) < 0).astype(np.uint8)
    distance, nearest = cv2.distanceTransformWithLabels(
        holes, cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL)
    yy, xx = np.unravel_index(seeds[seeds >= 0][nearest - 1], (height, width))
    position = np.stack((xx, yy), axis=-1).astype(np.float32)
    for _ in range(5):
        actual = cv2.remap(mapped, position, None, cv2.INTER_LINEAR)
        j = cv2.remap(jacobian, position, None, cv2.INTER_LINEAR)
        a, b, c, d = np.moveaxis(j, -1, 0)
        det = a * d - b * c
        dx, dy = np.moveaxis(target - actual, -1, 0)
        det = np.where(np.abs(det) > 1e-4, det, np.inf)
        change = np.stack(((d * dx - c * dy) / det, (a * dy - b * dx) / det), axis=-1)
        position += np.nan_to_num(change, nan=0., posinf=0., neginf=0.).clip(-4, 4)
    actual = cv2.remap(mapped, position, None, cv2.INTER_LINEAR)
    coverage = cv2.remap(accepted.astype(np.float32), position, None, cv2.INTER_LINEAR)
    good = (distance <= 8) & (coverage >= .999) & (
        np.linalg.norm(actual - target, axis=-1) < .09)
    inverse = np.stack(((position[..., 0] + .5) / width,
                        1 - (position[..., 1] + .5) / height), axis=-1)
    return inverse, good


def bake_inverse(request):
    from pathlib import Path

    for frame, path in zip(request["frames"], request["paths"]):
        uv, valid = read_uv(path, request["alpha"])
        if min(valid.shape) < 2:
            raise ValueError("Inverse UV requires a map at least 2 × 2 pixels.")
        inverse, coverage = invert_uv(uv, valid, request["tear"])
        write_uv(Path(request["output"]) / f"uv.{frame:04d}.exr", inverse, coverage,
                 request["pixel_aspect"])
        print(f"Frame {frame}", flush=True)
    return {}


def triangles_around(uv, valid, x, y, limit, scale):
    height, width = valid.shape
    for top in range(max(0, y - 2), min(height - 1, y + 2)):
        for left in range(max(0, x - 2), min(width - 1, x + 2)):
            for offsets in (((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 1), (0, 1))):
                xy = np.asarray(offsets) + (left, top)
                tx, ty = xy.T
                if not valid[ty, tx].all():
                    continue
                vertices = uv[ty, tx] * scale
                sides = vertices[1:] - vertices[0]
                if limit > 0 and max(np.linalg.norm(sides[0]), np.linalg.norm(sides[1]),
                                     np.linalg.norm(vertices[2] - vertices[1])) > limit:
                    continue
                if abs(np.linalg.det(sides)) > 1e-5:
                    yield xy, vertices[0], sides


def reference_queries(uv, valid, points, tear, scale):
    result = []
    for point in points:
        x, y = np.floor(point).astype(int)
        candidates = triangles_around(uv, valid, x, y, tear, scale)
        matched = None
        for xy, start, sides in candidates:
            weights = np.linalg.solve((xy[1:] - xy[0]).T, point - xy[0])
            if min(weights) >= -1e-5 and weights.sum() <= 1 + 1e-5:
                matched = start + weights @ sides
                break
        if matched is None:
            raise ValueError("Place each reference point inside valid UV coverage.")
        result.append(matched)
    return result


def recover_queries(uv, valid, queries, previous, tear, scale):
    indices = np.flatnonzero(valid)
    positions = previous.copy()
    measured = np.zeros(len(queries), dtype=bool)
    if len(indices) == 0:
        return positions, measured
    values = uv.reshape(-1, 2)[indices] * scale
    for index, query in enumerate(queries):
        squared = np.square(values - query).sum(axis=1)
        count = min(8, len(squared))
        nearest = indices[np.argpartition(squared, count - 1)[:count]]
        candidates = []
        used = set()
        for row, column in zip(*np.unravel_index(nearest, valid.shape)):
            for xy, start, sides in triangles_around(uv, valid, column, row, tear, scale):
                key = tuple(xy.ravel())
                if key in used:
                    continue
                used.add(key)
                weights = np.linalg.solve(sides.T, query - start)
                if min(weights) >= -1e-5 and weights.sum() <= 1 + 1e-5:
                    candidates.append(xy[0] + weights @ (xy[1:] - xy[0]))
        if candidates:
            positions[index] = min(candidates, key=lambda pt: np.linalg.norm(pt - previous[index]))
            measured[index] = True
    return positions, measured


def track_uv(request):
    from .solve import repair

    paths, frames = request["paths"], request["frames"]
    anchor = frames.index(request["reference"])
    uv, valid = read_uv(paths[anchor], request["alpha"])
    shape = valid.shape
    scale = np.array(shape[::-1], dtype=np.float32)
    points = np.asarray(request["points"], dtype=np.float64)
    tear = request["tear"]
    queries = reference_queries(uv, valid, points, tear, scale)
    samples = np.zeros((len(frames), len(points), 2), dtype=np.float64)
    measured = np.zeros(samples.shape[:2], dtype=bool)
    samples[anchor], measured[anchor] = points, True
    for direction in (1, -1):
        previous = points.copy()
        for index in range(anchor + direction, len(frames) if direction > 0 else -1, direction):
            uv, valid = read_uv(paths[index], request["alpha"])
            if valid.shape != shape:
                raise ValueError("UV map format changes within the sequence.")
            positions, good = recover_queries(uv, valid, queries, previous, tear, scale)
            samples[index], measured[index] = positions, good
            previous[good] = positions[good]
            print(f"Frame {frames[index]}", flush=True)
    return {"frames": frames, "shape": list(shape), "reference": request["reference"],
            "points": repair(samples, measured, 0).tolist(), "measured": measured.tolist()}
