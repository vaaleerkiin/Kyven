"""Motion-assisted straight RGB recovery. All coordinate maps use top-left pixel centres."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from kyven.cancellation import CancellationToken
from kyven.refine.edge_extend import extend_rgb


@dataclass(frozen=True)
class Settings:
    extend_size: int = 16
    temporal_radius: int = 2
    temporal_strength: float = 0.85
    preserve_core: float = 0.98
    inner_band: int = 0

    def __post_init__(self) -> None:
        if not (
            0 <= self.extend_size <= 256
            and 0 <= self.temporal_radius <= 12
            and 0 <= self.temporal_strength <= 1
            and 0.9 <= self.preserve_core <= 1
            and 0 <= self.inner_band <= 24
        ):
            raise ValueError("Invalid edge settings")


@dataclass
class Frame:
    rgb: np.ndarray
    alpha: np.ndarray
    spatial: np.ndarray
    inward: np.ndarray
    distance: np.ndarray
    support: np.ndarray
    core: np.ndarray
    depth: np.ndarray
    detail: np.ndarray
    donor_trust: np.ndarray | None = None


def sample(image: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Sparse bilinear STMap. Chunk queries to respect OpenCV's short index limit."""
    if len(xy) > 32000:
        return np.concatenate(
            [sample(image, chunk) for chunk in np.array_split(xy, len(xy) // 32000 + 1)]
        )
    return cv2.remap(image, xy[:, None, :], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)[
        :, 0
    ]


def squared(x: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", x, x)


def blur(x: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), sigma)


def _rim_trust(rgb, depth, soft, estimate, band):
    """Reject the tail of a bright background ramp inside an already opaque matte."""
    y, x = np.where(soft)
    if not len(x):
        return np.ones_like(depth)
    # Follow the normal towards the outside. A fading bright backing can pass
    # a per-pixel colour test and produce a narrow second contour.
    field = blur(depth, 1.5)
    normal = np.stack([cv2.Sobel(field, -1, i, 1 - i)[y, x] for i in (1, 0)], axis=1)
    normal /= np.maximum(np.sqrt(squared(normal))[:, None], 1e-5)
    xy = np.stack((x, y), axis=1).astype(np.float32)
    outer = sample(blur(rgb, 0.8), xy - normal * min(band, 4))
    bright = np.maximum(outer - np.maximum(estimate, rgb[y, x]), 0)
    risk = squared(bright) / (0.00065 + 0.06 * squared(estimate))
    # Leave dark fine texture intact. A true interior highlight that is
    # brighter than its surroundings has no outward rise.
    above = np.maximum(rgb[y, x] - estimate, 0)
    aligned = np.einsum("ij,ij->i", above, bright)
    match = aligned / np.sqrt(squared(above) * squared(bright) + 1e-13)
    trust = np.ones_like(depth)
    trust[y, x] = 1 - np.clip(1.5 * match, 0, 1) * (risk / (1 + risk))
    return trust


def prepare(rgb: np.ndarray, a: np.ndarray, cfg: Settings, token: CancellationToken) -> Frame:
    # Kyven provides the basic spatial estimate, including the no-core fallback.
    base = extend_rgb(rgb, a, 0, token)
    depth = cv2.distanceTransform((a >= cfg.preserve_core).astype(np.uint8), cv2.DIST_L2, 5)
    core = depth > cfg.inner_band
    inside = cv2.erode(a, np.ones((3, 3), np.uint8)) >= 0.98
    if cfg.inner_band and (depth >= 5).any():
        inside = (depth >= 5) & (a >= 0.98)
    if not inside.any():
        inside = a >= 0.98
    if not inside.any():
        return Frame(
            rgb,
            a,
            base,
            np.zeros((*a.shape, 2), np.float32),
            np.full_like(a, np.inf),
            inside,
            core,
            depth,
            np.zeros_like(a),
        )
    distance, ij = distance_transform_edt(~inside, return_indices=True)
    near = ij[::-1].transpose(1, 2, 0).astype(np.float32)
    # Smooth the Voronoi boundaries of the nearest-core estimate, not the plate.
    spread = rgb[ij[0], ij[1]]
    seed = blur(spread, 1.65)
    soft = (a > 0) & ~core & (distance <= 36)
    v = a[soft, None]
    # Avoid bringing back bright background at soft silhouettes. Retain more detail
    # as alpha approaches the core. Very isolated translucent islands keep the fallback.
    keep = (v**6) * (0.35 + 0.65 * np.clip((v - 0.83) / 0.15, 0, 1))
    estimate = seed[soft]
    detail = np.zeros_like(a)
    donor_trust = None
    if cfg.inner_band:
        # A clipped alpha may mark contaminated RGB as opaque. Give deeper samples
        # greater weight and reject plate-colour outliers close to the silhouette.
        reliability = np.minimum(depth / 9, 1) ** 6
        # A soft highlight on the original parking lot must not dominate the
        # linear RGB average. Bias the guide only, never compress the HDR plate.
        reliability *= (0.12 / (0.035 + rgb.mean(axis=2).clip(0))) ** 1.5
        for sigma in (8.0, 4.0):
            w = blur(reliability, sigma)[soft, None]
            avg = blur(rgb * reliability[..., None], sigma)[soft] / np.maximum(w, 1.0e-8)
            estimate += (avg - estimate) * np.clip(w / 0.0003, 0, 1)
        d = np.maximum(0, depth[soft, None] - 1) / max(1, cfg.inner_band - 1)
        # Preserve dark texture and detail in the plate. Strong positive residuals
        # from a bright backing require stricter rejection on this shot.
        contrast = rgb[soft] - estimate
        scale = 0.001 + 0.095 * squared(estimate)
        scale *= np.where(contrast.mean(axis=1) < 0, 5.0, 1.0)
        diff = (squared(contrast) / scale)[:, None]
        # A near-opaque value alone is not evidence that the plate is clean.
        # Restore plate detail gradually from the interior only. Mixing in
        # moderate residuals right at the boundary creates a one-pixel rim.
        t = np.clip((depth[soft, None] - 1) / 4, 0, 1)
        safe = t * t * (3 - 2 * t)
        # A small dip in matte density inside a dark textured area (watch strap)
        # must not erase the texture. Require coverage throughout a neighbourhood.
        covered = cv2.erode(a, np.ones((7, 7), np.uint8))[soft, None]
        darker = -contrast.mean(axis=1, keepdims=True) / (
            0.01 + np.abs(estimate).mean(axis=1, keepdims=True)
        )
        safe = np.maximum(safe, np.clip(darker * 4, 0, 1) * np.clip((covered - 0.55) / 0.3, 0, 1))
        donor_trust = _rim_trust(rgb, depth, soft, estimate, cfg.inner_band)
        keep = np.maximum(d**8, safe * v**4 * donor_trust[soft, None] / (1 + diff**2))
        # A bright feature against a *darker* backing (e.g. a shoe sole) should
        # survive. Require support on the outside as well as solid coverage.
        luma = rgb.mean(axis=2)
        outside = (a < 0.015).astype(np.float32)
        den = blur(outside, 8.0)[soft, None]
        backing = blur(luma * outside, 8.0)[soft, None] / np.maximum(den, 1.0e-6)
        highlight = np.clip((luma[soft, None] - 1.5 * backing - 0.035) / 0.15, 0, 1)
        highlight *= np.clip(den / 0.02, 0, 1) * np.clip((covered - 0.55) / 0.3, 0, 1)
        # A bright background crossing the matte can also pass this test.
        # Defer restoration until another frame corroborates it.
        detail[soft] = (highlight * v**4)[:, 0]
    base[soft] = estimate + keep * (rgb[soft] - estimate)
    base[core] = rgb[core]
    return Frame(
        rgb, a, base, near, distance.astype(np.float32), inside, core, depth, detail, donor_trust
    )


def repair(src: Frame, dst: Frame, uv: np.ndarray, back: np.ndarray) -> np.ndarray:
    """Extend consistent inner motion, retaining raw boundary motion where it agrees."""
    out = uv.copy()
    y, x = np.where(src.support)
    if not len(y):
        return out
    target = np.stack((x, y), axis=-1).astype(np.float32) + uv[y, x]
    err2 = squared(uv[y, x] + sample(back, target))
    conf = np.zeros_like(src.alpha)
    conf[y, x] = (sample(dst.alpha, target) ** 2) / (1 + err2 / 4)
    den = blur(conf, 2.5)
    clean = blur(uv * conf[..., None], 2.5) / np.maximum(den[..., None], 1e-6)
    y, x = np.where((~src.support) & (src.distance < 40))
    if len(y):
        ix, iy = src.inward[y, x].astype(np.int32).T
        local = np.where((den[iy, ix] > 0.025)[:, None], clean[iy, ix], uv[iy, ix])
        raw = uv[y, x]
        trust = 1 / (1 + squared(raw - local) / 9)
        out[y, x] = local + (raw - local) * (0.8 * trust[:, None])
    return out


def step(
    xy: np.ndarray, forward: np.ndarray, backward: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compose the flow at the advected point, checking the reverse at its endpoint."""
    h, w = forward.shape[:2]
    shift = sample(forward, xy)
    q = xy + shift
    valid = (q[:, 0] >= 0) & (q[:, 1] >= 0) & (q[:, 0] <= w - 1) & (q[:, 1] <= h - 1)
    cycle = squared(shift + sample(backward, q))
    tolerance = 2.25 + 0.0016 * squared(shift)
    return q, valid * np.exp(-cycle / tolerance) * (cycle < 4 * tolerance)


def extend(straight: np.ndarray, a: np.ndarray, size: int) -> np.ndarray:
    """Reflect a short strip inward along the edge normal, gated by support."""
    if not size or not (a > 0).any() or not (a == 0).any():
        return straight
    source = a >= min(0.02, float(a.max()))
    dist, ij = distance_transform_edt(~source, return_indices=True)
    y, x = np.where((a == 0) & (dist <= size))
    if not len(y):
        return straight
    sy, sx = ij[:, y, x]
    start = np.stack((sx, sy), axis=-1).astype(np.float32)
    normal = start - np.stack((x, y), axis=-1).astype(np.float32)
    q = start + normal * np.minimum(1, 10 / dist[y, x, None]).astype(np.float32)
    fallback = straight[sy, sx]
    trust = np.clip((sample(a, q) - 0.08) * 2, 0, 1)
    trust *= np.clip(sample(a, (q + start) * 0.5) * 5, 0, 1)
    reflected = fallback + (sample(straight, q) - fallback) * trust[:, None]
    straight[y, x] = reflected
    return straight


def recover(
    n: int,
    frames: dict[int, Frame],
    flows: dict[tuple[int, int], np.ndarray],
    cfg: Settings,
    token: CancellationToken,
    validity: dict[int, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return straight RGB and two additive contribution maps (direct, inward)."""
    token.raise_if_cancelled()
    src = frames[n]
    a = src.alpha
    result = src.spatial.copy()
    maps = np.zeros((*a.shape, 2), np.float32)
    y, x = np.where((a >= 0.005) & ~src.core)
    if not (len(y) and cfg.temporal_radius and cfg.temporal_strength):
        return extend(result, a, cfg.extend_size), maps

    xy = np.stack((x, y), axis=-1).astype(np.float32)
    anchor = src.inward[y, x]
    near = src.distance[y, x] <= 24
    seed = result[y, x]
    sums = np.zeros_like(seed)
    weights = np.zeros((len(y), 2), np.float32)
    support = np.zeros(len(y), np.float32)
    observed = src.rgb[y, x]
    for direction in (-1, 1):
        p = np.concatenate((xy, anchor))
        path = np.ones(len(p), np.float32)
        i = n
        for k in range(1, cfg.temporal_radius + 1):
            token.raise_if_cancelled()
            j = i + direction
            if j not in frames:
                break
            if validity is not None:
                path *= sample(validity[i], p)
            p, cycle = step(p, flows[i, j], flows[j, i])
            if validity is not None:
                path *= sample(validity[j], p)
            target = frames[j]
            alpha = sample(target.alpha, p)
            path *= cycle
            # A flow-consistent, fully opaque bilinear footprint can act as a donor.
            confidence = path * np.clip((alpha - 0.98) / 0.018, 0, 1) * (0.72 ** (k - 1))
            if cfg.inner_band:
                confidence *= np.clip((sample(target.depth, p) - 1) / 4, 0, 1)
                if target.donor_trust is not None:
                    confidence *= sample(target.donor_trust, p)
            candidates = sample(target.rgb, p)
            for which, (candidate, weight) in enumerate(
                zip(np.split(candidates, 2), np.split(confidence, 2))
            ):
                # Prevent a plausible motion match on e.g. the sleeve from painting skin.
                delta = squared(candidate - seed)
                scale = 0.0025 + 0.18 * squared(seed)
                similarity = 1 / (1 + delta / scale)
                if which:
                    weight *= near * 0.42
                else:
                    same = squared(candidate - observed) / (0.001 + 0.12 * squared(observed))
                    support = np.maximum(support, weight * np.exp(-same))
                    # No local prior on thin islands. Trust a verified direct observation.
                    similarity = np.where(near, similarity, 1)
                weight *= similarity
                sums += candidate * weight[:, None]
                weights[:, which] += weight
            # Do not keep chaining through empty background / occlusions.
            path *= np.clip(alpha * 8, 0, 1)
            i = j

    total = weights.sum(axis=1)
    mix = cfg.temporal_strength / (0.65 + total)
    if validity is not None:
        mix *= validity[n][y, x]
    if cfg.inner_band:
        mix *= 1 - (src.depth[y, x] / cfg.inner_band) ** 2
    else:
        mix *= 1 - np.clip((a[y, x] - 0.82) / (cfg.preserve_core - 0.82), 0, 1) ** 2
    restored = src.detail[y, x] * np.clip(support * 2, 0, 1) * cfg.temporal_strength
    if validity is not None:
        restored *= validity[n][y, x]
    maps[y, x] = weights * (mix * (1 - restored))[:, None]
    estimate = seed + (sums - seed * total[:, None]) * mix[:, None]
    result[y, x] = estimate + (observed - estimate) * restored[:, None]
    return extend(result, a, cfg.extend_size), maps
