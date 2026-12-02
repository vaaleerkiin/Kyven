"""Source-anchored correction confined to an inward boundary band."""

from __future__ import annotations

import numpy as np


def match_local_boundary(generated, source, permission, sampling_mask):
    """Match colors across a removal seam, including context exposed by live Grow."""
    import cv2

    selected = np.asarray(permission) > 0
    bounds = cv2.boundingRect(selected.astype(np.uint8))
    x, y, width, height = bounds
    if not width or not height:
        return generated, {"applied": False}
    pad = 64
    top, left = max(0, y - pad), max(0, x - pad)
    bottom = min(selected.shape[0], y + height + pad)
    right = min(selected.shape[1], x + width + pad)
    if (bottom - top) * (right - left) > 2_000_000:
        return generated, {"applied": False}
    window = np.s_[top:bottom, left:right]
    mask = selected[window]
    if mask.all():
        return generated, {"applied": False}
    distance_out = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    clean = (~mask) & (np.asarray(sampling_mask)[window] == 0)
    outside_samples = clean & (distance_out <= 12)
    if np.count_nonzero(outside_samples) < 24:
        return generated, {"applied": False}
    distance_in = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    depth = float(distance_in.max())
    width = max(2, min(27, depth / 2))
    inside_samples = mask & (distance_in <= 5)
    inner_edge = mask & (distance_in <= 2)
    src = np.asarray(source)[window].astype(np.float32)
    patch = np.asarray(generated)[window].astype(np.float32)

    def local_mean(pixels, weights, sigma):
        weights = weights.astype(np.float32, copy=False)
        support = cv2.GaussianBlur(weights, (0, 0), sigma)
        mean = cv2.GaussianBlur(pixels * weights[..., None], (0, 0), sigma)
        return mean / np.maximum(support[..., None], 1e-4)

    context_mean = local_mean(src, outside_samples, 4)
    context_square = local_mean(src * src, outside_samples, 4)
    variance = np.maximum(context_square[inner_edge] - context_mean[inner_edge] ** 2, 0)
    variation = np.sqrt(variance).mean(axis=-1)
    pair_across_edge = depth >= 18 and np.median(variation) < 8
    if pair_across_edge:
        # Compare corresponding sides of the contour instead of averaging
        # the wall and ceiling together across the silhouette.
        outside_distance, outside_labels = cv2.distanceTransformWithLabels(
            (~outside_samples).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
        )
        plate_colors = np.zeros((int(outside_labels.max()) + 1, 3), dtype=np.float32)
        plate_colors[outside_labels[outside_samples]] = local_mean(src, outside_samples, 2)[outside_samples]
        patch_mean = local_mean(patch, inside_samples, 3)
        edge_delta = np.clip(plate_colors[outside_labels[inner_edge]] - patch_mean[inner_edge], -32, 32)
        edge_delta *= (np.clip((16 - outside_distance[inner_edge]) / 8, 0, 1)
                       * np.clip((8 - variation) / 5, 0, 1))[:, None]
        _, inside_labels = cv2.distanceTransformWithLabels(
            (~inner_edge).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL,
        )
        offsets = np.zeros((int(inside_labels.max()) + 1, 3), dtype=np.float32)
        offsets[inside_labels[inner_edge]] = edge_delta
        in_weight = np.clip(1 - distance_in / width, 0, 1) * mask
        band = in_weight > 0
        patch[band] += offsets[inside_labels[band]] * in_weight[band, None]
    else:
        # For thin repairs or busy texture, keep the existing gentle
        # calibration from paired exterior pixels.
        luminance = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
        dx = cv2.Sobel(luminance, cv2.CV_32F, 1, 0, scale=.125)
        dy = cv2.Sobel(luminance, cv2.CV_32F, 0, 1, scale=.125)
        weights = (clean & (distance_out <= 17)) / (1 + (dx * dx + dy * dy) / 100)
        support = cv2.GaussianBlur(weights, (0, 0), 12)
        change = local_mean(np.clip(src - patch, -32, 32), weights, 12)
        band = mask & (distance_in < 16) & (support > .01)
        fade = (1 - distance_in[band] / 16) ** 1.4
        patch[band] += change[band] * (fade * np.minimum(1, support[band] / .07))[:, None]
    # Keep the clean plate through small live Grow values. Begin the
    # transition farther out so the grown mask doesn't reveal a second rim.
    out_weight = np.clip((28 - distance_out) / 12, 0, 1)
    out_weight = out_weight**2 * (3 - 2 * out_weight) * clean
    patch += (src - patch) * out_weight[..., None]
    result = np.asarray(generated).copy()
    result[window] = np.clip(np.rint(patch), 0, 255).astype(np.uint8)
    return result, {"applied": True, "method": "paired_color_boundary" if pair_across_edge
                    else "exterior_color_boundary", "band_pixels": int(band.sum())}


def repair_boundary(generated, source, mask, width=24):
    import cv2
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu

    selected = np.asarray(mask) > 0
    result = np.asarray(generated).copy()
    distance = cv2.distanceTransform(selected.astype(np.uint8), cv2.DIST_L2, 5)
    band = selected & (distance <= width)
    if not band.any() or selected.all():
        result[~selected] = source[~selected]
        return result, {"applied": False}
    index = np.full(selected.shape, -1, dtype=np.int32)
    index[band] = np.arange(int(band.sum()))
    delta = np.asarray(source, dtype=np.float64) - result.astype(np.float64)
    outer = selected & ~cv2.erode(selected.astype(np.uint8), np.ones((3, 3), np.uint8),
                                 borderType=cv2.BORDER_CONSTANT, borderValue=1).astype(bool)
    clean = cv2.inpaint(np.asarray(source), selected.astype(np.uint8) * 255, 3,
                       cv2.INPAINT_NS).astype(np.float64)
    fixed = outer[band]
    rhs = np.zeros((int(band.sum()), 3))
    diagonal = np.full(len(rhs), 0.015)
    rows, cols, values = [], [], []
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ys, xs = np.nonzero(band)
        yy, xx = ys + dy, xs + dx
        valid = (yy >= 0) & (yy < band.shape[0]) & (xx >= 0) & (xx < band.shape[1])
        valid &= ~outer[ys, xs]
        ys, xs, yy, xx = ys[valid], xs[valid], yy[valid], xx[valid]
        ids, neighbors = index[ys, xs], index[yy, xx]
        diagonal[ids] += 1
        inner = neighbors >= 0
        rows.extend(ids[inner])
        cols.extend(neighbors[inner])
        values.extend(-np.ones(inner.sum()))
        anchor = ~selected[yy, xx]
        rhs[ids[anchor]] += delta[yy[anchor], xx[anchor]]
    diagonal[fixed] = 1
    rhs[fixed] = (clean - result.astype(np.float64))[outer]
    rows.extend(range(len(rhs)))
    cols.extend(range(len(rhs)))
    values.extend(diagonal)
    matrix = coo_matrix((values, (rows, cols)), shape=(len(rhs), len(rhs))).tocsc()
    correction = splu(matrix, permc_spec="MMD_AT_PLUS_A").solve(rhs)
    result[band] = np.clip(np.rint(result[band].astype(float) + correction), 0, 255)
    result[~selected] = source[~selected]
    return result, {
        "applied": True,
        "method": "screened-boundary-band",
        "band_pixels": int(band.sum()),
        "width": width,
        "interior_preserved": True,
    }
