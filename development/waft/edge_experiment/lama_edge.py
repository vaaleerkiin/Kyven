# SPDX-License-Identifier: Apache-2.0
"""Experimental straight RGB recovery from a generated plate and an artist matte.

Use render(generate(frames, models_dir)) to stream straight linear sRGB and
the original alpha. Approximates foreground colours and does not restore HDR.
For existing plates, render() accepts linear arrays directly. No Nuke callbacks.
"""

from pathlib import Path

import cv2
import numpy as np

from kyven.cancellation import CancellationToken
from kyven.inpaint.providers.big_lama import BigLamaProvider
from kyven.models.catalog import ModelCatalog
from kyven.refine.providers.background_matting import BackgroundMattingProvider
from kyven.refine.temporal_edge import extend


def linear(s):
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def generate(frames, models_dir, device="auto", dilate=4, roi=None):
    """Feed fixed-size (straight sRGB float 0..1, alpha) pairs. No on-disk frames.

    roi is a (rows, cols) slice pair within the larger inference area. A new
    iterator is required at scene cuts. Models are loaded from the local catalog.
    """
    import torch

    if not 0 <= dilate <= 64:
        raise ValueError("Invalid matte expansion")
    catalog = ModelCatalog.builtin()
    ls = catalog.get("big-lama-native")
    ms = catalog.get("background-matting-v2")
    lama = BigLamaProvider(str(Path(models_dir) / ls.filename), ls.sha256, device)
    bg = BackgroundMattingProvider(Path(models_dir) / ms.filename, ms.sha256, device)
    token = CancellationToken()
    model = lama._load()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate + 1, 2 * dilate + 1))
    if roi is None:
        roi = np.s_[:, :]
    for rgb, a in frames:
        rgb = np.asarray(rgb, dtype=np.float32)
        a = np.asarray(a, dtype=np.float32)
        if a.ndim != 2 or rgb.shape != (*a.shape, 3):
            raise ValueError("Expected matched RGB and alpha")
        if not (
            np.isfinite(rgb).all()
            and np.isfinite(a).all()
            and rgb.min() >= 0
            and rgb.max() <= 1
            and a.min() >= 0
            and a.max() <= 1
        ):
            raise ValueError("Expected finite normalized input")
        h, w = a.shape
        mask = cv2.dilate((a > 0.018).astype(np.uint8), kernel)
        x = np.pad(rgb, ((0, -h % 8), (0, -w % 8), (0, 0)), mode="reflect")
        m = np.pad(mask, ((0, -h % 8), (0, -w % 8)), mode="edge")
        with torch.inference_mode():
            j = model(
                torch.from_numpy(x.transpose(2, 0, 1)[None]).to(lama._device),
                torch.as_tensor(m[None, None], device=lama._device, dtype=torch.float32),
            )
            pred = j[0].permute(1, 2, 0).cpu().numpy()[:h, :w].clip(0, 1)
            del j
        plate = linear(np.where(mask[:, :, None] > 0, pred, rgb))
        p = linear(rgb)
        fg, mat = bg.predict(p, plate, token)
        yield p[roi], a[roi], plate[roi], fg[roi], mat[roi]


def interior(mask):
    return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)


def local_stats(rgb, weights):
    # Average only over trusted samples. Fall back to the wider neighborhood
    # wherever the closest interior/exterior is farther from the pixel.
    samples = np.dstack((weights, rgb * weights[..., None], weights * np.mean(rgb**2, axis=-1)))
    stats = None
    for radius in (25, 12, 6):
        w = radius * 2 + 1
        avg = cv2.boxFilter(samples, -1, (w, w), borderType=cv2.BORDER_REPLICATE)
        if stats is None:
            stats = avg
        else:
            amount = np.clip((avg[:, :, :1] - 0.02) * 8, 0, 1)
            stats += (avg - stats) * amount
    support = stats[:, :, 0]
    values = stats[:, :, 1:] / np.maximum(support[:, :, None], 1e-6)
    mean = values[:, :, :3]
    var = np.maximum(values[:, :, 3] - np.mean(mean * mean, axis=-1), 0)
    return mean, var, np.minimum(1, support * 30)


def repair(rgb, alpha, plate, neural, matte):
    inside = interior(alpha >= 0.98)
    guard = np.clip((7 - inside) / 4, 0, 1)
    fg, vf, sf = local_stats(rgb, np.clip((inside - 4) / 3, 0, 1))
    outside = interior(alpha < 0.015)
    local, vb, sb = local_stats(rgb, np.clip((outside - 1) / 2, 0, 1))
    # Trust the inpaint near visible matching structure. Disagreement with
    # the nearby uncovered plate is common on trees and moving occluders.
    pred = cv2.GaussianBlur(plate, (7, 7), 1.25)
    variance = np.mean((pred - local) ** 2, axis=-1)
    reliable = (0.0015 + vb) / (0.0015 + vb + variance)
    blend = 1 - sb * (1 - 0.85 * reliable)
    bg = local + (pred - local) * blend[..., None]
    line = fg - bg
    contrast = np.sum(line * line, axis=-1)
    coverage = np.clip(np.sum((rgb - bg) * line, axis=-1) / (contrast + 1e-7), 0, 1)
    residual = rgb - bg - coverage[..., None] * line
    error = np.sum(residual**2, axis=-1)
    trust = contrast / (contrast + 0.0015 + 6 * vf + 3 * vb)
    trust *= np.exp(-error / (0.0004 + 0.038 * contrast + vf + vb))
    trust *= guard * sf
    delta = np.minimum(np.maximum(alpha - coverage, 0) * trust, alpha * 0.96)
    # Estimate how much the RGB moves from the interior towards the plate.
    miss = np.sum((rgb - fg) ** 2, axis=-1)
    spill = np.clip((1 - coverage) * 25, 0, 1)
    evidence = miss / (miss + 0.00025 + 2 * vf)
    aligned = np.exp(-error / (0.0005 + 0.1 * contrast + 3 * vb + vf))
    amount = np.clip(guard * sf * spill * evidence * np.minimum(1.3, 1.9 * aligned), 0, 1)
    amount = cv2.GaussianBlur(amount, (7, 7), 1.25)
    amount = np.minimum(guard, np.minimum(1, 1.45 * amount))
    # Use BGM detail only where both its colour and coverage are plausible.
    agreement = np.exp(-(((matte - alpha) / 0.25) ** 2))
    match = np.mean((neural - fg) ** 2, axis=-1)
    weight = agreement * reliable * np.clip(matte * 3, 0, 1)
    weight *= np.exp(-match / (0.0008 + 3 * vf))
    prior = fg + (neural - fg) * weight[..., None]
    clean = rgb + (prior - rgb) * amount[..., None]
    return np.where((alpha > 0)[..., None], clean, rgb), delta, amount


def motion_pair(first, second):
    """Bidirectional displacements in top-left pixel coordinates. No model weights."""

    def estimate(a, b):
        return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 5, 21, 4, 7, 1.5, 0)

    return estimate(first, second), estimate(second, first)


def align(center, neighbor, flow, reverse):
    """Reject disocclusions, uncertain tracks and mismatched matte edges."""
    h, w = center.shape
    y, x = np.indices((h, w), dtype=np.float32)
    u = x + flow[..., 0]
    v = y + flow[..., 1]

    def warp(plane):
        return cv2.remap(plane, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    residual = flow + warp(reverse)
    valid = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
    cycle2 = np.sum(residual**2, axis=-1)
    trust = valid * np.exp(-cycle2 / 2 - ((center - warp(neighbor)) / 0.24) ** 2)
    return warp, trust


def prepare(rgb, a, plate, fg, mat):
    clean, delta, amount = repair(rgb, a, plate, fg, mat)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    guide = (255 * np.sqrt(np.clip(gray, 0, 1))).astype(np.uint8)
    return a, clean, delta, amount, guide


def finish(frame, others, extend_size=16, alpha_mix=0.0):
    if not 0 <= alpha_mix <= 1 or not 0 <= extend_size <= 256:
        raise ValueError("Invalid mixing or extension settings")
    a, clean, delta, amount, _ = frame
    numerator = clean.copy()
    denominator = np.ones_like(a)
    alpha_num = delta.copy()
    alpha_den = np.ones_like(a)
    for (other, other_clean, change, other_amount, _), flow, reverse in others:
        warp, weight = align(a, other, flow, reverse)
        alpha_num += weight * warp(change)
        alpha_den += weight
        col = warp(other_clean)
        colour_agreement = np.mean((col - clean) ** 2, axis=-1)
        w = (
            weight
            * amount
            * warp(other_amount)
            * np.exp(-colour_agreement / (0.0007 + 0.02 * np.mean(clean**2, axis=-1)))
        )
        numerator += w[..., None] * col
        denominator += w
    color = numerator / denominator[..., None]
    aout = a - alpha_mix * np.minimum(alpha_num / alpha_den, delta * 1.12)
    color[aout == 0] = 0
    return extend(color, aout, extend_size), aout


def render(frames, extend_size=16, alpha_mix=0.0):
    """Stream (linear RGB, alpha, linear plate, BGM foreground, BGM alpha) tuples."""
    prepared = (prepare(*pair) for pair in frames)
    curr = next(prepared, None)
    previous = []
    while curr is not None:
        nxt = next(prepared, None)
        adj = previous.copy()
        if nxt is not None:
            if curr[0].shape != nxt[0].shape:
                raise ValueError("All frames must use the same ROI")
            forward, back = motion_pair(curr[-1], nxt[-1])
            adj.append((nxt, forward, back))
            previous = [(curr, back, forward)]
        yield finish(curr, adj, extend_size, alpha_mix)
        curr = nxt
