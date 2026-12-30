# SPDX-License-Identifier: Apache-2.0
"""Experimental temporal refinement of an existing soft alpha matte.

Requires numpy, opencv-python, onnxruntime and Pillow. Use the two files listed
in HASHES from https://huggingface.co/withoutbg/snap/tree/main (Apache-2.0).
The second, coarse matting stage is skipped. Supply a linear coverage matte.
Example: for alpha in refine_sequence(Snap(weights_folder), pairs): ...
"""

from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as rt
from PIL import Image

REVISION = "a073b52b42bb515982d058e27319de8023b26d4f"
DEPTH = "depth_anything_v2_vits_slim.onnx"
REFINER = "snap_refiner_0.1.0.onnx"
HASHES = {
    DEPTH: "396bc234301510f59fd45ada24cbb72cdc7cf201f6578dfce76f42b67bc609f7",
    REFINER: "9c10a55fcb01f871b35acc5db03dc30a8c92a15c0e445d4d8ba3c8f4da3c3a80",
}


def session(root, key):
    path = Path(root) / key
    with path.open("rb") as file:
        digest = sha256()
        for block in iter(lambda: file.read(1048576), b""):
            digest.update(block)
    if digest.hexdigest() != HASHES[key]:
        raise ValueError(f"Unexpected weights for {key}")
    options = rt.SessionOptions()
    options.intra_op_num_threads = 4
    return rt.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def infer(model, array):
    tensor = np.ascontiguousarray(array.transpose(2, 0, 1)[None], dtype=np.float32)
    return model.run(None, {model.get_inputs()[0].name: tensor})[0].squeeze()


class Snap:
    def __init__(self, models):
        self.depth = session(models, DEPTH)
        self.refine = session(models, REFINER)

    def estimate(self, rgb, alpha):
        if rgb.dtype != np.uint8 or rgb.shape != (*alpha.shape, 3) or alpha.ndim != 2:
            raise ValueError("Expected uint8 RGB and matching 2D alpha")
        h, w = alpha.shape
        scale = 518 / min(h, w)
        size = tuple(14 * round(side * scale / 14) for side in (w, h))
        small = Image.fromarray(rgb).resize(size, Image.Resampling.BICUBIC)
        x = np.asarray(small, dtype=np.float32) / 255
        depth = infer(self.depth, (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225])
        depth = (depth - depth.min()) / max(np.ptp(depth), 1e-6)
        dep = Image.fromarray((255 * depth).astype("uint8")).resize(
            (w, h), Image.Resampling.LANCZOS
        )
        guide = np.dstack(
            (
                rgb.astype(np.float32) / 255,
                np.asarray(dep, dtype=np.float32) / 255,
                alpha.clip(0, 1),
            )
        )
        guide = np.pad(guide, ((0, -h % 32), (0, -w % 32), (0, 0)), mode="edge")
        return infer(self.refine, guide)[:h, :w].clip(0, 1)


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


def correction(alpha, prediction):
    """Only take away coverage. Keep the original inside and outside intact."""
    alpha = np.asarray(alpha, dtype=np.float32)
    if alpha.ndim != 2 or alpha.shape != prediction.shape:
        raise ValueError("Matte and prediction must be aligned 2D arrays")
    if not (np.isfinite(alpha).all() and np.isfinite(prediction).all()):
        raise ValueError("Non-finite matte or prediction")
    core_guard = np.clip((0.98 - alpha) / 0.15, 0, 1)
    return np.minimum(np.maximum(alpha - prediction, 0), 0.8 * np.maximum(alpha, 0)) * core_guard


def stabilize(alpha, delta, adjacent, strength=0.9):
    """Reconcile the proposed *change* over three frames, without blurring the matte."""
    if not 0 <= strength <= 1:
        raise ValueError("strength must be within [0,1]")
    numerator = delta.copy()
    denominator = np.ones_like(delta)
    for neighbor, change, flow, reverse in adjacent:
        warp, weight = align(alpha, neighbor, flow, reverse)
        numerator += weight * warp(change)
        denominator += weight
    # A neighbor cannot initiate removal here. Avoid a trailing hole when
    # a gap between fingers closes or the silhouette changes direction.
    proposal = np.minimum(numerator / denominator, delta * 1.12)
    return alpha - strength * proposal


def refine_sequence(model, frames, strength=0.9):
    """Yield corrected float32 alpha from consecutive (uint8 sRGB, float alpha) pairs.

    Use a fixed region for each contiguous shot. Start a fresh iterator on cuts.
    One future frame is needed. No server, GPU, external flow or disk cache.
    """

    def prepare(pair):
        rgb, alpha = pair
        alpha = np.asarray(alpha, dtype=np.float32)
        d = correction(alpha, model.estimate(rgb, alpha))
        return alpha, d, cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    prepared = map(prepare, frames)
    curr = next(prepared, None)
    previous = []
    while curr is not None:
        a, d, gray = curr
        nxt = next(prepared, None)
        if nxt is None:
            yield stabilize(a, d, previous, strength)
            break
        if a.shape != nxt[0].shape:
            raise ValueError("All frames must use the same ROI")
        forward, back = motion_pair(gray, nxt[2])
        yield stabilize(a, d, previous + [(nxt[0], nxt[1], forward, back)], strength)
        previous = [(a, d, back, forward)]
        curr = nxt
