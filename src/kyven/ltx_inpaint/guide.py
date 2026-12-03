"""Construct the SDR #66FF00 reference expected by the In/Outpainting IC-LoRA."""
from __future__ import annotations

import numpy as np
from PIL import Image

from kyven.ltx_clean_plate.images import guide_rgb, mask_frame


def masked_guide(channels: dict, coverage: np.ndarray, roi, content, canvas, guide_padding: int = 0) -> np.ndarray:
    guide = guide_rgb(channels, roi, content, canvas)
    left, top, right, bottom = roi
    edit = coverage[top:bottom, left:right] > 0
    if guide_padding:
        from scipy.ndimage import maximum_filter

        edit = maximum_filter(edit, size=2 * guide_padding + 1, mode="constant", cval=False)
    if (right-left, bottom-top) != tuple(content):
        # BOX retains positive coverage from subpixel details when reducing the model input.
        edit = np.asarray(Image.fromarray(edit.astype(np.float32)).resize(tuple(content), Image.Resampling.BOX)) > 0
    edit = np.pad(edit, ((0, canvas[1]-content[1]), (0, canvas[0]-content[0])), mode="edge")
    guide[edit] = (102 / 255, 1, 0)
    return guide


def reference(job, frame, header, source, content, canvas) -> np.ndarray:
    pattern = job.get("mask_pattern")
    alpha = mask_frame(pattern % frame if pattern else None, header, source)
    return masked_guide(source, alpha, job["processing_roi"], content, canvas, job["guide_padding"])
