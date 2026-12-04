"""Extend the PF0061 removal matte across the soft, moving shadow on the pavement."""
from __future__ import annotations

import cv2
import numpy as np
from ltx_example_plate import FRAMES, WORK, frame_path
from PIL import Image


def prepare_shadow_mattes():
    for name in ("cast-shadow", "removal-shadow"):
        (WORK / name).mkdir(exist_ok=True)
    for frame in FRAMES:
        sam = cv2.imread(str(WORK / "reference-sam" / f"sam.{frame:04d}.png"), cv2.IMREAD_GRAYSCALE)
        actor = cv2.imread(str(frame_path("removal", frame)), cv2.IMREAD_GRAYSCALE)
        rows, cols = np.where(sam > 127)
        floor = rows.max()
        height = np.ptp(rows)
        soles = cols[rows > floor - .18 * height]
        left, right = np.percentile(soles, [1, 99])
        cx = (left + right) / 2 - .025 * height
        cy = floor + .017 * height
        # A soft garbage matte covers the whole penumbra, including the shadow under an airborne shoe.
        # Static tree shadows inside it are visible in the registered background observations.
        y, x = np.ogrid[:sam.shape[0], :sam.shape[1]]
        rx = (right - left) / 2 + .48 * height
        ry = np.where(y < cy, .105 * height, .24 * height)
        distance = np.hypot((x - cx) / rx, (y - cy) / ry)
        feather = np.clip((1 - distance) / .16, 0, 1)
        shadow = np.rint(255 * feather**2 * (3 - 2*feather)).astype(np.uint8)
        Image.fromarray(shadow).save(frame_path("cast-shadow", frame), compress_level=1)
        Image.fromarray(np.maximum(actor, shadow)).save(frame_path("removal-shadow", frame), compress_level=1)
