"""Use a native-pixel moving crop for the small pavement edit and place its EXRs back on the plate."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import OpenEXR
from ltx_example_masks import ground_transforms
from ltx_example_plate import FRAMES, SIZE, WORK, frame_path
from PIL import Image

from kyven.ltx_clean_plate import images

TILE = (832, 512)


def tile_mask_layer(mask_name: str) -> str:
    return "ground-mask" if mask_name == "crack" else "cone-tile-mask"


def tile_source_layer(mask_name: str) -> str:
    return "ground-tile" if mask_name == "crack" else "cone-tile"


def slices(left: int, top: int) -> tuple:
    w, h = TILE
    l, t, r, b = max(0, left), max(0, top), min(SIZE[0], left+w), min(SIZE[1], top+h)
    return np.s_[t:b, l:r], np.s_[t-top:b-top, l-left:r-left]


def prepare_tracks(mask_name: str) -> dict:
    transforms = ground_transforms()
    origins = {}
    layer = tile_mask_layer(mask_name)
    source_layer = tile_source_layer(mask_name)
    for folder in (source_layer, layer):
        (WORK / folder).mkdir(exist_ok=True)
    w, h = TILE
    for f, H in transforms.items():
        anchor = cv2.perspectiveTransform(np.float32([[[455, 432 if mask_name == "crack" else 407]]]), H)[0, 0] * 2
        if mask_name == "cone":
            anchor[1] -= 96
        left, top = np.rint(anchor - [w/2, h/2]).astype(int).tolist()
        origins[f] = (left, top)
        ys = np.clip(np.arange(h) + top, 0, SIZE[1]-1)
        xs = np.clip(np.arange(w) + left, 0, SIZE[0]-1)
        _, plate = images.read_exr(frame_path("linear", f, "exr"))
        patch = {key: pixels[np.ix_(ys, xs)] for key, pixels in plate.items()}
        OpenEXR.File({}, patch).write(str(frame_path(source_layer, f, "exr")))
        image_sl, tile_sl = slices(left, top)
        with Image.open(frame_path(mask_name, f)) as image:
            mask = np.asarray(image)
        tile_mask = np.zeros((h, w), np.uint8)
        tile_mask[tile_sl] = mask[image_sl]
        assert np.count_nonzero(tile_mask) == np.count_nonzero(mask), f"Incomplete tracked mask at frame {f}"
        Image.fromarray(tile_mask).save(frame_path(layer, f), compress_level=1)
    return origins


def restore_outputs(raw: dict, origins: dict, mask_name: str) -> dict:
    """Translate server samples by whole pixels. Verify identical source samples anywhere the mask is zero."""
    folder = Path(raw["output_pattern"]).parent / "full-frame"
    folder.mkdir(exist_ok=True)
    for f in FRAMES:
        image_sl, tile_sl = slices(*origins[f])
        header, full = images.read_exr(frame_path("linear", f, "exr"))
        _, tile = images.read_exr(raw["output_pattern"] % f)
        _, support = images.read_exr(raw["support_pattern"] % f)
        _, tile_src = images.read_exr(frame_path(tile_source_layer(mask_name), f, "exr"))
        selected = support["A"] != 0
        with Image.open(frame_path(mask_name, f)) as image:
            full_mask = np.asarray(image) > 0
        assert np.array_equal(selected[tile_sl], full_mask[image_sl]) and np.count_nonzero(selected) == full_mask.sum()
        assert tile["A"].tobytes() == tile_src["A"].tobytes()
        cov = np.zeros(SIZE[::-1], dtype=support["A"].dtype)
        cov[image_sl] = support["A"][tile_sl]
        for key in "RGB":
            assert tile[key][~selected].tobytes() == tile_src[key][~selected].tobytes()
            np.copyto(full[key][image_sl], tile[key][tile_sl], where=selected[tile_sl])
            assert np.array_equal(full[key][image_sl][selected[tile_sl]], tile[key][tile_sl][selected[tile_sl]])
        images.write_result(folder / f"result.{f:04d}.exr", header, full)
        OpenEXR.File({}, {"A": cov}).write(str(folder / f"support.{f:04d}.exr"))
    (folder / "origins.json").write_text(json.dumps(origins), encoding="utf-8")
    return {**raw, "output_pattern": str(folder / "result.%04d.exr"), "support_pattern": str(folder / "support.%04d.exr")}
