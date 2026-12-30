"""Local verification fixture for the existing PF0061 Nuke test."""

from pathlib import Path

import numpy as np
import OpenEXR

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / ".runtime/waft-edge-pf0061"
OLD = ROOT / ".runtime/fba/NON-COMMERCIAL-TEST"
FRAMES = range(39, 52)
# Top-left pixel coordinates. Includes >= 64 px context around alpha > 1%.
BOX = (496, 184, 1168, 968)


def crop(box: tuple[int, ...]) -> tuple[slice, slice]:
    x, y, r, b = box
    if not (0 <= x < r <= 1920 and 0 <= y < b <= 1080):
        raise ValueError(f"ROI outside HD frame: {box}")
    return slice(y, b), slice(x, r)


def read(path: Path) -> np.ndarray:
    with OpenEXR.File(str(path)) as exr:
        return exr.channels()["RGBA"].pixels.astype(np.float32)


def shot(n: int) -> tuple[np.ndarray, np.ndarray]:
    rgb = read(ROOT / f".runtime/ltx-pf0061/linear/linear.{n:04}.exr")[..., :3]
    premult = read(OLD / f"Runner-Premult-NON-COMMERCIAL-TEST.{n:04}.exr")
    a = premult[..., 3]
    if not np.array_equal(rgb * a[..., None], premult[..., :3]):
        raise ValueError(f"Plate/alpha mismatch on {n}")
    return rgb, a


def reference(n: int, a: np.ndarray) -> np.ndarray:
    fba = read(OLD / f"Runner-FBA-NON-COMMERCIAL-TEST.{n:04}.exr")
    if not np.array_equal(fba[..., 3], a):
        raise ValueError(f"Reference alpha mismatch on {n}")
    return fba[..., :3]


def srgb(rgb: np.ndarray) -> np.ndarray:
    x = rgb.clip(0, 1)
    return np.where(x < 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def linear(rgb: np.ndarray) -> np.ndarray:
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055).clip(0) ** 2.4)
