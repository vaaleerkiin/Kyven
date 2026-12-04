"""Inputs and display transforms for the ActionVFX PF0061 documentation capture."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import OpenEXR
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".runtime/ltx-pf0061"
FIRST, LAST = 21, 69
FRAMES = range(FIRST, LAST + 1)
FPS = 24000 / 1001
SIZE = (1920, 1080)
SOURCE_SHA = "35bcc5fee436ca855901176dadadcd06504d953f7dca6ee0dc6975c860f5f8fb"
# A loose animated locator in the quarter-size contact sheet, used only to crop Alpha Gen.
BOXES = {
    21: (71, 48, 150, 212), 27: (129, 53, 206, 214), 33: (138, 59, 229, 224),
    39: (136, 62, 249, 230), 45: (161, 76, 254, 228), 51: (159, 70, 281, 222),
    57: (180, 71, 279, 209), 63: (193, 72, 309, 206), 69: (234, 73, 332, 209),
}


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def frame_path(layer: str, frame: int, ext: str = "png") -> Path:
    return WORK / layer / f"{layer}.{frame:04d}.{ext}"


def ffmpeg() -> str:
    tool = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not tool:
        raise RuntimeError("Set FFMPEG to the ffmpeg executable or add it to PATH.")
    return tool


def display_rgb(linear: np.ndarray) -> np.ndarray:
    linear = np.clip(linear, 0, 1)
    encoded = np.where(linear <= .0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - .055)
    return np.rint(encoded * 255).astype(np.uint8)


def prepare(clip: Path) -> None:
    if digest(clip) != SOURCE_SHA:
        raise ValueError("This capture uses the original PF0061-01 Clip 1 Rec.709 HD MP4.")
    for layer in ("decoded", "plate", "linear", "locator"):
        (WORK / layer).mkdir(parents=True, exist_ok=True)
    # The HD grade is labeled Rec.709, but its H.264 stream omits color tags.
    # Decode studio-range YCbCr with the 709 matrix, then linearize the display master.
    decode_pattern = WORK / "decoded/decoded.%04d.png"
    subprocess.run([ffmpeg(), "-v", "error", "-y", "-i", str(clip), "-vf",
                    f"trim=start_frame={FIRST - 1}:end_frame={LAST},scale=in_color_matrix=bt709:in_range=tv:out_range=pc",
                    "-pix_fmt", "rgb24", "-fps_mode", "passthrough", "-start_number", str(FIRST),
                    str(decode_pattern)], check=True)
    keys = sorted(BOXES)
    for frame in FRAMES:
        with Image.open(frame_path("decoded", frame)) as original:
            if original.size != SIZE:
                raise ValueError("Unexpected source dimensions")
            linear = (np.asarray(original, dtype=np.float32) / 255) ** 2.4
        Image.fromarray(display_rgb(linear)).save(frame_path("plate", frame), compress_level=1)
        channels = {c: np.ascontiguousarray(linear[:, :, i], dtype=np.float16) for i, c in enumerate("RGB")}
        channels["A"] = np.ones(linear.shape[:2], np.float16)
        OpenEXR.File({}, channels).write(str(frame_path("linear", frame, "exr")))
        box = [round(4 * np.interp(frame, keys, [BOXES[k][i] for k in keys])) for i in range(4)]
        locator = np.zeros(linear.shape[:2], np.uint8)
        cv2.rectangle(locator, box[:2], box[2:], 255, -1)
        Image.fromarray(locator).save(frame_path("locator", frame))
