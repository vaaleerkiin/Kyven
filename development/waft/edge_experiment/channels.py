"""Lossless motion-vector handoff. Nuke motion channels use positive Y upwards."""

import json
from pathlib import Path

import numpy as np
import OpenEXR
from shot import FRAMES, OUT, crop, read, shot


def motion(path: Path, roi: tuple, direction: int) -> np.ndarray:
    layer = "forward" if direction == 1 else "backward"
    with OpenEXR.File(str(path), separate_channels=True) as f:
        c = f.channels()
        u, v = (c[f"{layer}.{name}"].pixels[roi] for name in "uv")
        if u.shape != v.shape or not np.isfinite(u).all() or not np.isfinite(v).all():
            raise ValueError(f"Bad vector planes in {path}")
        return np.stack((u, -v), axis=2).astype(np.float32)


def export(out: Path) -> None:
    roi = crop(json.loads((out / "waft.json").read_text())["box"])
    for n in FRAMES:
        _rgb, a = shot(n)
        straight = read(out / f"straight.{n:04}.exr")
        pm = read(out / f"premult.{n:04}.exr")
        assert np.array_equal(a, straight[..., 3]) and np.array_equal(a, pm[..., 3])
        assert np.array_equal(straight[..., :3] * a[..., None], pm[..., :3])
        maps = np.load(out / f"weights.{n}.npy")
        channels = {"A": a.copy()}
        for name, plane in zip("RGB", [maps[:, :, 0], maps[:, :, 1], maps.sum(axis=2)]):
            channels[name] = np.zeros_like(a, order="C")
            channels[name][roi] = plane
        for direction, layer in [(1, "forward"), (-1, "backward")]:
            for k, axis in enumerate("uv"):
                channel = np.zeros_like(a, order="C")
                if n + direction in FRAMES:
                    uv = np.load(out / f"uv.{n}.{n + direction}.npy")
                    channel[roi] = uv[:, :, k] * (1 if k == 0 else -1)
                channels[f"{layer}.{axis}"] = channel
        path = out / f"motion.{n:04}.exr"
        OpenEXR.File({}, channels).write(str(path))
        for d in (-1, 1):
            if n + d in FRAMES:
                assert np.array_equal(motion(path, roi, d), np.load(out / f"uv.{n}.{n + d}.npy"))
    print("Verified 24 motion directions, alpha and premultiplication on all 13 frames")


if __name__ == "__main__":
    export(OUT / "wide")
