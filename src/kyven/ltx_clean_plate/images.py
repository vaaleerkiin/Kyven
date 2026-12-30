"""Single-part full-frame linear plates, straight mask coverage, and lossless compositing."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def read_exr(path, *, allow_data_window=False):
    import OpenEXR

    with OpenEXR.File(str(path), separate_channels=True) as image:
        header = dict(image.header())
        if len(image.parts) != 1 or header["type"] not in (OpenEXR.scanlineimage, OpenEXR.tiledimage):
            raise ValueError(f"{Path(path).name}: export a flat, single-part EXR")
        if not allow_data_window and not np.array_equal(header["dataWindow"], header["displayWindow"]):
            raise ValueError(f"{path}: export a flat, full-frame EXR")
        if any(c.xSampling != 1 or c.ySampling != 1 for c in image.channels().values()):
            raise ValueError(f"{path}: export full-resolution channels")
        channels = {k: v.pixels for k, v in image.channels().items()}
        if any(c.ndim != 2 for c in channels.values()):
            raise ValueError(f"{path}: unsupported channel dimensions")
        return header, channels


def color(channels):
    rgb = [channels[key] for key in ("R", "G", "B")]
    if any(v.dtype not in (np.float16, np.float32) or v.shape != rgb[0].shape for v in rgb):
        raise ValueError("Source RGB must contain full-resolution HALF or FLOAT samples")
    return rgb


def mask_frame(path, header, source):
    if path is None:
        if "A" not in source:
            raise ValueError("Connect Mask or provide a Source with an alpha channel")
        mask = source["A"]
    elif Path(path).suffix.lower() == ".exr":
        mask_header, channels = read_exr(path)
        if not np.array_equal(header["dataWindow"], mask_header["dataWindow"]):
            raise ValueError("Mask EXR must use the Source window and origin")
        mask = next((channels[k] for k in ("A", "Y", "R") if k in channels), None)
    else:
        with Image.open(path) as image:
            if "A" in image.getbands():
                image = image.getchannel("A")
            elif image.mode not in ("L", "I;16", "I;16B", "I"):
                image = image.convert("RGB").getchannel("R")
            divisor = 255.0 if image.mode == "L" else 65535.0
            mask = np.asarray(image, dtype=np.float32) / divisor
    if mask is None or mask.shape != source["R"].shape or not np.isfinite(mask).all():
        raise ValueError("Mask must contain finite coverage in Source coordinates")
    return np.clip(mask.astype(np.float32), 0, 1)


def guide_rgb(channels, roi, content, canvas):
    x, y, r, t = roi
    linear = np.stack([c[y:t, x:r] for c in color(channels)], axis=-1).astype(np.float32).clip(0, 1)
    srgb = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
    if (r-x, t-y) != tuple(content):
        srgb = np.stack([np.asarray(Image.fromarray(c).resize(tuple(content), Image.Resampling.LANCZOS))
                         for c in srgb.transpose(2, 0, 1)], axis=-1).clip(0, 1)
    return np.pad(srgb, ((0, canvas[1]-content[1]), (0, canvas[0]-content[0]), (0, 0)), mode="edge")


def _linear_prediction(prediction, content, grade):
    if prediction.shape != (content[1], content[0], 3) or not np.isfinite(prediction).all():
        raise ValueError("Worker returned invalid Clean Plate RGB")
    srgb = prediction.astype(np.float32)
    if grade is not None:
        srgb = srgb * grade[:, 0] + grade[:, 1]
    srgb = srgb.clip(0, 1)
    return np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)


def full_rgb(prediction, content, size, grade=None):
    linear = _linear_prediction(prediction, content, grade)
    return {
        key: (channel.copy() if tuple(content) == tuple(size) else
              np.asarray(Image.fromarray(channel).resize(tuple(size), Image.Resampling.BICUBIC)).copy())
        for key, channel in zip("RGB", linear.transpose(2, 0, 1))
    }


def composite(channels, coverage, prediction, roi, content, *, color_match=None, strength=0.0):
    """Only assign covered RGB samples. Coverage is evaluated on the original pixel grid."""
    x, y, r, t = roi
    weight = coverage[y:t, x:r]
    edited = weight > 0
    if not edited.any():
        return
    linear = _linear_prediction(prediction, content, None)
    if color_match is not None and strength > 0:
        linear = color_match(linear, channels, weight, roi, strength)
    feather = (weight > 0) & (weight < 1)
    opaque = weight == 1
    for channel, new in zip(color(channels), linear.transpose(2, 0, 1)):
        if (r-x, t-y) != tuple(content):
            new = np.asarray(Image.fromarray(new).resize((r-x, t-y), Image.Resampling.BICUBIC))
        target = channel[y:t, x:r]
        target[opaque] = new[opaque]
        a = weight[feather]
        target[feather] = target[feather].astype(np.float32) * (1-a) + new[feather] * a


def write_result(path, header, channels):
    import OpenEXR

    # Always use lossless storage, including when the input used DWA compression.
    header = {k: v for k, v in header.items() if k not in ("channels", "tiles", "chunkCount")}
    header.update(compression=OpenEXR.ZIP_COMPRESSION, type=OpenEXR.scanlineimage)
    OpenEXR.File(header, channels).write(str(path))
