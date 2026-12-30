"""Prepare one model frame at a time, independently of the Nuke viewer."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from kyven.atomic_io import is_windows_share
from kyven.cache_layout import local_input
from kyven.ltx_clean_plate.images import color, read_exr

_STUDIO = "studio-config-v2.2.0_aces-v1.3_ocio-v2.4"
_NATIVE = ("sRGB", "Linear Rec.709")
_LINEAR = (
    "Linear Rec.709 (sRGB)", "Utility - Linear - sRGB", "Linear Rec.709",
    "Linear sRGB", "lin_rec709", "lin_srgb", "linear_rec709", "linear",
)
Transform = Callable[[np.ndarray], np.ndarray]


def _config(config: str):
    if not isinstance(config, str) or "\0" in config:
        raise ValueError("Choose a local .ocio configuration file or leave the path empty.")
    try:
        import PyOpenColorIO as ocio
    except ImportError as exc:
        if not config:
            return None, {}
        raise ValueError("Install opencolorio to read a custom OCIO config.") from exc

    try:
        if config:
            path = Path(config)
            if not path.is_absolute() or path.suffix.lower() != ".ocio" or is_windows_share(path):
                raise ValueError("Choose an absolute, local .ocio configuration file.")
            if not path.is_file():
                raise ValueError(f"OCIO configuration file not found: {path}")
            cfg = ocio.Config.CreateFromFile(str(path))
        else:
            cfg = ocio.Config.CreateFromBuiltinConfig(_STUDIO)
        # The reference-filtered iterator rescans large legacy configs on each step.
        # Iterate active spaces once, keeping the same scene-referred inputs.
        names = {s.getName(): s.getName() for s in cfg.getColorSpaces()
                 if s.getReferenceSpaceType() == ocio.REFERENCE_SPACE_SCENE and not s.isData()}
        if "ACES - ACEScg" in names:
            names.setdefault("ACEScg", "ACES - ACEScg")
        return cfg, names
    except (ocio.Exception, ocio.ExceptionMissingFile) as exc:
        raise ValueError(f"Cannot read OCIO config {config or _STUDIO}: {exc}") from exc


def color_spaces(config: str = "") -> list[str]:
    """Offer the two native transfers and active scene-referred OCIO inputs."""
    _, names = _config(config)
    preferred = [*_NATIVE, "ACEScg"] if "ACEScg" in names else list(_NATIVE)
    return preferred + [name for name in names if name not in preferred]


def _processor(space: str, config: str):
    cfg, names = _config(config)
    if space in _NATIVE:
        return None
    if cfg is None:
        raise ValueError(f"Install opencolorio to use {space}.")
    if space not in names:
        raise ValueError(f"Unknown input color space in this OCIO config: {space}")
    import PyOpenColorIO as ocio

    for candidate in _LINEAR:
        target = cfg.getColorSpace(candidate)
        if target is None or target.isData():
            continue
        # A 'linear' role can be a different gamut. Nuke's default space is named linear.
        if candidate == "linear" and target.getName().lower() != "linear":
            continue
        try:
            return cfg.getProcessor(names[space], target.getName()).getDefaultCPUProcessor()
        except (ocio.Exception, ocio.ExceptionMissingFile) as exc:
            raise ValueError(f"OCIO cannot convert {space} to Linear Rec.709: {exc}") from exc
    raise ValueError("The OCIO configuration needs a Linear Rec.709 (sRGB) color space.")


def _byte(values: np.ndarray) -> np.ndarray:
    return np.rint(values.clip(0, 1) * 255).astype(np.uint8)


def make_transform(space: str, config: str = "") -> Transform:
    """Resolve OCIO once per shot. Consume packed float RGB and return model RGB8."""
    if not isinstance(space, str) or not space:
        raise ValueError("Choose an input color space.")
    processor = _processor(space, config) if config != "" or space not in _NATIVE else None

    def convert(rgb: np.ndarray) -> np.ndarray:
        if processor is not None:
            import PyOpenColorIO as ocio

            try:
                processor.applyRGB(rgb)
            except (ocio.Exception, ocio.ExceptionMissingFile) as exc:
                raise ValueError(f"Cannot apply the {space} OCIO transform: {exc}") from exc
        if not np.isfinite(rgb).all():
            raise ValueError("Source RGB contains non-finite pixels.")
        if space != "sRGB":
            # Match KyvenEncodeModelSRGB after the linear primaries transform.
            rgb = rgb.clip(0, 1)
            rgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - .055)
        return _byte(rgb)

    return convert


def _wide_raster(path: Path) -> dict[str, np.ndarray]:
    # Pillow drops the low byte of multichannel 16-bit PNG and TIFF on load.
    try:
        import cv2
    except ImportError as exc:
        raise ValueError(f"Install opencv-python to decode high bit depth {path.name}.") from exc
    try:
        pixels = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except cv2.error as exc:
        raise ValueError(f"Cannot decode image {path.name}: {exc}") from exc
    if pixels is None:
        raise ValueError(f"Cannot decode image {path.name}.")
    if pixels.ndim == 2:
        return dict.fromkeys("RGB", pixels)
    return dict(zip("BGRA", np.moveaxis(pixels, -1, 0)))


def _raster(path: Path) -> dict[str, np.ndarray]:
    try:
        with Image.open(path, formats=("JPEG", "PNG", "TIFF")) as image:
            if image.format == "PNG":
                with path.open("rb") as stream:
                    if stream.read(25)[24] > 8:  # Bit depth in the IHDR chunk.
                        return _wide_raster(path)
            if image.format == "TIFF" and max(image.tag_v2.get(258, (8,))) > 8:
                return _wide_raster(path)
            # Keep straight RGBA intact. OpenCV can premultiply 8-bit TIFF on read.
            has_alpha = "A" in image.getbands() or "transparency" in image.info
            mode = "RGBA" if has_alpha else "RGB"
            pixels = np.asarray(image.convert(mode))
            return dict(zip(mode, np.moveaxis(pixels, -1, 0)))
    except UnidentifiedImageError:
        if path.suffix.lower() in {".tif", ".tiff"}:  # e.g. RGB float TIFF.
            return _wide_raster(path)
        raise
    except (Image.DecompressionBombError, SyntaxError, IndexError) as exc:
        raise ValueError(f"Cannot decode image {path.name}: {exc}") from exc


def _channels(path: Path) -> dict[str, np.ndarray]:
    with local_input(path) as local:
        if path.suffix.lower() != ".exr":
            return _raster(local)
        try:
            return read_exr(local)[1]
        except ImportError as exc:
            raise ValueError("Install OpenEXR to read EXR frames.") from exc
        except RuntimeError as exc:
            raise ValueError(f"Cannot read EXR {path.name}: {exc}") from exc


def _support(values: np.ndarray) -> Image.Image:
    if not np.isfinite(values).all():
        raise ValueError("Crop guide contains non-finite values.")
    return Image.fromarray((values > 0).astype(np.uint8) * 255)


def read_source(path: Path, transform: Transform) -> tuple[Image.Image, Image.Image | None]:
    """Return display-encoded RGB and optional raw positive-alpha crop support."""
    channels = _channels(path)
    if not all(name in channels for name in "RGB"):
        raise ValueError(f"Source {path.name} needs R, G and B channels.")
    planes = color(channels) if path.suffix.lower() == ".exr" else [channels[k] for k in "RGB"]
    rgb = np.stack(planes, axis=-1, dtype=np.float32)
    if np.issubdtype(planes[0].dtype, np.integer):
        rgb /= np.iinfo(planes[0].dtype).max
    support = _support(channels["A"]) if "A" in channels else None
    return Image.fromarray(transform(rgb)), support


def read_mask(path: Path) -> Image.Image:
    """External crop guides use alpha, then grayscale or red, without a transfer."""
    channels = _channels(path)
    for key in ("A", "Y", "R"):
        if key in channels:
            return _support(channels[key])
    raise ValueError(f"Mask {path.name} needs an A, Y or R channel.")


def read_matte(path: Path) -> Image.Image:
    """Display the raw, fractional EXR alpha without gamma encoding."""
    alpha = _channels(path).get("A")
    if alpha is None or not np.isfinite(alpha).all():
        raise ValueError(f"Matte {path.name} needs a finite A channel.")
    return Image.fromarray(_byte(alpha.astype(np.float32)))
