import sys

import numpy as np
import pytest
from PIL import Image

from kyven.alpha_web.colors import (
    color_spaces,
    make_transform,
    read_mask,
    read_matte,
    read_source,
)


def _write_exr(path, **channels):
    exr = pytest.importorskip("OpenEXR")
    exr.File({}, channels).write(str(path))
    return path


def test_studio_uses_linear_rec709_then_native_srgb(tmp_path):
    pytest.importorskip("PyOpenColorIO")
    spaces = color_spaces()
    assert spaces[:3] == ["sRGB", "Linear Rec.709", "ACEScg"]
    assert "ARRI LogC4" in spaces and "Raw" not in spaces
    rgb = np.full((2, 4, 3), [.31, .12, .08], np.float32)
    path = _write_exr(tmp_path / "plate.exr", RGB=rgb)
    transform = make_transform("ACEScg")
    for _ in range(2):
        source, mask = read_source(path, transform)
        assert mask is None
        # Same sample as tests/nuke/project_color.py, encoded for the PNG8 model input.
        assert source.mode == "RGB" and source.getpixel((3, 1)) == (178, 87, 74)
    with pytest.raises(ValueError, match="Unknown"):
        make_transform("Raw")


def test_custom_config_and_legacy_aces_names(tmp_path):
    ocio = pytest.importorskip("PyOpenColorIO")
    config = ocio.Config.CreateRaw()
    config.addColorSpace(ocio.ColorSpace(name="ACES - ACEScg"))
    config.addColorSpace(ocio.ColorSpace(name="Camera ABC"))
    path = tmp_path / "project.ocio"
    path.write_text(config.serialize(), encoding="utf-8")
    assert color_spaces(str(path))[:3] == ["sRGB", "Linear Rec.709", "ACEScg"]
    assert "Camera ABC" in color_spaces(str(path))
    with pytest.raises(ValueError, match="Linear Rec.709"):
        make_transform("Camera ABC", str(path))
    config.addColorSpace(ocio.ColorSpace(name="Utility - Linear - sRGB"))
    path.write_text(config.serialize(), encoding="utf-8")
    convert = make_transform("ACEScg", str(path))
    assert convert(np.full((1, 1, 3), .18, np.float32)).tolist() == [[[118] * 3]]
    with pytest.raises(ValueError, match="absolute"):
        color_spaces("project.ocio")
    path.write_text("invalid", encoding="utf-8")
    with pytest.raises(ValueError, match="OCIO"):
        make_transform("sRGB", str(path))


def test_exr_preserves_raw_coverage_and_encodes_linear_source(tmp_path):
    values = np.array([[-1, .003, .18, 5]], np.float32)
    alpha = np.array([[-.2, .00001, .5, 1.5]], np.float16)
    path = _write_exr(tmp_path / "plate.exr", R=values, G=values, B=values, A=alpha)
    source, support = read_source(path, make_transform("Linear Rec.709"))
    assert np.asarray(source)[0, :, 0].tolist() == [0, 10, 118, 255]
    assert support.mode == "L" and np.asarray(support).tolist() == [[0, 255, 255, 255]]
    assert read_mask(path).tobytes() == support.tobytes()
    matte = read_matte(path)
    assert matte.mode == "L" and np.asarray(matte).tolist() == [[0, 0, 128, 255]]
    coverage = _write_exr(tmp_path / "mask.exr", Y=alpha)
    assert read_mask(coverage).tobytes() == support.tobytes()
    with pytest.raises(ValueError, match="A channel"):
        read_matte(coverage)
    with pytest.raises(ValueError, match="R, G and B"):
        read_source(coverage, make_transform("sRGB"))


@pytest.mark.parametrize("ext", [".png", ".jpg", ".tiff"])
def test_srgb_raster_and_red_guide(tmp_path, ext):
    path = tmp_path / f"кадр{ext}"
    Image.new("RGB", (4, 3), (0, 70, 180)).save(path)
    source, alpha = read_source(path, make_transform("sRGB"))
    assert alpha is None and source.size == (4, 3)
    with Image.open(path) as original:
        assert source.tobytes() == original.convert("RGB").tobytes()
    if ext != ".jpg":
        assert not read_mask(path).getbbox()


def test_rgba16_keeps_low_byte_before_conversion_and_threshold(tmp_path):
    cv2 = pytest.importorskip("cv2")
    bgra = np.array([[[0, 65535, 200, 1], [1, 2, 65535, 0]]], dtype=np.uint16)
    path = tmp_path / "image.png"
    path.write_bytes(cv2.imencode(".png", bgra)[1].tobytes())
    source, support = read_source(path, make_transform("Linear Rec.709"))
    assert source.getpixel((0, 0)) == (10, 255, 0)
    assert np.asarray(support).tolist() == [[255, 0]]
    assert read_mask(path).tobytes() == support.tobytes()


@pytest.mark.parametrize("ext", [".png", ".tif"])
def test_straight_rgba_keeps_rgb_and_uses_alpha_as_guide(tmp_path, ext, monkeypatch):
    monkeypatch.setitem(sys.modules, "PyOpenColorIO", None)
    monkeypatch.setitem(sys.modules, "cv2", None)
    assert color_spaces() == ["sRGB", "Linear Rec.709"]
    with pytest.raises(ValueError, match="opencolorio"):
        make_transform("ACEScg")
    path = tmp_path / f"rgba{ext}"
    Image.new("RGBA", (3, 5), (0, 15, 98, 1)).save(path)
    source, support = read_source(path, make_transform("sRGB"))
    assert source.getpixel((0, 0)) == (0, 15, 98)
    assert support.getextrema() == (255, 255)
    assert read_mask(path).tobytes() == support.tobytes()


def test_invalid_coverage_and_corrupt_files(tmp_path):
    path = _write_exr(tmp_path / "mask.exr", A=np.full((2, 2), np.nan, np.float32))
    with pytest.raises(ValueError, match="non-finite"):
        read_mask(path)
    for name in ("broken.exr", "broken.png", "broken.tif", "broken.jpg"):
        path = tmp_path / name
        path.write_bytes(b"corrupt")
        with pytest.raises((ValueError, OSError), match=name):
            read_source(path, make_transform("sRGB"))
