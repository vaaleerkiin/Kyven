"""Path discovery only; fixtures intentionally contain no image pixels."""
import os
from pathlib import Path

import pytest

from kyven.alpha_web.sequences import discover, frame_path


def test_folder_lists_sequences_without_recursing_or_opening_images(tmp_path):
    root = tmp_path / "Исходники 01"
    root.mkdir()
    for filename in ("take2.1001.EXR", "take2.1003.EXR", "take2.1004.EXR", "B-005.png",
                     "B-006.png", "thumbnail.jpg", "test.0001.txt"):
        (root / filename).touch()
    (root / "extras").mkdir()
    (root / "extras" / "plate.1001.exr").touch()
    (root / "fake.1234.png").mkdir()
    b, take = discover(f'  "{root}"  ')
    assert take == {"source_pattern": str(root / "take2.%04d.EXR"), "first_frame": 1001,
                    "last_frame": 1004, "name": "take2", "missing": 1, "count": 3}
    assert b == {"source_pattern": str(root / "B-%03d.png"), "first_frame": 5,
                 "last_frame": 6, "name": "B", "missing": 0, "count": 2}
    assert discover(str(root / "take2.1003.EXR")) == [take]
    assert discover(f"'{root / 'B-###.png'}'") == [b]


@pytest.mark.parametrize("ext", ["exr", "jpg", "jpeg", "png", "tif", "tiff"])
def test_frame_fields_match_only_reproducible_paths(tmp_path, ext):
    for num in ["1", "9", "10", "0001", "0003"]:
        (tmp_path / f"{num}.{ext}").touch()
    padded, = discover(str(tmp_path / f"####.{ext}"))
    assert padded == {"source_pattern": str(tmp_path / f"%04d.{ext}"), "first_frame": 1,
                      "last_frame": 3, "missing": 1, "count": 2, "name": tmp_path.name}
    assert discover(str(tmp_path / f"%04d.{ext}")) == [padded]
    assert discover(str(tmp_path / f"0003.{ext}")) == [padded]
    plain, = discover(str(tmp_path / f"%d.{ext}"))
    assert (plain["count"], plain["last_frame"], plain["missing"]) == (3, 10, 7)
    assert discover(str(tmp_path / f"10.{ext}")) == [plain]
    assert discover(str(tmp_path)) == [padded, plain]


def test_explicit_pattern_handles_suffix_sign_and_width_overflow(tmp_path):
    for frame in (-2, -1, 0, 10000):
        (tmp_path / f"take[1].{frame:04d}.left.exr").touch()
    path = str(tmp_path / "take[1].####.left.exr")
    row, = discover(path)
    assert (row["first_frame"], row["last_frame"], row["count"]) == (-2, 10000, 4)
    assert frame_path(path, -1) == tmp_path / "take[1].-001.left.exr"
    assert frame_path(row["source_pattern"], 10000).is_file()


def test_still_is_only_discovered_when_named_and_can_be_reused(tmp_path):
    path = tmp_path / "Guide image.png"
    path.touch()
    assert discover(str(path)) == [{"source_pattern": str(path), "first_frame": 1, "last_frame": 1,
                                   "name": "Guide image", "missing": 0, "count": 1}]
    assert frame_path(str(path), 1001) == path
    with pytest.raises(ValueError, match="No numbered"):
        discover(str(tmp_path))


@pytest.mark.skipif(os.name != "nt", reason="Windows path syntax")
def test_unc_copy_as_path_requires_no_network_for_frame_substitution():
    assert frame_path(r'"\\server\share\Roto 01\plate.%04d.exr"', 17) == Path(
        r"\\server\share\Roto 01\plate.0017.exr")


@pytest.mark.parametrize("bad", ["plate.%s.png", "plate.##.##.jpg", "shot.%d.##.exr",
                                  "shot.%020000000d.exr", "shot.%04d.mov"])
def test_invalid_patterns_are_rejected_even_without_discovery(tmp_path, bad):
    with pytest.raises(ValueError):
        frame_path(str(tmp_path / bad), 1)


def test_missing_paths_and_nonabsolute_paths(tmp_path):
    with pytest.raises(ValueError, match="absolute"):
        discover("source.%04d.exr")
    with pytest.raises(FileNotFoundError):
        discover(str(tmp_path / "missing.0001.png"))
    with pytest.raises(ValueError, match="No frames"):
        discover(str(tmp_path / "missing.%04d.png"))
