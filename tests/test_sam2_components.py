"""Verify the shipped SAM 2 binary and both connected-component contracts."""
from __future__ import annotations

import hashlib
import runpy
import sys
import zipfile
from contextlib import nullcontext
from email import message_from_bytes
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage


def test_sam2_wheel_identity_and_upstream_requirements():
    setup = runpy.run_path(str(Path(__file__).parents[1] / "scripts/setup_sam2.py"))
    wheel = setup["REQUIREMENTS"] / "wheels" / setup["WHEEL"]
    assert hashlib.sha256(wheel.read_bytes()).hexdigest() == setup["WHEEL_SHA256"]
    with zipfile.ZipFile(wheel) as archive:
        assert archive.read("sam2/_C.pyd")[:2] == b"MZ"
        info, = {name.split("/")[0] for name in archive.namelist() if ".dist-info/" in name}
        assert b"Tag: cp310-abi3-win_amd64" in archive.read(info + "/WHEEL")
        for notice in ("LICENSE", "LICENSE_cctorch", "LICENSE_CUDA", "NOTICE"):
            assert archive.read(f"{info}/licenses/{notice}")
        metadata = message_from_bytes(archive.read(info + "/METADATA"))
        declared = metadata.get_all("Requires-Dist")
        assert any(item.startswith("opencv-python>=") for item in declared)
        assert any(item.startswith("matplotlib>=") for item in declared)


def native_runtime():
    if sys.platform != "win32":
        pytest.skip("Kyven ships the native wheel for Windows")
    try:
        version("HQ-SAM-2")
    except PackageNotFoundError:
        pytest.skip("Optional SAM 2 runtime is not installed")
    import torch
    from sam2 import _C

    return torch, _C


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_labels_and_areas_match_eight_connected_reference(device):
    torch, native = native_runtime()
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    from kyven.runtime_checks import check_sam2_hole_fill

    check_sam2_hole_fill(device)
    rng = np.random.default_rng(42)
    stream = torch.cuda.Stream() if device == "cuda" else None
    for height, width in ((1, 1), (2, 1), (1, 17), (8, 8), (9, 23), (65, 48)):
        images = (rng.random((4, 1, height, width)) < 0.35).astype("uint8")
        images[0] = 0
        images[1] = 1
        with torch.cuda.stream(stream) if stream else nullcontext():
            mask = torch.from_numpy(images).to(device).transpose(-1, -2)
            labels, counts = native.get_connected_componnets(mask)
        if stream:
            stream.synchronize()
        assert labels.device == counts.device == mask.device
        assert labels.dtype == counts.dtype == torch.int32
        for image, actual, areas in zip(images[:, 0], labels.cpu().numpy()[:, 0],
                                        counts.cpu().numpy()[:, 0], strict=True):
            reference, _ = ndimage.label(image.T, structure=np.ones((3, 3)))
            sizes = np.bincount(reference.ravel())
            sizes[0] = 0
            np.testing.assert_array_equal(areas, sizes[reference])
            np.testing.assert_array_equal(actual == 0, reference == 0)
            ids, first_indices = np.unique(reference, return_index=True)
            native_ids = actual.ravel()[first_indices]
            assert len(np.unique(native_ids)) == len(ids)
            np.testing.assert_array_equal(actual, native_ids[np.searchsorted(ids, reference)])
    empty = torch.empty((0, 1, 9, 7), dtype=torch.uint8, device=device)
    assert all(result.shape == empty.shape for result in native.get_connected_componnets(empty))
    with pytest.raises(ValueError, match="uint8"):
        native.get_connected_componnets(empty.float())


def test_native_full_resolution_fill_matches_cached_matte_fallback(monkeypatch):
    _, native = native_runtime()
    from kyven.segment.postprocess import _fill_runs, fill_enclosed_holes

    calls = []
    original = native.connected_components_cpu

    def observe(image, connectivity):
        calls.append(connectivity)
        return original(image, connectivity)

    monkeypatch.setattr(native, "connected_components_cpu", observe)
    mask = np.ones((11, 13), dtype=bool)
    mask[0, 0] = mask[1, 1] = mask[2, 2] = False
    mask[5:7, 5:8] = False
    for limit, expected in ((0, (3, 8)), (2, (2, 2))):
        result = fill_enclosed_holes(mask, limit)
        fallback = _fill_runs(mask, limit)
        assert (result.filled_holes, result.filled_pixels) == expected
        np.testing.assert_array_equal(result.mask, fallback.mask)
        assert not result.mask[0, 0]
    assert calls == [4, 4]
