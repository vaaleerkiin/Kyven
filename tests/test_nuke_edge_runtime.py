"""Opt-in Nuke render tests. Set KYVEN_NUKE_EXECUTABLE to a matching Nuke binary."""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest


def run_nuke(script, marker, **extra_env):
    executable = os.environ.get("KYVEN_NUKE_EXECUTABLE")
    if not executable:
        pytest.skip("Set KYVEN_NUKE_EXECUTABLE to run licensed Nuke tests")
    path = Path(__file__).parent / "nuke" / script
    result = subprocess.run(
        [executable, "-t", "-i", "-m", "4", "--safe", str(path)],
        env={**os.environ, **extra_env},
        capture_output=True, text=True, errors="replace", timeout=120, check=False,
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    # Terminal Nuke can exit with status 0 after a Python assertion failure.
    log = result.stdout + result.stderr
    assert result.returncode == 0 and marker in result.stdout and "Traceback" not in log, log


@pytest.mark.parametrize(("script", "marker"), [
    ("foreground_recovery.py", "LIVE_FOREGROUND_RECOVERY_OK"),
    ("foreground_recovery_motion.py", "LIVE_FOREGROUND_RECOVERY_MOTION_OK"),
    ("smart_edge_live.py", "LIVE_SMART_EDGE_OK"),
    ("edge_roundtrip.py", "EDGE_ROUNDTRIP_OK"),
])
def test_native_edge_nodes(script, marker):
    run_nuke(script, marker)


def test_waft_with_animated_roi():
    root = Path(__file__).resolve().parents[1]
    weights = root / "plugins/Cattery/WAFT/WAFT.cat"
    if not weights.is_file() or weights.stat().st_size < 1024:
        pytest.skip("Full WAFT Git LFS model required for inference")
    run_nuke(root / "development/waft/tools/verify_roi.py", "WAFT_ROI_OK")


@pytest.fixture(scope="module")
def sequence(tmp_path_factory):
    """Three frames with a moving soft edge, a pulsing foreground and limited flow ROI."""
    if not os.environ.get("KYVEN_NUKE_EXECUTABLE"):
        pytest.skip("Set KYVEN_NUKE_EXECUTABLE to run licensed Nuke tests")
    exr = pytest.importorskip("OpenEXR")
    folder = tmp_path_factory.mktemp("edge test")
    y, x = np.indices((128, 176), dtype=np.float32)
    for frame in (1001, 1002, 1003):
        u = x - 6 * (frame - 1002)
        alpha = np.clip((106 - u) / 12, 0, 1)
        plate = np.where(u >= 91, 0.65, 0.215 if frame == 1002 else 0.2).astype("f")
        channels = {"A": alpha}
        for c, value in zip("RGB", (1.65, -0.05, 0.38)):
            channels[c] = np.where(u < 25, value, plate).astype("f")
        # OpenEXR owns its channel dictionary and clears it on close.
        with exr.File({}, dict(channels)) as output:
            output.write(str(folder / f"source.{frame}.exr"))
        # A shot cut has coincident silhouettes and even a consistent flow field.
        # The neighbouring object's colour alone must be enough to reject it.
        cut = dict(channels)
        if frame != 1002:
            for c in "RGB":
                cut[c] = np.full_like(alpha, 4)
        with exr.File({}, cut) as output:
            output.write(str(folder / f"cut.{frame}.exr"))
        dx = np.where(y < 64, 6, 0).astype("f")
        dy = np.zeros_like(dx)
        vectors = {"forward.u": dx, "forward.v": dy, "backward.u": -dx, "backward.v": dy}
        with exr.File({}, dict(vectors)) as output:
            output.write(str(folder / f"vectors.{frame}.exr"))
        # Unusable motion data must never make the RGBA output non-finite.
        bad = np.where(x < 100, np.nan, np.inf).astype("f")
        with exr.File({}, {**vectors, "forward.u": bad, "backward.u": bad}) as output:
            output.write(str(folder / f"bad.{frame}.exr"))

    run_nuke("edge_sequence.py", "EDGE_SEQUENCE_OK", KYVEN_EDGE_FIXTURE=str(folder))

    def rgba(tag, frame=1002):
        with exr.File(str(folder / f"{tag}.{frame}.exr"), separate_channels=True) as image:
            return np.stack([image.channels()[c].pixels for c in "RGBA"], axis=-1)

    return rgba


@pytest.mark.parametrize("node", ["KyvenForegroundRecovery", "KyvenSmartEdgeExtend"])
def test_full_frame_rgba_and_bypass(sequence, node):
    for frame in (1001, 1002, 1003):
        src = sequence("source", frame)
        result = sequence(node + ".temporal", frame)
        assert np.isfinite(result).all()
        np.testing.assert_array_equal(result[..., 3], src[..., 3])
        # Include the negative and HDR values well inside the protected core.
        np.testing.assert_array_equal(result[:, :45], src[:, :45])
    stable = sequence(node + ".temporal")
    spatial = sequence(node + ".spatial")
    assert np.max(np.abs(stable[:48, 96:104, :3] - spatial[:48, 96:104, :3])) > 1e-4
    np.testing.assert_array_equal(sequence(node + ".repeat"), stable)
    np.testing.assert_array_equal(sequence(node + ".disabled"), spatial)
    premult = sequence(node + ".premult")
    np.testing.assert_array_equal(premult[..., 3], stable[..., 3])
    np.testing.assert_allclose(premult[..., :3], stable[..., :3] * stable[..., 3:], atol=1e-6)
    assert np.all(stable[:, 110, 3] == 0) and np.all(stable[:, 110, 0] > 0)
    assert np.all(premult[:, 110, :3] == 0)


def test_foreground_recovery_respects_motion_roi(sequence):
    spatial = sequence("KyvenForegroundRecovery.spatial")
    stable = sequence("KyvenForegroundRecovery.temporal")
    np.testing.assert_array_equal(stable[64:], spatial[64:])


@pytest.mark.parametrize("reason", ["cut", "bad"])
def test_foreground_recovery_rejects_unreliable_neighbours(sequence, reason):
    spatial = sequence("KyvenForegroundRecovery.spatial")
    rejected = sequence("KyvenForegroundRecovery." + reason)
    np.testing.assert_array_equal(rejected, spatial)
