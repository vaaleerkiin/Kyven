"""Smart Edge Extend tests with real float EXRs and no model or Nuke dependency."""

import numpy as np
import pytest

from kyven.errors import KyvenError
from kyven.ltx_clean_plate.images import read_exr
from kyven.refine.edge_service import EdgeRequest, EdgeService
from kyven.refine.edge_vectors import flow, read_edge_exr


def test_fading_background_inside_opaque_alpha():
    pytest.importorskip("cv2")
    from kyven.cancellation import CancellationToken
    from kyven.refine.temporal_edge import Settings, prepare, recover

    alpha = np.ones((48, 96), np.float32)
    alpha[:, :16] = 0
    foreground = np.float32([0.02, 0.026, 0.025])
    plate = np.broadcast_to(foreground, (*alpha.shape, 3)).copy()
    # A bright cyan backing fades into a dark subject over several pixels
    # even after the matte has reached 1.0.
    ramp = np.float32([0.31, 0.27, 0.21, 0.15, 0.1, 0.055, 0.021, 0.009, 0.002])
    plate[:, 16:25] += ramp[None, :, None] * np.float32([0.25, 1, 1.08])
    plate[:, :16] = [0.16, 0.42, 0.45]
    plate[:, 35] = [1.25, -0.04, 0.5]
    token = CancellationToken()
    cfg = Settings(inner_band=12)
    frame = prepare(plate, alpha, cfg, token)
    result, _ = recover(0, {0: frame}, {}, cfg, token)
    assert frame.donor_trust[24, 22] < 0.15
    assert result[24, 20:25, 1].max() < 0.033
    np.testing.assert_array_equal(result[frame.core], plate[frame.core])
    strict = prepare(plate, alpha, Settings(inner_band=0), token)
    np.testing.assert_array_equal(strict.spatial[alpha == 1], plate[alpha == 1])


def test_smart_and_motion_use_same_array_coordinates():
    roi = np.s_[1:3, 2:5]
    plane = np.ones((4, 6), np.float32)
    smart = {
        "smartvector_f01_v01." + k: v * plane
        for k, v in zip(("n_u", "n_v", "p_u", "p_v"), (4, -3, -5, 2))
    }
    motion = {
        k: v * plane
        for k, v in zip(("forward.u", "forward.v", "backward.u", "backward.v"), (5, -2, -4, 3))
    }
    for direction, dxdy in [(1, [5, 2]), (-1, [-4, -3])]:
        expected = np.tile(dxdy, (2, 3, 1))
        for channels in [smart, motion]:
            np.testing.assert_array_equal(flow(channels, direction, roi), expected)
    with pytest.raises(ValueError, match="Vectors"):
        flow({"forward.u": plane}, 1, roi)
    plane[1, 3] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        flow({**motion, "forward.v": plane}, 1, roi)


def test_temporal_edge_cache_and_roi(tmp_path):
    exr = pytest.importorskip("OpenEXR")
    pytest.importorskip("cv2")

    def write(name, channels):
        filename = str(tmp_path / (name + ".exr"))
        with exr.File({}, channels) as image:
            image.write(filename)
        return filename

    plane = np.ones((64, 96), np.float32)

    def plate(name, value, coverage):
        return write(
            name,
            {"R": plane * value, "G": plane * value, "B": plane * value, "A": plane * coverage},
        )

    src = plate("frame1", 0.3, 0.5)
    dst = plate("frame2", 0.12, 1)
    disp = plane.copy()
    disp[:, :44] = 0
    vectors = write(
        "uv",
        {"forward.u": disp, "forward.v": plane * 0, "backward.u": -disp, "backward.v": plane * 0},
    )
    temporal = {
        "frames": [[src, vectors], [dst, vectors]],
        "center": 0,
        "strength": 0.85,
        "preserve_core": 0.98,
        "inner_band": 0,
    }
    args = {"source": src, "output": str(tmp_path / "out.exr"), "temporal": temporal}
    request = EdgeRequest.from_payload(args)
    service = EdgeService(None)
    first = service.run(request)
    assert first["metadata"]["method"] == "vectors"
    assert service.run(request)["metadata"]["cache_hit"]
    _, out = read_exr(request.output)
    np.testing.assert_array_equal(out["A"], 0.5 * plane)
    np.testing.assert_array_equal(out["R"][:, :44], 0.3 * plane[:, :44])
    assert 0.12 < out["R"][32, 65] < 0.3
    spatial = EdgeRequest.from_payload({**args, "temporal": {**temporal, "frames": []}})
    assert not service.run(spatial)["metadata"]["cache_hit"]
    _, out = read_exr(request.output)
    np.testing.assert_array_equal(out["R"], 0.3 * plane)
    for invalid in [
        {"center": 1},
        {"center": -1},
        {"strength": 1.1},
        {"frames": [[src, vectors]] * 10},
        {"frames": [[src]]},
        {"inner_band": 25},
    ]:
        with pytest.raises(KyvenError):
            EdgeRequest.from_payload({**args, "temporal": {**temporal, **invalid}})


def test_animated_overscan_and_offset_vectors(tmp_path):
    exr = pytest.importorskip("OpenEXR")
    pytest.importorskip("cv2")
    display = ((0, 0), (95, 63))
    data = ((-7, -4), (104, 65))

    def write(name, bounds, channels, fmt=display):
        path = tmp_path / (name + ".exr")
        header = {"displayWindow": fmt, "dataWindow": bounds}
        with exr.File(header, channels) as image:
            image.write(str(path))
        return path

    plane = np.ones((70, 112), np.float32)
    a = plane * 0.5
    a[:3, :3] = 1.065934
    src = write("source", data, {"R": plane * 0.3, "G": plane * 0.4, "B": plane * 0.2, "A": a})
    donor = np.ones((72, 98), np.float32)
    dst = write(
        "donor",
        ((-2, -7), (95, 64)),
        {"R": donor * 0.12, "G": donor * 0.15, "B": donor * 0.1, "A": donor},
    )
    uv = np.ones((64, 96), np.float32)
    vectors = write(
        "motion",
        display,
        {"forward.u": uv, "forward.v": uv * 0, "backward.u": -uv, "backward.v": uv * 0},
    )
    with pytest.raises(ValueError, match="full-frame"):
        read_exr(src)
    header, _ = read_edge_exr(src)
    _, aligned = read_edge_exr(vectors, header)
    expected = plane * 0
    expected[4:68, 7:103] = 1
    np.testing.assert_array_equal(aligned["forward.u"], expected)
    _, aligned = read_edge_exr(dst, header)
    expected[:] = 0
    expected[:69, 5:103] = 1
    np.testing.assert_array_equal(aligned["A"], expected)

    args = {
        "source": str(src),
        "output": str(tmp_path / "out.exr"),
        "temporal": {
            "frames": [[str(src), str(vectors)], [str(dst), str(vectors)]],
            "center": 0,
            "strength": 0.85,
            "preserve_core": 0.98,
            "inner_band": 0,
        },
    }
    request = EdgeRequest.from_payload(args)
    service = EdgeService(None)
    result = service.run(request)
    assert result["metadata"]["method"] == "vectors"
    assert service.run(request)["metadata"]["cache_hit"]
    # Validate that the cache stored the actual overscan, independent of the alignment code.
    h, out = read_exr(request.output, allow_data_window=True)
    np.testing.assert_array_equal(h["displayWindow"], display)
    np.testing.assert_array_equal(h["dataWindow"], data)
    np.testing.assert_array_equal(out["A"], a)
    assert out["R"][0, 0] == np.float32(0.3)
    assert 0.12 < out["R"][32, 65] < 0.3
    assert np.isclose(out["R"][32, 105], 0.3)

    partial = write("partial", ((2, 3), (4, 6)), {"A": np.ones((4, 3), np.float32)})
    h, cropped = read_edge_exr(partial)
    np.testing.assert_array_equal(h["dataWindow"], display)
    assert cropped["A"].shape == (64, 96)
    assert cropped["A"].sum() == 12 and cropped["A"][3, 2] == 1
    wrong = write("wrong", display, {"A": uv}, ((0, 0), (96, 63)))
    with pytest.raises(ValueError, match="different display"):
        read_edge_exr(wrong, header)
