"""Tracking quality targets and opt-in native Nuke integration."""
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")
from kyven.tracking.solve import fit_plane, project, track

ROOT = Path(__file__).resolve().parents[1]


def _write_sequence(folder, images, masks):
    files, holdouts = [], []
    for frame, (image, mask) in enumerate(zip(images, masks), 1):
        files.append(folder / f"plate.{frame:04d}.png")
        holdouts.append(folder / f"holdout.{frame:04d}.png")
        Image.fromarray(image).save(files[-1])
        Image.fromarray(np.repeat(mask[..., None], 4, axis=-1)).save(holdouts[-1])
    return {"frames": list(range(1, len(files) + 1)), "source": files, "holdout": holdouts,
            "reference": 1, "coast": 5}


def _translation(folder):
    rng = np.random.default_rng(42)
    texture = rng.uniform(10, 245, (200, 320, 3)).astype(np.uint8)
    texture = cv2.GaussianBlur(texture, (5, 5), .8)
    images, masks = [], []
    for frame in range(1, 10):
        offset = (frame - 2) * 1.25
        image = cv2.warpAffine(texture, np.float32([[1, 0, offset], [0, 1, 0]]), (320, 200))
        alpha = np.zeros((200, 320), np.uint8)
        if 4 <= frame <= 6:
            alpha[:] = 255
            image[:] = 128
        images.append(image)
        masks.append(alpha)
    request = _write_sequence(folder, images, masks)
    request["reference"] = 2
    return request


@pytest.mark.parametrize("motion", [None, "Perspective", "Affine", "Similarity", "Translation"])
def test_occlusion_reacquires_and_bridges(tmp_path, motion):
    planar = motion is not None
    request = _translation(tmp_path)
    seeds = [[55, 134], [244, 134], [244, 44], [55, 44]] if planar else [[110, 99]]
    result = track({**request, "planar": planar, "points": seeds, "planar_motion": motion})
    visible = np.array(result["measured"])
    assert not visible[3:6].any() and visible[[0, 1, 2, 6, 7, 8]].all()
    expected = np.array(seeds)[None] + np.stack((1.25 * (np.arange(9) - 1),
                                                np.zeros(9)), axis=1)[:, None]
    error = np.linalg.norm(np.asarray(result["points"]) - expected, axis=-1)
    assert error.max() < .18
    print(f"{'planar' if planar else 'point'} occlusion max error: {error.max():.4f} px")


@pytest.mark.parametrize(("motion", "matrix"), [
    ("Translation", [[1, 0, 7], [0, 1, -3], [0, 0, 1]]),
    ("Similarity", [[.9, -.3, 5], [.3, .9, 2], [0, 0, 1]]),
    ("Affine", [[1.1, .2, 5], [-.07, .85, 2], [0, 0, 1]]),
    ("Perspective", [[1, .2, 5], [.04, .85, 2], [.001, -.0008, 1]]),
])
def test_planar_motion_with_foreground_outliers(motion, matrix):
    rng = np.random.default_rng(42)
    corners = np.float32([[0, 0], [200, 0], [200, 120], [0, 120]])
    source = rng.uniform([0, 0], [200, 120], (80, 2)).astype(np.float32)
    matrix = np.asarray(matrix, dtype=np.float64)
    target = project(matrix, source)
    target[:20] += [35, -20]
    fitted = fit_plane(source, target, corners, motion)
    assert fitted is not None
    np.testing.assert_allclose(project(fitted, corners), project(matrix, corners), atol=.02)


def test_trapezoid_surface_corners_follow_the_outline():
    from kyven.tracking.solve import mask_surface_corners

    mask = np.zeros((230, 360), np.uint8)
    vertices = np.int32([[33, 180], [310, 194], [134, 54], [49, 62]])
    cv2.fillConvexPoly(mask, vertices, 255)
    expected = vertices.astype(float) + .5
    expected[:, 1] = mask.shape[0] - expected[:, 1]
    np.testing.assert_allclose(mask_surface_corners(mask), expected, atol=2)


def test_point_keeps_subpixel_motion(tmp_path):
    rng = np.random.default_rng(6)
    texture = cv2.GaussianBlur(rng.integers(10, 245, (200, 320), dtype=np.uint8), (9, 9), 1.5)
    shifts = np.array([0, .1, .25, .5, 1., .5, .25, .1, 0])
    images = [cv2.warpAffine(texture, np.float32([[1, 0, shift], [0, 1, -shift]]), (320, 200))
              for shift in shifts]
    mask = np.zeros_like(texture)
    request = _write_sequence(tmp_path, images, [mask] * len(images))
    seeds = [[70, 60], [150, 110], [220, 95], [110, 70]]
    result = track({**request, "planar": False, "points": seeds})
    error = np.linalg.norm(np.asarray(result["points"]) - (
        np.asarray(seeds)[None] + np.stack((shifts, -shifts), axis=1)[:, None]), axis=-1)
    assert np.asarray(result["measured"]).all()
    assert error.max() < .055
    print(f"point subpixel max error: {error.max():.4f} px")


def test_point_follows_visible_surface_outside_and_back(tmp_path):
    texture = np.random.default_rng(42).integers(20, 230, (300, 360), dtype=np.uint8)
    texture = cv2.GaussianBlur(texture, (5, 5), .9)
    shifts = [0, 4, 8, 12, 16, 20, 25, 30, 36, 39, 39, 35, 29, 22, 16, 10, 4, 0]
    images = [texture[y:y+160, :240] for y in shifts]
    masks = [np.zeros((160, 240), np.uint8)] * len(images)
    request = _write_sequence(tmp_path, images, masks)
    for anchor in (1, len(images)):
        result = track(dict(request, reference=anchor, points=[[120, 14]], planar=False, coast=1))
        positions = np.asarray(result["points"])[:, 0]
        np.testing.assert_allclose(positions[:, 1], 14 - np.asarray(shifts), atol=.3)
        assert not result["measured"][8][0] and result["edge_support"]["9"] == [0]
        assert result["measured"][0][0] and result["measured"][-1][0]


@pytest.mark.parametrize("size", [32, 127, 512])
def test_refine_passes_requested_source_window_to_model(tmp_path, size):
    from kyven.tracking.refine import refine

    class CaptureCrop:
        def initialize(self, image, seeds, shape):
            assert image.shape == (size, size, 3) and shape == (size, size)
            self.seed = seeds

        def reset(self):
            pass

        def predict(self, image):
            assert image.shape == (size, size, 3)
            return self.seed, np.ones(1)

    request = _translation(tmp_path)
    guide = [[110 + (f - 2) * 1.25, 99] for f in request["frames"]]
    result = refine(dict(request, guide=guide, pattern=[21, 21], shape=[200, 320],
                         crop_size=size), CaptureCrop())
    assert result["crop_size"] == size
    assert result["accepted"][-1]
    np.testing.assert_allclose(result["points"][-1], guide[-1], atol=.15)


def test_classical_process_resolution_keeps_source_coordinates(tmp_path):
    request = _translation(tmp_path)
    result = track(dict(request, planar=False, points=[[110, 99]], process_resolution=256))
    assert result["shape"] == [200, 320]
    np.testing.assert_allclose(result["points"][-1][0], [118.75, 99], atol=.25)


def test_stabilized_crops_correct_a_drifting_guide(tmp_path):
    from kyven.tracking.refine import refine

    request = _translation(tmp_path)
    truth = np.stack((110 + (np.arange(9) - 1) * 1.25, np.full(9, 99)), axis=1)
    guide = truth + np.array([(1, -2), (0, 0), (2, 1), (2, 1), (3, -2),
                              (3, -2), (4, 2), (3, 1), (2, -1)])
    result = refine(dict(request, guide=guide.tolist(), pattern=[21, 21], shape=[200, 320]), None)
    assert result["accepted"] == [True, False, True, False, False, False, True, True, True]
    keep = ~np.asarray(result["accepted"])
    np.testing.assert_array_equal(np.asarray(result["points"])[keep], guide[keep])
    np.testing.assert_allclose(np.asarray(result["points"])[~keep], truth[~keep], atol=.12)


def test_refine_round_marker_behind_a_moving_edge(tmp_path):
    from kyven.tracking.refine import refine

    images = []
    centers = [(100, 80), (103, 82), (106, 84), (109, 86)]
    for i, (x, y) in enumerate(centers):
        image = np.full((180, 240, 3), 110, np.uint8)
        cv2.circle(image, (x, y), 9, (50, 160, 40), -1, cv2.LINE_AA)
        if i in (1, 2):
            image[:, :x + 1] = 45
        if i == 3:
            image[:] = 45
        images.append(image)
    request = _write_sequence(tmp_path, images, [np.zeros((180, 240), np.uint8)] * 4)
    guide = np.array(centers) + [(0, 0), (3, 1), (-3, 2), (2, 1)]
    result = refine(dict(request, guide=guide.tolist(), pattern=[21, 21], shape=[180, 240]), None)
    assert result["accepted"] == [False, True, True, False]
    np.testing.assert_allclose(result["points"][1:3], centers[1:3], atol=.8)
    np.testing.assert_array_equal(result["points"][-1], guide[-1])


def test_point_rejects_an_unmasked_textured_occluder(tmp_path):
    rng = np.random.default_rng(42)
    target, unrelated = [cv2.GaussianBlur(
        rng.integers(30, 200, (200, 320), dtype=np.uint8), (9, 9), 1.7)
        for _ in range(2)]
    images = [cv2.warpAffine(target, np.float32([[1, 0, dx], [0, 1, 0]]), (320, 200))
              for dx in (0, 4, 8, 12, 16, 20, 24)]
    images[2:5] = [unrelated] * 3
    request = _write_sequence(tmp_path, images, [np.zeros_like(target)] * len(images))
    result = track({**request, "planar": False, "points": [[110, 99]]})
    assert [row[0] for row in result["measured"]] == [True, True, False, False, False, True, True]
    np.testing.assert_allclose(np.asarray(result["points"])[:, 0, 0],
                               110 + np.arange(7) * 4, atol=.18)


def test_pattern_reacquisition_respects_search_box():
    from kyven.tracking.solve import recover_points

    reference = np.random.default_rng(42).integers(0, 256, (128, 160), dtype=np.uint8)
    current = cv2.warpAffine(reference, np.float32([[1, 0, 30], [0, 1, 8]]), (160, 128))
    seed = np.array([[60., 55.]], dtype=np.float32)
    missing = np.array([True])
    _, narrow = recover_points(reference, current, seed, seed, missing, None,
                               [(17, 15)], [(21, 21)])
    found, wide = recover_points(reference, current, seed, seed, missing, None,
                                  [(17, 15)], [(93, 73)])
    assert not narrow[0] and wide[0]
    np.testing.assert_allclose(found[0], [90., 63.], atol=.01)


def test_planar_tracks_outside_corners_and_reacquires_after_leaving(tmp_path):
    example = ROOT / "docs" / "images" / "examples" / "waft-frame-2.png"
    texture = np.array(Image.open(example).convert("RGB").resize((640, 360)))
    patch = texture[60:300, 150:475]
    height, width = texture.shape[:2]
    base = np.full_like(texture, 22)
    base[60:300, 150:475] = patch
    corners = np.float32([[157, 67], [468, 67], [468, 293], [157, 293]])
    x_offsets = [0, 16, 40, 64, 87, 118, 143, 166, 192, 219, 242, 267, 290,
                 321, 355, 392, 430, 470, 505, 530, 505, 440, 335, 240, 145, 80]
    images, masks, positions = [], [], []
    for index, dx in enumerate(x_offsets):
        # A small perspective change plus a pan takes two corners off screen.
        dy = min(index, 20) * .17
        dst = corners + np.float32([[dx, dy], [dx + dy, -dy],
                                    [dx - 2 * dy, dy], [dx, 2 * dy]])
        transform = cv2.getPerspectiveTransform(corners, dst)
        image = cv2.warpPerspective(base, transform, (width, height),
                                    borderValue=(22, 22, 22))
        holdout = np.zeros((height, width), np.uint8)
        if 8 <= index <= 10:
            holdout[70:170, 390:500] = 255
            image[holdout > 0] = 100
        if 18 <= index <= 20:
            holdout[:] = 255
        images.append(image)
        masks.append(holdout)
        positions.append(dst)
    request = _write_sequence(tmp_path, images, masks)
    result = track({**request, "planar": True, "points": corners.tolist()})
    solved, measured = np.asarray(result["points"]), np.asarray(result["measured"])[:, 0]
    assert not measured[18:21].any()
    assert measured[9] and solved[9, 1, 0] > width
    assert measured[-3:].all()
    near = [1, 5, 9, 23, 24, 25]
    error = np.linalg.norm(solved[near] - np.array(positions)[near], axis=-1)
    assert error.max() < 3.0
    print(f"perspective and re-entry max corner error: {error.max():.4f} px")


def test_ai_hybrid_cuda_reacquires(tmp_path):
    checkpoint = os.environ.get("KYVEN_TAPIR_CHECKPOINT")
    if not checkpoint:
        pytest.skip("Set KYVEN_TAPIR_CHECKPOINT for the CUDA tracking check")
    from kyven.tracking.tapir import BootsTapir

    request = _translation(tmp_path)
    result = track({**request, "planar": False, "points": [[110, 99]]}, BootsTapir(checkpoint))
    assert np.asarray(result["measured"])[[0, 1, 2, 6, 7, 8]].all()
    assert not np.asarray(result["measured"])[3:6].any()


def test_hidden_point_follows_visible_neighbors_through_a_turn(tmp_path):
    class NoDirectProposal:
        def initialize(self, *args):
            pass

        def reset(self):
            pass

        def predict(self, path):
            return np.zeros((1, 2), np.float32), np.zeros(1)

    seed = np.array([120, 100])
    rng = np.random.default_rng(42)
    texture = rng.integers(10, 245, (220, 320), np.uint8)
    images, masks, expected = [], [], []
    for frame in range(16):
        offset = (min(frame, 7) * 2, max(0, frame - 7) * 3)
        center = seed + offset
        image = cv2.warpAffine(texture, np.float32([[1, 0, offset[0]], [0, 1, offset[1]]]),
                               (320, 220))
        if frame >= 5:
            x, y = center
            image[y-17:y+18, x-17:x+18] = 128
        images.append(image)
        masks.append(np.zeros_like(image))
        expected.append(center)
    request = _write_sequence(tmp_path, images, masks)
    result = track({**request, "points": [seed.tolist()], "planar": False}, NoDirectProposal())
    assert not np.asarray(result["measured"])[5:].any()
    np.testing.assert_allclose(np.asarray(result["points"])[:, 0], expected, atol=.5)


def test_inverse_uv_preserves_subpixel_motion_and_disocclusion():
    from kyven.tracking.maps import invert_uv

    height, width = 72, 96
    y, x = np.indices((height, width), dtype=np.float32)
    uv = np.stack(((x - 3.25 + .5) / width, 1 - (y + 2.5 + .5) / height), axis=-1)
    covered = np.ones((height, width), dtype=bool)
    covered[25:44, 35:65] = False
    inverse, valid = invert_uv(uv, covered, 64)
    np.testing.assert_allclose(inverse[52, 48], [(48 + 3.25 + .5) / width,
                                                  1 - (52 - 2.5 + .5) / height], atol=2e-4)
    assert valid[52, 48]
    assert not valid[38, 48]
    assert not valid[10, -1]


def test_vector_stmap_composes_each_direction_and_masks_roundtrip(tmp_path):
    exr = pytest.importorskip("OpenEXR")
    from kyven.tracking.maps import compose_vectors, read_uv

    frames = [1, 2, 3]
    height, width = 40, 56
    paths = []
    for frame in frames:
        constant = np.ones((height, width), np.float32)
        paths.append(str(tmp_path / f"flow.{frame:04d}.exr"))
        with exr.File({}, {"forward.u": 1.25 * constant, "forward.v": .5 * constant,
                           "backward.u": -1.25 * constant, "backward.v": -.5 * constant}) as file:
            file.write(paths[-1])
    mask = np.zeros((height, width), np.uint8)
    Image.fromarray(mask).save(tmp_path / "empty.png")
    mask[10:20, 20:30] = 255
    Image.fromarray(mask).save(tmp_path / "holdout.png")
    compose_vectors({"frames": frames, "paths": paths, "reference": 2, "output": str(tmp_path),
                     "pixel_aspect": 1., "consistency": 1.,
                     "holdout": [str(tmp_path / name)
                                 for name in ("empty.png", "empty.png", "holdout.png")]})
    before, before_valid = read_uv(str(tmp_path / "uv.0001.exr"), True)
    after, after_valid = read_uv(str(tmp_path / "uv.0003.exr"), True)
    np.testing.assert_allclose(before[22, 30], [(30 + 1.25 + .5) / width, 1 - 22. / height],
                               atol=1e-5)
    np.testing.assert_allclose(after[22, 30], [(30 - 1.25 + .5) / width, 1 - 23. / height],
                               atol=1e-5)
    assert before_valid[22, 30] and after_valid[22, 30]
    assert not after_valid[13, 25]


def test_native_nuke_tracking_and_exports(tmp_path):
    executable = os.environ.get("KYVEN_NUKE_EXECUTABLE")
    if not executable:
        pytest.skip("Set KYVEN_NUKE_EXECUTABLE for licensed Nuke integration checks")
    _translation(tmp_path)
    # Two textured surfaces move in opposite directions within a single plate.
    texture = np.random.default_rng(411).integers(15, 235, (200, 320, 3), dtype=np.uint8)
    for frame in range(1, 6):
        left = np.roll(texture[:, :160], 2 * (frame - 3), axis=1)
        right = np.roll(texture[:, 160:], -3 * (frame - 3), axis=1)
        Image.fromarray(np.concatenate((left, right), axis=1)).save(
            tmp_path / f"split.{frame:04d}.png")
    gpu = ["--gpu"] if os.environ.get("KYVEN_TEST_WAFT") else []
    result = subprocess.run(
        [executable, "--nukex", "-i", "-t", *gpu, str(ROOT / "tests" / "nuke" / "tracking.py")],
        env={**os.environ, "KYVEN_TRACKING_TEST": str(tmp_path)}, text=True,
        capture_output=True, timeout=180, check=False)
    assert result.returncode == 0 and "KYVEN_TRACKING_NUKE_PASSED" in result.stdout, (
        result.stdout + result.stderr)


def test_native_nuke_tracking_cache_scenarios(tmp_path):
    executable = os.environ.get("KYVEN_NUKE_EXECUTABLE")
    if not executable:
        pytest.skip("Set KYVEN_NUKE_EXECUTABLE for licensed Nuke integration checks")
    result = subprocess.run(
        [executable, "--nukex", "-i", "-t", str(ROOT / "tests" / "nuke" / "tracking_cache.py")],
        env={**os.environ, "KYVEN_TRACKING_TEST": str(tmp_path)}, text=True,
        capture_output=True, timeout=120, check=False)
    assert result.returncode == 0 and "KYVEN_TRACKING_CACHE_PASSED" in result.stdout, (
        result.stdout + result.stderr)
