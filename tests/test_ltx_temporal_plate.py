import numpy as np
import pytest

from kyven.cancellation import CancellationToken
from kyven.ltx_clean_plate.plate_match import PlateMatcher
from kyven.ltx_clean_plate.temporal_plate import TemporalPlate

cv = pytest.importorskip("cv2")
exr = pytest.importorskip("OpenEXR")


def channels(rgb):
    return {key: rgb[..., i].copy() for i, key in enumerate("RGB")}


def temporal_shot(tmp_path, footage, masks, fills):
    h, w = masks[0].shape
    rgb_pattern = str(tmp_path / "clean.%04d.exr")
    support_pattern = str(tmp_path / "support.%04d.exr")
    raw = []
    for i, (src, mask, fill) in enumerate(zip(footage, masks, fills)):
        rgb = src + mask[..., None] * (fill - src)
        raw.append(rgb)
        exr.File({}, channels(rgb)).write(rgb_pattern % i)
        exr.File({}, {"A": (mask > 0).astype(np.float16)}).write(support_pattern % i)
    base = {"source_size": (w, h), "processing_roi": (0, 0, w, h), "output_pattern": rgb_pattern,
            "support_pattern": support_pattern}
    matcher = PlateMatcher(lambda f: ({}, channels(footage[f]), masks[f]), 0, len(raw)-1,
                           (w, h), CancellationToken())
    return TemporalPlate(matcher, base, tmp_path), raw


def test_flicker_on_a_tracked_background_respects_the_cut_and_strength(tmp_path):
    rng = np.random.default_rng(42)
    backgrounds = [cv.GaussianBlur(rng.uniform(level, level+.10, (112, 218, 3)).astype(np.float32), (3, 3), .7)
                   for level in (.16, .64)]
    footage, masks, fills, truth = [], [], [], []
    for i in range(14):
        x = i % 7 * 2
        scene = backgrounds[i//7][:, x:x+200].copy()
        mask = np.zeros(scene.shape[:2], np.float32)
        mask[22:92, 48:139] = 1
        mask[22:92, 47] = .25
        src = scene.copy()
        src[mask > 0] = [.9, .06, .12]
        footage.append(src)
        masks.append(mask)
        fills.append(scene + (.024 if i % 2 else -.024))
        truth.append(scene)
    temporal, raw = temporal_shot(tmp_path, footage, masks, fills)
    assert temporal.matcher.groups[6] != temporal.matcher.groups[7]
    corrected = []
    for f in range(14):
        out = channels(raw[f])
        temporal.apply(f, channels(footage[f]), out, masks[f], 1)
        rgb = np.stack(list(out.values()), axis=2)
        np.testing.assert_array_equal(rgb[masks[f] == 0], footage[f][masks[f] == 0])
        corrected.append(rgb)
    for start in (0, 7):
        # Follow the same permanently covered patch through the two-pixel pan.
        area = [np.s_[38:72, 81-2*i:117-2*i] for i in range(7)]
        actual = np.stack([corrected[start+i][a] for i, a in enumerate(area)])
        before = np.stack([raw[start+i][a] for i, a in enumerate(area)])
        assert np.mean(np.abs(np.diff(actual, axis=0))) < .2 * np.mean(np.abs(np.diff(before, axis=0)))
        # Texture moves with the plate and stays on this side of the edit point.
        assert np.corrcoef(actual[2].ravel(), truth[start+2][area[2]].ravel())[0, 1] > .8
    halfway = channels(raw[10])
    temporal.apply(10, channels(footage[10]), halfway, masks[10], .5)
    np.testing.assert_allclose(np.stack(list(halfway.values()), axis=2), .5 * (raw[10] + corrected[10]), atol=1e-6)


def test_independent_motion_recovers_photographed_detail_behind_a_foreground_matte(tmp_path):
    rng = np.random.default_rng(23)
    background = cv.GaussianBlur(rng.uniform(.15, .41, (144, 300, 3)).astype(np.float32), (3, 3), .8)
    paint = rng.uniform(.0, .28, (56, 100, 1)).astype(np.float32)
    vehicle = np.float32([.52, .035, .02]) + cv.GaussianBlur(paint[..., 0], (3, 3), .65)[..., None]
    footage, masks, truth = [], [], []
    for f in range(13):
        scene = background.copy()
        x = -95 + 16 * f
        l, r = max(0, x), min(scene.shape[1], x+100)
        scene[48:104, l:r] = vehicle[:, l-x:r-x]
        mask = np.zeros(scene.shape[:2], np.float32)
        mask[34:118, 110:140] = 1
        src = scene.copy()
        src[mask > 0] = [.02, .75, .1]
        footage.append(src)
        masks.append(mask)
        truth.append(scene)
    temporal, raw = temporal_shot(tmp_path, footage, masks, [background] * len(footage))
    for f in (9, 10):
        out = channels(raw[f])
        temporal.apply(f, channels(footage[f]), out, masks[f], 1)
        rgb = np.stack(list(out.values()), axis=2)
        car = np.s_[58:91, 114:133]
        assert np.abs(rgb[car] - truth[f][car]).mean() < .025
        assert np.corrcoef(rgb[car][..., 0].ravel(), truth[f][car][..., 0].ravel())[0, 1] > .75
        np.testing.assert_array_equal(rgb[masks[f] == 0], footage[f][masks[f] == 0])


def test_one_clear_frame_supplies_texture_even_between_regular_samples(tmp_path):
    rng = np.random.default_rng(16)
    scene = rng.uniform(.26, .31, (72, 132, 3)).astype(np.float32)
    mask = np.zeros(scene.shape[:2], np.float32)
    mask[19:56, 32:97] = 1
    object_frame = scene.copy()
    object_frame[mask > 0] = [.84, .07, .13]
    footage = [object_frame] * 25
    masks = [mask] * 25
    # The thirteen evenly spaced observations are all even frames.
    footage[11], masks[11] = scene, np.zeros_like(mask)
    temporal, raw = temporal_shot(tmp_path, footage, masks, [np.full_like(scene, .245)] * 25)
    out = channels(raw[2])
    temporal.apply(2, channels(footage[2]), out, mask, 1)
    actual = np.stack(list(out.values()), axis=2)[27:49, 42:82]
    target = scene[27:49, 42:82]
    assert np.abs(actual - target).mean() < .002
    assert np.corrcoef(actual.ravel(), target.ravel())[0, 1] > .98
