import numpy as np
import pytest

from kyven.cancellation import CancellationToken
from kyven.ltx_clean_plate.plate_match import PlateMatcher
from kyven.ltx_clean_plate.temporal_plate import TemporalPlate

cv = pytest.importorskip("cv2")
exr = pytest.importorskip("OpenEXR")


def channels(rgb):
    return {key: rgb[..., i].copy() for i, key in enumerate("RGB")}


def temporal_shot(tmp_path, footage, masks, fills, *, external_mask=False):
    h, w = masks[0].shape
    rgb_pattern = str(tmp_path / "clean.%04d.exr")
    support_pattern = str(tmp_path / "support.%04d.exr")
    mask_pattern = str(tmp_path / "mask.%04d.exr") if external_mask else None
    raw = []
    for i, (src, mask, fill) in enumerate(zip(footage, masks, fills)):
        rgb = src + mask[..., None] * (fill - src)
        raw.append(rgb)
        alpha = np.ones_like(mask) if external_mask else mask
        exr.File({}, {**channels(rgb), "A": alpha}).write(rgb_pattern % i)
        exr.File({}, {"A": (mask > 0).astype(np.float16)}).write(support_pattern % i)
        if mask_pattern:
            exr.File({}, {"A": mask}).write(mask_pattern % i)
    base = {"source_size": (w, h), "processing_roi": (0, 0, w, h), "output_pattern": rgb_pattern,
            "support_pattern": support_pattern}
    matcher = PlateMatcher(lambda f: ({}, channels(footage[f]), masks[f]), 0, len(raw)-1,
                           (w, h), CancellationToken())
    return TemporalPlate(matcher, base, tmp_path, mask_pattern=mask_pattern), raw


@pytest.mark.parametrize("external_mask", [False, True])
def test_static_feather_is_composited_once_when_the_background_never_opens(tmp_path, external_mask):
    scene = np.full((80, 144, 3), [.18, .24, .32], np.float32)
    mask = np.zeros(scene.shape[:2], np.float32)
    mask[16:64, 32:112] = 1
    mask[16:64, 24:32] = .25
    mask[16:64, 112:120] = .5
    source = scene.copy()
    source[mask > 0] = [.82, .06, .12]
    temporal, raw = temporal_shot(tmp_path, [source] * 5, [mask] * 5, [scene] * 5, external_mask=external_mask)
    out = channels(raw[2])
    temporal.apply(2, channels(source), out, mask, 1)
    np.testing.assert_allclose(np.stack(list(out.values()), axis=2), raw[2], atol=2e-6)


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


def test_local_motion_continues_detail_under_a_moving_mask_edge():
    from kyven.ltx_clean_plate.moving_plate import align_detail, match_boundary

    y, x = np.indices((120, 196), dtype=np.float32)
    pattern = .3 + .048 * np.sin(.31*x + .20*y) + .04 * np.sin(.15*x - .24*y)
    donor = np.repeat(pattern[..., None], 3, axis=2)
    valid = np.ones(x.shape, bool)
    before, after = [], []
    for frame in range(13):
        shift = np.float32(2.5 + 2 * np.cos(frame*1.6))
        target = cv.remap(donor, x + shift, y, cv.INTER_LINEAR, borderMode=cv.BORDER_REFLECT)
        edge = 90 + frame
        known = x < edge
        source = target.copy()
        source[~known] = [.8, .03, .16]
        repaired = match_boundary(cv, align_detail(cv, donor, source, known, valid), source, known, valid)
        strip = np.s_[20:100, edge:edge+7]
        before.append((donor - target)[strip])
        after.append((repaired - target)[strip])
    assert np.abs(after).mean() < .75 * np.abs(before).mean()
    assert np.abs(np.diff(after, axis=0)).mean() < .75 * np.abs(np.diff(before, axis=0)).mean()


def test_moving_shadow_crosses_a_textured_receiver(tmp_path):
    rng = np.random.default_rng(116)
    y, x = np.indices((140, 320), dtype=np.float32)
    base = cv.GaussianBlur(rng.uniform(.25, .48, (*x.shape, 3)).astype(np.float32), (3, 3), .6)
    panel = rng.uniform(.0, .15, (43, 74, 3)).astype(np.float32) + np.float32([.08, .27, .58])
    footage, masks, truth = [], [], []
    for frame in range(15):
        left = frame * 12
        shade = np.exp(-((x-left-63)/42)**2 - ((y-90)/9)**2)
        scene = base * (1 - shade[..., None] * np.float32([.78, .73, .62]))
        scene[43:86, left:left+74] = panel
        mask = np.zeros_like(x)
        mask[35:105, 150:174] = 1
        masked = scene.copy()
        masked[mask > 0] = [.81, .10, .06]
        footage.append(masked)
        masks.append(mask)
        truth.append(scene)
    temporal, raw = temporal_shot(tmp_path, footage, masks, [base] * len(footage))
    for frame in (8, 9):
        out = channels(raw[frame])
        temporal.apply(frame, channels(footage[frame]), out, masks[frame], 1)
        actual = np.stack(list(out.values()), axis=2)
        shadow = np.s_[88:94, 151:173]
        assert np.abs(actual[shadow] - truth[frame][shadow]).mean() < .035
        np.testing.assert_array_equal(actual[masks[frame] == 0], footage[frame][masks[frame] == 0])
