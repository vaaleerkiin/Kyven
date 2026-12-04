import numpy as np
import pytest

from kyven.cancellation import CancellationToken
from kyven.ltx_clean_plate import plate_match


def channels(rgb):
    return {name: rgb[..., index].copy() for index, name in enumerate("RGB")}


def test_registered_photography_restores_a_moving_mask_once_in_linear_space():
    cv = pytest.importorskip("cv2")
    rng = np.random.default_rng(42)
    background = cv.GaussianBlur(rng.uniform(.1, .9, (128, 226, 3)).astype(np.float32), (3, 3), .65)
    frames = {}
    truths = {}
    for f in range(5):
        scene = background[:, 3*f:3*f+210].copy()
        truths[f] = scene.copy()
        mask = np.zeros(scene.shape[:2], np.float32)
        mask[35:90, 12+32*f:36+32*f] = 1
        mask[35:90, 11+32*f] = .25
        scene[mask > 0] = [.95, .04, .07]
        frames[f] = ({}, channels(scene), mask)
    matcher = plate_match.PlateMatcher(frames.__getitem__, 0, 4, (210, 128), CancellationToken())
    assert len(set(matcher.groups.values())) == 1
    _, src, mask = frames[2]
    original = np.stack(list(src.values()), axis=2)
    raw = original + mask[..., None] * (.35 - original)
    result = channels(raw)
    matcher.apply(2, src, result, mask, 1)
    out = np.stack(list(result.values()), axis=2)
    target = original + mask[..., None] * (truths[2] - original)
    for coverage in (.25, 1):
        selected = mask == coverage
        assert np.mean(np.abs(out[selected] - target[selected])) < np.mean(np.abs(raw[selected] - target[selected])) * .35
    assert out[mask == 0].tobytes() == original[mask == 0].tobytes()


def test_single_frame_matches_edge_without_copying_the_foreground(monkeypatch):
    monkeypatch.setattr(plate_match, "opencv", lambda: None)
    mask = np.zeros((120, 140), np.float32)
    mask[20:100, 25:115] = 1
    source = np.full((*mask.shape, 3), .55, np.float32)
    source[mask == 1] = [.9, .04, .07]
    raw = source.copy()
    raw[mask == 1] = .37
    matcher = plate_match.PlateMatcher(None, 1, 1, (140, 120), CancellationToken())
    output = channels(raw)
    matcher.apply(1, channels(source), output, mask, 1)
    matched = np.stack(list(output.values()), axis=2)
    np.testing.assert_array_equal(matched[mask == 0], source[mask == 0])
    assert np.abs(matched[21:23, 45:95] - .55).mean() < .02
    assert np.max(np.ptp(matched[mask == 1], axis=1)) < .0001


def test_edge_match_preserves_a_continuous_door_frame_crossing_a_soft_matte():
    y, x = np.indices((144, 192))
    background = np.full((144, 192, 3), [.15, .12, .09], np.float32)
    background[(y < 46) | ((x > 92) & (x < 100))] = [.65, .60, .52]
    mask = np.clip(45 - np.hypot(x - 92, y - 78), 0, 1).astype(np.float32)
    source = background.copy()
    source[mask == 1] = [.04, .76, .12]
    matched = plate_match._shoulder(source, background, mask)
    np.testing.assert_array_equal(matched, background)


def test_camera_cut_prevents_cross_shot_source_samples():
    pytest.importorskip("cv2")
    rng = np.random.default_rng(81)
    first, second = rng.uniform(.03, .9, (2, 100, 165, 3)).astype(np.float32)
    mask = np.zeros(first.shape[:2], np.float32)
    mask[35:70, 60:85] = 1
    frames = {f: ({}, channels(first if f < 3 else second), mask) for f in range(6)}
    matcher = plate_match.PlateMatcher(frames.__getitem__, 0, 5, (165, 100), CancellationToken())
    assert matcher.groups[0] == matcher.groups[2] != matcher.groups[3] == matcher.groups[5]


def test_passing_car_keeps_the_current_fill_while_static_background_recovers():
    cv = pytest.importorskip("cv2")
    rng = np.random.default_rng(16)
    background = cv.GaussianBlur(rng.uniform(.15, .55, (144, 360, 3)).astype(np.float32), (3, 3), .7)
    empty = np.zeros(background.shape[:2], np.float32)
    frames = {f: ({}, channels(background), empty) for f in range(4)}
    scene = background.copy()
    scene[48:88, 16:120] = [.65, .05, .025]
    mask = empty.copy()
    mask[36:104, 92:140] = 1
    mask[42:96, 252:290] = 1
    source = scene.copy()
    source[mask > 0] = [.02, .75, .1]
    frames[4] = ({}, channels(source), mask)
    raw = scene.copy()
    raw[42:96, 252:290] = .65
    result = channels(raw)
    matcher = plate_match.PlateMatcher(frames.__getitem__, 0, 4, (360, 144), CancellationToken())
    matcher.apply(4, frames[4][1], result, mask, 1)
    out = np.stack(list(result.values()), axis=2)
    np.testing.assert_allclose(out[56:80, 94:114], scene[56:80, 94:114], atol=.002)
    assert np.abs(out[50:85, 258:284] - background[50:85, 258:284]).mean() < .02


def test_faint_moving_shadow_is_lifted_without_erasing_static_road_shadows():
    cv = pytest.importorskip("cv2")
    rng = np.random.default_rng(31)
    clean = cv.GaussianBlur(rng.uniform(.25, .6, (120, 245, 3)).astype(np.float32), (3, 3), .7)
    clean[58:74] *= .65
    frames = {}
    for f in range(5):
        src = clean.copy()
        mask = np.zeros(clean.shape[:2], np.float32)
        mask[35:91, 4+47*f:43+47*f] = 1
        src[mask > 0] *= .965
        frames[f] = ({}, channels(src), mask)
    _, src, mask = frames[2]
    matcher = plate_match.PlateMatcher(frames.__getitem__, 0, 4, (245, 120), CancellationToken())
    generated = channels(np.where(mask[..., None] > 0, .35, clean))
    matcher.apply(2, src, generated, mask, 1)
    out = np.stack(list(generated.values()), axis=2)
    source = np.stack(list(src.values()), axis=2)
    for region in (np.s_[48:57, 107:129], np.s_[62:69, 107:129]):
        assert np.mean(np.abs(out[region] - clean[region])) < .5*np.mean(np.abs(source[region] - clean[region]))
    np.testing.assert_array_equal(out[mask == 0], clean[mask == 0])


def test_permanently_occluded_surface_uses_generated_fill():
    pytest.importorskip("cv2")
    mask = np.zeros((128, 180), np.float32)
    mask[30:102, 42:142] = 1
    source = np.full((*mask.shape, 3), .42, np.float32)
    source[mask > 0] = [.07, .8, .03]
    matcher = plate_match.PlateMatcher(lambda f: ({}, channels(source), mask), 0, 4, (180, 128), CancellationToken())
    fill = channels(np.full_like(source, .42))
    matcher.apply(2, channels(source), fill, mask, 1)
    np.testing.assert_allclose(np.stack(list(fill.values())), .42, rtol=2e-6)
