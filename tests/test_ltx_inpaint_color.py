import numpy as np
import pytest

from kyven.ltx_clean_plate import images
from kyven.ltx_inpaint.color_match import match_edge_color


def test_recovers_a_color_cast_on_sloping_wood_without_blurring_generated_detail():
    y, x = np.indices((67, 93), dtype=np.float32)
    clean = (.18 + .002*x + .0007*y + .012*np.sin(1.7*x))[..., None] * np.array([1., .85, .58], np.float32)
    mask = np.zeros(x.shape, np.float32)
    mask[17:49, 31:62] = 1
    mask[16, 31:62] = .25
    plate = clean.copy()
    plate[mask > 0] = (7., .01, -.8)
    channels = {key: plate[:, :, i] for i, key in enumerate("RGB")}
    cast = np.array([.055, -.026, .044], np.float32)
    patch = clean+cast
    patch[29:34, 41:50] += .12
    for strength in (.25, 1.):
        fixed = match_edge_color(patch, channels, mask, (0, 0, 93, 67), strength)
        np.testing.assert_allclose(fixed[mask > 0], (patch-strength*cast)[mask > 0], atol=3e-6)
    np.testing.assert_array_equal(patch[mask == 0], (clean+cast)[mask == 0])


def test_large_mask_at_frame_edge_preserves_deep_replacement_and_uses_only_real_exterior():
    mask = np.zeros((260, 310), np.float32)
    mask[:230, :245] = 1
    patch = np.full((*mask.shape, 3), .12, np.float32)
    patch[8:30, 7:50, 2] = .9
    plate = {c: np.full_like(mask, .32) for c in "RGB"}
    fixed = match_edge_color(patch, plate, mask, (0, 0, 310, 260), 1)
    np.testing.assert_array_equal(fixed[:35, :60], patch[:35, :60])
    np.testing.assert_allclose(fixed[225, 160], [.32]*3, atol=1e-6)


@pytest.mark.parametrize("whole_mask", [False, True])
def test_empty_or_full_matte_has_no_boundary(whole_mask):
    alpha = np.full((19, 23), whole_mask, np.float32)
    patch = np.full((19, 23, 3), .25, np.float32)
    assert match_edge_color(patch, {}, alpha, (0, 0, 23, 19), 1) is patch


def test_reduced_grid_excludes_all_source_under_even_a_fractional_pixel():
    alpha = np.zeros((153, 207), np.float32)
    alpha[31:111, 47:153] = 1
    alpha[30, 48:145] = .002
    roi = (13, 16, 189, 142)
    weights = alpha[16:142, 13:189]
    patch = np.full((33, 47, 3), .2, np.float32)
    channels = {c: np.where(alpha > 0, 10., .33).astype(np.float32) for c in "RGB"}
    a = match_edge_color(patch, channels, weights, roi, 1)
    for channel in channels.values():
        channel[alpha > 0] = -500.
    b = match_edge_color(patch, channels, weights, roi, 1)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(b[8:18, 12:31], .33, atol=1e-6)


def test_matching_ignores_nonfinite_context_and_keeps_hdr_alpha_and_auxiliary_bits():
    shape = (51, 83)
    alpha = np.zeros(shape, np.float32)
    alpha[17:38, 13:45] = 1
    alpha[16, 13:45] = .375
    channels = {c: np.full(shape, v, dtype) for c,v,dtype in
                (("R", 2.25, np.float32), ("G", -.125, np.float16), ("B", .288, np.float32),
                 ("A", .7, np.float16), ("depth.Z", 42, np.uint32))}
    for c in "RGB":
        channels[c][alpha > 0] = .01
    channels["R"][16, 12] = np.nan
    channels["B"][22, 12] = np.inf
    old = {k:v.copy() for k,v in channels.items()}
    prediction = np.full((*shape, 3), .5, np.float32)
    images.composite(channels, alpha, prediction, (0, 0, 83, 51), (83, 51), color_match=match_edge_color, strength=1.)
    for c,v in zip("RGB", (2.25, -.125, .288)):
        assert channels[c][alpha == 0].tobytes() == old[c][alpha == 0].tobytes()
        np.testing.assert_allclose(channels[c][alpha > 0], ((1-alpha)*.01 + alpha*v)[alpha > 0], atol=2e-4)
    assert all(channels[c].tobytes() == old[c].tobytes() for c in ("A", "depth.Z"))


def test_perfect_correspondence_around_a_contrast_edge_is_a_no_op():
    ys, xs = np.indices((70, 90))
    patch = np.repeat((((xs+ys) % 17 < 3)*.65 + .24)[..., None], 3, axis=2).astype(np.float32)
    alpha = np.zeros(xs.shape, np.float32)
    alpha[20:53, 24:57] = 1
    plate = {c: patch[:, :, i].copy() for i,c in enumerate("RGB")}
    patch[alpha > 0] = [.85, .44, .07]
    fixed = match_edge_color(patch, plate, alpha, (0, 0, 90, 70), 1.)
    np.testing.assert_array_equal(fixed, patch)
