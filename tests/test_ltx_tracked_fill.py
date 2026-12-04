from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_alpha import runtime
from kyven.ltx_clean_plate import images, plate_match
from kyven.ltx_clean_plate.request import CleanPlateRequest
from kyven.ltx_clean_plate.service import CleanPlateService
from kyven.ltx_inpaint.request import LtxInpaintRequest
from kyven.segment.providers.registry import ProviderRegistry

exr = pytest.importorskip("OpenEXR")


@pytest.fixture
def shot(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)
    background = rng.uniform(0.14, 0.53, (96, 188)).astype(np.float32)
    source = str(tmp_path / "source.%04d.exr")
    masks = str(tmp_path / "mask.%04d.png")
    for f in range(5):
        x = 56 - 2 * f
        rgb = background[:, 2 * f : 2 * f + 176].copy()
        mask = np.zeros(rgb.shape, np.uint8)
        mask[35:63, x : x + 21] = 255
        mask[35:63, x - 1] = 96
        rgb[mask > 0] = 0.87
        exr.File(
            {},
            {
                "R": rgb,
                "G": rgb.copy(),
                "B": rgb.copy(),
                "A": (rgb * 0.5).astype(np.float16),
                "depth.Z": np.arange(rgb.size, dtype=np.uint32).reshape(rgb.shape),
            },
        ).write(source % f)
        Image.fromarray(mask).save(masks % f)
    monkeypatch.setattr(
        runtime, "configuration", lambda *a, **k: pytest.fail("Auto Remove loaded LTX weights")
    )
    calls = []

    def paint(req, token):
        token.raise_if_cancelled()
        with Image.open(req.source) as im, Image.open(req.mask) as mask:
            data = np.array(im.convert("RGB"))
            data[np.array(mask) > 0] = 132
        calls.append(req)
        return SimpleNamespace(rgb=data)

    registry = ProviderRegistry()
    registry.register(
        "big-lama-native",
        lambda: SimpleNamespace(
            predict=paint,
            unload=lambda: None,
            capabilities=SimpleNamespace(provider_version="1", model_checksum="test"),
        ),
    )
    params = {
        "source_pattern": source,
        "mask_pattern": masks,
        "first_frame": 0,
        "last_frame": 4,
        "output_dir": str(tmp_path / "output"),
        "fill_method": "auto",
    }
    return CleanPlateService(registry, tmp_path), params, calls


def test_auto_tracks_one_fill_preserves_exterior_and_applies_the_soft_matte_once(shot):
    pytest.importorskip("cv2")
    service, params, calls = shot
    req = CleanPlateRequest.from_payload(params)
    assert req.working_sizes((393, 384)) == ((393, 384), (400, 384))
    result = service.run(req, CancellationToken())
    assert result["anchor_frames"] == [0] and result["tracked_frames"] == 4 and len(calls) == 1
    for f in range(5):
        _, before = images.read_exr(params["source_pattern"] % f)
        _, out = images.read_exr(result["output_pattern"] % f)
        mask = np.asarray(Image.open(params["mask_pattern"] % f))
        for key in before:
            indices = mask == 0 if key in ("R", "G", "B") else np.ones(mask.shape, bool)
            assert before[key][indices].tobytes() == out[key][indices].tobytes()
        alpha = mask[40, 55 - 2 * f] / 255
        expected = 0.87 * (1 - alpha) + ((132 / 255 + 0.055) / 1.055) ** 2.4 * alpha
        assert out["R"][40, 55 - 2 * f] == pytest.approx(expected, abs=0.015)
    assert service.run(req, CancellationToken())["cached"] and len(calls) == 1
    # A missing method record must invalidate the publication just like a damaged EXR.
    (Path(result["output_pattern"]).parent / "method.json").unlink()
    assert not service.run(req, CancellationToken())["cached"] and len(calls) == 2


def test_auto_uses_a_clear_source_frame_and_needs_no_installed_weights(shot):
    pytest.importorskip("cv2")
    service, params, _ = shot
    service.registry = ProviderRegistry()
    # The last two frames reveal the actual surface. Leave other frames occluded.
    for f in (3, 4):
        path = Path(params["source_pattern"] % f)
        header, channels = images.read_exr(path)
        mask = np.asarray(Image.open(params["mask_pattern"] % f))
        for c in "RGB":
            channels[c][mask > 0] = 0.23
        images.write_result(path, header, channels)
        Image.fromarray(np.zeros_like(mask)).save(params["mask_pattern"] % f)
    result = service.run(CleanPlateRequest.from_payload(params), CancellationToken())
    assert result["anchor_frames"] == [] and result["photographed_frames"] == [0, 1, 2]
    assert (
        Path(result["output_pattern"] % 4).read_bytes()
        == Path(params["source_pattern"] % 4).read_bytes()
    )
    _, filled = images.read_exr(result["output_pattern"] % 1)
    assert filled["R"][45, 59] == pytest.approx(0.23, abs=0.015)


def test_auto_handles_cuts_unavailable_tracking_and_missing_weights(shot, monkeypatch):
    service, params, calls = shot
    req = CleanPlateRequest.from_payload(params)
    if plate_match.opencv() is not None:
        # A hard cut is a new shot, even with identical screen-space mask positions.
        original_step = plate_match._camera_step
        steps = iter((False, True, False, False))
        monkeypatch.setattr(
            plate_match, "_camera_step", lambda *args: None if next(steps) else original_step(*args)
        )
        result = service.run(req, CancellationToken())
        assert result["anchor_frames"] == [0, 2]
    monkeypatch.setattr(plate_match, "opencv", lambda: None)
    result = service.run(req, CancellationToken())
    assert result["anchor_frames"] == list(range(5)) and result["tracked_frames"] == 0 and calls
    service.registry = ProviderRegistry()
    with pytest.raises(KyvenError) as err:
        service.run(req, CancellationToken())
    assert (
        err.value.code == ErrorCode.MODEL_NOT_FOUND
        and "Model Manager" in err.value.suggested_action
    )
    cancel = CancellationToken()
    cancel.cancel()
    with pytest.raises(KyvenError) as stopped:
        service.run(req, cancel)
    assert stopped.value.code == ErrorCode.CANCELLED


def test_background_description_selects_mask_conditioned_video_and_preserves_input_settings(
    shot, monkeypatch
):
    from kyven.ltx_inpaint.service import LtxInpaintService

    service, params, _ = shot
    seen = []

    def fake_run(self, request, token):
        seen.append(request)
        return {"output_pattern": "result", "cached": False}

    monkeypatch.setattr(LtxInpaintService, "run", fake_run)
    req = CleanPlateRequest.from_payload(
        {
            **params,
            "fill_method": "described",
            "prompt": "oak grain",
            "seed": 123,
            "window": 17,
            "plate_match": 0.6,
        }
    )
    assert service.run(req, CancellationToken())["fill_method"] == "described"
    [r] = seen
    assert isinstance(r, LtxInpaintRequest) and r.prompt == "oak grain" and r.fill_method == "ltx"
    assert (r.mask_pattern, r.window, r.seed, r.plate_match) == (req.mask_pattern, 17, 123, 0.6)
    assert r.guide_padding == 16 and r.edge_color_match == 1
    with pytest.raises(KyvenError):
        LtxInpaintRequest.from_payload(params)
    with pytest.raises(KyvenError):
        CleanPlateRequest.from_payload({**params, "fill_method": []})
    assert (
        CleanPlateRequest.from_payload(
            {k: v for k, v in params.items() if k != "fill_method"}
        ).fill_method
        == "ltx"
    )
