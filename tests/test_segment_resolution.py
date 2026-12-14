"""Segment input size applies to the model, while prompts stay in source pixels."""

import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from kyven.errors import ErrorCode, KyvenError
from kyven.segment.providers.sam2 import Sam2Provider
from kyven.segment_resolution import RESOLUTIONS
from kyven.server.jobs import JobManager

sys.path.insert(0, str(Path(__file__).parents[1] / "hosts" / "nuke"))
from kyven_nuke.live import affects_live_result
from kyven_nuke.payload import segment_payload, segment_video_payload


@pytest.mark.parametrize("video", [False, True])
def test_resolution_survives_host_and_server_and_separates_cache(tmp_path, video):
    source = tmp_path / "0001.jpg"
    Image.new("RGB", (192, 96), "orange").save(source)
    options = {
        "model_index": 1, "profile": "balanced", "image_width": 192, "image_height": 96,
        "positive_points": [(50, 42)], "negative_points": [], "box_enabled": True,
        "box": (10, 5, 120, 78),
    }
    if video:
        payload = segment_video_payload(**options, frames_dir=str(tmp_path), first_frame=1,
                                        last_frame=1, key_frame=1, direction="both",
                                        output_pattern=str(tmp_path / "mask.%04d.png"),
                                        process_resolution=768)
        parse = JobManager.video_request_from_payload
    else:
        payload = segment_payload(**options, source=str(source), output=str(tmp_path / "mask.png"),
                                  process_resolution=768)
        parse = JobManager.request_from_payload
    current = parse(payload)
    current.validate()
    assert current.process_resolution == 768
    del payload["process_resolution"]
    legacy = parse(payload)
    assert current.points == legacy.points and current.roi == legacy.roi
    assert legacy.process_resolution == 1024
    if not video:
        assert "process_resolution" not in legacy.canonical()
    keys = {}
    for size in RESOLUTIONS:
        request = replace(current, process_resolution=size)
        request.validate()
        keys[size] = request.cache_key("test", "weights")
    assert legacy.cache_key("test", "weights") == keys[1024]
    assert len(set(keys.values())) == len(RESOLUTIONS)
    for invalid in (None, True, 0, 513, -1, "512", 512.0, 8192):
        with pytest.raises(KyvenError) as error:
            parse({**payload, "process_resolution": invalid}).validate()
        assert error.value.code == ErrorCode.INVALID_REQUEST
    assert affects_live_result("process_resolution", "segment")


def test_sam_reuses_the_matching_predictor_and_rebuilds_both_at_a_new_size(tmp_path, monkeypatch):
    pytest.importorskip("hydra")
    checkpoint = tmp_path / "fixture.pt"
    checkpoint.write_bytes(b"fixture")
    calls = []

    def build(config, path, *, device, hydra_overrides_extra):
        calls.append(hydra_overrides_extra)
        size = int(hydra_overrides_extra[0].split("=")[1]) if hydra_overrides_extra else 1024
        return SimpleNamespace(image_size=size, sam_mask_decoder=SimpleNamespace(forward=Mock()))

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)))
    monkeypatch.setitem(sys.modules, "sam2.build_sam",
                        SimpleNamespace(build_sam2=build, build_sam2_video_predictor=build))
    monkeypatch.setitem(sys.modules, "sam2.sam2_image_predictor",
                        SimpleNamespace(SAM2ImagePredictor=lambda model: SimpleNamespace(model=model)))
    provider = Sam2Provider(str(checkpoint), "fixture", device="cpu")
    provider._select_resolution(512)
    predictor = provider._load()
    assert predictor._bb_feat_sizes == [(128, 128), (64, 64), (32, 32)]
    provider._select_resolution(512)
    assert provider._load() is predictor
    provider._select_resolution(768)
    assert provider._load_video().image_size == 768
    provider._select_resolution(1024)
    assert provider._load_video().image_size == 1024
    assert calls == [["model.image_size=512"], ["model.image_size=768"], []]
