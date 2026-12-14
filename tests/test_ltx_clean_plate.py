import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from kyven.cancellation import CancellationToken
from kyven.client import KyvenClient
from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_alpha import runtime
from kyven.ltx_clean_plate import images
from kyven.ltx_clean_plate.request import CleanPlateRequest
from kyven.ltx_clean_plate.service import CleanPlateService
from kyven.models.catalog import ModelCatalog
from kyven.segment.providers.registry import ProviderRegistry
from kyven.segment.service import SegmentService
from kyven.server.app import KyvenServer, ServerConfig
from kyven.server.jobs import JobManager

exr = pytest.importorskip("OpenEXR")


@pytest.fixture
def shot(tmp_path, monkeypatch):
    models = tmp_path / "models"
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(tmp_path / "runtime"))
    cfg = {"provider_id": runtime.CLEAN_ID, "library_key": "test", "conditioning_key": "text",
           "source": str(models), "python": "fake", "core": "fixture",
           "assets": {role: {"sha256": role} for role in runtime.FILES}}
    monkeypatch.setattr(runtime, "configuration", lambda *args, **kwargs: cfg)
    source = str(tmp_path / "source.%04d.exr")
    masks = str(tmp_path / "mask.%04d.exr")
    height, width = 73, 99
    header = {"dataWindow": ((-3, 10), (width-4, height+9)),
              "displayWindow": ((-3, 10), (width-4, height+9)), "pixelAspectRatio": 1.5}
    for i, frame in enumerate((1001, 1002, 1003)):
        chan = {"R": np.linspace(-2, 4, width*height, dtype=np.float32).reshape(height, width),
                "G": np.full((height, width), 3.75, np.float16), "B": np.full((height, width), -.375, np.float32),
                "A": np.full((height, width), .375, np.float32),
                "depth.Z": np.arange(width*height, dtype=np.uint32).reshape(height, width)}
        exr.File(header, chan).write(source % frame)
        mask = np.zeros((height, width), np.float32)
        if i < 2:
            mask[12+i:18+i, 7+10*i:14+10*i] = .25
            mask[14+i, 10+10*i] = 1
            mask[13+i, 11+10*i] = .00001
        exr.File(header, {"A": mask}).write(masks % frame)
    calls = []

    def fake(python, job, token):
        calls.append(job)
        w, h = job["content_size"]
        for frame in range(job["first_frame"], job["last_frame"]+1):
            np.save(Path(job["stage"]) / f"rgb.{frame:04d}.npy", np.full((h, w, 3), .5, np.float32))
        return {}

    registry = ProviderRegistry()
    registry.register(runtime.CLEAN_ID, lambda: SimpleNamespace(generate=fake, unload=lambda: None))
    payload = {"source_pattern": source, "mask_pattern": masks, "output_dir": str(tmp_path / "results"),
               "first_frame": 1001, "last_frame": 1003, "context_padding": 3}
    return payload, CleanPlateService(registry, models), calls


def test_clean_plate_rejects_an_input_in_the_public_sequence_before_generation(shot, tmp_path):
    payload, service, calls = shot
    pattern = str(tmp_path / "clean.%04d.exr")
    frame = Path(pattern % 1001)
    original = Path(payload["source_pattern"] % 1001).read_bytes()
    frame.write_bytes(original)
    request = CleanPlateRequest.from_payload({
        **payload, "source_pattern": pattern, "last_frame": 1001,
        "output_dir": str(tmp_path), "artist_sequence": True,
    })
    with pytest.raises(KyvenError) as error:
        service.run(request, CancellationToken())
    assert error.value.code == ErrorCode.INVALID_REQUEST
    assert frame.read_bytes() == original and not calls


def test_artist_clean_plate_uses_selected_version_for_every_frame_and_prompt(shot):
    payload, service, calls = shot
    root = Path(payload["output_dir"])
    for frame in (1002, 1001, 1002):
        request = CleanPlateRequest.from_payload({**payload, "artist_sequence": True,
                                                  "first_frame": frame, "last_frame": frame})
        result = service.run(request, CancellationToken())
        assert Path(result["output_pattern"]) == root / "clean.%04d.exr"
    assert result["cached"] and len(calls) == 2
    assert {p.name for p in root.iterdir()} == {"_kyven_work", "clean.1001.exr", "clean.1002.exr"}
    for job in calls:
        for field in ("scratch", "stage", "conditioning_cache"):
            assert Path(job[field]).is_relative_to(root / "_kyven_work")


def test_full_range_default_and_saved_window_override(shot):
    payload = {**shot[0], "last_frame": 1100}
    assert CleanPlateRequest.from_payload(payload).temporal_plan(50) == (0, 1)
    assert CleanPlateRequest.from_payload({**payload, "window": 17}).temporal_plan(50)[1] > 1


def test_default_processing_fits_1920_and_native_is_optional(shot):
    payload = shot[0]
    request = CleanPlateRequest.from_payload(payload)
    assert request.long_edge == 1920
    assert request.working_sizes((3840, 2160)) == ((1920, 1080), (1920, 1088))


def test_native_full_rgb_ignores_legacy_mask_and_padding(shot):
    payload, service, calls = shot
    req = CleanPlateRequest.from_payload({**payload, "crop_mode": "auto", "long_edge": "native", "plate_match": 1,
                                          "color_match": False})
    result = service.run(req, CancellationToken())
    assert result["processing_roi"] == [0, 0, 99, 73]
    assert result["content_size"] == [99, 73] and result["canvas"] == [128, 96]
    assert req.working_sizes((2048, 1080)) == ((2048, 1080), (2048, 1088))
    assert req.working_sizes((2160, 3840)) == ((2160, 3840), (2176, 3840))
    assert "support_pattern" not in result and "mask_pattern" not in calls[0]
    assert calls[0]["temporal_overlap"] == 0 and calls[0]["window"] == 0
    for frame in (1001, 1002, 1003):
        head, _ = images.read_exr(payload["source_pattern"] % frame)
        new_head, out = images.read_exr(result["output_pattern"] % frame)
        assert np.array_equal(head["dataWindow"], new_head["dataWindow"]) and new_head["pixelAspectRatio"] == 1.5
        assert set(out) == set("RGB")
        for key in "RGB":
            assert out[key].dtype == np.float32
            np.testing.assert_allclose(out[key], ((.5 + .055) / 1.055) ** 2.4)
    assert service.run(req, CancellationToken())["cached"] and len(calls) == 1


@pytest.mark.parametrize(("options", "roi"), [
    ({"crop_mode": "alpha"}, [4, 9, 27, 22]),
    ({"crop_mode": "manual", "roi": [10, 20, 40, 50]}, [7, 17, 43, 53]),
])
def test_native_crop_uses_one_rectangle_and_writes_its_source_position(shot, options, roi):
    payload, service, calls = shot
    result = service.run(CleanPlateRequest.from_payload({**payload, **options, "color_match": False}),
                         CancellationToken())
    l, t, r, b = roi
    assert result["processing_roi"] == calls[0]["processing_roi"] == roi
    assert result["content_size"] == [r-l, b-t] and "mask_pattern" not in calls[0]
    for frame in (1001, 1002, 1003):
        with exr.File(result["output_pattern"] % frame, separate_channels=True) as output:
            assert np.array_equal(output.header()["dataWindow"], ((l-3, t+10), (r-4, b+9)))
            assert np.array_equal(output.header()["displayWindow"], ((-3, 10), (95, 82)))
            assert output.channels()["R"].pixels.shape == (b-t, r-l)


def test_source_color_match_recovers_a_smooth_rgb_shift(shot, monkeypatch):
    payload, service, _ = shot
    rng = np.random.default_rng(42)
    reference = rng.uniform(.14, .72, (73, 99, 3)).astype(np.float32)
    predicted = reference * 1.04 + .055
    predicted[26:39, 38:51] = .94
    linear = ((reference + .055) / 1.055) ** 2.4
    for f in (1001, 1002, 1003):
        exr.File({}, dict(zip("RGB", np.moveaxis(linear, -1, 0).copy()))).write(payload["source_pattern"] % f)

    def fake(_, job, __):
        for f in (1001, 1002, 1003):
            np.save(Path(job["stage"]) / f"rgb.{f:04d}.npy", predicted)
        return {}

    monkeypatch.setattr(service.registry.get(runtime.CLEAN_ID), "generate", fake)
    raw = service.run(CleanPlateRequest.from_payload({**payload, "color_match": False}), CancellationToken())
    matched = service.run(CleanPlateRequest.from_payload(payload), CancellationToken())
    assert matched["cache_key"] != raw["cache_key"]
    for result, threshold in ((raw, .04), (matched, .012)):
        _, out = images.read_exr(result["output_pattern"] % 1002)
        err = np.abs(out["R"][:20] - linear[:20, :, 0]).mean()
        assert (err < threshold) == (result is matched)
    assert out["R"][30, 45] > .65


@pytest.mark.parametrize("first", [1001, 1003])
def test_publishes_worker_pixels_on_the_source_grid(shot, monkeypatch, first):
    payload, service, _ = shot
    scene = np.random.default_rng(42).uniform(.1, .6, (96, 139)).astype(np.float32)
    for frame in range(first, 1004):
        x = (frame - first) * 3
        exr.File({}, dict.fromkeys("RGB", scene[:, x:x+128].copy())).write(payload["source_pattern"] % frame)
    prediction = np.roll(scene[:, :128], 5, axis=1)
    rgb = np.repeat(prediction[..., None], 3, axis=2)

    def fake(_, job, __):
        assert "guide_offsets" not in job and "generation_canvas" not in job
        assert job["canvas"] == [128, 96]
        for frame in range(first, 1004):
            np.save(Path(job["stage"]) / f"rgb.{frame:04d}.npy", rgb)
        return {}

    monkeypatch.setattr(service.registry.get(runtime.CLEAN_ID), "generate", fake)
    request = CleanPlateRequest.from_payload({**payload, "first_frame": first, "color_match": False})
    result = service.run(request, CancellationToken())
    for frame in range(first, 1004):
        _, out = images.read_exr(result["output_pattern"] % frame)
        np.testing.assert_allclose(out["R"], ((prediction + .055) / 1.055) ** 2.4, atol=1e-6)


def test_removing_an_object_needs_no_typed_prompt(shot):
    from kyven.ltx_clean_plate.request import DEFAULT_PROMPT

    payload, service, calls = shot
    req = CleanPlateRequest.from_payload({**payload, "prompt": "  "})
    assert req.prompt == DEFAULT_PROMPT
    service.run(req, CancellationToken())
    assert service.run(CleanPlateRequest.from_payload(payload), CancellationToken())["cached"]
    assert len(calls) == 1


@pytest.mark.parametrize("last", [1001, 1003])
@pytest.mark.parametrize("legacy_method", ["auto", "described"])
def test_legacy_requests_render_with_the_clean_plate_adapter(shot, last, legacy_method):
    payload, service, calls = shot
    settings = {**payload, "last_frame": last, "prompt": "An empty pavement", "window": 17, "seed": 123}
    request = CleanPlateRequest.from_payload({**settings, "fill_method": legacy_method})
    assert request.fill_method == "ltx" and request.working_sizes((393, 384)) == ((393, 384), (416, 384))
    result = service.run(request, CancellationToken())
    assert result["model_id"] == runtime.CLEAN_ID and result["output_count"] == last - 1000
    [job] = calls
    assert (job["first_frame"], job["last_frame"], job["prompt"], job["window"], job["seed"]) == (
        1001, last, "An empty pavement", 17, 123)
    assert service.run(CleanPlateRequest.from_payload(settings), CancellationToken())["cached"]


def test_clean_plate_requires_its_own_model(shot, monkeypatch):
    payload, service, calls = shot
    service.registry.register("big-lama-native", lambda: pytest.fail("Clean Plate activated LaMa"))

    def missing(models_dir, *, model_id):
        assert model_id == runtime.CLEAN_ID
        raise KyvenError(ErrorCode.MODEL_NOT_FOUND, "LTX Clean Plate weights are missing.")

    monkeypatch.setattr(runtime, "configuration", missing)
    with pytest.raises(KyvenError) as error:
        service.run(CleanPlateRequest.from_payload({**payload, "fill_method": "auto"}), CancellationToken())
    assert error.value.code == ErrorCode.MODEL_NOT_FOUND and not calls


@pytest.mark.parametrize("method", [None, [], "big-lama-native"])
def test_rejects_unknown_clean_plate_fill_method(shot, method):
    payload, _, _ = shot
    with pytest.raises(KyvenError) as err:
        CleanPlateRequest.from_payload({**payload, "fill_method": method})
    assert err.value.code == ErrorCode.INVALID_REQUEST


@pytest.mark.parametrize("value", [0, 1, None, "true"])
def test_invalid_color_match(shot, value):
    payload, _, _ = shot
    with pytest.raises(KyvenError):
        CleanPlateRequest.from_payload({**payload, "color_match": value})


def test_worker_pads_reference_and_publishes_only_native_rgb(shot, tmp_path, monkeypatch):
    from kyven.ltx_clean_plate import worker

    class CpuPixels(np.ndarray):
        def float(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.asarray(self)

    colors = np.array([.25, .75, .125], np.float32)
    vae = Mock()
    vae.decode.return_value = np.broadcast_to(colors, (9, 64, 64, 3)).view(CpuPixels)
    sd = Mock()
    sd.VAE.return_value = vae
    sd.load_lora_for_models.return_value = ("clean-model", None)
    utils = Mock()
    utils.load_torch_file.side_effect = [("weights", {}), "adapter"]
    comfy = SimpleNamespace(sd=sd, utils=utils, model_management=Mock(), samplers=Mock())
    nodes = SimpleNamespace(EmptyLTXVLatentVideo=Mock(), LTXVConditioning=Mock())
    nodes.EmptyLTXVLatentVideo.execute.return_value = ["latent"]
    nodes.LTXVConditioning.execute.return_value.result = ("pos", "neg")
    reference = {}

    def encode(pos, neg, vae, latent, video, **kwargs):
        reference.update(video=video.copy(), options=kwargs)
        return SimpleNamespace(result=(pos, neg, latent))

    fusion = Mock()
    fusion.return_value.sample.return_value = ({"samples": "generated"},)
    for name, module in {
        "torch": SimpleNamespace(inference_mode=nullcontext, tensor=np.asarray, from_numpy=np.asarray,
                                 cuda=SimpleNamespace(max_memory_reserved=lambda: 0)),
        "comfy": comfy, **{f"comfy.{k}": v for k, v in vars(comfy).items()},
        "comfy_extras.nodes_lt": nodes,
        "kyven_ltx_library.iclora": SimpleNamespace(LTXAddVideoICLoRAGuide=SimpleNamespace(execute=encode)),
        "kyven_ltx_library.tiled_fusion_sampler": SimpleNamespace(LTXVTiledFusionSampler=fusion),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(worker, "initialize", Mock())
    monkeypatch.setattr(worker, "conditioning", Mock(return_value="scene"))
    job = {"source_pattern": shot[0]["source_pattern"], "first_frame": 1001, "last_frame": 1002,
           "models": {k: k for k in runtime.FILES}, "core": "fixture", "stage": str(tmp_path),
           "scratch": str(tmp_path), "conditioning_cache": str(tmp_path / "prompt"), "prompt": "Empty street.",
           "window": 49, "seed": 42, "fps": 25, "canvas": (64, 64), "content_size": (5, 7),
           "processing_roi": (7, 12, 12, 19)}
    worker.run(job)
    worker.conditioning.assert_called_once_with("encoder", "Empty street.", tmp_path / "prompt")
    assert reference["options"]["strength"] == 1 and reference["options"]["use_streaming"]
    assert reference["video"].shape == (9, 64, 64, 3)
    np.testing.assert_array_equal(reference["video"][-1], reference["video"][1])
    sd.load_lora_for_models.assert_called_once_with(sd.load_diffusion_model.return_value, None, "adapter", 1., 0)
    assert fusion.return_value.sample.call_args.kwargs["cfg"] == 1.
    vae.decode.assert_called_once_with("generated")
    assert sorted(p.name for p in tmp_path.glob("rgb.*")) == ["rgb.1001.npy", "rgb.1002.npy"]
    np.testing.assert_array_equal(np.load(tmp_path / "rgb.1001.npy"), np.broadcast_to(colors, (7, 5, 3)))


def test_cache_ignores_legacy_mask_and_respects_prompt(shot):
    payload, service, calls = shot
    req = CleanPlateRequest.from_payload(payload)
    original = service.run(req, CancellationToken())
    Path(payload["mask_pattern"] % 1001).unlink()
    changed = service.run(req, CancellationToken())
    assert changed["cached"] and changed["cache_key"] == original["cache_key"]
    prompt = service.run(CleanPlateRequest.from_payload({**payload, "prompt": "Empty street at dusk."}), CancellationToken())
    assert prompt["cache_key"] != changed["cache_key"]
    assert calls[0]["conditioning_cache"] != calls[1]["conditioning_cache"]


def test_failed_retry_keeps_published_plate(shot):
    payload, service, _ = shot
    req = CleanPlateRequest.from_payload(payload)
    result = service.run(req, CancellationToken())
    current = req.output_dir / result["cache_key"] / "current.json"
    first = json.loads(current.read_text())
    Path(result["output_pattern"] % 1001).unlink()

    def cancel(*args):
        token = args[-1]
        token.cancel()
        token.raise_if_cancelled()

    service.registry.get(runtime.CLEAN_ID).generate = cancel
    with pytest.raises(KyvenError) as err:
        service.run(req, CancellationToken())
    assert err.value.code == ErrorCode.CANCELLED and json.loads(current.read_text()) == first


def test_http_clean_plate_uses_shared_queue_and_caches_outputs(shot, tmp_path):
    payload, service, calls = shot
    server = KyvenServer(ServerConfig(token="x"*32, models_dir=tmp_path, port=0),
                         JobManager(SegmentService(service.registry), clean_plate_service=service),
                         service.registry, ModelCatalog.builtin())
    server.start()
    try:
        client = KyvenClient(f"http://127.0.0.1:{server.port}", "x"*32)
        for method, cached in (("auto", False), ("ltx", True)):
            job_id = client.submit_ltx_clean_plate({**payload, "fill_method": method})
            job = client.wait(job_id, timeout_seconds=5, poll_seconds=.01)
            assert job["status"] == "succeeded", job["error"]
            assert job["result"]["model_id"] == runtime.CLEAN_ID and job["result"]["cached"] is cached
        assert len(calls) == 1
    finally:
        server.shutdown()


def test_clean_plate_smb_resume_keeps_verified_rgb_without_regenerating(shot, tmp_path, monkeypatch):
    import os
    import tempfile

    from kyven import atomic_io
    from kyven.ltx_alpha import network_cache, sequence_cache
    from kyven.ltx_clean_plate import service as clean

    payload, service, calls = shot
    request = CleanPlateRequest.from_payload({**payload, "artist_sequence": True})
    scratch = tmp_path / "local"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setattr(atomic_io, "_wait", lambda _: None)
    for module in (sequence_cache, network_cache, clean):
        monkeypatch.setattr(module, "is_windows_share", lambda path: path.is_relative_to(tmp_path))
    real = os.replace

    def interrupt(src, dst):
        if dst == request.output_dir / "clean.1002.exr":
            exc = OSError("Temporary session loss")
            exc.winerror = 64
            raise exc
        real(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(KyvenError, match="Generated frames retained"):
            service.run(request, CancellationToken())
    assert Path(calls[0]["scratch"]).is_relative_to(scratch)
    assert Path(calls[0]["source_pattern"]).is_relative_to(scratch)
    assert not list(request.output_dir.glob("*.exr"))
    recovered = service.run(request, CancellationToken())
    assert len(calls) == 1 and recovered["cached"]
    assert Path(recovered["output_pattern"]) == request.output_dir / "clean.%04d.exr"
    for frame in (1001, 1002, 1003):
        _, channels = images.read_exr(recovered["output_pattern"] % frame)
        assert set(channels) == {"R", "G", "B"}
    assert not list(scratch.rglob(".pending.json"))
