import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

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


def test_native_full_rgb_ignores_legacy_mask_and_padding(shot):
    payload, service, calls = shot
    req = CleanPlateRequest.from_payload({**payload, "crop_mode": "auto", "plate_match": 1,
                                          "color_match": False})
    result = service.run(req, CancellationToken())
    assert result["processing_roi"] == [0, 0, 99, 73]
    assert result["content_size"] == [99, 73] and result["canvas"] == [128, 96]
    assert req.working_sizes((2048, 1080)) == ((2048, 1080), (2048, 1088))
    assert req.working_sizes((2160, 3840)) == ((2160, 3840), (2176, 3840))
    assert "support_pattern" not in result and "mask_pattern" not in calls[0]
    assert calls[0]["temporal_overlap"] == .5 and calls[0]["window"] == 49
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


def test_clean_plate_aligns_shifted_rgb_before_publishing(shot, monkeypatch):
    cv = pytest.importorskip("cv2")
    payload, service, _ = shot
    rng = np.random.default_rng(42)
    reference = rng.uniform(.15, .75, (192, 256)).astype(np.float32)
    reference = cv.GaussianBlur(reference, (0, 0), 1.2)
    linear = ((reference + .055) / 1.055) ** 2.4
    frames = (1001, 1002, 1003)
    shifts = (0, 3, 7)
    for frame in frames:
        exr.File({}, dict.fromkeys("RGB", linear)).write(payload["source_pattern"] % frame)

    def fake(_, job, __):
        for frame, shift in zip(frames, shifts):
            moved = cv.warpAffine(reference, np.float32([[1, 0, shift], [0, 1, 0]]),
                                  (256, 192), borderMode=cv.BORDER_REFLECT_101)
            moved[60:105, 70:120] = .8
            rgb = np.repeat(moved[..., None], 3, axis=2)
            np.save(Path(job["stage"]) / f"rgb.{frame:04d}.npy", rgb)
        return {}

    monkeypatch.setattr(service.registry.get(runtime.CLEAN_ID), "generate", fake)
    request = CleanPlateRequest.from_payload({**payload, "color_match": False})
    result = service.run(request, CancellationToken())
    for frame in frames:
        _, out = images.read_exr(result["output_pattern"] % frame)
        np.testing.assert_allclose(out["R"][18:50, 25:-25], linear[18:50, 25:-25], atol=.004)
        assert out["R"][80, 95] > .59
    assert service.run(request, CancellationToken())["cached"]


def test_texture_stabilization_follows_camera_motion_and_preserves_a_large_change():
    cv = pytest.importorskip("cv2")
    from kyven.ltx_clean_plate import stabilize

    shape = (160, 224)
    rng = np.random.default_rng(59)
    guide = rng.integers(30, 210, size=shape, dtype=np.uint8)
    guide = cv.GaussianBlur(guide, (0, 0), 1)
    clean = guide.astype(np.float32) / 255
    pattern = np.sin(np.arange(shape[1]) * 2).astype(np.float32)[None, :]
    frames = []
    for frame, flicker in enumerate((-.015, .015, -.015)):
        shift = np.float32([[1, 0, 3 * (frame-1)], [0, 1, 0]])
        source = cv.warpAffine(guide, shift, shape[::-1], borderMode=cv.BORDER_REFLECT_101)
        rgb = cv.warpAffine(clean + flicker * pattern, shift, shape[::-1],
                             borderMode=cv.BORDER_REFLECT_101)
        if frame == 1:
            rgb[60:100, 85:130] = .9
        frames.append((frame, {}, source, dict.fromkeys("RGB", rgb)))
    stabilized = list(stabilize.sequence(cv, frames))[1][2]["R"]
    patch = np.s_[20:47, 22:-22]
    original_error = np.abs(frames[1][3]["R"][patch] - clean[patch]).mean()
    assert np.abs(stabilized[patch] - clean[patch]).mean() < .4 * original_error
    np.testing.assert_array_equal(stabilized[72:88, 98:117], frames[1][3]["R"][72:88, 98:117])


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


def test_minimax_nuke_composite_copies_only_covered_rgb(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "hosts/nuke"))
    from kyven_nuke import ltx_clean_plate_node as host

    made = {}

    def create(**kwargs):
        name = kwargs.get("name", "")
        knobs = {}
        node = MagicMock()
        node.__getitem__.side_effect = lambda field: knobs.setdefault(field, Mock())
        node.inputs = kwargs.get("inputs", [])
        made[name] = node
        return node

    types = ("Input", "Copy", "Write", "Read", "Switch", "OCIOColorSpace", "Output", "Expression")
    nuke = SimpleNamespace(nodes=SimpleNamespace(**dict.fromkeys(types, create)))
    monkeypatch.setattr(host, "configure_color", Mock())
    host._graph(nuke, MagicMock(), minimax=True)
    copy = made["CleanCoveredRGB"]
    assert copy.inputs == [made["Source"], made["Clean709ToWorking"], made["CleanSupportRead"]]
    copy["maskChannelMask"].setValue.assert_called_once_with("rgba.alpha")
    copy["maskChannelInput"].setValue.assert_not_called()
    for index, name in enumerate(("red", "green", "blue")):
        for field in ("from", "to"):
            copy[f"{field}{index}"].setValue.assert_called_once_with(f"rgba.{name}")
    copy["to3"].setValue.assert_not_called()
    for write in ("CleanSourceWrite", "CleanMaskWrite"):
        made[write]["datatype"].setValue.assert_called_once_with("32 bit float")
        made[write]["compression"].setValue.assert_called_once_with("Zip (16 scanlines)")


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
