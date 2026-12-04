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


@pytest.mark.parametrize("mode", ["full", "auto"])
def test_native_masked_rgb_and_hdr_plate(shot, mode):
    payload, service, calls = shot
    req = CleanPlateRequest.from_payload({**payload, "crop_mode": mode, "plate_match": 0})
    result = service.run(req, CancellationToken())
    assert result["processing_roi"] == ([4, 9, 27, 22] if mode == "auto" else [0, 0, 99, 73])
    assert calls[0]["temporal_overlap"] == .5 and calls[0]["window"] == 49
    for frame in (1001, 1002, 1003):
        head, src = images.read_exr(payload["source_pattern"] % frame)
        new_head, out = images.read_exr(result["output_pattern"] % frame)
        mask = images.read_exr(payload["mask_pattern"] % frame)[1]["A"]
        support = images.read_exr(result["support_pattern"] % frame)[1]["A"]
        assert np.array_equal(support, mask > 0) and set(src) == set(out)
        assert np.array_equal(head["dataWindow"], new_head["dataWindow"]) and new_head["pixelAspectRatio"] == 1.5
        for key in ("R", "G", "B"):
            assert out[key].dtype == src[key].dtype
            assert out[key][mask == 0].tobytes() == src[key][mask == 0].tobytes()
            linear = ((.5 + .055) / 1.055) ** 2.4
            np.testing.assert_allclose(out[key][mask > 0], (src[key] * (1-mask) + linear*mask)[mask > 0],
                                       rtol=.001, atol=1e-6)
        assert out["A"].tobytes() == src["A"].tobytes() and out["depth.Z"].tobytes() == src["depth.Z"].tobytes()
    assert service.run(req, CancellationToken())["cached"] and len(calls) == 1


def test_source_matching_reuses_generation_and_preserves_original_exrs(shot):
    payload, service, calls = shot
    raw = service.run(CleanPlateRequest.from_payload({**payload, "plate_match": 0}), CancellationToken())
    matched = service.run(CleanPlateRequest.from_payload(payload), CancellationToken())
    assert matched["generation_cached"] and matched["generation_cache_key"] == raw["cache_key"]
    assert matched["generation_output_pattern"] == raw["output_pattern"] and matched["plate_match"] == 1
    assert not matched["cached"] and matched["output_pattern"] != raw["output_pattern"]
    for frame in (1001, 1002, 1003):
        _, src = images.read_exr(payload["source_pattern"] % frame)
        _, out = images.read_exr(matched["output_pattern"] % frame)
        _, mask = images.read_exr(payload["mask_pattern"] % frame)
        for key in src:
            selected = mask["A"] == 0 if key in "RGB" else np.ones(mask["A"].shape, bool)
            assert src[key][selected].tobytes() == out[key][selected].tobytes()
        assert Path(matched["support_pattern"] % frame).read_bytes() == Path(raw["support_pattern"] % frame).read_bytes()
    assert Path(matched["output_pattern"] % 1003).read_bytes() == Path(raw["output_pattern"] % 1003).read_bytes()
    half = service.run(CleanPlateRequest.from_payload({**payload, "plate_match": .5}), CancellationToken())
    assert half["cache_key"] != matched["cache_key"] and half["generation_cached"]
    assert service.run(CleanPlateRequest.from_payload(payload), CancellationToken())["cached"] and len(calls) == 1


def test_removing_an_object_needs_no_typed_prompt(shot):
    from kyven.ltx_clean_plate.request import DEFAULT_PROMPT
    from kyven.ltx_inpaint.request import LtxInpaintRequest

    payload, service, calls = shot
    req = CleanPlateRequest.from_payload({**payload, "prompt": "  "})
    assert req.prompt == DEFAULT_PROMPT
    service.run(req, CancellationToken())
    assert service.run(CleanPlateRequest.from_payload(payload), CancellationToken())["cached"]
    assert len(calls) == 1 and LtxInpaintRequest.from_payload({**payload, "prompt": "  "}).prompt == ""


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


def test_clean_plate_requires_its_own_model_for_a_nonempty_mask(shot, monkeypatch):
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


@pytest.mark.parametrize("strength", [True, float("nan"), -1, 1.01, "1"])
def test_invalid_plate_matching_strength(shot, strength):
    payload, _, _ = shot
    with pytest.raises(KyvenError):
        CleanPlateRequest.from_payload({**payload, "plate_match": strength})


def test_empty_mask_without_any_model_preserves_original_files(shot, monkeypatch):
    payload, service, calls = shot
    req = CleanPlateRequest.from_payload({**payload, "first_frame": 1003})
    monkeypatch.setattr(runtime, "configuration", lambda *a, **k: pytest.fail("Loaded weights for an empty mask"))
    result = service.run(req, CancellationToken())
    assert result["empty_mask"] and result["temporal_windows"] == 0 and not calls
    assert Path(result["output_pattern"] % 1003).read_bytes() == Path(payload["source_pattern"] % 1003).read_bytes()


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


def test_nuke_composite_connects_the_original_and_copies_only_covered_rgb(monkeypatch):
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

    types = ("Input", "Copy", "Write", "Read", "Switch", "OCIOColorSpace", "Output")
    nuke = SimpleNamespace(nodes=SimpleNamespace(**dict.fromkeys(types, create)))
    monkeypatch.setattr(host, "configure_color", Mock())
    host._graph(nuke, MagicMock())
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


def test_embedded_alpha_and_cache_changes_even_in_full_frame_mode(shot):
    payload, service, calls = shot
    req = CleanPlateRequest.from_payload(payload)
    original = service.run(req, CancellationToken())
    path = payload["mask_pattern"] % 1001
    header, chan = images.read_exr(path)
    chan["A"][:] = .75
    images.write_result(path, header, chan)
    changed = service.run(req, CancellationToken())
    assert changed["cache_key"] != original["cache_key"]
    embedded = service.run(CleanPlateRequest.from_payload({**payload, "mask_pattern": None}), CancellationToken())
    assert not embedded["empty_mask"] and embedded["cache_key"] != changed["cache_key"]
    prompt = service.run(CleanPlateRequest.from_payload({**payload, "prompt": "Empty street at dusk."}), CancellationToken())
    assert prompt["cache_key"] != changed["cache_key"]
    assert calls[1]["conditioning_cache"] != calls[-1]["conditioning_cache"]


@pytest.mark.parametrize("strength", [0, 1])
def test_failed_retry_keeps_published_plate(shot, monkeypatch, strength):
    payload, service, _ = shot
    req = CleanPlateRequest.from_payload({**payload, "plate_match": strength})
    result = service.run(req, CancellationToken())
    current = req.output_dir / result["cache_key"] / "current.json"
    first = json.loads(current.read_text())
    Path(result["support_pattern"] % 1001).unlink()

    def cancel(*args):
        token = args[-1]
        token.cancel()
        token.raise_if_cancelled()

    if strength:
        from kyven.ltx_clean_plate import plate_match
        monkeypatch.setattr(plate_match, "PlateMatcher", cancel)
    else:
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
