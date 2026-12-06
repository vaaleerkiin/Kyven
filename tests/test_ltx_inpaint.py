from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from kyven.cancellation import CancellationToken
from kyven.client import KyvenClient
from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_alpha import assets, runtime
from kyven.ltx_clean_plate import images
from kyven.ltx_inpaint.guide import masked_guide, reference
from kyven.ltx_inpaint.provider import LtxInpaintProvider
from kyven.ltx_inpaint.request import LtxInpaintRequest
from kyven.ltx_inpaint.service import LtxInpaintService
from kyven.models.catalog import ModelCatalog
from kyven.segment.providers.registry import ProviderRegistry
from kyven.segment.service import SegmentService
from kyven.server.app import KyvenServer, ServerConfig
from kyven.server.jobs import JobManager


def test_alpha_keys_only_the_model_reference_and_preserves_every_native_zero():
    coverage = np.zeros((29, 47), np.float32)
    coverage[11:18, 19:28] = 1
    coverage[10, 22] = .125
    rgb = {k: np.full(coverage.shape, .18, np.float32) for k in ("R", "G", "B")}
    roi, content, canvas = (4, 3, 41, 25), (37, 22), (64, 64)
    ordinary = images.guide_rgb(rgb, roi, content, canvas)
    guide = masked_guide(rgb, coverage, roi, content, canvas)
    support = np.pad(coverage[3:25, 4:41] > 0, ((0, 42), (0, 27)), mode="edge")
    np.testing.assert_array_equal(guide[~support], ordinary[~support])
    key = np.array([102 / 255, 1, 0], np.float32)
    np.testing.assert_array_equal(guide[support], np.broadcast_to(key, guide[support].shape))
    for channel in rgb.values():
        np.testing.assert_array_equal(channel, np.full(coverage.shape, .18, np.float32))


def test_reduced_reference_preserves_a_thin_edit_and_replication_at_frame_edges():
    coverage = np.zeros((128, 160), np.float32)
    coverage[-1, -1] = .01
    rgb = {k: np.zeros_like(coverage) for k in ("R", "G", "B")}
    guide = masked_guide(rgb, coverage, (0, 0, 160, 128), (40, 32), (64, 64))
    assert (guide[:, :, 1] > 0).sum() == (64-39) * (64-31)
    assert guide[-1, -1, 1] == 1


def test_guide_expansion_reaches_past_the_soft_matte_without_changing_coverage():
    coverage = np.zeros((37, 45), np.float32)
    coverage[18, 19] = .125
    rgb = {k: np.zeros_like(coverage) for k in ("R", "G", "B")}
    guide = masked_guide(rgb, coverage, (0, 0, 45, 37), (45, 37), (64, 64), 4)
    expected = np.zeros((64, 64), dtype=bool)
    expected[14:23, 15:24] = True
    np.testing.assert_array_equal(guide[:, :, 1] == 1, expected)
    assert coverage.sum() == .125


def test_provider_uses_pinned_adapter_and_shared_weights_on_optional_cuda(tmp_path):
    model = ModelCatalog.builtin().get(runtime.INPAINT_ID)
    provider = ModelCatalog.builtin().registry(tmp_path, "cpu").get(model.model_id)
    weights = assets.weights(model.model_id)
    assert isinstance(provider, LtxInpaintProvider) and provider.worker.is_file()
    assert model.sha256 == weights["adapter"].sha256 == provider.capabilities.model_checksum
    assert model.source == weights["adapter"].url("resolve") and model.license_acceptance_required
    assert model.size_bytes == sum(w.size for w in weights.values())
    assert not model.supports_cpu and not model.snapshot(tmp_path, 4096)["compatible"]
    assert model.license_url == provider.capabilities.license_url
    assert all(weights[k] is assets.COMMON[k] for k in ("transformer", "vae", "encoder"))
    with pytest.raises(KyvenError) as err:
        provider.generate("unused", {}, CancellationToken())
    assert err.value.code == ErrorCode.PROVIDER_UNAVAILABLE


@pytest.fixture
def paint_shot(tmp_path, monkeypatch):
    exr = pytest.importorskip("OpenEXR")
    source = str(tmp_path / "source.%04d.exr")
    matte = str(tmp_path / "external.%04d.exr")
    alpha = np.zeros((55, 87), np.float32)
    alpha[20:35, 30:43] = 1
    alpha[19, 30:43] = .25
    channels = {k: np.full_like(alpha, v) for k, v in (("R", 3.5), ("G", -.5), ("B", .17), ("A", .5))}
    for channel in "RGB":
        channels[channel][23:31, 33:41] = .875
    for frame in (1, 2):
        exr.File({}, channels).write(source % frame)
        exr.File({}, {"A": alpha if frame == 1 else np.zeros_like(alpha)}).write(matte % frame)
    cache = tmp_path / "private"
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(cache))
    config = {"provider_id": runtime.INPAINT_ID, "library_key": "runtime", "conditioning_key": "encoder",
              "source": str(tmp_path), "python": "offline", "core": "fixture",
              "assets": {role: {"sha256": role} for role in runtime.FILES}}
    def installed(models, *, model_id):
        assert model_id == runtime.INPAINT_ID
        return config
    monkeypatch.setattr(runtime, "configuration", installed)
    registry = ProviderRegistry()
    def generate(python, job, token):
        for frame in range(job["first_frame"], job["last_frame"]+1):
            header, original = images.read_exr(source % frame)
            guide = reference(job, frame, header, original, job["content_size"], job["canvas"])
            assert guide.shape == (job["canvas"][1], job["canvas"][0], 3)
            w, h = job["content_size"]
            np.save(Path(job["stage"]) / f"rgb.{frame:04d}.npy", np.full((h, w, 3), .5, np.float32))
        return {}
    provider = Mock()
    provider.generate.side_effect = generate
    registry.register(runtime.INPAINT_ID, lambda: provider)
    payload = {"source_pattern": source, "mask_pattern": matte, "output_dir": str(tmp_path / "out"),
               "first_frame": 1, "last_frame": 2, "context_padding": 6}
    return payload, LtxInpaintService(registry, tmp_path), provider


def test_manual_roi_limits_the_edit_and_its_support(paint_shot):
    payload, service, provider = paint_shot
    options = dict(crop_mode="manual", roi=[31, 16, 36, 27], context_padding=0)
    result = service.run(LtxInpaintRequest.from_payload({**payload, **options}), CancellationToken())
    assert provider.generate.call_args.args[1]["processing_roi"] == options["roi"]
    _, support = images.read_exr(result["support_pattern"] % 1)
    _, dst = images.read_exr(result["output_pattern"] % 1)
    _, src = images.read_exr(payload["source_pattern"] % 1)
    outside = np.ones(support["A"].shape, dtype=bool)
    outside[16:27, 31:36] = False
    assert not support["A"][outside].any() and support["A"][~outside].any()
    for channel in "RGB":
        np.testing.assert_array_equal(dst[channel][outside], src[channel][outside])


def test_server_routes_the_inpaint_job_and_caches_complete_native_output(paint_shot, tmp_path):
    payload, service, provider = paint_shot
    manager = JobManager(SegmentService(service.registry), ltx_inpaint_service=service)
    server = KyvenServer(ServerConfig(token="x"*32, models_dir=tmp_path, port=0), manager,
                         service.registry, ModelCatalog.builtin())
    server.start()
    try:
        client = KyvenClient(f"http://127.0.0.1:{server.port}", "x"*32)
        for cached in (False, True):
            job = client.wait(client.submit_ltx_inpaint(payload), timeout_seconds=5, poll_seconds=.01)
            assert job["status"] == "succeeded", job["error"]
            result = job["result"]
            assert result["cached"] is cached and result["processing_roi"] == [24, 13, 49, 41]
        provider.generate.assert_called_once()
        args = provider.generate.call_args.args[1]
        assert Path(args["conditioning_cache"]).name == "empty-encoder.safetensors"
        assert args["mask_pattern"] == payload["mask_pattern"] and args["guide_padding"] == 16
        assert args["window"] == 57 and args["temporal_overlap"] == .5
        _, src = images.read_exr(payload["source_pattern"] % 1)
        _, dst = images.read_exr(result["output_pattern"] % 1)
        _, matte = images.read_exr(payload["mask_pattern"] % 1)
        alpha = matte["A"]
        for k, background in zip("RGB", (3.5, -.5, .17)):
            np.testing.assert_array_equal(src[k][alpha == 0], dst[k][alpha == 0])
            np.testing.assert_allclose(dst[k][alpha > 0],
                                       (src[k] * (1-alpha) + background*alpha)[alpha > 0], atol=2e-6)
        np.testing.assert_array_equal(src["A"], dst["A"])
        assert Path(result["output_pattern"] % 2).read_bytes() == Path(payload["source_pattern"] % 2).read_bytes()
    finally:
        server.shutdown()


def test_prompt_guide_embedded_alpha_and_cancellation(paint_shot):
    payload, service, provider = paint_shot
    keys = set()
    for change in ({}, {"prompt": "wood"}, {"guide_padding": 0}, {"crop_mode": "full"}, {"mask_pattern": None},
                   {"edge_color_match": 0}):
        request = LtxInpaintRequest.from_payload({**payload, **change})
        record = service.run(request, CancellationToken())
        assert not record["cached"]
        keys.add(record["cache_key"])
    assert len(keys) == 6
    _, raw = images.read_exr(record["output_pattern"] % 1)
    np.testing.assert_allclose(raw["R"][20:35, 30:43], ((.5+.055)/1.055)**2.4, atol=1e-6)
    blank = LtxInpaintRequest.from_payload({**payload, "prompt": "  "})
    assert service.run(blank, CancellationToken())["cached"]
    assert Path(provider.generate.call_args_list[1].args[1]["conditioning_cache"]).name.startswith("scene-")
    token = CancellationToken()
    token.cancel()
    with pytest.raises(KyvenError) as err:
        service.run(request, token)
    assert err.value.code == ErrorCode.CANCELLED and provider.generate.call_count == 6


@pytest.mark.parametrize("crop", [False, True])
def test_nuke_inpaint_submits_native_exr_mask_and_selected_crop(tmp_path, monkeypatch, crop):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "hosts/nuke"))
    from kyven_nuke import ltx_alpha_node as panel

    node = MagicMock()
    values = {"kyven_kind": "ltx_inpaint", "kyven_uuid": "shot-id", "cache_root": str(tmp_path),
              "alpha_name": "shot", "cache_version": "v001", "crop_to_alpha": crop, "context_padding": 88,
              "temporal_window": "57", "temporal_overlap": "50%", "working_size": "640", "seed": 42,
              "guide_padding": 16, "prompt": "wooden floor", "edge_color_match": .4, "plate_match": .25}
    knobs = {k: Mock(value=Mock(return_value=v)) for k, v in values.items()}
    node.knobs.return_value = knobs
    node.__getitem__.side_effect = knobs.__getitem__
    node.fullName.return_value = "KyvenLTXInpaint"
    nuke = MagicMock(GUI=False)
    nuke.thisNode.return_value = node
    nuke.frame.return_value = 1001
    nuke.root.return_value.__getitem__.return_value.value.return_value = 24.
    monkeypatch.setattr(panel.host, "_nuke", lambda: nuke)
    monkeypatch.setattr(panel.host, "_begin_node_operation", lambda n: True)
    monkeypatch.setattr(panel.host, "_start_progress", Mock())
    monkeypatch.setattr(panel.input_cache, "prepare_range", Mock(return_value=True))
    submit = Mock()
    monkeypatch.setattr(panel, "_submit", submit)
    panel.process(current=True)
    name, payload, kind = submit.call_args.args
    assert name == "KyvenLTXInpaint" and kind == "ltx_inpaint"
    request = LtxInpaintRequest.from_payload(payload)
    assert request.crop_mode == ("auto" if crop else "full")
    assert request.source_pattern.suffix == request.mask_pattern.suffix == ".exr"
    assert request.first_frame == request.last_frame == 1001
    assert request.prompt == "wooden floor" and request.guide_padding == 16 and request.edge_color_match == .4
    assert request.plate_match == .25


@pytest.mark.parametrize("changes", [{"guide_padding": -1}, {"guide_padding": True}, {"guide_padding": 129},
                                     {"prompt": 4}, {"prompt": "x"*4001}, {"edge_color_match": -1},
                                     {"edge_color_match": 1.01}, {"edge_color_match": True},
                                     {"edge_color_match": float("nan")}])
def test_rejects_invalid_inpaint_parameters(tmp_path, changes):
    with pytest.raises(KyvenError) as err:
        LtxInpaintRequest.from_payload({"source_pattern": str(tmp_path/"src.%04d.exr"), "output_dir": str(tmp_path),
                                        "first_frame": 1, "last_frame": 1, **changes})
    assert err.value.code == ErrorCode.INVALID_REQUEST
