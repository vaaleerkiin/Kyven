"""Exercise masked shot publication, job routing and the local H3 model contract."""
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest

from kyven.cancellation import CancellationToken
from kyven.client import KyvenClient
from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_clean_plate import images
from kyven.minimax_h3.graph import workflow
from kyven.minimax_h3.request import MiniMaxRequest
from kyven.minimax_h3.runtime import MiniMaxRuntime
from kyven.minimax_h3.service import MiniMaxService
from kyven.models.catalog import ModelCatalog
from kyven.segment.providers.registry import ProviderRegistry
from kyven.segment.service import SegmentService
from kyven.server.app import KyvenServer, ServerConfig
from kyven.server.jobs import JobManager


class FakeRuntime:
    def __init__(self):
        self.graphs = []
        self.failure = None

    def signature(self):
        return ["fixture-model"]

    @contextmanager
    def launch(self, scratch, token):
        self.scratch = scratch
        (scratch / "input").mkdir()
        (scratch / "output").mkdir()
        yield self

    def generate(self, graph, token):
        self.graphs.append(graph)
        if self.failure:
            self.failure(token)
        name = graph["1"]["inputs"]["filename"]
        clip = graph["8"]["inputs"]
        with np.load(self.scratch / "input" / name) as batch:
            assert batch["rgb"].shape == (clip["length"], clip["height"], clip["width"], 3)
            assert batch["mask"].shape == batch["rgb"].shape[:-1]
            assert batch["mask"].max() == 255
            result = np.full(batch["rgb"].shape, .75, dtype=np.float32)
        if "5" in graph:
            assert graph["5"]["inputs"]["mask"] == ["1", 1]
            assert graph["5"]["inputs"]["source_video"] == ["1", 0]
        else:
            assert graph["17"]["inputs"]["mask"] == ["1", 1]
            assert graph["16"]["inputs"]["pixels"] == ["1", 0]
            assert graph["13"]["inputs"]["latent_image"] == ["17", 0]
        np.save(self.scratch / "output" / graph["15"]["inputs"]["filename"], result)


@pytest.fixture
def shot(tmp_path):
    payload = {"source_pattern": str(tmp_path / "source.%04d.exr"),
               "mask_pattern": str(tmp_path / "mask.%04d.exr"),
               "output_dir": str(tmp_path / "out"), "first_frame": 1001, "last_frame": 1009,
               "window": 5, "guide_padding": 1, "context_padding": 0}
    for number in range(1001, 1010):
        red = np.full((48, 64), .125, dtype=np.float32)
        red[0, :2] = [-.1, 4]
        alpha = np.linspace(0, 1, red.size, dtype=np.float32).reshape(red.shape)
        mask = np.zeros_like(red)
        offset = number - 1001
        mask[10:20, 10+offset:20+offset] = 1
        mask[10:20, 9+offset] = .25
        packet = {"R": red, "G": red.copy(), "B": red.copy(), "A": alpha, "depth.Z": red.copy()}
        images.write_result(Path(payload["source_pattern"] % number), {}, packet)
        images.write_result(Path(payload["mask_pattern"] % number), {}, {"A": mask})
    return payload


def test_masked_shot_preserves_samples_and_caches_all_outputs(shot):
    model = FakeRuntime()
    service = MiniMaxService(runtime_factory=lambda: model)
    request = MiniMaxRequest.from_payload({**shot, "prompt": " A blue prop ", "steps": 8})
    assert list(request.windows()) == [(1001, 1005), (1003, 1007), (1005, 1009)]
    result = service.run(request, CancellationToken())
    assert result["temporal_windows"] == 3 and not result["cached"]
    assert len(model.graphs) == 3
    assert all(g["8"]["inputs"]["prompt"] == "A blue prop" and g["10"]["inputs"]["steps"] == 8
               for g in model.graphs)

    generated = ((.75 + .055) / 1.055) ** 2.4
    for number in range(1001, 1010):
        _, src = images.read_exr(shot["source_pattern"] % number)
        _, mask = images.read_exr(shot["mask_pattern"] % number)
        _, out = images.read_exr(result["output_pattern"] % number)
        _, support = images.read_exr(result["support_pattern"] % number)
        weight = mask["A"]
        for key in "RGB":
            assert out[key][weight == 0].tobytes() == src[key][weight == 0].tobytes()
            np.testing.assert_allclose(out[key][weight == 1], generated, atol=1e-6)
            np.testing.assert_allclose(out[key][weight == .25], .125 * .75 + generated * .25, atol=1e-6)
        for key in ("A", "depth.Z"):
            assert out[key].tobytes() == src[key].tobytes()
        np.testing.assert_array_equal(support["A"], weight > 0)

    repeat = service.run(request, CancellationToken())
    assert repeat["cached"] and repeat["output_pattern"] == result["output_pattern"]
    Path(result["support_pattern"] % 1006).unlink()
    repaired = service.run(request, CancellationToken())
    assert not repaired["cached"] and Path(repaired["support_pattern"] % 1006).is_file()
    assert len(model.graphs) == 6


def test_one_frame_pads_to_model_grid_and_uses_source_alpha(shot):
    model = FakeRuntime()
    service = MiniMaxService(runtime_factory=lambda: model)
    request = MiniMaxRequest.from_payload({**shot, "last_frame": 1001, "mask_pattern": None, "crop_mode": "full"})
    result = service.run(request, CancellationToken())
    assert result["output_count"] == 1
    assert model.graphs[0]["8"]["inputs"]["length"] == 5
    _, source = images.read_exr(shot["source_pattern"] % 1001)
    _, support = images.read_exr(result["support_pattern"] % 1001)
    np.testing.assert_array_equal(support["A"], source["A"] > 0)


def test_empty_mask_passes_through_even_without_weights(shot):
    frame = 1001
    path = Path(shot["mask_pattern"] % frame)
    images.write_result(path, {}, {"A": np.zeros((48, 64), dtype=np.float32)})
    request = MiniMaxRequest.from_payload({**shot, "last_frame": frame})
    result = MiniMaxService("cpu", runtime_factory=lambda: pytest.fail("No model needed")).run(
        request, CancellationToken())
    assert result["empty_mask"]
    assert Path(result["output_pattern"] % frame).read_bytes() == Path(shot["source_pattern"] % frame).read_bytes()


def test_cancelled_window_keeps_complete_previous_result(shot):
    model = FakeRuntime()
    service = MiniMaxService(runtime_factory=lambda: model)
    request = MiniMaxRequest.from_payload(shot)
    previous = service.run(request, CancellationToken())

    def cancel(token):
        token.cancel()
        token.raise_if_cancelled()

    model.failure = cancel
    with pytest.raises(KyvenError) as failure:
        service.run(MiniMaxRequest.from_payload({**shot, "prompt": "A black door"}), CancellationToken())
    assert failure.value.code is ErrorCode.CANCELLED
    assert len(list(Path(shot["output_dir"]).rglob("current.json"))) == 1
    assert Path(previous["output_pattern"] % 1001).is_file()
    assert service.run(request, CancellationToken())["cached"]


@pytest.mark.parametrize("changes", [{"window": 17}, {"steps": 0}, {"steps": True}, {"prompt": 5},
                                    {"guide_padding": -1}, {"last_frame": 1000}, {"edit_method": "anything"}])
def test_request_validation(shot, changes):
    with pytest.raises(KyvenError) as failure:
        MiniMaxRequest.from_payload({**shot, **changes})
    assert failure.value.code is ErrorCode.INVALID_REQUEST


def test_authenticated_minimax_endpoint_runs_the_shot(shot, tmp_path):
    model = FakeRuntime()
    registry = ProviderRegistry()
    queue = JobManager(SegmentService(registry), minimax_service=MiniMaxService(runtime_factory=lambda: model))
    token = "h" * 32
    server = KyvenServer(ServerConfig(token=token, models_dir=tmp_path, port=0), queue, registry, ModelCatalog.builtin())
    server.start()
    try:
        client = KyvenClient(f"http://127.0.0.1:{server.port}", token)
        job = client.wait(client.submit_minimax_inpaint({**shot, "last_frame": 1002, "edit_method": "latent_mask"}),
                          timeout_seconds=15, poll_seconds=.05)
        assert job["status"] == "succeeded", job
        assert job["result"]["output_count"] == 2
        assert Path(job["result"]["output_pattern"] % 1002).is_file()
    finally:
        server.shutdown()


@pytest.mark.skipif(not os.environ.get("KYVEN_TEST_MINIMAX_RUNTIME"), reason="Opt-in private ComfyUI runtime")
def test_real_comfy_frame_exchange_without_model(tmp_path):
    runtime = MiniMaxRuntime.resolve()
    color = np.full((5, 64, 64, 3), 127, dtype=np.uint8)
    mask = np.zeros(color.shape[:-1], dtype=np.uint8)
    token = CancellationToken()
    with runtime.launch(tmp_path, token) as worker:
        catalog = worker.request("/object_info")
        for kind in ("KyvenH3LoadFrames", "KyvenH3SaveFrames", "KyvenH3SeedPlate",
                     "MiniMaxH3FunControlNetApply", "ClipProjApply"):
            assert kind in catalog
        job_graph = workflow(MiniMaxRequest(tmp_path / "source.%04d.exr", tmp_path, 1, 5),
                             (64, 64), 5, "clip.npz", "clip.npy")
        for node in job_graph.values():
            arguments = catalog[node["class_type"]]["input"]
            assert arguments.get("required", {}).keys() <= node["inputs"].keys()
            assert node["inputs"].keys() <= arguments.get("required", {}).keys() | arguments.get("optional", {}).keys()
        np.savez(tmp_path / "input/clip.npz", rgb=color, mask=mask)
        worker.generate({
            "1": {"class_type": "KyvenH3LoadFrames", "inputs": {"filename": "clip.npz"}},
            "2": {"class_type": "KyvenH3SaveFrames", "inputs": {"filename": "clip.npy", "images": ["1", 0]}},
        }, token)
        result = np.load(tmp_path / "output/clip.npy")
        np.testing.assert_array_equal(result, color.astype(np.float32) / 255)


@pytest.mark.skipif(not os.environ.get("KYVEN_TEST_MINIMAX_GPU"), reason="Opt-in H3 checkpoint render")
@pytest.mark.parametrize("method", ["fun_controlnet", "latent_mask"])
def test_real_gpu_masked_shot(shot, method):
    request = MiniMaxRequest.from_payload({**shot, "last_frame": 1005, "steps": 8, "window": 5, "edit_method": method})
    try:
        result = MiniMaxService().run(request, CancellationToken())
    except KyvenError as exc:
        pytest.fail(f"{exc}\n{exc.technical_detail or ''}", pytrace=False)
    assert result["temporal_windows"] == 1 and not result["cached"]
    for number in range(1001, 1006):
        _, source = images.read_exr(shot["source_pattern"] % number)
        _, mask = images.read_exr(shot["mask_pattern"] % number)
        _, rendered = images.read_exr(result["output_pattern"] % number)
        outside = mask["A"] == 0
        assert np.isfinite(rendered["R"]).all()
        assert rendered["A"].tobytes() == source["A"].tobytes()
        assert rendered["R"][outside].tobytes() == source["R"][outside].tobytes()
        assert any(np.any(rendered[key][~outside] != source[key][~outside]) for key in "RGB")
