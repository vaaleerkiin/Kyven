"""Service-level recovery after sampling, without CUDA or model files."""
import hashlib
from dataclasses import replace
from pathlib import Path

import pytest
from PIL import Image

from kyven import recovery
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_alpha import runtime, sequence_cache, service
from kyven.ltx_alpha.request import AlphaRequest
from kyven.segment.providers.registry import ProviderRegistry


class DecodeWorker:
    def __init__(self):
        self.failure = None
        self.checkpoints = []
        self.samples = 0

    def generate(self, python, job, token):
        path = Path(job["decode_checkpoint"])
        self.checkpoints.append(path)
        assert path.name == job["decode_key"] + ".safetensors"
        assert path.parent.is_dir() and not path.is_relative_to(job["scratch"])
        resumed = path.exists()
        assert job["resume_decode"] is resumed
        if not resumed:
            assert Path(job["conditioning_cache"]).read_bytes() in {b"empty", b"new prompt"}
            self.samples += 1
            path.write_bytes(b"sampled")
        else:
            assert path.read_bytes() == b"sampled"
        if self.failure == "crash":
            raise KyvenError(ErrorCode.INFERENCE_FAILED, "Decoder crashed")
        if self.failure == "cancel":
            token.cancel()
            token.raise_if_cancelled()
        for frame in range(job["first_frame"], job["last_frame"] + 1):
            (Path(job["stage"]) / (service.PATTERN % frame)).write_bytes(b"alpha")
            if self.failure == "incomplete":
                break
        return {"resumed_decode": resumed}


@pytest.fixture
def shot(tmp_path, monkeypatch):
    worker = DecodeWorker()
    registry = ProviderRegistry()
    registry.register(runtime.PROVIDER_ID, lambda: worker)
    monkeypatch.setenv("KYVEN_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setattr(service, "WORKER", tmp_path / "worker.py")
    for name in ("worker.py", "streaming_decode.py", "decode_checkpoint.py"):
        (tmp_path / name).write_bytes(name.encode())
    config = {"source": str(tmp_path), "python": "python", "core": "fixture",
              "assets": {role: {"sha256": role} for role in runtime.FILES}, "library_key": "test",
              "conditioning_key": "embed", "conditioning_sha256": hashlib.sha256(b"empty").hexdigest()}
    monkeypatch.setattr(service, "configuration", lambda _: config)
    prompt = runtime.directory(tmp_path) / "empty-embed.safetensors"
    prompt.parent.mkdir(parents=True)
    prompt.write_bytes(b"empty")
    request = AlphaRequest(tmp_path / "plate.%04d.png", tmp_path / "out", 1, 2)
    for path in request.sources():
        Image.new("RGB", (77, 41), "blue").save(path)

    def render(**changes):
        return service.AlphaService(registry, tmp_path).run(replace(request, **changes), CancellationToken())

    return render, worker, request, config, prompt


@pytest.mark.parametrize(("failure", "code"), [
    ("crash", ErrorCode.INFERENCE_FAILED), ("cancel", ErrorCode.CANCELLED),
    ("incomplete", ErrorCode.OUTPUT_FAILED),
])
def test_retry_retains_samples_until_all_frames_are_published(shot, failure, code):
    render, worker, request, _, prompt = shot
    worker.failure = failure
    with pytest.raises(KyvenError) as failed:
        render()
    assert failed.value.code is code
    checkpoint, = worker.checkpoints
    assert checkpoint.is_file() and not list(request.output_dir.rglob("current.json"))
    assert not list(request.output_dir.rglob(".job-*"))
    # A decode-only retry must not expect the worker to regenerate conditioning.
    if failure == "crash":
        prompt.write_bytes(b"damaged")
    if failure == "cancel":
        prompt.unlink()
    worker.failure = None
    result = render()
    assert checkpoint.parent == request.output_dir / result["cache_key"] / "ltx_alpha" / "decode"
    assert result["resumed_decode"] and worker.samples == 1
    assert worker.checkpoints[-1] == checkpoint and not checkpoint.exists()
    # Emulate an interruption immediately after commit but before cleanup.
    checkpoint.write_bytes(b"sampled")
    assert render()["cached"] and len(worker.checkpoints) == 2
    assert not checkpoint.exists()


def test_recovery_identity_tracks_inputs_settings_conditioning_and_worker_code(shot):
    render, worker, request, config, prompt = shot
    worker.failure = "crash"

    def attempt(**settings):
        with pytest.raises(KyvenError, match="Decoder crashed"):
            render(artist_sequence=True, **settings)

    attempt()
    attempt(seed=8)
    attempt(crop_mode="manual", roi=(2, 4, 30, 25), context_padding=0)
    Image.new("RGB", (77, 41), "red").save(next(request.sources()))
    attempt()
    config["conditioning_key"] = "new"
    prompt = prompt.with_name("empty-new.safetensors")
    prompt.write_bytes(b"empty")
    attempt()
    config["conditioning_sha256"] = hashlib.sha256(b"new prompt").hexdigest()
    (request.output_dir / "_kyven_work" / "conditioning" / prompt.name).write_bytes(b"new prompt")
    attempt()
    for name in ("worker.py", "streaming_decode.py", "decode_checkpoint.py"):
        service.WORKER.with_name(name).write_bytes(b"new implementation")
        attempt()
    assert worker.samples == len(set(worker.checkpoints)) == len(worker.checkpoints)
    assert all(path.is_file() for path in worker.checkpoints)
    worker.failure = None
    assert render(artist_sequence=True)["resumed_decode"]
    assert not worker.checkpoints[-1].exists() and worker.checkpoints[0].is_file()


def test_smb_crash_then_republish_cleans_only_after_commit(shot, monkeypatch, tmp_path):
    render, worker, request, _, _ = shot
    monkeypatch.setattr(sequence_cache, "is_windows_share", lambda _: True)
    monkeypatch.setattr(sequence_cache, "local_temp", lambda: tmp_path / "local")
    monkeypatch.setattr(recovery, "local_temp", lambda: tmp_path / "local")

    def disconnected(*args, **kwargs):
        raise OSError("share unavailable")

    worker.failure = "crash"
    with pytest.raises(KyvenError, match="Decoder crashed"):
        render(artist_sequence=True)
    checkpoint, = worker.checkpoints
    assert checkpoint.parent == request.output_dir / "_kyven_work" / "ltx_alpha" / "decode"
    assert checkpoint.is_file() and not list((tmp_path / "local").rglob(".job-*"))

    worker.failure = None
    with monkeypatch.context() as patch:
        patch.setattr(sequence_cache, "publish_files", disconnected)
        with pytest.raises(KyvenError, match="Generated frames retained"):
            render(artist_sequence=True)
    assert worker.samples == 1 and checkpoint.is_file()
    assert render(artist_sequence=True)["cached"]
    assert not checkpoint.exists() and worker.checkpoints == [checkpoint, checkpoint]
