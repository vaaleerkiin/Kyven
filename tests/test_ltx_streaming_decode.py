"""Contract for the LTX Conv VAE's sequential BCTHW output writes."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kyven.cancellation import CancellationToken
from kyven.errors import KyvenError
from kyven.ltx_alpha import provider, worker


def test_old_server_job_requires_restart_before_loading_any_model():
    with pytest.raises(RuntimeError, match="restart Kyven Server"):
        worker.run({"core": "outdated"})


def test_worker_retry_starts_at_vae_without_encoder_or_transformer(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    samples = torch.randn(1, 128, 89, 2, 3)
    checkpoint = tmp_path / "latent.safetensors"
    job = {"first_frame": 1001, "last_frame": 1700, "canvas": [96, 64],
           "decode_checkpoint": str(checkpoint), "decode_key": "test-key",
           "models": {"vae": "native"}}
    monkeypatch.setattr(worker, "_load_vae", lambda path: object())
    monkeypatch.setattr(worker, "_sample", lambda *args: samples)

    def fail_decode(job, vae, tensor, kept, padded):
        assert checkpoint.is_file() and torch.equal(tensor, samples)
        raise RuntimeError("decoder interrupted")

    monkeypatch.setattr(worker, "_decode", fail_decode)
    with pytest.raises(RuntimeError, match="decoder interrupted"):
        worker._render(job)
    monkeypatch.setattr(worker, "_sample", lambda *args: pytest.fail("resampled on retry"))
    restored = []
    monkeypatch.setattr(worker, "_decode", lambda job, vae, tensor, kept, padded:
                        restored.append((torch.equal(tensor, samples), len(kept), padded)))
    worker._render(job)
    assert restored == [(True, 700, 705)] and checkpoint.is_file()


def test_missing_checkpoint_after_preflight_does_not_restart_the_sampler(tmp_path, monkeypatch):
    pytest.importorskip("safetensors")
    from kyven.ltx_alpha.decode_checkpoint import InvalidCheckpoint

    job = {"first_frame": 1001, "last_frame": 1700, "resume_decode": True,
           "decode_checkpoint": str(tmp_path / "disappeared.safetensors")}
    monkeypatch.setattr(worker, "_load_vae", lambda *_: pytest.fail("unexpected model load"))
    with pytest.raises(InvalidCheckpoint, match="missing"):
        worker._render(job)


@pytest.mark.parametrize("hold", [1, 2, 3, 4, 8])
def test_one_native_pass_matches_full_alpha_across_boundaries_and_tail(hold):
    torch = pytest.importorskip("torch")
    from kyven.ltx_alpha.streaming_decode import stream_alpha

    kept = worker.retained_indices(1001, 1012, hold)
    padded = ((kept[-1] + 7) // 8) * 8 + 1
    rgb = torch.randn(1, 3, padded, 8, 12, generator=torch.Generator().manual_seed(7)).bfloat16()
    expected = ((rgb.float() + 1) / 2).clamp(0, 1)
    received = []
    calls = []

    def decode(samples, output_buffer):
        calls.append(samples.shape)
        for start in range(0, padded, 5):
            stop = min(start + 5, padded)
            output_buffer[:, :, start:stop].copy_(rgb[:, :, start:stop])
            # The decoder has not returned yet. Completed frames must already be on their way out.
            assert len(received) == sum(i < stop for i in kept)

    def write(index, red):
        assert index == len(received)
        assert red.dtype == np.float32
        assert np.array_equal(red, expected[0, 0, kept[index]].numpy())
        received.append(index)

    model = SimpleNamespace(comfy_has_chunked_io=True, decode_output_shape=lambda _: rgb.shape,
                            decode=decode)
    vae = SimpleNamespace(first_stage_model=model, device="cpu", vae_dtype=torch.bfloat16,
                          output_device="cpu", vae_output_dtype=lambda: torch.float32,
                          process_output=lambda x: x.add_(1).div_(2).clamp_(0, 1))
    stream_alpha(vae, torch.zeros(1), kept, padded, (12, 8), write)
    assert len(calls) == 1 and len(received) == 12


@pytest.mark.parametrize("broken", ["gap", "duplicate", "short", "wrong_size", "overflow"])
def test_malformed_stream_never_completes(broken):
    torch = pytest.importorskip("torch")
    from kyven.ltx_alpha.streaming_decode import stream_alpha

    def decode(samples, output_buffer):
        output_buffer[:, :, 0:4].copy_(torch.zeros(1, 3, 4, 8, 12))
        if broken == "short":
            return
        start = {"gap": 5, "duplicate": 3}.get(broken, 4)
        stop = 10 if broken == "overflow" else 9
        width = 8 if broken == "wrong_size" else 12
        output_buffer[:, :, start:stop].copy_(torch.zeros(1, 3, stop - start, 8, width))

    model = SimpleNamespace(comfy_has_chunked_io=True, decode_output_shape=lambda _: (1, 3, 9, 8, 12),
                            decode=decode)
    vae = SimpleNamespace(first_stage_model=model, device="cpu", vae_dtype=torch.bfloat16,
                          output_device="cpu", vae_output_dtype=lambda: torch.float32,
                          process_output=lambda x: x)
    with pytest.raises(RuntimeError, match="VAE"):
        stream_alpha(vae, torch.zeros(1), range(1), 9, (12, 8), lambda *_: None)


def test_decode_process_crash_explains_how_to_reuse_samples(tmp_path, monkeypatch):
    script = tmp_path / "offline_worker.py"
    script.write_text(
        "import os, json, sys\nfrom pathlib import Path\n"
        "job = json.loads(Path(sys.argv[1]).read_text())\n"
        "path = Path(job['decode_checkpoint'])\n"
        "if not path.exists():\n"
        "    path.write_bytes(b'latent fixture')\n"
        "    os._exit(22)\n"
        "print('KYVEN '+json.dumps({'resumed_decode': True}))\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(provider, "WORKER", script)
    job = {"scratch": str(tmp_path), "decode_checkpoint": str(tmp_path / "latent.safetensors")}
    engine = provider.AlphaProvider("auto")
    with pytest.raises(KyvenError, match="saved") as exc:
        engine.generate(sys.executable, job, CancellationToken())
    assert "same" in exc.value.suggested_action and Path(job["decode_checkpoint"]).exists()
    assert engine.generate(sys.executable, job, CancellationToken())["resumed_decode"]
