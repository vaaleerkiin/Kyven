"""Verify exact and crash-safe Alpha Gen latent recovery without running LTX."""
from pathlib import Path

import pytest

from kyven.ltx_alpha import decode_checkpoint as checkpoint


@pytest.fixture
def job(tmp_path):
    return {
        "decode_checkpoint": str(tmp_path / "recovery" / "alpha.safetensors"),
        "decode_key": "a" * 64,
        "canvas": [96, 64],
        "first_frame": 1001,
        "last_frame": 1001,
    }


@pytest.fixture
def torch():
    pytest.importorskip("safetensors")
    return pytest.importorskip("torch")


@pytest.mark.parametrize(("frames", "hold", "length", "dtype"), [
    (1, 1, 2, "float16"),
    (10, 3, 5, "float16"),
    (10, 4, 6, "bfloat16"),
    (700, 1, 89, "float32"),
])
def test_exact_latent_recovery(job, torch, frames, hold, length, dtype):
    job.update(last_frame=1000 + frames, frame_hold=hold)
    samples = torch.randn(
        1, 128, length, 2, 6, dtype=getattr(torch, dtype), generator=torch.Generator().manual_seed(7)
    )[..., ::2]
    assert checkpoint.load_checkpoint(job) is None
    with torch.inference_mode():
        checkpoint.save_checkpoint(job, samples)
        recovered = checkpoint.load_checkpoint(job)
    assert recovered.device.type == "cpu" and recovered.dtype == samples.dtype
    assert torch.equal(recovered.view(torch.uint8), samples.contiguous().view(torch.uint8))


def test_checkpoint_rejects_mismatched_shots_and_damaged_data(job, torch):
    path = Path(job["decode_checkpoint"])
    checkpoint.save_checkpoint(job, torch.zeros(1, 128, 2, 2, 3))
    for changed in ({"decode_key": "b" * 64}, {"canvas": [64, 96]}, {"last_frame": 1010}):
        with pytest.raises(checkpoint.InvalidCheckpoint, match=path.name):
            checkpoint.load_checkpoint({**job, **changed})
    contents = path.read_bytes()
    for damaged in (contents[:-1], contents[:-1] + b"\x01", b""):
        path.write_bytes(damaged)
        with pytest.raises(checkpoint.InvalidCheckpoint, match=path.name):
            checkpoint.load_checkpoint(job)
        assert path.read_bytes() == damaged


def test_invalid_samples_are_never_committed(job, torch):
    samples = torch.ones(1, 128, 2, 2, 3)
    for invalid in (samples[:, :, :1], samples.long(), samples * float("nan")):
        with pytest.raises(ValueError):
            checkpoint.save_checkpoint(job, invalid)
        assert checkpoint.load_checkpoint(job) is None


def test_failed_replacement_preserves_checkpoint(job, torch, monkeypatch):
    path = Path(job["decode_checkpoint"])
    samples = torch.zeros(1, 128, 2, 2, 3)
    checkpoint.save_checkpoint(job, samples)

    def interrupt(source, target):
        assert Path(source).parent == path.parent and Path(target) == path
        raise OSError("interrupted rename")

    monkeypatch.setattr(checkpoint.os, "replace", interrupt)
    with pytest.raises(OSError, match="interrupted rename"):
        checkpoint.save_checkpoint(job, samples + 1)
    assert list(path.parent.iterdir()) == [path]
    assert torch.equal(checkpoint.load_checkpoint(job), samples)


def test_share_checks_the_committed_samples_after_a_lock_and_lost_ack(job, torch, tmp_path, monkeypatch):
    from kyven import atomic_io

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    job["scratch"] = str(scratch)
    path = Path(job["decode_checkpoint"])
    monkeypatch.setattr(atomic_io, "is_windows_share", lambda p: p.parent == path.parent)
    monkeypatch.setattr(atomic_io.time, "sleep", lambda _: None)
    replace = atomic_io.os.replace
    attempts = []

    def interrupt(source, target):
        attempts.append(target)
        if len(attempts) == 1:
            exc = PermissionError("locked")
            exc.winerror = 32
        else:
            replace(source, target)
            exc = OSError("lost response")
            exc.winerror = 64
        raise exc

    monkeypatch.setattr(atomic_io.os, "replace", interrupt)
    samples = torch.randn(1, 128, 2, 2, 3)
    checkpoint.save_checkpoint(job, samples)
    assert len(attempts) == 2 and list(path.parent.iterdir()) == [path]
    assert torch.equal(checkpoint.load_checkpoint(job), samples)
