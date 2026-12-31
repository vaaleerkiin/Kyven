"""Atomic, lossless handoff from Alpha Gen sampling to the native video VAE."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any

from kyven import atomic_io
from kyven.cache_layout import copy_atomic


class InvalidCheckpoint(RuntimeError):
    """The saved latent cannot safely be used for the requested shot."""


def _checksum(job: dict, samples: Any) -> str:
    import torch

    width, height = job["canvas"]
    intervals = (job["last_frame"] - job["first_frame"]) * job.get("frame_hold", 1)
    # LTX pads even one source frame to a minimum of nine video frames.
    expected = (1, 128, max(2, 1 + (intervals + 7) // 8), height // 32, width // 32)
    if samples.shape != expected or samples.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"Expected floating-point Alpha Gen samples with shape {expected}")
    if not all(math.isfinite(value) for value in torch.aminmax(samples)):
        raise ValueError("Non-finite Alpha Gen samples")
    digest = hashlib.sha256(f"{job['decode_key']}:{expected}:{samples.dtype}".encode())
    # A byte view preserves BF16 and avoids a second shot-sized copy.
    digest.update(samples.view(torch.uint8).numpy())
    return digest.hexdigest()


def save_checkpoint(job: dict, samples: Any) -> None:
    """Make only a complete sample tensor visible to future decode attempts."""
    from safetensors.torch import save_file

    path = Path(job["decode_checkpoint"])
    samples = samples.detach().cpu().contiguous()
    checksum = _checksum(job, samples)
    atomic_io.ensure_directory(path.parent)
    remote = atomic_io.is_windows_share(path)
    # Keep safetensors on local storage. Kyven handles retries and verifies
    # the final bytes on the share even if a rename acknowledgement is lost.
    temporary = atomic_io.sibling(Path(job["scratch"]) / path.name if remote else path)
    try:
        save_file({"samples": samples}, str(temporary), metadata={"sha256": checksum})
        with temporary.open("r+b") as stream:
            os.fsync(stream.fileno())
        if remote:
            copy_atomic(temporary, path)
        else:
            atomic_io.replace_with_retry(temporary, path)
    finally:
        atomic_io.cleanup(temporary)


def load_checkpoint(job: dict) -> Any | None:
    """Return CPU samples, or None only if this shot has no checkpoint yet."""
    from safetensors import SafetensorError, safe_open

    path = Path(job["decode_checkpoint"])
    try:
        source = atomic_io.native_path(path)
        if atomic_io.is_windows_share(path):
            if not atomic_io.file_exists(path):
                raise FileNotFoundError(path)
            source = atomic_io.native_path(Path(job["scratch"]) / path.name)
            atomic_io.copy_verified(path, source)
        with safe_open(str(source), framework="pt", device="cpu") as saved:
            samples = saved.get_tensor("samples")
            if _checksum(job, samples) != (saved.metadata() or {}).get("sha256"):
                raise ValueError("Shot identity or sample checksum mismatch")
            return samples
    except FileNotFoundError as exc:
        if job.get("resume_decode"):
            raise InvalidCheckpoint(f"Alpha Gen decode checkpoint is missing: {path}") from exc
        return None
    except (ValueError, SafetensorError) as exc:
        raise InvalidCheckpoint(
            f"Invalid Alpha Gen decode checkpoint {path}. Restore the file or move it aside "
            "to sample the shot again."
        ) from exc
