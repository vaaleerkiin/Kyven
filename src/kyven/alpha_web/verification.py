"""Verify artist mattes and publish a complete sequence from verified shot chunks."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from kyven.atomic_io import file_exists, native_path, retry_share_io, temporary_directory
from kyven.cache_layout import WAITING_FOR_READ, local_input, publish_files, scratch_root
from kyven.cancellation import CancellationToken
from kyven.hashing import cached_file_sha256, file_sha256
from kyven.ltx_alpha.service import PATTERN
from kyven.ltx_clean_plate.images import read_exr
from kyven.media import validate_output_paths


def _digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _index(output_dir: Path, key: str) -> Path:
    return output_dir / "_kyven_work" / "manifests" / f"{key}.json"


def _alpha(path: Path, digest: str, size: tuple[int, int]) -> np.ndarray:
    try:
        # On SMB, local_input already verifies the local copy against this digest.
        with local_input(path, digest) as source:
            if source == path and cached_file_sha256(source) != digest:
                raise ValueError("SHA-256 mismatch")
            header, channels = read_exr(source)
        if set(channels) != {"A"} or channels["A"].dtype != np.float16:
            raise ValueError("expected a single HALF A channel")
        alpha = channels["A"]
        if alpha.shape != (size[1], size[0]) or tuple(header["dataWindow"][0]) != (0, 0):
            raise ValueError(f"expected a {size[0]}×{size[1]} matte at origin (0, 0)")
        if not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1:
            raise ValueError("alpha must be finite and in [0, 1]")
        return alpha
    except (OSError, ImportError, RuntimeError, KeyError, ValueError) as exc:
        raise ValueError(f"Cannot verify {path}: {exc}") from exc


def verify_output(
    output_dir: Path, first: int, last: int, size: tuple[int, int], result: dict,
    token: CancellationToken,
) -> list[str]:
    """Validate the reported range, manifest and every physical frame in order."""
    token.raise_if_cancelled()
    count = last - first + 1
    if not isinstance(result, dict) or not _digest(result.get("cache_key")):
        raise ValueError("Missing or invalid Alpha Gen cache key.")
    if (count < 1 or result.get("first_frame") != first or result.get("last_frame") != last
            or result.get("output_count") != count):
        raise ValueError(f"Alpha Gen did not report the expected range {first}–{last}.")
    pattern = result.get("output_pattern")
    if not isinstance(pattern, str) or Path(pattern) != output_dir / PATTERN:
        raise ValueError(f"Expected Alpha Gen output at {output_dir / PATTERN}.")
    index = _index(output_dir, result["cache_key"])
    with token.cache_io():
        try:
            record = json.loads(retry_share_io(native_path(index).read_bytes))
        except (OSError, ValueError) as exc:
            raise ValueError(f"Cannot read Alpha Gen manifest {index}: {exc}") from exc
        if not isinstance(record, dict):
            raise TypeError(f"Invalid Alpha Gen manifest {index}.")
        geometry, hashes = record.get("geometry"), record.get("hashes")
        if (not isinstance(geometry, dict) or geometry.get("source_size") != list(size)
                or any(k not in result or result[k] != v for k, v in geometry.items())):
            raise ValueError(f"Source size or geometry does not match the manifest {index}.")
        if not isinstance(hashes, list) or len(hashes) != count or not all(map(_digest, hashes)):
            raise ValueError(f"Expected {count} frame hashes in {index}.")
        for offset, digest in enumerate(hashes):
            token.raise_if_cancelled()
            token.report_progress(token.progress_snapshot()[0],
                                  f"Verifying alpha {first + offset} · {offset + 1} / {count}")
            _alpha(output_dir / (PATTERN % (first + offset)), digest, size)
        token.raise_if_cancelled()
    return hashes


def _blend(
    destination: Path, left: tuple[Path, str], right: tuple[Path, str, float],
    size: tuple[int, int],
) -> str:
    import OpenEXR

    path, digest, weight = right
    if not 0 <= weight <= 1:
        raise ValueError(f"Invalid overlap weight for {destination.name}.")
    mixed = _alpha(*left, size).astype(np.float32)
    mixed *= np.float32(1 - weight)
    other = _alpha(path, digest, size).astype(np.float32)
    other *= np.float32(weight)
    mixed += other
    with OpenEXR.File({}, {"A": mixed.astype(np.float16)}) as image:
        image.write(str(destination))
    return file_sha256(destination)


def publish_chunks(
    output_dir: Path, frames: dict[int, tuple[Path, str]], size: tuple[int, int],
    token: CancellationToken, *, overwrite: bool,
    blends: dict[int, tuple[Path, str, float]] | None = None,
) -> dict:
    """Use the right-hand weight in overlaps. Commit the sequence manifest last."""
    token.raise_if_cancelled()
    blends = blends or {}
    if not frames or any(type(n) is not int for n in frames):
        raise ValueError("Expected numbered chunk frames.")
    first, last = min(frames), max(frames)
    if last - first + 1 != len(frames) or not blends.keys() <= frames.keys():
        raise ValueError("Chunk frames must be consecutive and include every overlap.")
    sources = [*frames.values(), *blends.values()]
    if any(not _digest(item[1]) for item in sources):
        raise ValueError("Missing or invalid chunk SHA-256.")
    targets = {n: output_dir / (PATTERN % n) for n in range(first, last + 1)}
    with token.cache_io(), temporary_directory(scratch_root(targets[first]), ".merge-") as work:
        validate_output_paths((item[0] for item in sources), targets.values())
        copies, hashes, checksums = [], [], {}
        for n, target in targets.items():
            token.raise_if_cancelled()
            source, digest = frames[n]
            if n in blends:
                token.report_progress(token.progress_snapshot()[0], f"Blending alpha {n}")
                source = work / target.name
                digest = _blend(source, frames[n], blends[n], size)
            if checksums.setdefault(source, digest) != digest:
                raise ValueError(f"Conflicting chunk hashes for {source}.")
            copies.append((source, target))
            hashes.append(digest)
        geometry = {"source_size": list(size)}
        manifest = {"geometry": geometry, "hashes": hashes, "conditioning_sha256": None}
        # A distinct namespace keeps assembled results separate from inference cache hits.
        key = hashlib.sha256(json.dumps(["alpha-merge-v1", first, last, manifest],
                                       sort_keys=True).encode()).hexdigest()
        temporary = work / "manifest.json"
        temporary.write_bytes(json.dumps(manifest).encode())
        if not overwrite:
            for target in targets.values():
                token.raise_if_cancelled()
                if file_exists(target):
                    raise ValueError(f"{target} already exists. Choose a new version.")
        token.report_progress(token.progress_snapshot()[0], "Publishing the complete alpha sequence")
        publish_files([*copies, (temporary, _index(output_dir, key))], checksums=checksums,
                      check_cancelled=token.raise_if_cancelled,
                      on_locked=lambda p: token.report_progress(token.progress_snapshot()[0],
                                                               WAITING_FOR_READ + str(p)))
    return {**geometry, "cache_key": key, "output_pattern": str(output_dir / PATTERN),
            "first_frame": first, "last_frame": last, "output_count": len(frames), "cached": False}
