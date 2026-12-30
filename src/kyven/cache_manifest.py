"""Small atomic cache manifests used to validate and resume completed inference."""

from __future__ import annotations

import json
import zipfile
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from kyven.atomic_io import (
    RetryableIOError,
    cleanup,
    error_detail,
    file_exists,
    is_windows_share,
    retry_share_io,
    temporary_directory,
    write_atomic,
)
from kyven.cache_layout import (
    copy_atomic,
    manifest_path,
    publish_files,
    revision_path,
    scratch_root,
    work_root,
)
from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import cached_file_sha256, file_sha256
from kyven.recovery import PendingResult

CACHE_MANIFEST_VERSION = 1


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported cache-manifest value: {type(value).__name__}")


def _valid_file(path: Path) -> bool:
    try:
        return retry_share_io(_inspect, path, action="inspect frame")
    except (OSError, EOFError, KeyError, TypeError, ValueError, zipfile.BadZipFile) as exc:
        if isinstance(exc, RetryableIOError) or (
            isinstance(exc, OSError) and (exc.errno or getattr(exc, "winerror", None))
        ):
            raise
        return False


def _inspect(path: Path) -> bool:
    if not file_exists(path) or path.stat().st_size <= 0:
        return False
    if path.suffix.lower() == ".exr":
        from kyven.cache_layout import local_input
        from kyven.ltx_clean_plate.images import read_exr

        try:
            # A complete result can include overscan. The stricter DLSS input
            # requirement of equal windows does not apply to cached output.
            with local_input(path) as source:
                header, planes = read_exr(source, allow_data_window=True)
            lo, hi = header["dataWindow"]
            start, end = header["displayWindow"]
            return (bool(planes) and bool(np.all(lo <= start)) and bool(np.all(hi >= end))
                    and all(np.isfinite(v).all() for v in planes.values()))
        except (ImportError, RuntimeError):
            return False
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            values = np.asarray(archive["logits"])
            return values.ndim == 2 and values.size > 0 and bool(np.isfinite(values).all())
    with Image.open(path) as image:
        image.verify()
        return image.width > 0 and image.height > 0


def read_valid_manifest(
    output: Path,
    cache_key: str,
    required_outputs: Iterable[Path | None],
    *,
    check_cancelled: Callable[[], None] | None = None,
) -> dict[str, Any] | None:
    outputs = [item for item in required_outputs if item is not None]
    result = _read_manifest(output, cache_key, outputs, check_cancelled)
    if result is not None or not is_windows_share(output):
        return result
    pending = _pending(output, cache_key, outputs).find()
    if pending is None:
        return None
    root, hashes, fields = pending
    if not isinstance(fields.get("metadata"), dict) or not isinstance(fields.get("extra"), dict):
        cleanup(root, tree=True)
        return None
    files = _staged_files(root, outputs)
    result = _publish_result(output, cache_key, fields["metadata"], files, fields["extra"],
                             check_cancelled, dict(zip(files.values(), hashes, strict=True)))
    cleanup(root, tree=True)
    return result


def _read_manifest(output: Path, cache_key: str, outputs: list[Path], check_cancelled) -> dict | None:
    path = manifest_path(output)
    if not file_exists(path):
        path = output.with_suffix(output.suffix + ".kyven.json")
    try:
        payload = json.loads(retry_share_io(path.read_text, encoding="utf-8"))
    except (FileNotFoundError, ValueError, TypeError):
        payload = {}
    if not isinstance(payload, dict):
        return None
    archived = None
    if payload.get("cache_key") != cache_key:
        archived = revision_path(output, cache_key)
        try:
            payload = json.loads(retry_share_io(archived.read_text, encoding="utf-8"))
        except (FileNotFoundError, ValueError, TypeError):
            return None
        if not isinstance(payload, dict):
            return None
    if not isinstance(payload.get("metadata", {}), dict):
        return None
    if payload.get("version") != CACHE_MANIFEST_VERSION or payload.get("cache_key") != cache_key:
        return None
    artifacts = payload.get("artifacts", {})
    if not outputs or not isinstance(artifacts, dict):
        return None
    restore = []
    checksums = {}
    for item in outputs:
        record = artifacts.get(str(retry_share_io(item.resolve)))
        if record is None:
            if archived is not None or payload.get("complete_outputs") or not _valid_file(item):
                return None
            continue
        if not isinstance(record, dict) or not isinstance(record.get("sha256"), str):
            return None
        digest = record["sha256"]
        if _matches(item, digest):
            continue
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            return None
        stored = _artifact_path(output, digest, item.suffix)
        if not _matches(stored, digest) or not _valid_file(stored):
            return None
        restore.append((stored, item))
        checksums[stored] = digest
    if archived is not None:
        restore.append((archived, manifest_path(output)))
    if restore:
        publish_files(restore, check_cancelled=check_cancelled, checksums=checksums)
    return payload


def _manifest_bytes(
    output: Path,
    cache_key: str,
    metadata: dict[str, Any],
    files: dict[Path, Path],
    complete: bool,
    result_fields: dict[str, Any],
    check_cancelled: Callable[[], None] | None = None,
    checksums: dict[Path, str] | None = None,
) -> bytes:
    artifacts = {}
    for target, item in files.items():
        if check_cancelled is not None:
            check_cancelled()
        if not _valid_file(item):
            raise KyvenError(ErrorCode.OUTPUT_FAILED, f"Missing or invalid result file: {target}")
        digest = (checksums or {}).get(item) or cached_file_sha256(item)
        stored = _artifact_path(output, digest, target.suffix)
        if not _matches(stored, digest):
            copy_atomic(item, stored, digest)
        artifacts[str(retry_share_io(target.resolve))] = {"sha256": digest}
    payload = {
        "version": CACHE_MANIFEST_VERSION,
        "cache_key": cache_key,
        "metadata": metadata,
        "artifacts": artifacts,
        "complete_outputs": complete,
        **result_fields,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=_json_default).encode()


def _staged_files(root: Path, outputs: list[Path]) -> dict[Path, Path]:
    return {path: root / f"{index}{path.suffix}" for index, path in enumerate(outputs)}


def _pending(output: Path, cache_key: str, outputs: list[Path]) -> PendingResult:
    identity = json.dumps([cache_key, [str(path.absolute()) for path in outputs]])
    names = [path.name for path in _staged_files(Path(), outputs).values()]
    return PendingResult(output, identity, names)


def _publish_result(output: Path, cache_key: str, metadata: dict, files: dict[Path, Path],
                    fields: dict, check_cancelled, checksums: dict[Path, str]) -> dict:
    manifest = next(iter(files.values())).parent / "manifest.json"
    encoded = _manifest_bytes(output, cache_key, metadata, files, True, fields,
                              check_cancelled, checksums)
    write_atomic(manifest, encoded)
    copies = [(source, target) for target, source in files.items()]
    copies.extend(((manifest, revision_path(output, cache_key)), (manifest, manifest_path(output))))
    publish_files(copies, check_cancelled=check_cancelled, checksums=checksums)
    return json.loads(encoded)


@contextmanager
def staged_result(
    output: Path,
    cache_key: str,
    metadata: dict[str, Any],
    required_outputs: Iterable[Path | None],
    *,
    check_cancelled: Callable[[], None],
    **result_fields: Any,
) -> Iterator[dict[Path, Path]]:
    """Keep the previous frame and its index intact until every new file is ready."""
    check_cancelled()
    try:
        outputs = [item for item in required_outputs if item is not None]
        with temporary_directory(scratch_root(output), ".result-") as root:
            files = _staged_files(root, outputs)
            yield files
            check_cancelled()
            checksums = {path: file_sha256(path) for path in files.values()}
            try:
                _publish_result(output, cache_key, metadata, files, result_fields, check_cancelled, checksums)
            except OSError:
                if is_windows_share(output):
                    fields = json.loads(json.dumps({"metadata": metadata, "extra": result_fields},
                                                   default=_json_default))
                    _pending(output, cache_key, outputs).retain(root, list(checksums.values()), fields)
                raise
    except (OSError, ValueError, KeyError) as exc:
        raise KyvenError(
            ErrorCode.OUTPUT_FAILED, f"Could not publish the result at {output}.",
            technical_detail=error_detail(exc) if isinstance(exc, OSError) else str(exc), recoverable=True,
            suggested_action="Check the output format, available space and file permissions, then retry.",
        ) from exc


def write_manifest_atomic(
    output: Path,
    cache_key: str,
    metadata: dict[str, Any],
    required_outputs: Iterable[Path | None] | None = None,
    **result_fields: Any,
) -> None:
    path = manifest_path(output)
    outputs = required_outputs if required_outputs is not None else (output,)
    files = {item: item for item in outputs if item is not None}
    encoded = _manifest_bytes(output, cache_key, metadata, files, required_outputs is not None, result_fields)
    with temporary_directory(scratch_root(output), ".metadata-") as root:
        temporary = root / "manifest.json"
        write_atomic(temporary, encoded)
        publish_files([(temporary, revision_path(output, cache_key)), (temporary, path)])


def _artifact_path(output: Path, digest: str, suffix: str) -> Path:
    # Content addressing shares identical artifacts across frames and node results.
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid artifact digest")
    return work_root(output) / "artifacts" / digest[:2] / (digest + suffix)


def _matches(path: Path, digest: str) -> bool:
    try:
        return file_exists(path) and cached_file_sha256(path) == digest
    except FileNotFoundError:
        return False
