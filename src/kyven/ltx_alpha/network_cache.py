"""Publish verified Alpha Gen frames to a Windows file share."""
from __future__ import annotations

import shutil
from contextlib import suppress
from pathlib import Path

from kyven.atomic_io import replace_with_retry, retry_share_io
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import file_sha256


def _cache_error(root: Path, exc: OSError) -> KyvenError:
    return KyvenError(ErrorCode.OUTPUT_FAILED, f"Could not write the network cache at {root}.",
                      str(exc), True, "Check the SMB connection and Kyven Server's write access, then retry.")


def prepare_share(root: Path) -> None:
    try:
        retry_share_io(root.mkdir, parents=True, exist_ok=True)
    except OSError as exc:
        raise _cache_error(root, exc) from exc


def _commit_manifest(pending: Path, current: Path, manifest: str) -> None:
    try:
        replace_with_retry(pending, current)
    except FileNotFoundError:
        # A previous attempt may have completed before the SMB response was lost.
        if current.read_text(encoding="utf-8") != manifest:
            raise


def publish_frames(stage: Path, destination: Path, patterns: list[str], first: int, hashes: list[str],
                   manifest: str, token: CancellationToken) -> None:
    root = destination.parent
    pending = root / f".current-{destination.name}.tmp"
    committing = False
    try:
        retry_share_io(destination.mkdir, exist_ok=True)
        for index, digest in enumerate(hashes):
            token.raise_if_cancelled()
            offset, channel = divmod(index, len(patterns))
            name = patterns[channel] % (first + offset)
            target = destination / name
            retry_share_io(shutil.copyfile, stage / name, target)
            if retry_share_io(file_sha256, target) != digest:
                raise OSError(f"Checksum mismatch after copying {target}")
        retry_share_io(pending.write_text, manifest, encoding="utf-8")
        token.raise_if_cancelled()
        # A lost acknowledgement can mean the server already committed the rename.
        # Keep the verified version once we attempt to make it visible to readers.
        committing = True
        retry_share_io(_commit_manifest, pending, root / "current.json", manifest)
    except OSError as exc:
        raise _cache_error(root, exc) from exc
    finally:
        if not committing:
            shutil.rmtree(destination, ignore_errors=True)
        with suppress(OSError):
            pending.unlink(missing_ok=True)
