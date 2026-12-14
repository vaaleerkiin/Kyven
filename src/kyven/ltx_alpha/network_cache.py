"""Network boundaries for LTX inputs and immutable API generations."""
from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path

from kyven.atomic_io import (
    cleanup,
    copy_verified,
    ensure_directory,
    error_detail,
    file_exists,
    is_windows_share,
    retry_share_io,
    transient_error,
    write_atomic,
)
from kyven.cache_layout import copy_atomic, copy_if_changed
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_alpha.request import AlphaRequest


def cache_error(root: Path, exc: OSError) -> KyvenError:
    return KyvenError(ErrorCode.OUTPUT_FAILED, f"Could not publish the sequence at {root}.",
                      error_detail(exc), True,
                      "Check the cache connection, free space and write access. Retry the same range.")


def prepare_share(root: Path) -> None:
    try:
        ensure_directory(root)
    except OSError as exc:
        raise cache_error(root, exc) from exc


def snapshot(request: AlphaRequest, work: Path, hashes: list[str], token: CancellationToken) -> AlphaRequest:
    """Give native decoders and worker processes stable, byte-identical SMB inputs."""
    offset = 0
    updates = {}
    for field in ("source_pattern", "mask_pattern"):
        pattern = getattr(request, field)
        if pattern is None or offset == len(hashes):
            break
        if is_windows_share(pattern):
            local = work / (field + ".%04d" + pattern.suffix)
            updates[field] = local
            for number, source in enumerate(request.sources(pattern), request.first_frame):
                token.raise_if_cancelled()
                copy_verified(source, Path(str(local) % number), hashes[offset])
                offset += 1
        else:
            offset += request.last_frame - request.first_frame + 1
    return replace(request, **updates) if updates else request


def publish_frames(stage: Path, destination: Path, patterns: list[str], first: int, hashes: list[str],
                   manifest: str, token: CancellationToken) -> None:
    """Only current.json exposes this new UUID directory. Never reuse an old generation."""
    root = destination.parent
    created = committing = uncertain = False
    try:
        # A fresh UUID directory is private until current.json has been committed.
        # An empty directory after a lost acknowledgement is safe to continue.
        def create() -> None:
            nonlocal uncertain
            try:
                destination.mkdir()
            except FileExistsError:
                if not uncertain or any(destination.iterdir()):
                    raise
            except OSError as exc:
                uncertain = transient_error(exc)
                raise

        retry_share_io(create, action="create generation", path=destination)
        created = True
        for index, digest in enumerate(hashes):
            token.raise_if_cancelled()
            offset, channel = divmod(index, len(patterns))
            name = patterns[channel] % (first + offset)
            copy_atomic(stage / name, destination / name, digest)
        token.raise_if_cancelled()
        committing = True
        write_atomic(root / "current.json", manifest.encode())
    except OSError as exc:
        raise cache_error(root, exc) from exc
    finally:
        if created and not committing:
            cleanup(destination, tree=True)


def sync_conditioning(source: Path, target: Path) -> None:
    """A missing reusable embedding must not invalidate successfully generated frames."""
    try:
        if file_exists(source):
            copy_if_changed(source, target)
    except OSError:
        logging.getLogger(__name__).exception("Could not save conditioning at %s", target)
