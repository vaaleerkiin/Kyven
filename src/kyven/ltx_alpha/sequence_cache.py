"""Publish node sequences at the artist's version root and retain legacy API layouts."""
from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from kyven.atomic_io import (
    cleanup,
    ensure_directory,
    file_exists,
    is_windows_share,
    local_temp,
    retry_share_io,
    temporary_directory,
    write_atomic,
)
from kyven.cache_layout import WAITING_FOR_READ, copy_atomic, publish_files
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_alpha import network_cache
from kyven.ltx_alpha.request import AlphaRequest
from kyven.media import validate_output_paths
from kyven.recovery import PendingResult


def validate_sequence_outputs(request: AlphaRequest, *patterns: str) -> None:
    """Check all public frames against all inputs before inference, including aliases."""
    if request.artist_sequence:
        validate_output_paths(
            request.inputs(),
            (request.output_dir / (pattern % frame)
             for frame in range(request.first_frame, request.last_frame + 1)
             for pattern in patterns),
        )


class SequenceCache:
    def __init__(self, request: AlphaRequest, key: str):
        self.request = request
        self.key = key
        self.root = request.output_dir / key
        self.index = self.root / "current.json"
        if request.artist_sequence:
            self.root = request.output_dir / "_kyven_work"
            self.index = self.root / "manifests" / f"{key}.json"
        self.remote = is_windows_share(self.root)
        self._conditioning: tuple[Path, Path] | None = None

    def prepare(self) -> None:
        network_cache.prepare_share(self.root)

    @contextmanager
    def workspace(self, prefix: str = ".job-") -> Iterator[Path]:
        self.prepare()
        parent = local_temp() / "kyven-ltx" if self.remote else self.root
        with temporary_directory(parent, prefix) as work:
            yield work

    def conditioning_path(self, installed: Path, work: Path) -> Path:
        if not self.request.artist_sequence:
            return installed
        target = self.root / "conditioning" / installed.name
        ensure_directory(target.parent)
        if self.remote:
            local = work / installed.name
            source = target if file_exists(target) else installed
            if file_exists(source):
                copy_atomic(source, local)
            self._conditioning = local, target
            return local
        if not file_exists(target) and file_exists(installed):
            copy_atomic(installed, target)
        return target

    def read(self) -> tuple[Path, dict]:
        record = json.loads(retry_share_io(self.index.read_text, encoding="utf-8"))
        if not isinstance(record, dict):
            raise TypeError("Invalid cached sequence manifest")
        if self.request.artist_sequence:
            return self.request.output_dir, record
        version = record["version"]
        if not re.fullmatch("[0-9a-f]{32}", version):
            raise ValueError("Invalid cached sequence version")
        return self.root / version, record

    def _names(self, patterns: list[str]) -> list[str]:
        return [pattern % frame for frame in range(self.request.first_frame, self.request.last_frame + 1)
                for pattern in patterns]

    def resume(self, patterns: list[str], token: CancellationToken, **metadata) -> Path | None:
        if not self.remote:
            return None
        pending = PendingResult(self.index, self.key, self._names(patterns)).find()
        if pending is None:
            return None
        stage, hashes, saved = pending
        if saved != metadata:
            return None
        token.report_progress(.98, f"Resuming verified frames to {self.request.output_dir}")
        self.prepare()
        destination = self._publish(stage, patterns, hashes, token, saved)
        cleanup(stage, tree=True)
        return destination

    def publish(self, stage: Path, patterns: list[str], hashes: list[str], token: CancellationToken,
                *, validate: Callable[[], None] | None = None, **metadata) -> Path:
        token.raise_if_cancelled()
        try:
            if validate is not None:
                validate()
            destination = self._publish(stage, patterns, hashes, token, metadata)
        except (OSError, KyvenError) as exc:
            if self.remote and (isinstance(exc, OSError) or isinstance(exc.__cause__, OSError)):
                pending = PendingResult(self.index, self.key, self._names(patterns))
                if pending.retain(stage, hashes, metadata):
                    detail = exc.technical_detail if isinstance(exc, KyvenError) else str(exc)
                    raise KyvenError(
                        ErrorCode.OUTPUT_FAILED,
                        f"Generated frames retained. Could not publish to {self.request.output_dir}.",
                        detail, True,
                        "Restore cache access and retry the same range and settings on this workstation.",
                    ) from exc
            raise
        if self._conditioning is not None:
            network_cache.sync_conditioning(*self._conditioning)
        return destination

    def _publish(self, stage: Path, patterns: list[str], hashes: list[str],
                 token: CancellationToken, metadata: dict) -> Path:
        token.raise_if_cancelled()
        record = {"hashes": hashes, **metadata}
        try:
            if self.request.artist_sequence:
                destination = self.request.output_dir
                copies = [(stage / name, destination / name) for name in self._names(patterns)]
                temporary = stage / ".manifest.json"
                write_atomic(temporary, json.dumps(record).encode())
                checksums = dict(zip((source for source, _ in copies), hashes, strict=True))
                publish_files([*copies, (temporary, self.index)], check_cancelled=token.raise_if_cancelled,
                              checksums=checksums,
                              on_locked=lambda path: token.report_progress(.99, WAITING_FOR_READ + str(path)))
                return destination
            version = uuid.uuid4().hex
            destination = self.root / version
            manifest = json.dumps({**record, "version": version})
            if self.remote:
                network_cache.publish_frames(stage, destination, patterns, self.request.first_frame,
                                             hashes, manifest, token)
            else:
                retry_share_io(stage.rename, destination, action="rename generation")
                write_atomic(self.index, manifest.encode())
            return destination
        except OSError as exc:
            raise network_cache.cache_error(self.root, exc) from exc
