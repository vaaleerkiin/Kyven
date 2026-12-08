"""Publish node sequences at the artist's version root and retain legacy API layouts."""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

from kyven.atomic_io import is_windows_share, replace_with_retry
from kyven.cache_layout import WAITING_FOR_READ, copy_atomic, publish_files
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.ltx_alpha import network_cache
from kyven.ltx_alpha.request import AlphaRequest


class SequenceCache:
    def __init__(self, request: AlphaRequest, key: str):
        self.request = request
        self.root = request.output_dir / key
        self.index = self.root / "current.json"
        if request.artist_sequence:
            self.root = request.output_dir / "_kyven_work"
            self.index = self.root / "manifests" / f"{key}.json"

    def prepare(self) -> None:
        if is_windows_share(self.root):
            network_cache.prepare_share(self.root)
        else:
            self.root.mkdir(parents=True, exist_ok=True)

    def conditioning_path(self, installed: Path) -> Path:
        if not self.request.artist_sequence:
            return installed
        folder = self.root / "conditioning"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / installed.name
        if not target.is_file() and installed.is_file():
            copy_atomic(installed, target)
        return target

    def read(self) -> tuple[Path, dict]:
        record = json.loads(self.index.read_text(encoding="utf-8"))
        if self.request.artist_sequence:
            return self.request.output_dir, record
        version = record["version"]
        if not re.fullmatch("[0-9a-f]{32}", version):
            raise ValueError("Invalid cached sequence version")
        return self.root / version, record

    def publish(self, stage: Path, patterns: list[str], hashes: list[str], token: CancellationToken,
                **metadata) -> Path:
        token.raise_if_cancelled()
        record = {"hashes": hashes, **metadata}
        temporary = stage.parent / "current.json"
        if self.request.artist_sequence:
            destination = self.request.output_dir
            copies = [(stage / (pattern % frame), destination / (pattern % frame))
                      for frame in range(self.request.first_frame, self.request.last_frame + 1)
                      for pattern in patterns]
            temporary.write_text(json.dumps(record), encoding="utf-8")
            try:
                checksums = dict(zip((source for source, _ in copies), hashes, strict=True))
                publish_files([*copies, (temporary, self.index)], check_cancelled=token.raise_if_cancelled,
                              checksums=checksums,
                              on_locked=lambda path: token.report_progress(.99, WAITING_FOR_READ + str(path)))
            except OSError as exc:
                raise KyvenError(ErrorCode.OUTPUT_FAILED, f"Could not publish the sequence at {destination}.",
                                 str(exc), True, "Check write access and close any other application holding this frame, then retry.") from exc
            return destination
        version = uuid.uuid4().hex
        destination = self.root / version
        manifest = json.dumps({**record, "version": version})
        if is_windows_share(self.root):
            network_cache.publish_frames(stage, destination, patterns, self.request.first_frame, hashes, manifest, token)
        else:
            temporary.write_text(manifest, encoding="utf-8")
            stage.rename(destination)
            replace_with_retry(temporary, self.index)
        return destination
