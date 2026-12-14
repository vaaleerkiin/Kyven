"""Short-lived local rescue copies for failed SMB publications, never cache hits."""
from __future__ import annotations

import hashlib
import json
import logging
import uuid
from pathlib import Path

from kyven.atomic_io import (
    check_cancelled,
    cleanup,
    ensure_directory,
    local_temp,
    retry_share_io,
    write_atomic,
)
from kyven.hashing import file_sha256

_LOG = logging.getLogger(__name__)
_RECEIPT = ".pending.json"


class PendingResult:
    """Identify a complete unpublished result by request, volume, destination and outputs.

    Only filenames supplied by the caller are opened. A receipt cannot redirect a write.
    Each failed job owns its own folder, so a second server cannot truncate a live job.
    """

    def __init__(self, destination: Path, key: str, names: list[str]):
        self.names = names
        identity = json.dumps([str(destination.absolute()), key, names]).encode()
        self.prefix = hashlib.sha256(identity).hexdigest()
        self.root = local_temp() / "kyven-pending"

    def retain(self, stage: Path, hashes: list[str], metadata: dict) -> bool:
        """Move just the encoded frames on the same local volume before scratch cleanup."""
        try:
            receipt = {"id": self.prefix, "hashes": hashes, "metadata": metadata}
            write_atomic(stage / _RECEIPT, json.dumps(receipt).encode())
            folder = self.root / f"{self.prefix}-{uuid.uuid4().hex}"
            ensure_directory(self.root)
            retry_share_io(stage.rename, folder, action="retain generated frames")
            _LOG.warning("Retained verified unpublished result at %s", folder)
            return True
        except OSError:
            _LOG.exception("Could not retain unpublished result from %s", stage)
            return False

    def find(self) -> tuple[Path, list[str], dict] | None:
        for folder in self.root.glob(self.prefix + "-*"):
            check_cancelled()
            try:
                payload = json.loads(retry_share_io((folder / _RECEIPT).read_bytes))
                hashes = payload["hashes"]
                if (payload["id"] != self.prefix or not isinstance(payload["metadata"], dict)
                        or not isinstance(hashes, list) or len(hashes) != len(self.names)):
                    raise ValueError("Invalid pending receipt")
                for name, digest in zip(self.names, hashes):
                    check_cancelled()
                    if file_sha256(folder / name) != digest:
                        raise ValueError("Damaged pending frame")
                return folder, hashes, payload["metadata"]
            except (FileNotFoundError, KeyError, TypeError, ValueError):
                _LOG.warning("Discarding incomplete pending result at %s", folder, exc_info=True)
                cleanup(folder, tree=True)
        return None
