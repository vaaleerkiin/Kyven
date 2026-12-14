"""Verify streamed installation files before publishing them."""
from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path

from kyven.atomic_io import replace_with_retry
from kyven.errors import ErrorCode, KyvenError


def check_cancelled(cancelled):
    if cancelled and cancelled():
        raise KyvenError(ErrorCode.CANCELLED, "LTX installation cancelled.")


def store_verified(response, destination, size, digest, cancelled, progress, *, replace=False):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".ltx-", delete=False) as output:
            temporary = Path(output.name)
            sha = hashlib.sha256()
            done = 0
            while chunk := response.read(4 * 1024**2):
                check_cancelled(cancelled)
                done += len(chunk)
                if done > size:
                    raise KyvenError(ErrorCode.MODEL_NOT_FOUND, f"Oversize response for {destination.name}.")
                sha.update(chunk)
                output.write(chunk)
                progress(done)
        if done != size or sha.hexdigest() != digest:
            raise KyvenError(ErrorCode.MODEL_NOT_FOUND, f"Size or SHA-256 mismatch for {destination.name}.")
        check_cancelled(cancelled)
        if replace:
            replace_with_retry(temporary, destination, expected=digest)
        else:
            try:
                if os.name == "nt":
                    temporary.rename(destination)
                else:
                    os.link(temporary, destination)
            except FileExistsError:
                pass  # The linker verifies the file that won the race.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
