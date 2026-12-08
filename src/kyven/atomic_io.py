"""Atomic filesystem operations resilient to short-lived Windows host locks."""

from __future__ import annotations

import ctypes
import os
import time
from pathlib import Path


def is_windows_share(path: Path) -> bool:
    if os.name != "nt":
        return False
    if path.drive.startswith("\\\\") and not path.drive.startswith("\\\\?\\"):
        return True
    return ctypes.windll.kernel32.GetDriveTypeW(path.anchor) == 4  # DRIVE_REMOTE, including mapped drives


def retry_share_io(operation, *args, **kwargs):
    """Retry operations that are safe to repeat after a lost SMB response."""
    for attempt in range(3):
        try:
            return operation(*args, **kwargs)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 59 or attempt == 2:
                raise
            time.sleep(0.25 * (attempt + 1))


def replace_with_retry(temporary: Path, output: Path, attempts: int = 20) -> None:
    """Retry an atomic replacement while preserving the old file on failure."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    disconnected = False
    for attempt in range(attempts):
        try:
            os.replace(temporary, output)
            return
        except FileNotFoundError:
            if disconnected and not temporary.exists() and output.is_file():
                return  # The share completed the rename before the connection dropped.
            raise
        except OSError as exc:
            if getattr(exc, "winerror", None) == 59:
                disconnected = True
            elif not isinstance(exc, PermissionError):
                raise
            if attempt + 1 == attempts:
                raise
            time.sleep(min(0.02 + attempt * 0.002, 0.1))
