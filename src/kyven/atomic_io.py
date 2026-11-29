"""Atomic filesystem operations resilient to short-lived Windows host locks."""

from __future__ import annotations

import os
import time
from pathlib import Path


def replace_with_retry(temporary: Path, output: Path, attempts: int = 20) -> None:
    """Retry an atomic replacement while preserving the old file on failure."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    for attempt in range(attempts):
        try:
            os.replace(temporary, output)
            return
        except PermissionError:
            if attempt + 1 == attempts:
                raise
            time.sleep(min(0.02 + attempt * 0.002, 0.1))
