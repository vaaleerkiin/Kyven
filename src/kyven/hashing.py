"""Shared bounded-memory hashing helpers."""

from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

from kyven.atomic_io import IncompleteTransfer, check_cancelled, native_path, retry_share_io

if os.name == "nt":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class _FileBasicInfo(ctypes.Structure):
        _fields_ = [
            ("creation", ctypes.c_longlong),
            ("access", ctypes.c_longlong),
            ("write", ctypes.c_longlong),
            ("change", ctypes.c_longlong),
            ("attributes", wintypes.DWORD),
        ]

_cache_lock = threading.RLock()
_FileVersion = tuple[int, int, int, int, int]
_file_cache: dict[str, tuple[_FileVersion, str]] = {}


def file_version(path: Path) -> _FileVersion | None:
    return retry_share_io(_file_version, path, action="read file identity")


def _file_version(path: Path) -> _FileVersion | None:
    """Include file identity and metadata change time even when a writer preserves mtime."""
    if os.name == "nt":
        # Path.stat().st_ctime can be creation time on Windows. Query ChangeTime
        # from the same open handle as the file ID, size and last-write time.
        with native_path(path).open("rb") as stream:
            stat = os.fstat(stream.fileno())
            info = _FileBasicInfo()
            handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
            if not ctypes.windll.kernel32.GetFileInformationByHandleEx(
                handle, 0, ctypes.byref(info), ctypes.sizeof(info),
            ) or not info.change:
                return None
            changed = info.change
    else:
        stat = path.stat()
        changed = stat.st_ctime_ns
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, changed


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    return retry_share_io(_hash, path, chunk_size, action="read SHA-256")


def _hash(path: Path, chunk_size: int) -> str:
    digest = hashlib.sha256()
    with native_path(path).open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        received = 0
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            check_cancelled()
            digest.update(chunk)
            received += len(chunk)
        if received != size:
            raise IncompleteTransfer(f"Read {received} of {size} bytes from {path}")
    return digest.hexdigest()


def cached_file_sha256(path: Path) -> str:
    """Reuse a digest only when the filesystem supplies a matching file version."""

    resolved = retry_share_io(path.resolve)
    key = str(resolved)
    version = file_version(resolved)
    if version is None:
        return file_sha256(resolved)
    with _cache_lock:
        cached = _file_cache.get(key)
    if cached is not None and cached[0] == version:
        return cached[1]
    digest = file_sha256(resolved)
    if file_version(resolved) != version:
        raise OSError(f"File changed while hashing: {resolved}")
    with _cache_lock:
        if key not in _file_cache and len(_file_cache) >= 4096:
            _file_cache.pop(next(iter(_file_cache)))
        _file_cache[key] = (version, digest)
    return digest
