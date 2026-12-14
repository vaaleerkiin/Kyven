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
    with native_path(path).open("rb") as stream:
        return _handle_version(stream)


def _handle_version(stream) -> _FileVersion | None:
    stat = os.fstat(stream.fileno())
    if not stat.st_ino:
        return None
    changed = stat.st_ctime_ns
    if os.name == "nt":
        # Windows st_ctime can be creation time. Use ChangeTime from the same handle.
        info = _FileBasicInfo()
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno()))
        if not ctypes.windll.kernel32.GetFileInformationByHandleEx(
            handle, 0, ctypes.byref(info), ctypes.sizeof(info),
        ) or not info.change:
            return None
        changed = info.change
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, changed


def file_sha256(path: Path, chunk_size: int = 1024 * 1024, *, remember: bool = False) -> str:
    return retry_share_io(_hash, path, chunk_size, remember, action="read SHA-256")


def _hash(path: Path, chunk_size: int, remember: bool) -> str:
    digest = hashlib.sha256()
    with native_path(path).open("rb") as stream:
        version = _handle_version(stream) if remember else None
        size = version[2] if version else os.fstat(stream.fileno()).st_size
        received = 0
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            check_cancelled()
            digest.update(chunk)
            received += len(chunk)
        if received != size:
            raise IncompleteTransfer(f"Read {received} of {size} bytes from {path}")
        if version is not None:
            if _handle_version(stream) != version:
                raise IncompleteTransfer(f"File changed while verifying: {path}")
            _remember(str(path.absolute()), version, digest.hexdigest())
    return digest.hexdigest()


def cached_file_sha256(path: Path) -> str:
    """Reuse a digest only when the filesystem supplies a matching file version."""

    # The handle identifies the actual file even through an alias. Resolving each
    # path first would incur a separate SMB lookup on every cache hit.
    key = str(path.absolute())
    version = file_version(path)
    if version is None:
        return file_sha256(path)
    with _cache_lock:
        cached = _file_cache.get(key)
    if cached is not None and cached[0] == version:
        return cached[1]
    digest = file_sha256(path)
    if file_version(path) != version:
        raise OSError(f"File changed while hashing: {path}")
    _remember(key, version, digest)
    return digest


def _remember(key: str, version: _FileVersion, digest: str) -> None:
    with _cache_lock:
        if key not in _file_cache and len(_file_cache) >= 4096:
            _file_cache.pop(next(iter(_file_cache)))
        _file_cache[key] = (version, digest)


def verified_version(path: Path, digest: str) -> _FileVersion | None:
    """Only return an identity observed while reading these exact bytes."""
    with _cache_lock:
        entry = _file_cache.get(str(path.absolute()))
    return entry[0] if entry is not None and entry[1] == digest else None


def remember_verified(path: Path, version: _FileVersion, digest: str) -> None:
    """Restore a matching verified input receipt. Later reads still check the file handle."""
    _remember(str(path.absolute()), version, digest)
