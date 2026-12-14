"""Read Windows file identities and ChangeTime for an input folder in one scan."""
from __future__ import annotations

import ctypes
import struct
from ctypes import wintypes
from pathlib import Path

from kyven.atomic_io import check_cancelled, native_path

_kernel = ctypes.WinDLL("kernel32", use_last_error=True)
_open = _kernel.CreateFileW
_open.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                  wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
_open.restype = wintypes.HANDLE
_read = _kernel.GetFileInformationByHandleEx
_read.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
_read.restype = wintypes.BOOL
_close = _kernel.CloseHandle
_close.argtypes = [wintypes.HANDLE]
_close.restype = wintypes.BOOL

# FILE_ID_BOTH_DIR_INFO through FileId. Skip FileIndex, creation/access times,
# allocation size, extended attributes and the short-name fields.
_HEADER = struct.Struct("<I20xqqq8xII32xQ")
_FILETIME_EPOCH = 116444736000000000
_FILE_ID_BOTH_DIRECTORY_INFO = 10
_ERROR_NO_MORE_FILES = 18


def directory_versions(directory: Path) -> dict[Path, tuple | None]:
    path = native_path(directory)
    volume = path.stat().st_dev
    # FILE_LIST_DIRECTORY, share read/write/delete, OPEN_EXISTING, BACKUP_SEMANTICS
    handle = _open(str(path), 1, 7, None, 3, 0x02000000, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    entries = {}
    try:
        buffer = ctypes.create_string_buffer(64 * 1024)
        while True:
            check_cancelled()
            if not _read(handle, _FILE_ID_BOTH_DIRECTORY_INFO, buffer, len(buffer)):
                error = ctypes.get_last_error()
                if error == _ERROR_NO_MORE_FILES:
                    return entries
                raise ctypes.WinError(error)
            offset = 0
            while True:
                following, write, change, size, flags, length, identity = _HEADER.unpack_from(buffer, offset)
                start = offset + _HEADER.size
                end = start + length
                if (not length or length % 2 or end > len(buffer)
                        or (following and (offset + following < end
                                           or offset + following + _HEADER.size > len(buffer)))):
                    raise ValueError("Invalid Windows directory record")
                name = buffer[start:end].decode("utf-16-le", "surrogatepass")
                if name not in (".", ".."):
                    version = None
                    # Directories and reparse points must not authenticate regular files.
                    if volume and identity and write and change and size > 0 and not flags & 0x410:
                        version = (volume, identity, size, (write - _FILETIME_EPOCH) * 100, change)
                    entries[directory / name] = version
                if not following:
                    break
                offset += following
    finally:
        _close(handle)
