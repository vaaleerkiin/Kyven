"""Bounded, cancellable retries for repeatable cache I/O. No host dependencies."""
from __future__ import annotations

import ctypes
import errno
import hashlib
import logging
import os
import shutil
import stat
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TypeVar

_LOG = logging.getLogger(__name__)
_T = TypeVar("_T")
# A disconnected mapping, lost session, timeout or transport failure. A bad share name,
# invalid path, failed authentication and insufficient space need user intervention.
_NETWORK = {53, 54, 59, 64, 121, 1201, 1222, 1225, 1229, 1231, 1232, 1236, 1237, 2250}
_TRANSPORT = {errno.ENETDOWN, errno.ENETUNREACH, errno.ECONNABORTED, errno.ECONNRESET,
              errno.ETIMEDOUT, errno.EHOSTUNREACH}
_ATTEMPTS = 6
_check: ContextVar[Callable[[], None] | None] = ContextVar("cache_cancel", default=None)
_progress: ContextVar[Callable[[str], None] | None] = ContextVar("cache_progress", default=None)


def native_path(path: Path) -> Path:
    """Long Win32 paths for I/O only. Keep Nuke knobs, keys and manifests unchanged."""
    if os.name != "nt" or len(str(path)) < 248 or not path.is_absolute():
        return path
    value = os.path.normpath(path)
    if value.startswith(("\\\\?\\", "\\\\.\\")):
        return path
    if value.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + value[2:])
    return Path("\\\\?\\" + value)


def is_windows_share(path: Path) -> bool:
    drive = path.drive.upper()
    if drive.startswith("\\\\?\\UNC\\") or (
        drive.startswith("\\\\") and not drive.startswith(("\\\\?\\", "\\\\.\\"))
    ):
        return True
    return bool(os.name == "nt" and path.anchor
                and ctypes.windll.kernel32.GetDriveTypeW(path.anchor) == 4)


@contextmanager
def io_context(*, check_cancelled: Callable[[], None] | None = None,
               progress: Callable[[str], None] | None = None) -> Iterator[None]:
    """Bind callbacks to this invocation, including deep hashing and manifest operations."""
    cancel = _check.set(check_cancelled)
    report = _progress.set(progress or _progress.get())
    try:
        yield
    finally:
        _check.reset(cancel)
        _progress.reset(report)


def check_cancelled() -> None:
    check = _check.get()
    if check is not None:
        check()


def parallel_files(path: Path, function: Callable, items: list) -> Iterator:
    """Bound independent SMB I/O. Only propagate cancellation and retry reporting."""
    if len(items) < 2 or not is_windows_share(path):
        for item in items:
            check_cancelled()
            yield function(item)
        return
    cancel, report = _check.get(), _progress.get()

    def run(item):
        with io_context(check_cancelled=cancel, progress=report):
            check_cancelled()
            return function(item)

    with ThreadPoolExecutor(max_workers=4, thread_name_prefix="kyven-transfer") as pool:
        for index in range(0, len(items), 4):
            check_cancelled()
            futures = [pool.submit(run, item) for item in items[index:index + 4]]
            wait(futures)
            # Report all successful siblings before stopping on the first failure.
            for future in futures:
                if future.exception() is None:
                    yield future.result()
            for future in futures:
                if future.exception() is not None:
                    future.result()


def _wait(delay: float) -> None:
    if _check.get() is None:
        time.sleep(delay)
        return
    while delay > 0:
        check_cancelled()
        interval = min(0.05, delay)
        time.sleep(interval)
        delay -= interval
    check_cancelled()


def transient_error(exc: OSError) -> bool:
    code = getattr(exc, "winerror", None)
    return code in _NETWORK if code is not None else exc.errno in _TRANSPORT


def error_detail(exc: OSError) -> str:
    return getattr(exc, "cache_detail", str(exc))


class RetryableIOError(OSError):
    """A positive transient failure signal from a library without a Windows code."""


class IncompleteTransfer(RetryableIOError):
    """The read-back of a private transfer differs from the original."""


def retry_share_io(operation: Callable[..., _T], *args, action: str | None = None,
                   path: Path | str | None = None, attempts: int = _ATTEMPTS,
                   lock_error: Callable[[OSError], bool] | None = None,
                   on_locked: Callable[[], None] | None = None, **kwargs) -> _T:
    """Retry one idempotent operation, never an inference or an entire transaction."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    name = action or getattr(operation, "__name__", "file operation")
    location = path or getattr(operation, "__self__", None) or (args[0] if args else "")
    history = []
    notified = False
    for attempt in range(1, attempts + 1):
        try:
            result = operation(*args, **kwargs)
        except OSError as exc:
            code = getattr(exc, "winerror", None)
            locked = code in (32, 33) or (lock_error is not None and lock_error(exc))
            retryable = locked or transient_error(exc) or isinstance(exc, RetryableIOError)
            # Do not multiply the budget of a lower-level operation that already failed.
            if hasattr(exc, "cache_detail"):
                raise
            if not retryable and isinstance(exc, (FileNotFoundError, FileExistsError)):
                raise
            reason = (f"WinError {code}" if code is not None
                      else f"errno {exc.errno}" if exc.errno is not None else str(exc))
            history.append(reason)
            limit = attempts if locked else min(attempts, _ATTEMPTS)
            detail = f"{name} {location} (attempt {attempt}, {', '.join(history)})"
            if not retryable or attempt >= limit:
                exc.cache_detail = f"{detail} — {exc}"
                _LOG.error("Cache I/O failed: %s", detail, exc_info=True)
                # Windows can map a broken connection (e.g. 53) to FileNotFoundError.
                # It must never be treated as an ordinary cache miss.
                if retryable and isinstance(exc, FileNotFoundError):
                    failure = RetryableIOError(exc.cache_detail)
                    failure.cache_detail = exc.cache_detail
                    failure.winerror = code
                    raise failure from exc
                raise
            delay = min(0.1, 0.02 * 2 ** (attempt - 1)) if locked else min(4., .25 * 2 ** (attempt - 1))
            msg = f"Retry {attempt}/{limit - 1} {name} {location} ({reason}, {delay:g}s)"
            if not locked or attempt == 1 or attempt % 25 == 0:
                _LOG.warning("%s; history=%s", msg, history, exc_info=True)
            progress = _progress.get()
            if locked and on_locked is not None:
                if not notified:
                    on_locked()
                    notified = True
            elif progress is not None:
                progress(msg)
            _wait(delay)
        else:
            if history:
                _LOG.warning("Recovered %s %s after %s", name, location, history)
            return result
    raise AssertionError("unreachable")


def ensure_directory(path: Path) -> None:
    retry_share_io(native_path(path).mkdir, parents=True, exist_ok=True, action="create directory", path=path)


def file_exists(path: Path) -> bool:
    # Path.is_file/exists may turn network errors into False on some Python versions.
    try:
        return stat.S_ISREG(retry_share_io(native_path(path).stat).st_mode)
    except FileNotFoundError:
        return False


def remove_file(path: Path) -> None:
    retry_share_io(native_path(path).unlink, missing_ok=True, action="remove file")


def cleanup(path: Path, *, tree: bool = False) -> bool:
    """Only for private scratch. Cleanup must never mask cancellation or a committed job."""
    try:
        with io_context():
            if tree:
                retry_share_io(shutil.rmtree, path, action="remove scratch", attempts=3)
            else:
                retry_share_io(native_path(path).unlink, missing_ok=True, action="remove temporary", attempts=3)
    except FileNotFoundError:
        pass
    except OSError as exc:
        _LOG.warning("Left temporary data at %s", path, exc_info=True)
        return not transient_error(exc)
    return True


def local_temp() -> Path:
    root = Path(tempfile.gettempdir())
    if is_windows_share(root):
        root = Path(os.environ["LOCALAPPDATA"]) / "Temp"
        if is_windows_share(root):
            raise OSError("A local temporary directory is required for SMB staging")
        ensure_directory(root)
    return root


@contextmanager
def temporary_directory(parent: Path, prefix: str) -> Iterator[Path]:
    """Use a stable, private name across a lost mkdir acknowledgement."""
    folder = parent / (prefix + uuid.uuid4().hex)
    ensure_directory(folder)
    try:
        yield folder
    finally:
        cleanup(folder, tree=True)


def _digest(path: Path, *, remember: bool = False) -> str:
    from kyven.hashing import file_sha256

    return file_sha256(path, remember=remember)


def verify(path: Path, expected: str, *, remember: bool = False) -> None:
    if _digest(path, remember=remember) != expected:
        raise IncompleteTransfer(f"Checksum mismatch for {path}")


def replace_with_retry(temporary: Path, output: Path, attempts: int = 20, *,
                       on_locked: Callable[[Path], None] | None = None,
                       expected: str | None = None) -> None:
    """A missing source after a lost reply is success only for the exact expected bytes."""
    if attempts < 1:
        raise ValueError("attempts must be positive")
    expected = expected or _digest(temporary)
    disconnected = False

    def replace() -> None:
        nonlocal disconnected
        if disconnected and not file_exists(temporary):
            return  # The same final read-back below is required for lost replies.
        try:
            os.replace(native_path(temporary), native_path(output))
        except OSError as exc:
            if transient_error(exc):
                disconnected = True
            raise

    try:
        retry_share_io(replace, action="replace", path=f"{temporary} -> {output}",
                       attempts=attempts, lock_error=lambda exc: isinstance(exc, PermissionError)
                       and getattr(exc, "winerror", None) in (None, 5) and file_exists(output),
                       on_locked=(lambda: on_locked(output)) if on_locked else None)
    except OSError:
        # Even the last attempt may have succeeded on the server.
        if not disconnected or file_exists(temporary):
            raise
    # Always read the final file. The next Cache Frames can reuse this exact
    # digest if the file ID, size, last write and change times still match.
    retry_share_io(verify, output, expected, remember=True, action="verify replacement")


def _flush(path: Path) -> None:
    if is_windows_share(path):
        with native_path(path).open("r+b") as stream:
            os.fsync(stream.fileno())


def copy_verified(source: Path, temporary: Path, expected: str | None = None, *,
                  attempts: int = _ATTEMPTS, allow_empty: bool = False) -> str:
    """Restart a short/interrupted copy from byte zero, reopening both files."""
    digest = expected or _digest(source)
    if not allow_empty and digest == hashlib.sha256(b"").hexdigest():
        raise OSError(f"Refusing to publish an empty file from {source}")

    def transfer() -> None:
        shutil.copyfile(native_path(source), native_path(temporary))
        _flush(temporary)
        verify(temporary, digest)

    retry_share_io(transfer, action="copy and verify", path=f"{source} -> {temporary}",
                   attempts=attempts)
    return digest


def sibling(path: Path) -> Path:
    return native_path(path.with_name(f".kyven-{uuid.uuid4().hex}.tmp"))


def write_atomic(path: Path, data: bytes) -> None:
    ensure_directory(path.parent)
    temporary = sibling(path)
    digest = hashlib.sha256(data).hexdigest()

    def write() -> None:
        temporary.write_bytes(data)
        _flush(temporary)
        verify(temporary, digest)

    try:
        retry_share_io(write, action="write and verify", path=temporary)
        replace_with_retry(temporary, path, expected=digest)
    except BaseException:
        cleanup(temporary)
        raise
