"""Cache layout and publication shared with lightweight host adapters."""
from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from kyven.atomic_io import (
    check_cancelled as check_io,
)
from kyven.atomic_io import (
    cleanup,
    copy_verified,
    ensure_directory,
    file_exists,
    io_context,
    is_windows_share,
    local_temp,
    native_path,
    parallel_files,
    remove_file,
    replace_with_retry,
    retry_share_io,
    sibling,
    temporary_directory,
    transient_error,
    write_atomic,
)
from kyven.hashing import cached_file_sha256, file_sha256

WAITING_FOR_READ = "Waiting for Nuke to release the cached frame: "
_LOG = logging.getLogger(__name__)


def work_root(output: Path) -> Path:
    for parent in output.parents:
        if parent.name == "_kyven_work":
            return parent
    return output.parent / "_kyven_work"


def scratch_root(output: Path) -> Path:
    """Only for disposable worker files. Published data always uses the selected volume."""
    root = work_root(output)
    if is_windows_share(root):
        root = local_temp() / "kyven-work" / hashlib.sha256(str(root).encode()).hexdigest()[:24]
    ensure_directory(root)
    return root


def manifest_path(output: Path) -> Path:
    return work_root(output) / "manifests" / f"{output.name}.kyven.json"


def revision_path(output: Path, cache_key: str) -> Path:
    identity = hashlib.sha256((str(retry_share_io(output.resolve)) + "\0" + cache_key).encode()).hexdigest()
    return work_root(output) / "manifests" / "revisions" / (identity + ".json")


def copy_if_changed(source: Path, target: Path) -> bool:
    """Publish bytes only when different, preserving durable staging results."""
    digest = file_sha256(source)
    if file_exists(target) and digest == file_sha256(target):
        return False
    copy_atomic(source, target, digest)
    return True


def publish_cached_output(source: Path, target: Path) -> None:
    """Copy an accepted result and remap its manifest without moving private data."""
    origin = manifest_path(source)
    if not file_exists(origin):
        origin = source.with_suffix(source.suffix + ".kyven.json")
    if not file_exists(origin):
        copy_if_changed(source, target)
        return
    payload = json.loads(retry_share_io(origin.read_text, encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("Invalid cache manifest")
    artifacts = payload.get("artifacts", {})
    if not isinstance(artifacts, dict):
        raise TypeError("Invalid cache artifact index")
    record = artifacts.pop(str(retry_share_io(source.resolve)), None)
    digest = file_sha256(source)
    if record is not None:
        if not isinstance(record, dict) or record.get("sha256") != digest:
            raise ValueError("Result does not match its cache manifest")
        artifacts[str(retry_share_io(target.resolve))] = record
        artifact = work_root(target) / "artifacts" / digest[:2] / (digest + target.suffix)
        copy_if_changed(source, artifact)
    destination = manifest_path(target)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if (file_exists(destination) and retry_share_io(destination.read_bytes) == encoded
            and file_exists(target) and file_sha256(target) == digest):
        return
    pending = scratch_root(target) / sibling(destination).name
    try:
        write_atomic(pending, encoded)
        publish_files([(source, target), (pending, destination)], checksums={source: digest})
    finally:
        cleanup(pending)


@contextmanager
def _publication_lock(root: Path) -> Iterator[None]:
    """Serialize writers across SMB clients. Reopen stale handles on acquisition failure."""
    path = root / "publish.lock"

    def acquire() -> BinaryIO:
        lock = native_path(path).open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return lock
        except BaseException:
            lock.close()
            raise

    lock = retry_share_io(acquire, action="lock publication", path=path, attempts=300,
                          lock_error=lambda exc: getattr(exc, "winerror", None) is None
                          and exc.errno in (errno.EAGAIN, errno.EACCES))
    try:
        yield
    finally:
        try:
            lock.close()
        except OSError:
            _LOG.warning("Could not close publication lock at %s", path, exc_info=True)


@dataclass
class _Change:
    incoming: Path
    target: Path
    digest: str
    backup: Path | None = None
    original: str | None = None
    committed: bool = False


def _backup(change: _Change, *, snapshot: bool = False) -> None:
    target = change.target
    if not file_exists(target):
        return
    change.original = cached_file_sha256(target) if snapshot else file_sha256(target)
    backup = sibling(target)
    change.backup = backup

    def link() -> bool:
        try:
            os.link(native_path(target), backup)
        except FileExistsError:
            # Acknowledgement lost. Never truncate what could be a hard link.
            if file_sha256(backup) != change.original:
                raise
        except OSError as exc:
            if transient_error(exc) or getattr(exc, "winerror", None) in (32, 33):
                raise
            return False  # Not every share allows hard links.
        return True

    if not retry_share_io(link, action="back up", path=target):
        # A previous link could have succeeded before the connection dropped.
        if file_exists(backup):
            if file_sha256(backup) != change.original:
                raise OSError(f"Could not verify backup of {target}")
        else:
            copy_verified(target, backup, change.original, allow_empty=True)


def _rollback(applied: list[_Change]) -> None:
    """Never let cancellation interrupt restoration, or delete an unrestored backup."""
    with io_context():
        for change in reversed(applied):
            try:
                if change.backup is None:
                    remove_file(change.target)
                else:
                    replace_with_retry(change.backup, change.target, expected=change.original)
            except OSError as exc:
                _LOG.exception("Rollback failed for %s. Retained backup %s", change.target, change.backup)
                change.backup = None
                if transient_error(exc):
                    # An offline share cannot be rolled back right now. Preserve
                    # remaining originals instead of spending a retry budget per frame.
                    for pending in applied:
                        if pending.backup:
                            _LOG.warning("Rollback backup for %s: %s", pending.target, pending.backup)
                            pending.backup = None
                    break
            else:
                change.backup = None


def _commit(staged: list[_Change], on_locked: Callable[[Path], None] | None, *,
            snapshot: bool = False) -> None:
    for change in staged:
        check_io()
        _backup(change, snapshot=snapshot)
    applied = []
    try:
        for change in staged:
            check_io()
            try:
                replace_with_retry(change.incoming, change.target, expected=change.digest,
                                   attempts=100 if on_locked else 20, on_locked=on_locked)
            except BaseException:
                # A failed verification can follow a successful server-side rename.
                with io_context():
                    try:
                        if not file_exists(change.incoming):
                            applied.append(change)
                    except OSError:
                        _LOG.exception("Unconfirmed rename of %s. Retaining %s",
                                       change.target, change.backup)
                        change.backup = None
                raise
            change.committed = True
            applied.append(change)
    except BaseException:
        _rollback(applied)
        raise


def publish_files(copies: list[tuple[Path, Path]], *,
                  check_cancelled: Callable[[], None] | None = None,
                  checksums: dict[Path, str] | None = None,
                  on_locked: Callable[[Path], None] | None = None) -> None:
    """Verify all sibling transfers first. Commit the manifest last under the writer lock."""
    if not copies:
        return
    root = work_root(copies[0][1])
    staged: list[_Change] = []
    # Inherit the job's progress reporter even when the caller provides its own check.
    with (io_context(check_cancelled=check_cancelled) if check_cancelled else nullcontext()):
        check_io()
        parents = set()
        try:
            for source, target in copies:
                check_io()
                if target.parent not in parents:
                    ensure_directory(target.parent)
                    parents.add(target.parent)
                digest = (checksums or {}).get(source) or file_sha256(source)
                change = _Change(sibling(target), target, digest)
                staged.append(change)
                copy_verified(source, change.incoming, digest)
            ensure_directory(root)
            with _publication_lock(root):
                _commit(staged, on_locked)
        finally:
            _discard(staged)


def _discard(staged: list[_Change]) -> None:
    # Bound cleanup even for a disconnected share with thousands of frames.
    for change in staged:
        if not change.committed and not cleanup(change.incoming):
            break
        if change.backup is not None and not cleanup(change.backup):
            break


class InputPublisher:
    """Publish distinct input files independently. Share the lock only during overlapping commits."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[Path, tuple[ExitStack, int]] = {}

    @contextmanager
    def _committing(self, root: Path) -> Iterator[None]:
        with self._guard:
            if root not in self._locks:
                stack = ExitStack()
                stack.enter_context(_publication_lock(root))
                self._locks[root] = stack, 0
            stack, count = self._locks[root]
            self._locks[root] = stack, count + 1
        try:
            yield
        finally:
            with self._guard:
                stack, count = self._locks[root]
                if count == 1:
                    del self._locks[root]
                    stack.close()
                else:
                    self._locks[root] = stack, count - 1

    def publish(self, source: Path, target: Path) -> str:
        """Caller prepares the destination directories once before starting workers."""
        if not is_windows_share(target):
            digest = file_sha256(source)
            copy_atomic(source, target, digest)
            return digest
        digest = file_sha256(source)
        if file_exists(target) and cached_file_sha256(target) == digest:
            return digest
        change = _Change(sibling(target), target, digest)
        try:
            copy_verified(source, change.incoming, digest)
            with self._committing(work_root(target)):
                _commit([change], None, snapshot=True)
            return digest
        finally:
            _discard([change])


def publish_inputs(sources: dict[Path, Path]) -> Iterator[tuple[Path, str]]:
    """Each input has its own receipt and rollback boundary."""
    groups: dict[Path, list[Path]] = {}
    publisher = InputPublisher()

    def publish(target):
        return target, publisher.publish(sources[target], target)

    for target in sources:
        groups.setdefault(work_root(target), []).append(target)
    for root, targets in groups.items():
        if is_windows_share(root):
            for directory in {root, *(target.parent for target in targets)}:
                ensure_directory(directory)
        yield from parallel_files(root, publish, targets)


def copy_atomic(source: Path, destination: Path, expected: str | None = None) -> None:
    if is_windows_share(destination) and file_exists(destination):
        publish_files([(source, destination)], checksums={source: expected} if expected else None)
        return
    ensure_directory(destination.parent)
    temporary = sibling(destination)
    try:
        digest = copy_verified(source, temporary, expected)
        check_io()
        replace_with_retry(temporary, destination, expected=digest)
    except BaseException:
        cleanup(temporary)
        raise


@contextmanager
def local_input(path: Path, expected: str | None = None) -> Iterator[Path]:
    """Isolate native image libraries which often swallow the underlying WinError."""
    if not is_windows_share(path):
        yield path
        return
    with temporary_directory(local_temp(), ".kyven-read-") as work:
        source = work / path.name
        copy_verified(path, source, expected)
        yield source


@contextmanager
def encoded_output(path: Path) -> Iterator[Path]:
    """Preserve the codec suffix, then commit only a completed encoding."""
    remote = is_windows_share(path)
    parent = local_temp() if remote else path.parent
    ensure_directory(parent)
    temporary = parent / (sibling(path).stem + path.suffix)
    try:
        yield temporary
        if not retry_share_io(temporary.stat).st_size:
            raise OSError(f"Encoder returned an empty file for {path}")
        if remote:
            copy_atomic(temporary, path)
        else:
            replace_with_retry(temporary, path)
    finally:
        cleanup(temporary)
