"""Cache layout and publication shared with lightweight host adapters."""
from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

from kyven.atomic_io import replace_with_retry, retry_share_io
from kyven.hashing import cached_file_sha256, file_sha256

WAITING_FOR_READ = "Waiting for Nuke to release the cached frame: "


def work_root(output: Path) -> Path:
    for parent in output.parents:
        if parent.name == "_kyven_work":
            return parent
    return output.parent / "_kyven_work"


def scratch_root(output: Path) -> Path:
    """Place temporary render files inside the selected cache, even on a share."""
    root = work_root(output)
    root.mkdir(parents=True, exist_ok=True)
    return root


def manifest_path(output: Path) -> Path:
    return work_root(output) / "manifests" / f"{output.name}.kyven.json"



def revision_path(output: Path, cache_key: str) -> Path:
    identity = hashlib.sha256((str(output.resolve()) + "\0" + cache_key).encode()).hexdigest()
    return work_root(output) / "manifests" / "revisions" / (identity + ".json")


def copy_if_changed(source: Path, target: Path) -> bool:
    """Publish bytes only when different; preserve durable staging results."""
    if target.is_file() and cached_file_sha256(source) == cached_file_sha256(target):
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".publish-", suffix=target.suffix, dir=target.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        shutil.copyfile(source, temporary)
        replace_with_retry(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def publish_cached_output(source: Path, target: Path) -> None:
    """Copy an accepted result and remap its manifest without moving private data."""
    origin = manifest_path(source)
    if not origin.is_file():
        origin = source.with_suffix(source.suffix + ".kyven.json")
    if not origin.is_file():
        copy_if_changed(source, target)
        return
    payload = json.loads(origin.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("Invalid cache manifest")
    artifacts = payload.get("artifacts", {})
    if not isinstance(artifacts, dict):
        raise TypeError("Invalid cache artifact index")
    record = artifacts.pop(str(source.resolve()), None)
    if record is not None:
        if not isinstance(record, dict) or record.get("sha256") != cached_file_sha256(source):
            raise ValueError("Result does not match its cache manifest")
        artifacts[str(target.resolve())] = record
        # The normal DLSS paths share a work root; support external staging too.
        digest = record["sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("Invalid artifact digest")
        artifact = work_root(target) / "artifacts" / digest[:2] / (digest + target.suffix)
        copy_if_changed(source, artifact)
    copy_if_changed(source, target)
    destination = manifest_path(target)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if destination.is_file() and destination.read_bytes() == encoded:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".manifest-", dir=destination.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        temporary.write_bytes(encoded)
        replace_with_retry(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def _publication_lock(root: Path, check_cancelled):
    """Serialize writers sharing a version, including writers on another SMB client."""
    with (root / "publish.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            def acquire():
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            def acquire():
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            if check_cancelled is not None:
                check_cancelled()
            try:
                acquire()
                break
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES):
                    raise
                time.sleep(0.1)
        yield  # Closing the descriptor releases the lock, also after a process exit.


def publish_files(copies: list[tuple[Path, Path]], *, check_cancelled=None, checksums=None, on_locked=None) -> None:
    """Stage the whole revision and roll back earlier replacements on a write failure."""
    if not copies:
        return
    if len(copies) == 1 and not checksums and on_locked is None:
        copy_atomic(*copies[0])
        return
    with ExitStack() as cleanup:
        root = scratch_root(copies[0][1])
        cleanup.enter_context(_publication_lock(root, check_cancelled))
        folders: dict[Path, Path] = {}
        staged = []
        for index, (source, target) in enumerate(copies):
            if check_cancelled is not None:
                check_cancelled()
            parent = target.parent
            if parent not in folders:
                parent.mkdir(parents=True, exist_ok=True)
                folders[parent] = Path(cleanup.enter_context(
                    tempfile.TemporaryDirectory(prefix=".publish-", dir=scratch_root(target))
                ))
            folder = folders[parent]
            incoming = folder / f"{index}.new"
            retry_share_io(shutil.copyfile, source, incoming)
            if checksums and source in checksums and retry_share_io(file_sha256, incoming) != checksums[source]:
                raise OSError(f"Checksum mismatch while publishing {target}")
            backup = None
            if target.is_file():
                backup = folder / f"{index}.old"
                try:
                    os.link(target, backup)
                except OSError:
                    shutil.copy2(target, backup)
            staged.append((incoming, target, backup))
        applied = []
        try:
            if check_cancelled is not None:
                check_cancelled()
            for incoming, target, backup in staged:
                try:
                    replace_with_retry(incoming, target)
                except PermissionError:
                    if on_locked is None:
                        raise
                    on_locked(target)
                    replace_with_retry(incoming, target, attempts=100)
                applied.append((target, backup))
        except BaseException:
            for target, backup in reversed(applied):
                if backup is None:
                    target.unlink(missing_ok=True)
                else:
                    replace_with_retry(backup, target)
            raise


def copy_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".cache-", suffix=destination.suffix,
                                       dir=destination.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        shutil.copyfile(source, temporary)
        replace_with_retry(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
