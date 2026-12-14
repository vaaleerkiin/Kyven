"""Lightweight shared input inventory; one SQLite database per cache work root."""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TypeVar

from kyven.atomic_io import (
    RetryableIOError,
    ensure_directory,
    file_exists,
    is_windows_share,
    replace_with_retry,
    retry_share_io,
)
from kyven.cache_layout import work_root

_active: ContextVar[dict | None] = ContextVar("input_index_connections", default=None)
_lock = threading.RLock()
_Result = TypeVar("_Result")


@contextmanager
def batch() -> Iterator[None]:
    connections: dict[Path, sqlite3.Connection] = {}
    token = _active.set(connections)
    try:
        yield
    finally:
        _active.reset(token)
        for connection in connections.values():
            connection.close()


@contextmanager
def _connection(path: Path, create: bool = False) -> Iterator[sqlite3.Connection | None]:
    database = work_root(path) / "inputs.sqlite3"
    connections = _active.get()
    existing = connections.get(database) if connections is not None else None
    if existing is not None:
        yield existing
        return
    if not create and not file_exists(database):
        yield None
        return
    ensure_directory(database.parent)
    connection = sqlite3.connect(database, timeout=10)
    try:
        # WAL needs shared memory on a single machine. Multiple Nuke hosts can open a shot over SMB.
        connection.execute("PRAGMA journal_mode=DELETE" if is_windows_share(database) else "PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("CREATE TABLE IF NOT EXISTS inputs (path TEXT PRIMARY KEY, record TEXT NOT NULL)")
        if connections is not None:
            connections[database] = connection
        yield connection
    finally:
        if connections is None or connections.get(database) is not connection:
            connection.close()


def _close(path: Path) -> Path:
    database = work_root(path) / "inputs.sqlite3"
    connections = _active.get()
    if connections is not None:
        connection = connections.pop(database, None)
        if connection is not None:
            connection.close()
    return database


def _recover(path: Path) -> None:
    """Quarantine corrupt disposable indexes, never media or a merely disconnected DB."""
    database = _close(path)
    backup = database.with_name(f"{database.name}.corrupt-{uuid.uuid4().hex}")
    # Never treat busy/locked databases as corruption. On Windows an index held by
    # another process cannot be moved; surface that failure rather than delete it.
    for suffix in ("", "-wal", "-shm"):
        source = database.with_name(database.name + suffix)
        if file_exists(source):
            replace_with_retry(source, backup.with_name(backup.name + suffix))


def _run(path: Path, action: str, operation: Callable[[], _Result]) -> _Result:
    def attempt() -> _Result:
        try:
            return operation()
        except sqlite3.OperationalError as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 0xff
            # SQLite hides the Windows code. Only retry actual IOERR on a share.
            # Busy/locked already have SQLite's timeout. Never quarantine either.
            if (code != 10 and str(exc) != "disk I/O error") or not is_windows_share(path):
                raise
            _close(path)
            raise RetryableIOError(str(exc)) from exc
    with _lock:
        try:
            return retry_share_io(attempt, action=f"input index {action}", path=work_root(path) / "inputs.sqlite3")
        except sqlite3.DatabaseError as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 0xff
            corrupt = code in {11, 26}  # SQLITE_CORRUPT / SQLITE_NOTADB, including extended codes.
            # sqlite_errorcode is exposed by Python 3.11+, while Kyven also supports 3.10.
            if not corrupt and str(exc) not in {
                "file is not a database", "database disk image is malformed",
                "file is encrypted or is not a database",
            }:
                raise
            _recover(path)
            return operation()


def read(path: Path) -> dict | None:
    def operation():
        with _connection(path) as connection:
            if connection is None:
                return None
            row = connection.execute("SELECT record FROM inputs WHERE path=?", (str(path.resolve()),)).fetchone()
            return json.loads(row[0]) if row else None
    return _run(path, "read", operation)


def _groups(paths) -> Iterator[list[Path]]:
    groups: dict[Path, list[Path]] = {}
    for path in paths:
        groups.setdefault(work_root(path), []).append(path)
    yield from groups.values()


def _keys(paths: list[Path]) -> dict[Path, str]:
    # Resolve a mapped drive / UNC alias once per directory. Input writers
    # create regular files with the exact frame names from their patterns.
    parents = {p: retry_share_io(p.resolve) for p in {path.parent for path in paths}}
    return {path: str(parents[path.parent] / path.name) for path in paths}


def read_many(paths: list[Path]) -> dict[Path, dict]:
    """Read a range in bounded queries without holding SQLite locks while hashing media."""
    def select(connection, keys, rows):
        placeholders = ",".join("?" for _ in keys)
        query = f"SELECT path, record FROM inputs WHERE path IN ({placeholders})"
        for key, data in connection.execute(query, tuple(keys)):
            try:
                rows[keys[key]] = json.loads(data)
            except (TypeError, ValueError):
                continue  # One malformed receipt only invalidates that frame.

    records = {}
    for group in _groups(paths):
        def operation(group=group):
            rows = {}
            with _connection(group[0]) as connection:
                if connection is None:
                    return rows
                for start in range(0, len(group), 256):
                    keys = {str(path.absolute()): path for path in group[start:start + 256]}
                    select(connection, keys, rows)
                    # Most Nuke paths are already canonical. Resolve aliases on a miss only.
                    missing = [p for p in keys.values() if p not in rows]
                    aliases = {key: p for p, key in _keys(missing).items() if key not in keys}
                    if aliases:
                        select(connection, aliases, rows)
                    aliases = {str(retry_share_io(p.resolve)): p for p in missing if p not in rows}
                    if aliases:
                        select(connection, aliases, rows)
            return rows
        records.update(_run(group[0], "read", operation))
    return records


def write_many(records: dict[Path, dict], *, previous: dict[Path, dict] | None = None) -> None:
    """One rollback journal and commit per root for a batch of verified frames."""
    for group in _groups(records):
        keys = _keys(group) if len(group) > 1 else {group[0]: str(retry_share_io(group[0].resolve))}
        rows = []
        for path, key in keys.items():
            record = json.dumps(records[path], sort_keys=True)
            if previous is None:
                rows.append((key, record))
            else:
                # Never clobber another client's refresh while adding identity
                # stamps to old receipts after successful byte verification.
                rows.append((record, key, json.dumps(previous[path], sort_keys=True)))

        def operation(path=group[0], rows=rows):
            with _connection(path, create=True) as connection, connection:
                if previous is None:
                    connection.executemany("INSERT OR REPLACE INTO inputs VALUES (?, ?)", rows)
                else:
                    connection.executemany("UPDATE inputs SET record=? WHERE path=? AND record=?", rows)
        _run(group[0], "write", operation)


def write(path: Path, record: dict) -> None:
    write_many({path: record})


def forget(path: Path) -> None:
    forget_many([path])


def forget_many(paths: list[Path]) -> None:
    """Invalidate interrupted refreshes in one transaction per root."""
    for group in _groups(paths):
        keys = ([(str(retry_share_io(group[0].resolve)),)] if len(group) == 1
                else [(key,) for key in _keys(group).values()])

        def operation(path=group[0], keys=keys):
            with _connection(path) as connection:
                if connection is not None:
                    with connection:
                        connection.executemany("DELETE FROM inputs WHERE path=?", keys)
        _run(group[0], "forget", operation)
