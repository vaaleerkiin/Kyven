"""Run SMB calls on an I/O thread. Nuke, Qt and progress tasks stay on the host thread."""
from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from pathlib import Path
from queue import SimpleQueue
from typing import TypeVar

from kyven import input_index
from kyven.atomic_io import (
    ensure_directory,
    io_context,
    is_windows_share,
    native_path,
    retry_share_io,
)

_T = TypeVar("_T")
_active: ContextVar[tuple | None] = ContextVar("nuke_cache_io", default=None)


class Cancelled(RuntimeError):
    pass


@contextmanager
def session(report: Callable[[str], None], cancelled: Callable[[], bool]) -> Iterator[None]:
    """Reuse one worker for the range. The worker never calls into Nuke."""
    # SQLite connections must be opened, used and closed on the same thread.
    batch = ExitStack()
    started = threading.Event()

    def initialize() -> None:
        batch.enter_context(input_index.batch())
        started.set()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="kyven-cache", initializer=initialize) as pool:
        token = _active.set((pool, report, cancelled))
        try:
            yield
        finally:
            _active.reset(token)
            if started.is_set():
                closing = pool.submit(batch.close)
                while not closing.done():
                    wait((closing,), timeout=.04)
                    if not closing.done():
                        _events()
                closing.result()


def _events() -> None:
    try:
        from PySide6.QtCore import QCoreApplication
    except ImportError:
        try:
            from PySide2.QtCore import QCoreApplication
        except ImportError:
            return
    QCoreApplication.processEvents()


def report_retry(message: str) -> None:
    active = _active.get()
    if active is not None:
        active[1](message)


def run(path: Path, function: Callable[..., _T], /, *args, **kwargs) -> _T:
    """Wait cooperatively for filesystem work, including Windows' own blocking calls."""
    if not is_windows_share(path) or threading.current_thread() is not threading.main_thread():
        return function(*args, **kwargs)
    active = _active.get()
    if active is None:
        if not getattr(sys.modules.get("nuke"), "GUI", False):
            return function(*args, **kwargs)
        task = None

        def report(msg: str) -> None:
            nonlocal task
            if task is None:
                task = sys.modules["nuke"].ProgressTask("Kyven Cache")
            task.setMessage(msg)

        with session(report, lambda: task is not None and task.isCancelled()):
            return run(path, function, *args, **kwargs)
    return submit(path, function, *args, **kwargs)()


def submit(path: Path, function: Callable[..., _T], /, *args, **kwargs) -> Callable[[], _T]:
    """Return a join function. The caller must join before deleting its scratch files."""
    active = _active.get()
    if active is None or not is_windows_share(path):
        result = function(*args, **kwargs)
        return lambda: result
    pool, report, cancelled = active
    stop = threading.Event()
    messages: SimpleQueue[str] = SimpleQueue()

    def check() -> None:
        if stop.is_set():
            raise Cancelled("Cache operation cancelled")

    def execute():
        with io_context(check_cancelled=check, progress=messages.put):
            return function(*args, **kwargs)

    future = pool.submit(execute)

    def join():
        try:
            while True:
                wait((future,), timeout=.04)
                if not future.done():
                    _events()
                    if cancelled():
                        stop.set()
                while not messages.empty():
                    report(messages.get())
                if future.done():
                    return future.result()
        finally:
            # A node or progress dialog may disappear while a batch is uploading.
            # The worker must release the stage before its caller can clean it up.
            if not future.done():
                stop.set()
                wait((future,))

    return join


def entries(directory: Path) -> list[Path]:
    """Read directory names in one pass, without per-child network stat calls."""
    def scan():
        with os.scandir(native_path(directory)) as children:
            return [directory / child.name for child in children]
    try:
        return run(directory, retry_share_io, scan, action="list cache directory", path=directory)
    except FileNotFoundError:
        return []


def mkdir(path: Path) -> None:
    run(path, ensure_directory, path)


def resolve(path: Path) -> Path:
    return run(path, retry_share_io, path.resolve)
