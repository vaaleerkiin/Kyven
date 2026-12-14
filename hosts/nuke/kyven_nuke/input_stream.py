"""Transfer closed Nuke inputs as they arrive. Only the host thread touches Nuke."""
from __future__ import annotations

import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from queue import SimpleQueue

from kyven import input_index
from kyven.atomic_io import cleanup, io_context
from kyven.cache_layout import InputPublisher
from kyven_nuke import cache_io, input_cache


def _record(receipts):
    # Finish a bounded transaction even when the artist cancels during a rename.
    with io_context():
        input_index.write_many(receipts)


class InputStream:
    def __init__(self, path, workers, stopped, update):
        self.path = path
        self.workers = workers
        self.stopped = stopped
        self.update = update
        self.publisher = InputPublisher()
        self.abort = threading.Event()
        self.messages = SimpleQueue()
        self.pending = set()
        self.failure = None
        self.receipts = {}
        self.join_index = None
        self.saved = 0
        self.last_flush = time.monotonic()
        self.pool = None

    @contextmanager
    def running(self):
        if self.workers:
            self.pool = ThreadPoolExecutor(self.workers, thread_name_prefix="kyven-input")
        try:
            yield self
        finally:
            try:
                # Keep every success, even when a sibling or the native writer failed.
                while self.pending:
                    self._poll(block=True)
            finally:
                if self.pool:
                    self.pool.shutdown()
                try:
                    self._collect()
                finally:
                    self._flush(final=True)
            self._raise_failure()

    def _raise_failure(self):
        if self.failure is not None:
            failure, self.failure = self.failure, None
            raise failure

    def _check(self):
        if self.abort.is_set():
            raise cache_io.Cancelled("Input caching cancelled")

    def _transfer(self, output, path, frame, state, encode):
        with io_context(check_cancelled=self._check, progress=self.messages.put):
            self._check()
            if encode:
                encode(output.with_suffix(".tif"), output)
            if not output.is_file() or not output.stat().st_size:
                raise RuntimeError(f"Input export did not create frame {frame}: {path.name}")
            digest = self.publisher.publish(output, path)
            cleanup(output)
            return path, input_cache.receipt_for(path, frame, state, digest)

    def _collect(self):
        done = {f for f in self.pending if f.done()}
        self.pending.difference_update(done)
        for future in done:
            error = future.exception()
            if error is None:
                path, receipt = future.result()
                self.receipts[path] = receipt
                self.saved += 1
            elif self.failure is None:
                self.failure = error

    def _flush(self, final=False):
        # Only SQLite writes are coalesced. File uploads never wait to form a group.
        if self.join_index:
            join, self.join_index = self.join_index, None
            join()
        if self.receipts:
            self.join_index = cache_io.submit(self.path, _record, self.receipts)
            self.receipts = {}
            self.last_flush = time.monotonic()
            if final:
                self.join_index()

    def _poll(self, block=False):
        if block:
            done, _ = wait(self.pending, timeout=.04, return_when=FIRST_COMPLETED)
            if not done:
                cache_io._events()
        if self.stopped():
            self.abort.set()
        self._collect()
        self.update(self.saved)
        while not self.messages.empty():
            cache_io.report_retry(self.messages.get())
        if self.receipts and (len(self.receipts) >= 32 or time.monotonic() - self.last_flush >= 1):
            self._flush()

    def send(self, output, path, frame, state, encode):
        self._poll()
        # Release a slot as soon as ANY transfer finishes, including out of order.
        while self.pending and len(self.pending) >= 2 * self.workers:
            self._poll(block=True)
        self._raise_failure()
        self._check()
        if self.pool:
            self.pending.add(self.pool.submit(self._transfer, output, path, frame, state, encode))
        else:
            path, receipt = self._transfer(output, path, frame, state, encode)
            self.receipts[path] = receipt
            self.saved += 1
