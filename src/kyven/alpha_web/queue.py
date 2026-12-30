"""The web host serializes preparation and forwards each shot to Kyven's GPU queue."""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from kyven.cancellation import CancellationToken
from kyven.client import KyvenClient, KyvenClientError
from kyven.errors import ErrorCode, KyvenError

from .shots import Shot

ACTIVE = {"queued", "running", "cancelling"}


def describe_error(error: dict) -> str:
    return " ".join(str(error[k]) for k in ("message", "technical_detail", "suggested_action")
                    if error.get(k))


@dataclass
class Entry:
    shot: Shot
    action: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    token: CancellationToken = field(default_factory=CancellationToken)
    status: str = "queued"
    result: dict | None = None
    error: str = ""

    def snapshot(self, include_spec: bool = False) -> dict:
        progress, message = self.token.progress_snapshot()
        data = {"id": self.id, "status": self.status, "progress": progress,
                "message": message, "action": self.action, "result": self.result,
                "error": self.error}
        if include_spec:
            data["spec"] = self.shot.spec
        return data


class BatchQueue:
    """Jobs survive browser reloads and closing the browser while this host is running."""

    def __init__(self, client: KyvenClient) -> None:
        self.client = client
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kyven-alpha-web")
        self._entries: dict[str, Entry] = {}
        self._lock = threading.Lock()

    def submit(self, specs: list[dict], action: str = "render") -> list[dict]:
        if action not in ("render", "prepare", "refresh") or not isinstance(specs, list) or not specs:
            raise ValueError("Add at least one shot to the queue.")
        new = [Entry(Shot.parse(spec), action) for spec in specs]
        with self._lock:
            active = [job for job in self._entries.values() if job.status in ACTIVE]
            # Reserve an entire version including its input cache for one job.
            outputs = set()
            sources = set()
            for job in active + new:
                shot = job.shot
                for directory in (shot.request.output_dir, shot.request.source_pattern.parent):
                    target = directory.resolve()
                    if target in outputs:
                        raise ValueError(f"Two jobs write to {target}. Change the shot name or version.")
                    outputs.add(target)
                sources.update(p.parent.resolve() for p in shot.paths(shot.request.first_frame))
            if outputs & sources:
                raise ValueError("Choose an output folder separate from the source and mask folders.")
            for job in new:
                self._entries[job.id] = job
                self._pool.submit(self._run, job)
            for key, job in list(self._entries.items()):
                if len(self._entries) <= 500:
                    break
                if job.status not in ACTIVE:
                    del self._entries[key]
            return [job.snapshot() for job in new]

    def list(self, include_specs: bool = False) -> list[dict]:
        with self._lock:
            return [job.snapshot(include_specs) for job in self._entries.values()]

    @staticmethod
    def _stop(job: Entry) -> None:
        if job.status in ACTIVE:
            job.token.cancel()
            job.status = "cancelled" if job.status == "queued" else "cancelling"

    def cancel(self, job_id: str) -> None:
        with self._lock:
            self._stop(self._entries[job_id])

    def close(self) -> None:
        with self._lock:
            for job in self._entries.values():
                self._stop(job)
        self._pool.shutdown(wait=True, cancel_futures=True)

    def _run(self, job: Entry) -> None:
        with self._lock:
            if job.token.is_cancelled:
                return
            job.status = "running"
        try:
            token = job.token
            token.report_progress(.005, "Checking input files and output folder")
            with token.cache_io():
                job.shot.validate_paths(token, render=job.action == "render")
                info = job.shot.prepare(token, refresh=job.action == "refresh")
            token.raise_if_cancelled()
            if job.action == "render":
                info = self._render(job)
                message = "Reused cached alpha" if info.get("cached") else "Alpha ready"
            else:
                message = f"Cache ready · frames reused {info['reused']}"
            token.report_progress(1, message)
            with self._lock:
                job.result, job.status = info, "succeeded"
        except Exception as exc:  # noqa: BLE001 - isolate each shot from the rest of the batch.
            cancelled = isinstance(exc, KyvenError) and exc.code == ErrorCode.CANCELLED
            detail = describe_error(exc.to_dict()) if isinstance(exc, KyvenError) else str(exc)
            with self._lock:
                job.status = "cancelled" if cancelled else "failed"
                job.error = "" if cancelled else detail or type(exc).__name__

    def _render(self, job: Entry) -> dict:
        token = job.token
        token.report_progress(.15, "Submitting shot to Kyven Server")
        remote = self.client.submit_ltx_alpha(job.shot.payload)
        cancelling = False
        failures = 0
        while True:
            try:
                if token.is_cancelled and not cancelling:
                    self.client.cancel(remote)
                    cancelling = True
                state = self.client.job(remote)
                failures = 0
            except KyvenClientError:
                failures += 1
                if failures >= 4:
                    raise
                token.report_progress(.15, "Reconnecting to Kyven Server")
                time.sleep(1)
                continue
            if state["status"] == "succeeded":
                return state["result"]
            if state["status"] == "cancelled":
                raise KyvenError(ErrorCode.CANCELLED, "Job cancelled.")
            if state["status"] == "failed":
                raise ValueError(describe_error(state.get("error") or {}) or "Kyven Server error.")
            token.report_progress(.15 + .85 * state["progress"], state["progress_message"])
            time.sleep(.4)
