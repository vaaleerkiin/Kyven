"""The web host serializes preparation and forwards each shot to Kyven's GPU queue."""

from __future__ import annotations

import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

from kyven.atomic_io import write_atomic
from kyven.cancellation import CancellationToken
from kyven.client import KyvenClient, KyvenClientError
from kyven.errors import ErrorCode, KyvenError

from .monitor import RemoteUncertain
from .overnight import Overnight
from .shots import Shot
from .split import split_limit

ACTIVE = {"queued", "running", "cancelling"}


def describe_error(error: dict) -> str:
    return " ".join(str(error[k]) for k in ("message", "technical_detail", "suggested_action")
                    if error.get(k))


class WebProgress(CancellationToken):
    """Keep the age of the last actual change independent of browser polling."""

    def __init__(self) -> None:
        super().__init__()
        self.started: float | None = None
        self.changed: float | None = None
        self.reported: float | None = None

    def report_progress(self, progress: float, message: str) -> None:
        with self._progress_lock:
            previous = self.progress_snapshot()
            super().report_progress(progress, message)
            self.reported = time.monotonic()
            if self.changed is None or previous != self.progress_snapshot():
                self.changed = self.reported

    def timing(self) -> dict[str, int]:
        with self._progress_lock:
            if self.started is None:
                return {}
            now = time.monotonic()
            return {key: int(now - max(self.started, stamp or self.started))
                    for key, stamp in (("elapsed_seconds", self.started),
                                       ("unchanged_seconds", self.changed),
                                       ("report_seconds", self.reported))}


@dataclass
class Entry:
    shot: Shot
    action: str
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    token: WebProgress = field(default_factory=WebProgress)
    status: str = "queued"
    result: dict | None = None
    error: str = ""
    checkpoint: dict | None = None
    uncertain: bool = False

    def unconfirmed(self) -> bool:
        return bool(self.checkpoint and (self.checkpoint["submitting"] or self.checkpoint["remote_id"]))

    def snapshot(self, include_spec: bool = False) -> dict:
        progress, message = self.token.progress_snapshot()
        data = {"id": self.id, "status": self.status, "progress": progress,
                "message": message, "action": self.action, "result": self.result,
                "error": self.error}
        if include_spec:
            data["spec"] = self.shot.spec
        if self.status in {"running", "cancelling"}:
            data.update(self.token.timing())
        if self.checkpoint:
            minutes = self.checkpoint["stall_minutes"]
            limit = self.checkpoint.get("split_limit", 0)
            data.update(overnight=bool(minutes), stall_minutes=minutes,
                        split=bool(limit or self.checkpoint["core"]), split_limit=limit,
                        verified=self.checkpoint["verified"],
                        attempts=self.checkpoint["attempts"])
        return data


class BatchQueue:
    """Jobs survive browser reloads and closing the browser while this host is running."""

    def __init__(self, client: KyvenClient, journal: Path | None = None) -> None:
        self.client = client
        self.journal = journal
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="kyven-alpha-web")
        self._entries: dict[str, Entry] = {}
        self._lock = threading.Lock()
        if journal is not None and journal.is_file():
            self._restore(journal)

    def _save(self) -> None:
        """Caller holds the queue lock. Only explicitly opted-in renders survive restart."""
        if self.journal is None:
            return
        entries = []
        for job in self._entries.values():
            if job.checkpoint and job.checkpoint["stall_minutes"]:
                entries.append({**job.snapshot(True), "checkpoint": job.checkpoint,
                                "uncertain": job.uncertain})
        if entries:
            write_atomic(self.journal, json.dumps({"version": 1, "jobs": entries}).encode())

    def _restore(self, journal: Path) -> None:
        try:
            data = json.loads(journal.read_bytes())
            if data["version"] != 1:
                raise ValueError("Unsupported queue version.")
            for item in data["jobs"]:
                status = item["status"]
                if status in {"queued", "running"}:
                    status = "queued"
                elif status == "cancelling":
                    status = "cancelled"
                job = Entry(Shot.parse(item["spec"]), "render", id=item["id"], status=status,
                            result=item["result"], error=item["error"],
                            checkpoint=item["checkpoint"], uncertain=item["uncertain"])
                if status == "cancelled" and job.unconfirmed():
                    job.uncertain = True
                    job.error = "Cancellation unconfirmed. Check Kyven Server and use a new version."
                job.token.report_progress(item["progress"], item["message"])
                self._entries[job.id] = job
        except (ValueError, KeyError, TypeError, KyvenError) as exc:
            raise ValueError(f"Cannot restore the overnight queue at {journal}. {exc}") from exc
        for job in self._entries.values():
            if job.status == "queued":
                self._pool.submit(self._run, job)

    def submit(self, specs: list[dict], action: str = "render", *,
               overnight: bool = False, stall_minutes: int = 60) -> list[dict]:
        if action not in ("render", "prepare", "refresh") or not isinstance(specs, list) or not specs:
            raise ValueError("Add at least one shot to the queue.")
        if type(overnight) is not bool or (overnight and (
                self.journal is None or action != "render" or type(stall_minutes) is not int
                or not 1 <= stall_minutes <= 1440)):
            raise ValueError("Overnight renders need a queue file and a timeout of 1–1440 minutes.")
        new = [Entry(Shot.parse(spec), action) for spec in specs]
        if action == "render":
            for job in new:
                limit = split_limit(job.shot.spec, len(job.shot.frames))
                if overnight or limit:
                    job.checkpoint = asdict(Overnight(stall_minutes if overnight else 0, split_limit=limit))
        with self._lock:
            active = [job for job in self._entries.values() if job.status in ACTIVE or job.uncertain]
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
            if overnight:
                try:
                    self._save()
                except OSError:
                    for job in new:
                        del self._entries[job.id]
                    raise
            for key, job in list(self._entries.items()):
                if len(self._entries) <= 500:
                    break
                if job.status not in ACTIVE and not job.uncertain:
                    del self._entries[key]
            for job in new:
                self._pool.submit(self._run, job)
            return [job.snapshot() for job in new]

    def list(self, include_specs: bool = False) -> list[dict]:
        with self._lock:
            return [job.snapshot(include_specs) for job in self._entries.values()]

    @staticmethod
    def _stop(job: Entry) -> None:
        if job.status in ACTIVE:
            job.token.cancel()
            job.status = "cancelled" if job.status == "queued" else "cancelling"
            if job.status == "cancelled" and job.unconfirmed():
                job.uncertain = True
                job.error = "Cancellation unconfirmed. Check Kyven Server and use a new version."

    def cancel(self, job_id: str) -> None:
        with self._lock:
            job = self._entries[job_id]
            self._stop(job)
            if job.checkpoint:
                self._save()

    def close(self) -> None:
        try:
            with self._lock:
                for job in self._entries.values():
                    self._stop(job)
                self._save()
        finally:
            self._pool.shutdown(wait=True, cancel_futures=True)

    def _run(self, job: Entry) -> None:
        with self._lock:
            if job.token.is_cancelled:
                return
            job.token.started = time.monotonic()
            job.status = "running"
        try:
            token = job.token
            token.report_progress(.005, "Checking input files and output folder")
            if job.checkpoint:
                self._run_checked(job)
                return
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
                job.uncertain = isinstance(exc, RemoteUncertain) or job.unconfirmed()
                if job.uncertain:
                    job.error += " Output reserved. Check Kyven Server and use a new version."
                if job.checkpoint:
                    self._save()

    def _run_checked(self, job: Entry) -> None:
        state = Overnight(**job.checkpoint)

        def save() -> None:
            with self._lock:
                job.checkpoint = asdict(state)
                if state.stall_minutes:
                    self._save()

        try:
            with job.token.cache_io():
                info = state.run(job.shot, self.client, job.token, save)
        finally:
            with self._lock:
                job.checkpoint = asdict(state)
        message = "Recovered alpha verified" if state.reason else "Alpha verified"
        job.token.report_progress(1, message)
        with self._lock:
            job.result, job.status = info, "succeeded"
            self._save()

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
