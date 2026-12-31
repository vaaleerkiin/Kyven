"""Follow a single server job, including after a web host restart."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import replace
from http.client import HTTPException

from kyven.cancellation import CancellationToken
from kyven.client import KyvenClient, KyvenClientError
from kyven.errors import ErrorCode, KyvenError

_TRANSPORT = (KyvenClientError, OSError, HTTPException, UnicodeError)
_TERMINAL = {"succeeded", "failed", "cancelled"}
_MEMORY = re.compile(
    r"\boom\b|out[ _]?of[ _]?memory|memoryerror|not enough memory|insufficient memory|"
    r"paging file|allocate memory|bad_alloc|alloc_failed", re.IGNORECASE,
)


class RetrySmaller(ValueError):
    """The job stopped and a lighter render may succeed."""


class RetrySavedDecode(RetrySmaller):
    """The worker ran out of memory after saving the sampled latents."""


class RemoteUncertain(ValueError):
    """Keep the output reserved until the remote job is reconciled."""


def _result(state: dict, stalled: bool, minutes: int) -> dict:
    if state["status"] == "succeeded":
        return state["result"]
    if state["status"] == "cancelled":
        if stalled:
            raise RetrySmaller(f"Stopped after {minutes} min without progress on Kyven Server.")
        raise KyvenError(ErrorCode.CANCELLED, "Job cancelled on Kyven Server.")
    error = state.get("error") or {}
    detail = " ".join(str(error[k]) for k in ("message", "technical_detail", "suggested_action")
                      if error.get(k))
    if error.get("message") == "Alpha Gen ran out of memory with saved samples.":
        raise RetrySavedDecode(detail)
    if _MEMORY.search(detail):
        raise RetrySmaller(detail)
    raise ValueError(detail or "Alpha Gen failed on Kyven Server.")


def run_remote(
    client: KyvenClient, payload: dict, token: CancellationToken, *, stall_minutes: int,
    remote_id: str | None, remember: Callable[[str], None], report: Callable[[float, str], None],
) -> dict:
    """Submit at most once. A cancel request alone never releases the output folder."""
    if remote_id is None:
        token.raise_if_cancelled()
        try:
            # The server inspects every prepared file before acknowledging a POST.
            # Allow for long network sequences without slowing status or cancel requests.
            submitter = client
            if isinstance(client, KyvenClient) and client.timeout_seconds < 120:
                submitter = replace(client, timeout_seconds=120)
            remote_id = submitter.submit_ltx_alpha(payload)
        except (*_TRANSPORT, KeyError, TypeError) as exc:
            if str(exc).startswith("Kyven server returned HTTP 4"):
                raise ValueError(str(exc)) from exc
            raise RemoteUncertain(f"Could not confirm submission to Kyven Server. {exc}") from exc
        if not remote_id:
            raise RemoteUncertain("No job ID returned by Kyven Server.")
        try:
            remember(remote_id)
        except OSError as exc:
            raise RemoteUncertain(f"Could not save Kyven job ID {remote_id}. {exc}") from exc

    last = None
    progress = changed = 0.0
    stalled = False
    cancel_sent = None
    failures = 0
    while True:
        try:
            if cancel_sent is None and (token.is_cancelled or stalled):
                ack = client.cancel(remote_id)
                cancel_sent = time.monotonic()
                if isinstance(ack, dict) and ack.get("status") in _TERMINAL:
                    token.raise_if_cancelled()
                    return _result(ack, stalled, stall_minutes)
            state = client.job(remote_id)
            failures = 0
        except _TRANSPORT as exc:
            failures += 1
            if failures >= 4 or "HTTP 404" in str(exc):
                raise RemoteUncertain(f"Cannot confirm status of Kyven job {remote_id}. {exc}") from exc
            report(progress, "Reconnecting to Kyven Server")
            time.sleep(2 ** (failures - 1))
            continue

        status = state.get("status")
        if status in _TERMINAL:
            token.raise_if_cancelled()
            return _result(state, stalled, stall_minutes)
        if status not in {"queued", "running"}:
            raise RemoteUncertain(f"Unknown status for Kyven job {remote_id}.")
        now = time.monotonic()
        if cancel_sent is not None and now - cancel_sent >= 90:
            raise RemoteUncertain(f"Kyven Server did not confirm cancellation of job {remote_id}.")
        progress = state.get("progress", 0.0)
        message = state.get("progress_message", status)
        if status == "queued":
            last = None
        elif last != (progress, message):
            last, changed = (progress, message), now
        elif stall_minutes > 0 and now - changed >= stall_minutes * 60:
            stalled = True
        if stalled or token.is_cancelled:
            report(progress, "Waiting for Kyven Server to confirm cancellation")
        else:
            report(progress, message)
        time.sleep(0.4)
