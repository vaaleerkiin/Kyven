"""Whole shots, planned sections and last-resort Overnight recovery."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

from kyven.cancellation import CancellationToken
from kyven.client import KyvenClient
from kyven.errors import KyvenError
from kyven.hashing import cached_file_sha256
from kyven.ltx_alpha.service import PATTERN

from .monitor import RemoteUncertain, RetrySavedDecode, RetrySmaller, run_remote
from .shots import Shot
from .split import blend_range, split_sections
from .verification import publish_chunks, verify_output


def sections(first: int, last: int, core: int) -> list[tuple[int, int]]:
    """Distribute the tail evenly, with up to 24 real source handles per side."""
    length = last - first + 1
    count = max(2, (length + core - 1) // core)
    handle = min(24, (length // count) // 2)
    cuts = [first + length * i // count for i in range(count + 1)]
    return [(max(first, left - handle), min(last, right - 1 + handle))
            for left, right in pairwise(cuts)]


def join_plan(parts: list[tuple[int, Path, list[str]]]) -> tuple[dict, dict]:
    """Crossfade corresponding frame numbers only, ignoring unreliable outer handles."""
    frames, blends = {}, {}
    previous_end = parts[0][0] - 1
    for start, folder, hashes in parts:
        overlap = previous_end - start + 1
        left, right = blend_range(start, overlap)
        for offset, digest in enumerate(hashes):
            frame = start + offset
            if frame < left:
                continue
            path = folder / (PATTERN % frame)
            if frame <= right:
                t = (frame - left + 1) / (right - left + 2)
                blends[frame] = (path, digest, t * t * (3 - 2 * t))
            else:
                frames[frame] = (path, digest)
        previous_end = start + len(hashes) - 1
    return frames, blends


def _fingerprint(shot: Shot, token: CancellationToken) -> str:
    digest = hashlib.sha256()
    for path in shot.request.inputs():
        token.raise_if_cancelled()
        digest.update(cached_file_sha256(path).encode("ascii"))
    return digest.hexdigest()


@dataclass
class Overnight:
    """Render state. Standalone Split keeps it in memory with the watchdog off."""

    stall_minutes: int
    attempts: int = 0
    verified: int = 0
    core: int = 0
    reason: str = ""
    prepared: dict = field(default_factory=dict)
    fingerprint: str = ""
    submitting: bool = False
    remote_id: str | None = None
    results: dict = field(default_factory=dict)
    decode_retry: str | None = None
    split_limit: int = 0

    def run(self, shot: Shot, client: KyvenClient, token: CancellationToken,
            save: Callable[[], None]) -> dict:
        self.verified = 0
        if self.submitting:
            raise RemoteUncertain("Submission was interrupted before a job ID was saved.")
        if not self.prepared:
            shot.validate_paths(token, render=True)
            # Keep geometry identical in API results and restored checkpoints.
            self.prepared = {k: list(v) if isinstance(v, tuple) else v
                             for k, v in shot.prepare(token).items()}
            self.fingerprint = _fingerprint(shot, token)
            save()
        else:
            if not self.core and not self.remote_id and {"whole", "combined"}.isdisjoint(self.results):
                # Another application may have written this version during downtime.
                shot.validate_paths(token, render=True)
            if _fingerprint(shot, token) != self.fingerprint:
                raise ValueError("Prepared inputs changed. Check the source and retry this shot.")
        request = shot.request
        size = tuple(self.prepared["source_size"])
        first, last = request.first_frame, request.last_frame
        output = request.output_dir

        if not self.core and not self.split_limit:
            try:
                result = self._submit("whole", shot.payload, client, token, save, .15, .66)
            except RetrySmaller as exc:
                token.raise_if_cancelled()
                if len(shot.frames) < 9:
                    raise
                self.core = 96
                self.reason = str(exc)
                save()
            else:
                token.report_progress(.96, "Verifying the complete EXR sequence")
                verify_output(output, first, last, size, result, token)
                self.verified = len(shot.frames)
                return result

        # A planned split skips the whole-shot attempt. Only Overnight may
        # replace that plan after an OOM or a confirmed timeout cancellation.
        while "combined" not in self.results:
            try:
                parts = self._parts(shot, client, token, save)
            except RetrySmaller as exc:
                token.raise_if_cancelled()
                if self.split_limit:
                    if not self.stall_minutes or self.split_limit != shot.spec["split_frames"]:
                        raise
                    shared = shot.spec["split_overlap"]
                    smaller = max(32, 3 * shared, self.split_limit // 2)
                    current = split_sections(first, last, request.frame_hold, self.split_limit, shared)
                    if all(b - a + 1 <= smaller for a, b in current):
                        raise
                    self.split_limit = smaller
                    self.reason = str(exc)
                elif self.core <= 48 or len(shot.frames) <= 96:
                    raise
                else:
                    self.core = 48
                save()
                continue
            if _fingerprint(shot, token) != self.fingerprint:
                raise ValueError("Prepared inputs changed during recovery. Retry this shot.")
            frames, blends = join_plan(parts)
            token.report_progress(.94, "Blending overlaps and publishing the complete sequence")
            self.results["combined"] = publish_chunks(
                output, frames, size, token, overwrite=shot.spec.get("overwrite") is True,
                blends=blends,
            )
            save()
        result = self.results["combined"]
        token.report_progress(.97, "Verifying the combined EXR sequence")
        verify_output(output, first, last, size, result, token)
        self.verified = len(shot.frames)
        return {**self.prepared, **result, "split": True, "recovery_reason": self.reason}

    def _parts(self, shot: Shot, client: KyvenClient, token: CancellationToken,
               save: Callable[[], None]) -> list[tuple[int, Path, list[str]]]:
        request = shot.request
        if self.split_limit:
            plan = split_sections(request.first_frame, request.last_frame, request.frame_hold,
                                  self.split_limit, shot.spec["split_overlap"])
            base, span = .15, .78
        else:
            plan = sections(request.first_frame, request.last_frame, self.core)
            base, span = .81, .12
        parts = []
        for i, (start, end) in enumerate(plan):
            token.raise_if_cancelled()
            key = f"{start}_{end}"
            folder = request.source_pattern.parent / "recovery" / key
            payload = {**shot.payload, "first_frame": start, "last_frame": end,
                       "output_dir": str(folder)}
            # Use one union crop for the shot so overlapping frames align exactly.
            if request.crop_mode == "auto":
                payload.pop("mask_pattern", None)
                payload.update(crop_mode="manual", roi=self.prepared["processing_roi"],
                               context_padding=0)
            mode = "Recovery" if self.reason else "Split"
            label = f"{mode} {i+1}/{len(plan)} · frames {start}–{end}"
            result = self._submit(key, payload, client, token, save, base + span * i / len(plan),
                                  span / len(plan), label)
            token.report_progress(.81 + .12 * i / len(plan), f"{label} · verifying EXRs")
            hashes = verify_output(folder, start, end, tuple(self.prepared["source_size"]),
                                   result, token)
            parts.append((start, folder, hashes))
        return parts

    def _submit(self, key: str, payload: dict, client: KyvenClient, token: CancellationToken,
                save: Callable[[], None], base: float, scale: float,
                label: str = "Whole shot") -> dict:
        if key in self.results:
            return self.results[key]

        def remember(remote_id: str) -> None:
            self.remote_id, self.submitting = remote_id, False
            save()

        def report(fraction: float, message: str) -> None:
            stage = f"{label} · Retrying saved samples" if self.decode_retry == key else label
            token.report_progress(base + scale * fraction, f"{stage} · {message}")

        while True:
            token.raise_if_cancelled()
            if not self.remote_id:
                self.submitting = True
                self.attempts += 1
                save()
            report(0, "Checking Kyven Server" if self.remote_id else "Submitting to Kyven Server")
            try:
                result = run_remote(client, payload, token, stall_minutes=self.stall_minutes,
                                    remote_id=self.remote_id, remember=remember, report=report)
                break
            except RemoteUncertain:
                raise
            except (ValueError, KyvenError) as exc:
                self.remote_id = None
                self.submitting = False
                if not self.stall_minutes or not isinstance(exc, RetrySavedDecode) or self.decode_retry == key:
                    raise
                # Only this exact range and payload can reuse the saved latent. Journal
                # the retry so a restart during its second OOM still goes to smaller parts.
                self.decode_retry = key
                save()
        self.results[key] = result
        self.remote_id = None
        save()
        return result
