"""Exercise the overnight queue on disk with a stand-in Kyven Server."""
import json
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from kyven.alpha_web import monitor
from kyven.alpha_web.queue import ACTIVE, BatchQueue
from kyven.client import KyvenClientError


def _shot(root, name):
    path = root / "still.png"
    if not path.exists():
        Image.new("RGB", (4, 3), "orange").save(path)
    return {"name": name, "source_pattern": str(path), "color_space": "sRGB",
            "output_root": str(root / "renders"), "first_frame": 1001, "last_frame": 1001}


def _finish(queue):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        jobs = queue.list()
        if all(j["status"] not in ACTIVE for j in jobs):
            return jobs
        time.sleep(.02)
    pytest.fail("Overnight jobs never finished")


def test_web_progress_distinguishes_duplicate_reports_from_real_progress(monkeypatch):
    from kyven.alpha_web.queue import WebProgress

    clock = Mock()
    monkeypatch.setattr("kyven.alpha_web.queue.time", clock)
    token = WebProgress()
    assert token.timing() == {}
    token.started = 100
    clock.monotonic.return_value = 105
    token.report_progress(.4, "Sampling")
    clock.monotonic.return_value = 120
    token.report_progress(.4, "Sampling")
    clock.monotonic.return_value = 125
    assert token.timing() == {"elapsed_seconds": 25, "unchanged_seconds": 20, "report_seconds": 5}
    clock.monotonic.return_value = 130
    assert token.timing()["unchanged_seconds"] == 25
    token.report_progress(.5, "Sampling")
    clock.monotonic.return_value = 133
    assert token.timing() == {"elapsed_seconds": 33, "unchanged_seconds": 3, "report_seconds": 3}
    token.report_progress(.5, "Decoding")
    assert token.timing() == {"elapsed_seconds": 33, "unchanged_seconds": 0, "report_seconds": 0}


def test_opt_in_and_timeout_validation(tmp_path):
    client = Mock()
    shot = _shot(tmp_path, "A")
    queue = BatchQueue(client, tmp_path / "night.json")
    try:
        for minutes in (None, 0, -1, 1441, 1.5, True):
            with pytest.raises(ValueError):
                queue.submit([shot], overnight=True, stall_minutes=minutes)
        with pytest.raises(ValueError):
            queue.submit([shot], "prepare", overnight=True)
        queue.submit([shot], "prepare")
        assert _finish(queue)[0]["status"] == "succeeded"
    finally:
        queue.close()
    assert not (tmp_path / "night.json").exists()


def test_restore_running_id_and_queued_shot_without_duplicate_submit(tmp_path):
    journal = tmp_path / "night.json"
    backup = tmp_path / "interrupted.json"
    client = Mock()
    started = threading.Event()
    client.submit_ltx_alpha.return_value = "render-A"
    client.job.side_effect = lambda _: started.set() or {"status": "running", "progress": .5}
    client.cancel.return_value = {"status": "cancelled"}
    queue = BatchQueue(client, journal)
    try:
        jobs = queue.submit([_shot(tmp_path, name) for name in ("A", "B")], overnight=True)
        assert started.wait(5)
        backup.write_bytes(journal.read_bytes())
        stored = json.loads(backup.read_bytes())["jobs"]
        assert stored[0]["checkpoint"]["remote_id"] == "render-A"
        assert stored[1]["status"] == "queued"
    finally:
        queue.close()
    # Explicit shutdown is durable. A copy taken before shutdown simulates an abrupt exit.
    stopped = BatchQueue(client, journal)
    try:
        assert [j["status"] for j in stopped.list()] == ["cancelled", "cancelled"]
    finally:
        stopped.close()
    other = Mock()
    other.submit_ltx_alpha.return_value = "render-B"
    other.job.return_value = {"status": "failed", "error": {"message": "No weights."}}
    resumed = BatchQueue(other, backup)
    try:
        restored = _finish(resumed)
        assert [j["id"] for j in restored] == [j["id"] for j in jobs]
        assert [j["error"] for j in restored] == ["No weights."] * 2
        assert all(not j["split"] for j in restored)
        assert [c.args[0] for c in other.job.call_args_list] == ["render-A", "render-B"]
        other.submit_ltx_alpha.assert_called_once()
        assert Path(other.submit_ltx_alpha.call_args.args[0]["output_dir"]).parent.name == "B"
    finally:
        resumed.close()


def test_uncertain_job_reserves_output_and_does_not_trigger_sections(tmp_path):
    client = Mock()
    client.submit_ltx_alpha.return_value = "remote"
    client.job.side_effect = KyvenClientError("HTTP 404")
    shot = _shot(tmp_path, "lost")
    queue = BatchQueue(client, tmp_path / "night.json")
    try:
        queue.submit([shot], overnight=True)
        job, = _finish(queue)
        assert job["status"] == "failed" and not job["split"] and "remote" in job["error"]
        with pytest.raises(ValueError, match="Two jobs"):
            queue.submit([shot])
        client.submit_ltx_alpha.assert_called_once()
    finally:
        queue.close()


@pytest.mark.parametrize("phase", ["preparing", "submitting", "cancelling"])
def test_restart_respects_another_writers_exrs_and_unknown_submission(tmp_path, phase):
    """Simulate interruption at each handoff before the GPU request is acknowledged."""
    from dataclasses import asdict

    from kyven.alpha_web.overnight import Overnight, _fingerprint
    from kyven.alpha_web.shots import Shot
    from kyven.cancellation import CancellationToken

    spec = _shot(tmp_path, "recover")
    shot = Shot.parse(spec)
    token = CancellationToken()
    state = Overnight(60)
    state.prepared = shot.prepare(token)
    state.fingerprint = _fingerprint(shot, token)
    state.submitting = phase == "submitting"
    if phase == "cancelling":
        state.remote_id = "unconfirmed"
    target = shot.request.output_dir / "alpha.1001.exr"
    if phase == "preparing":
        target.write_bytes(b"existing render")
    journal = tmp_path / "night.json"
    journal.write_text(json.dumps({"version": 1, "jobs": [{
        "id": "test", "spec": spec, "status": "cancelling" if phase == "cancelling" else "running",
        "result": None, "error": "", "progress": .15, "message": "", "uncertain": False,
        "checkpoint": asdict(state),
    }]}), encoding="utf-8")
    client = Mock()
    queue = BatchQueue(client, journal)
    try:
        job, = _finish(queue)
        assert job["status"] in {"failed", "cancelled"}
        client.submit_ltx_alpha.assert_not_called()
        if phase == "preparing":
            assert "already exists" in job["error"] and target.read_bytes() == b"existing render"
        else:
            with pytest.raises(ValueError, match="Two jobs"):
                queue.submit([spec])
    finally:
        queue.close()


def test_watchdog_waits_for_terminal_before_recovery_and_advances_after_error(tmp_path, monkeypatch):
    client = Mock()
    clock = Mock()
    clock.monotonic.side_effect = [0, 61, 62, 63]
    monkeypatch.setattr(monitor, "time", clock)
    running = {"status": "running", "progress": .86, "progress_message": "Decoding"}
    failed = {"status": "failed", "error": {"message": "No weights."}}
    events = []
    replies = iter([running, running, running, {"status": "cancelled"}, failed, failed])

    def poll(_):
        reply = next(replies)
        events.append(reply["status"])
        return reply

    client.submit_ltx_alpha.side_effect = lambda payload: events.append(
        (payload["first_frame"], payload["last_frame"])) or "remote"
    client.job.side_effect = poll
    client.cancel.return_value = running
    queue = BatchQueue(client, tmp_path / "night.json")
    try:
        first = {**_shot(tmp_path, "large"), "last_frame": 1100, "frame_hold": 4}
        queue.submit([first, _shot(tmp_path, "next")], overnight=True, stall_minutes=1)
        a, b = _finish(queue)
        assert a["split"] and a["attempts"] == 2 and a["error"] == "No weights."
        assert not b["split"] and b["attempts"] == 1
        assert events == [(1001, 1100), "running", "running", "running", "cancelled",
                          (1001, 1074), "failed", (1001, 1001), "failed"]
        client.cancel.assert_called_once_with("remote")
    finally:
        queue.close()
