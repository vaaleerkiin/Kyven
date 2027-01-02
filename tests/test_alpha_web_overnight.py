"""Exercise whole-shot and interrupted overnight renders without a GPU or server."""
from __future__ import annotations

import json
from dataclasses import asdict
from itertools import pairwise

import numpy as np
import pytest
from PIL import Image
from test_alpha_web_journal import _finish

from kyven.alpha_web.monitor import RemoteUncertain, RetrySmaller
from kyven.alpha_web.overnight import Overnight, sections
from kyven.alpha_web.queue import BatchQueue
from kyven.alpha_web.shots import Shot
from kyven.alpha_web.split import split_sections
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import file_sha256
from kyven.ltx_alpha.request import AlphaRequest
from kyven.ltx_clean_plate.images import read_exr

exr = pytest.importorskip("OpenEXR")
OOM = {"status": "failed", "error": {"message": "CUDA out of memory"}}
SAVED_OOM = {"status": "failed", "error": {
    "code": "inference_failed", "message": "Alpha Gen ran out of memory with saved samples.",
    "technical_detail": "torch.OutOfMemoryError",
}}


def _shot(folder, length):
    for i in range(length):
        image = Image.new("RGBA", (12, 8), (i % 256, 20, 40, 0))
        if i in (0, length - 1):
            image.putpixel((2, 1) if i == 0 else (8, 5), (10, 0, 0, 255))
        image.save(folder / f"source.{1001 + i}.png")
    return Shot.parse({
        "name": "runner", "source_pattern": str(folder / "source.####.png"),
        "output_root": str(folder / "out"), "first_frame": 1001, "last_frame": 1000 + length,
        "color_space": "sRGB", "crop_mode": "auto", "context_padding": 1,
        "frame_hold": 4, "window": 97, "long_edge": 960, "seed": 123,
        "overlap_percent": 25, "fps": 23.976,
    })


class FakeClient:
    """Each submission receives a terminal state or a constant foreground coverage."""

    def __init__(self, *responses):
        self.responses = responses
        self.requests = []
        self.cancelled = []

    def submit_ltx_alpha(self, payload):
        request = AlphaRequest.from_payload(payload)
        assert all(path.is_file() for path in request.inputs())
        self.requests.append(request)
        return str(len(self.requests))

    def cancel(self, remote_id):
        self.cancelled.append(remote_id)
        return {"status": "cancelled"}

    def job(self, remote_id):
        index = int(remote_id) - 1
        response = self.responses[index]
        if isinstance(response, dict):
            return response
        request = self.requests[index]
        output = request.output_dir
        manifests = output / "_kyven_work" / "manifests"
        manifests.mkdir(parents=True, exist_ok=True)
        hashes = []
        for n in range(request.first_frame, request.last_frame + 1):
            path = output / f"alpha.{n:04d}.exr"
            alpha = np.zeros((8, 12), dtype=np.float16)
            alpha[:7, 1:10] = response
            alpha[2, 2] = (n % 256) / 256  # A separate pixel identifies the source frame.
            exr.File({}, {"A": alpha}).write(str(path))
            hashes.append(file_sha256(path))
        geometry = {"source_size": [12, 8], "processing_roi": [1, 0, 10, 7]}
        key = f"{index + 1:064x}"
        record = {"hashes": hashes, "geometry": geometry, "conditioning_sha256": None}
        (manifests / f"{key}.json").write_text(json.dumps(record), encoding="utf-8")
        return {"status": "succeeded", "result": {
            **geometry, "cache_key": key, "output_pattern": str(output / "alpha.%04d.exr"),
            "first_frame": request.first_frame, "last_frame": request.last_frame,
            "output_count": len(hashes), "cached": False,
        }}


def test_whole_shot_success_is_reverified_without_resubmitting(tmp_path):
    shot = _shot(tmp_path, 17)
    client = FakeClient(.25)
    saved = Overnight(stall_minutes=5)
    result = saved.run(shot, client, CancellationToken(), lambda: None)
    assert saved.verified == 17 and saved.core == 0
    assert result["output_count"] == 17 and not result.get("split")
    restored = Overnight(**asdict(saved))
    assert restored.run(shot, client, CancellationToken(), lambda: None) == result
    (shot.request.output_dir / "alpha.1007.exr").write_bytes(b"damaged")
    with pytest.raises(ValueError, match="alpha.1007.exr"):
        restored.run(shot, client, CancellationToken(), lambda: None)
    assert client.requests == [shot.request]


@pytest.mark.parametrize("overnight", [False, True])
def test_planned_split_starts_with_parts_and_blends_matching_frames(tmp_path, overnight):
    spec = dict(_shot(tmp_path, 120).spec, split_enabled=True, split_frames=80,
                split_overlap=24, frame_hold=3)
    client = FakeClient(0, 1)
    journal = tmp_path / "night.json"
    queue = BatchQueue(client, journal)
    try:
        queued, = queue.submit([spec], overnight=overnight, stall_minutes=7)
        assert queued["split"] and queued["overnight"] is overnight
        assert queued["stall_minutes"] == (7 if overnight else 0)
        job, = _finish(queue)
    finally:
        queue.close()
    assert journal.exists() is overnight
    assert job["status"] == "succeeded", job["error"]
    assert job["verified"] == job["result"]["output_count"] == 120
    assert [(r.first_frame, r.last_frame) for r in client.requests] == [(1001, 1072), (1049, 1120)]
    assert all(r.roi == (1, 0, 10, 7) and r.frame_hold == 3 and r.window == 97
               and r.overlap_percent == 25 and r.seed == 123 for r in client.requests)
    output = Shot.parse(spec).request.output_dir
    weights = []
    for frame in range(1049, 1073):
        matte = read_exr(output / f"alpha.{frame}.exr")[1]["A"]
        assert matte[2, 2] == (frame % 256) / 256
        weights.append(matte[1, 1])
    assert weights[:4] == [0] * 4 and weights[-4:] == [1] * 4
    assert np.all(np.diff(weights[3:-3]) > 0)


def test_planned_split_only_over_limit_and_validated_before_queueing(tmp_path):
    spec = dict(_shot(tmp_path, 32).spec, split_enabled=True, split_frames=32, split_overlap=8)
    client = FakeClient(.25)
    queue = BatchQueue(client)
    try:
        with pytest.raises(ValueError, match="overlap"):
            queue.submit([spec, dict(spec, name="bad", split_overlap=32)])
        assert not queue.list()
        queue.submit([spec], overnight=False)
        assert _finish(queue)[0]["status"] == "succeeded"
        assert client.requests == [Shot.parse(spec).request]
    finally:
        queue.close()


def test_planned_split_resumes_at_same_section_then_retries_smaller_only_with_overnight(tmp_path):
    shot = Shot.parse(dict(_shot(tmp_path, 128).spec, split_enabled=True, split_frames=80,
                           split_overlap=12))
    client = FakeClient(0, OOM, .25, .25, .25, .25, .25)
    saved = Overnight(stall_minutes=5, split_limit=80)

    def interrupt():
        if saved.remote_id == "2":
            raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        saved.run(shot, client, CancellationToken(), interrupt)
    resumed = Overnight(**json.loads(json.dumps(asdict(saved))))
    result = resumed.run(shot, client, CancellationToken(), lambda: None)
    assert result["split"] and resumed.verified == 128 and resumed.split_limit == 40
    assert len(client.requests) == 7
    assert all(r.last_frame - r.first_frame < 40 for r in client.requests[2:])
    assert all(a.last_frame - b.first_frame + 1 == 12 for a, b in pairwise(client.requests[2:]))
    manual = Shot.parse(dict(shot.spec, version="v002"))
    client = FakeClient(OOM)
    with pytest.raises(RetrySmaller):
        Overnight(stall_minutes=0, split_limit=80).run(manual, client, CancellationToken(), lambda: None)
    assert len(client.requests) == 1


def test_overnight_does_not_repeat_same_planned_sections_when_overlap_limits_recovery(tmp_path):
    shot = Shot.parse(dict(_shot(tmp_path, 67).spec, split_enabled=True, split_frames=65,
                           split_overlap=21))
    client = FakeClient(OOM)
    with pytest.raises(RetrySmaller):
        Overnight(stall_minutes=5, split_limit=65).run(shot, client, CancellationToken(), lambda: None)
    assert len(client.requests) == 1


@pytest.mark.parametrize("hold", [1, 2, 3, 4, 8])
def test_planned_ranges_respect_cap_and_exact_overlap_even_with_uneven_tails(hold):
    for limit, shared in ((32, 8), (65, 21), (200, 40), (208, 40)):
        for length in (limit + 1, 2 * limit - shared, 2 * limit - shared + 1, 693, 700, 100_000):
            ranges = split_sections(-7, length - 8, hold, limit, shared)
            assert ranges[0][0] == -7 and ranges[-1][-1] == length - 8
            assert len(ranges) == 1 + (length - shared - 1) // (limit - shared)
            assert all(shared < b - a + 1 <= limit for a, b in ranges)
            assert all(b - c + 1 == shared for (_, b), (c, _) in pairwise(ranges))
            assert all(b < c for (_, b), (c, _) in zip(ranges, ranges[2:]))


def test_saved_samples_get_one_identical_request_before_splitting(tmp_path):
    shot = _shot(tmp_path, 17)
    state = Overnight(5)
    client = FakeClient(SAVED_OOM, .25)
    result = state.run(shot, client, CancellationToken(), lambda: None)
    assert client.requests == [shot.request, shot.request]
    assert state.attempts == 2 and state.verified == 17 and not result.get("split")


def test_second_saved_samples_oom_after_restart_falls_back_to_sections(tmp_path):
    shot = _shot(tmp_path, 17)
    state = Overnight(5)
    client = FakeClient(SAVED_OOM, SAVED_OOM, .25, .75)

    def interrupt():
        if state.remote_id == "2":
            raise RuntimeError("interrupted during decode retry")

    with pytest.raises(RuntimeError, match="interrupted during decode retry"):
        state.run(shot, client, CancellationToken(), interrupt)
    restored = Overnight(**json.loads(json.dumps(asdict(state))))
    result = restored.run(shot, client, CancellationToken(), lambda: None)
    assert client.requests[:2] == [shot.request, shot.request]
    assert [(r.first_frame, r.last_frame) for r in client.requests[2:]] == [
        (1001, 1012), (1005, 1017),
    ]
    assert restored.attempts == 4 and result["split"] and restored.verified == 17


def test_cancel_before_saved_decode_retry_prevents_another_submission(tmp_path):
    shot = _shot(tmp_path, 9)
    state, token, client = Overnight(5), CancellationToken(), FakeClient(SAVED_OOM)

    def stop():
        if state.decode_retry:
            token.cancel()

    with pytest.raises(KyvenError) as failure:
        state.run(shot, client, token, stop)
    assert failure.value.code == ErrorCode.CANCELLED
    assert client.requests == [shot.request] and not state.core


def test_oom_recovers_with_one_crop_and_smooth_overlaps_across_restart(tmp_path):
    shot = _shot(tmp_path, 216)
    client = FakeClient(OOM, 0, .5, 1)
    saved = Overnight(stall_minutes=5)

    def interrupt():
        if saved.remote_id == "3":  # One verified section and one live job.
            raise RuntimeError("web host stopped")

    with pytest.raises(RuntimeError, match="web host stopped"):
        saved.run(shot, client, CancellationToken(), interrupt)
    assert client.requests[0] == shot.request
    assert saved.core == 96 and len(saved.results) == 1
    assert not list(shot.request.output_dir.glob("alpha.*.exr"))
    restored = Overnight(**json.loads(json.dumps(asdict(saved))))
    result = restored.run(shot, client, CancellationToken(), lambda: None)
    assert result["split"] and "out of memory" in result["recovery_reason"]
    assert restored.attempts == 4 and restored.verified == result["output_count"] == 216
    parts = client.requests[1:]
    assert [(p.first_frame, p.last_frame) for p in parts] == [
        (1001, 1096), (1049, 1168), (1121, 1216),
    ]
    for part in parts:
        assert part.roi == (1, 0, 10, 7) and part.context_padding == 0
        assert part.crop_mode == "manual" and part.mask_pattern is None
        assert part.source_pattern == shot.request.source_pattern and part.artist_sequence
        assert (part.frame_hold, part.window, part.long_edge, part.seed, part.overlap_percent,
                part.fps) == (4, 97, 960, 123, 25, 23.976)

    output = shot.request.output_dir
    assert sorted(output.glob("alpha.*.exr")) == [output / f"alpha.{n}.exr" for n in shot.frames]
    samples = {}
    for n in shot.frames:
        alpha = read_exr(output / f"alpha.{n}.exr")[1]["A"]
        assert alpha[2, 2] == (n % 256) / 256
        samples[n] = float(alpha[1, 1])
    assert samples[1001] == 0 and samples[1216] == 1
    for start, base in [(1049, 0), (1121, .5)]:
        overlap = [samples[start + i] for i in range(48)]
        assert overlap[:8] == [base] * 8 and overlap[-8:] == [base + .5] * 8
        assert np.all(np.diff(overlap[7:41]) > 0)
        t = np.arange(1, 33) / 33
        np.testing.assert_allclose(overlap[8:40], base + .5 * t**2 * (3 - 2 * t), atol=.00025)
    resumed = Overnight(**asdict(restored))
    assert resumed.run(shot, client, CancellationToken(), lambda: None) == result
    assert len(client.requests) == 4


def test_short_shot_uses_only_available_real_handles_and_stops_at_minimum(tmp_path):
    assert sections(1001, 1009, 96) == [(1001, 1006), (1003, 1009)]
    shot = _shot(tmp_path, 8)
    client = FakeClient(OOM)
    with pytest.raises(RetrySmaller):
        Overnight(5).run(shot, client, CancellationToken(), lambda: None)
    assert client.requests == [shot.request]


@pytest.mark.parametrize(("response", "error"), [
    ({"status": "failed", "error": {"message": "Invalid input mask"}}, ValueError),
    ({"status": "failed", "error": {"message": "Alpha Gen stopped with saved samples."}}, ValueError),
    ({"status": "unknown"}, RemoteUncertain),
    ({"status": "cancelled"}, KyvenError),
])
def test_user_and_protocol_errors_do_not_start_recovery(tmp_path, response, error):
    shot = _shot(tmp_path, 9)
    client = FakeClient(response)
    state = Overnight(5)
    with pytest.raises(error) as failure:
        state.run(shot, client, CancellationToken(), lambda: None)
    assert type(failure.value) is error
    assert not state.core and client.requests == [shot.request]


def test_manual_cancel_after_submission_never_splits(tmp_path):
    shot = _shot(tmp_path, 9)
    token = CancellationToken()
    state = Overnight(5)
    client = FakeClient(OOM)

    def stop():
        if state.remote_id:
            token.cancel()

    with pytest.raises(KyvenError) as failure:
        state.run(shot, client, token, stop)
    assert failure.value.code == ErrorCode.CANCELLED
    assert client.cancelled == ["1"] and client.requests == [shot.request] and not state.core
