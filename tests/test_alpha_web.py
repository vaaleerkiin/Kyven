"""Exercise the browser API and its queue with synthetic plates and a stand-in engine."""
from __future__ import annotations

import base64
import io
import json
import threading
import time
from http.client import HTTPConnection

import numpy as np
import pytest
from PIL import Image

from kyven.alpha_web.app import WebServer
from kyven.alpha_web.shots import Shot
from kyven.cancellation import CancellationToken
from kyven.errors import KyvenError
from kyven.ltx_alpha.request import AlphaRequest


class FakeClient:
    def __init__(self):
        self.payloads = []
        self.errors = {}
        self.cancelled = []
        self.hold = False
        self.started = threading.Event()

    def health(self):
        return {"service": "kyven"}

    def submit_ltx_alpha(self, payload):
        request = AlphaRequest.from_payload(payload)
        assert all(path.is_file() for path in request.inputs())
        self.payloads.append(payload)
        return str(len(self.payloads))

    def job(self, job_id):
        if job_id in self.cancelled:
            return {"status": "cancelled"}
        if job_id in self.errors:
            return {"status": "failed", "error": self.errors[job_id]}
        if self.hold:
            self.started.set()
            return {"status": "running", "progress": .25, "progress_message": "Sampling"}
        return {"status": "succeeded", "result": {"cached": False, "id": job_id}}

    def cancel(self, job_id):
        self.cancelled.append(job_id)


@pytest.fixture
def web():
    with WebServer(FakeClient(), port=0) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture
def shot(tmp_path):
    def create(name="plate", **settings):
        for frame, point in [(1001, (1, 2)), (1002, (7, 4))]:
            image = Image.new("RGBA", (12, 8), (64, 0, 0, 0))
            image.putpixel(point, (64, 0, 0, 1))
            image.save(tmp_path / f"{name}.{frame}.png")
        return {"source_pattern": str(tmp_path / f"{name}.####.png"), "first_frame": 1001,
                "last_frame": 1002, "color_space": "sRGB", "name": name, "version": "v001",
                "output_root": str(tmp_path / "out"), **settings}
    return create


def post(web, method, data=None, expected=200, **headers):
    client = HTTPConnection(*web.server_address, timeout=5)
    auth = {"Authorization": f"Bearer {web.token}", "Origin": web.origin,
            "Content-Type": "application/json"}
    try:
        client.request("POST", f"/api/{method}", json.dumps({} if data is None else data),
                       {**auth, **headers})
        response = client.getresponse()
        result = json.loads(response.read())
        assert response.status == expected, result
        assert response.getheader("Cache-Control") == "no-store"
        assert web.token not in json.dumps(result)
        if expected != 200:
            assert result["error"]
        return result
    finally:
        client.close()


def finished(web):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        jobs = post(web, "jobs")["jobs"]
        if jobs and all(j["status"] in {"succeeded", "cancelled", "failed"} for j in jobs):
            return jobs
        time.sleep(.02)
    pytest.fail(f"Jobs did not finish: {jobs}")


def test_english_page_and_assets_are_available_without_exposing_credentials(web):
    for path, mime in (("/", "text/html"), ("/app.css", "text/css"), ("/kyven.png", "image/png"),
                       ("/app.js", "text/javascript"), ("/viewer.js", "text/javascript")):
        client = HTTPConnection(*web.server_address, timeout=5)
        try:
            client.request("GET", path)
            response = client.getresponse()
            body = response.read()
            assert response.status == 200 and body
            assert response.headers.get_content_type() == mime
            assert web.token.encode() not in body
            if path == "/":
                assert b'lang="en"' in body
                assert b"Run Queue" in body and b"Add Shots" in body
        finally:
            client.close()


def test_http_session_validation_and_settings(web):
    assert web.server_address[0] == "127.0.0.1"
    assert web.url == web.origin + "/#" + web.token
    post(web, "init", expected=403, Origin="http://example.invalid")
    post(web, "init", expected=403, Host="example.invalid")
    post(web, "init", expected=403, Authorization="")
    post(web, "init", expected=403, Authorization="Bearer other")
    post(web, "init", expected=400, **{"Content-Type": "text/plain"})
    post(web, "init", [], expected=400)
    init = post(web, "init")
    assert init["health"] == {"service": "kyven"} and not init["jobs"]
    assert "sRGB" in init["spaces"] and 57 in init["windows"] and init["holds"] == [1, 2, 3, 4, 8]
    assert post(web, "colors", {"config": ""})["spaces"] == init["spaces"]
    data = {"count": 49, "window": 57, "hold": 4, "overlap": 25}
    assert post(web, "workload", data) == {
        "held": 193, "padded": 193, "windows": 4, "frames_per_step": 228}
    assert post(web, "workload", {"count": 73, "window": 145, "hold": 3, "overlap": 50}) == {
        "held": 217, "padded": 217, "windows": 2, "frames_per_step": 290}
    post(web, "workload", {**data, "window": 10}, expected=400)


def test_planned_split_preview_counts_all_windows_and_live_joins(web):
    assert post(web, "init")["split_supported"]
    settings = {"first_frame": 1001, "count": 693, "window": 257, "hold": 3, "overlap": 50,
                "split_enabled": True, "split_frames": 200, "split_overlap": 40}
    plan = post(web, "workload", settings)
    assert plan["sections"] == [[1001, 1168], [1129, 1304], [1265, 1432],
                                [1393, 1560], [1521, 1693]]
    assert plan["blends"][0] == [1135, 1162]
    assert plan["windows"] == 15 and plan["frames_per_step"] == 15 * 257
    assert len(post(web, "workload", {**settings, "split_frames": 208})["sections"]) == 4
    for count in (1, 200):
        assert "sections" not in post(web, "workload", {**settings, "count": count})
    for bad in ({"split_enabled": 1}, {"split_frames": True}, {"split_frames": 0},
                {"split_overlap": 0}, {"split_overlap": 67}, {"split_overlap": 8.5}):
        post(web, "workload", {**settings, **bad}, expected=400)


def test_discover_and_preview_do_not_require_output_or_start_jobs(web, tmp_path, shot):
    spec = shot(crop_mode="auto", context_padding=1, color_space="Linear Rec.709")
    del spec["output_root"]
    row, = post(web, "discover", {"path": str(tmp_path)})["shots"]
    assert (row["first_frame"], row["last_frame"], row["count"]) == (1001, 1002, 2)
    data = post(web, "preview", {"spec": spec, "frame": 1001})
    assert data["source_size"] == [12, 8] and data["processing_roi"] == [0, 1, 3, 4]
    assert data["content_size"] == [3, 3] and data["canvas"] == [64, 64]
    with Image.open(io.BytesIO(base64.b64decode(data["image"]))) as image:
        assert image.getpixel((0, 0)) == (137, 0, 0)
    post(web, "preview", {"spec": spec, "frame": 1003}, expected=400)
    assert not web.client.payloads and not (tmp_path / "out").exists()


def test_playback_proxies_reuse_color_only_until_pause_and_keep_original_roi(
    web, tmp_path, shot,
):
    spec = shot(crop_mode="manual", roi=[200, 80, 1200, 900], context_padding=0)
    for frame in (1001, 1002):
        Image.new("RGB", (1600, 1000), (64, 64, 64)).save(tmp_path / f"plate.{frame}.png")
    data = {"spec": spec, "playback": True}
    for frame in (1001, 1002):
        proof = post(web, "preview", {**data, "frame": frame})
        assert proof["source_size"] == [1600, 1000]
        assert proof["processing_roi"] == spec["roi"] and proof["mime"] == "image/jpeg"
        with Image.open(io.BytesIO(base64.b64decode(proof["image"]))) as image:
            assert image.size == (768, 480) and image.getpixel((0, 0)) == (64, 64, 64)
    assert web._preview_transform.cache_info().hits == 1
    spec["color_space"] = "Linear Rec.709"
    proof = post(web, "preview", {**data, "frame": 1001})
    with Image.open(io.BytesIO(base64.b64decode(proof["image"]))) as image:
        assert image.getpixel((0, 0)) == (137, 137, 137)
    still = post(web, "preview", {"spec": spec, "frame": 1002})
    with Image.open(io.BytesIO(base64.b64decode(still["image"]))) as image:
        assert image.size == (1280, 800) and still["mime"] == "image/png"
    assert not web.client.payloads and not (tmp_path / "out").exists()


def test_preview_preserves_fractional_exr_coverage_in_each_mode(web, shot):
    exr = pytest.importorskip("OpenEXR")
    spec = shot()
    request = {"spec": spec, "frame": 1001, "mode": "alpha"}
    post(web, "preview", request, expected=400)
    target = Shot.parse(spec).request.output_dir / "alpha.1001.exr"
    target.parent.mkdir(parents=True)
    exr.File({}, {"A": np.full((8, 12), .5, dtype=np.float16)}).write(str(target))
    for mode, pixel in [("alpha", 128), ("rgba", (64, 0, 0, 128)), ("cutout", (32, 0, 0))]:
        data = post(web, "preview", {**request, "mode": mode})
        with Image.open(io.BytesIO(base64.b64decode(data["image"]))) as image:
            assert image.getpixel((0, 0)) == pixel
        if mode in {"alpha", "rgba"}:
            proxy = post(web, "preview", {**request, "mode": mode, "playback": True})
            assert proxy["mime"] == "image/png" and proxy["image"] == data["image"]


def test_render_two_shots_maps_each_request_and_survives_reload(web, tmp_path, shot):
    mask = tmp_path / "crop.png"
    Image.new("L", (12, 8), 1).save(mask)
    first = shot("A", crop_mode="auto", mask_pattern=str(mask), context_padding=3,
                 long_edge=960, window=97, frame_hold=4, overlap_percent=25, fps=23.976,
                 seed="9223372036854775807", output_dir="ignored", artist_sequence=False)
    second = shot("B", crop_mode="manual", roi=[1, 2, 9, 6], color_space="Linear Rec.709", frame_hold=3)
    queued = post(web, "submit", {"shots": [first, second]})["jobs"]
    jobs = finished(web)
    assert [j["id"] for j in jobs] == [j["id"] for j in queued]
    assert all(j["status"] == "succeeded" and j["progress"] == 1 for j in jobs)
    assert [j["spec"] for j in post(web, "init")["jobs"]] == [first, second]
    assert all("spec" not in job for job in jobs)
    a, b = [AlphaRequest.from_payload(p) for p in web.client.payloads]
    assert b.frame_hold == 3
    assert (a.seed, a.fps, a.long_edge, a.frame_hold, a.window, a.overlap_percent) == (
        2**63 - 1, 23.976, 960, 4, 97, 25)
    assert (a.crop_mode, a.context_padding, b.crop_mode, b.roi) == ("auto", 3, "manual", (1, 2, 9, 6))
    assert a.artist_sequence and b.artist_sequence and b.mask_pattern is None
    assert a.output_dir == tmp_path / "out" / "A" / "v001"
    assert b.output_dir == tmp_path / "out" / "B" / "v001"
    with Image.open(next(a.sources(a.mask_pattern))) as guide:
        assert guide.getbbox() == (0, 0, 12, 8) and guide.getpixel((0, 0)) == 255
    for request, red in [(a, 64), (b, 137)]:
        with Image.open(next(request.sources())) as image:
            assert image.mode == "RGB" and image.getpixel((0, 0)) == (red, 0, 0)


def test_current_frame_preserves_web_range_and_prepares_only_selected_slog3_frame(web, shot, tmp_path):
    ocio = pytest.importorskip("PyOpenColorIO")
    space = "S-Log3 S-Gamut3.Cine"
    spec = shot(color_space=space, web_range=[1001, 1002], first_frame=1002, last_frame=1002)
    sample = (102, 82, 71)
    Image.new("RGB", (12, 8), sample).save(tmp_path / "plate.1002.png")

    queued, = post(web, "submit", {"shots": [spec]})["jobs"]
    job, = finished(web)
    assert job["id"] == queued["id"] and job["status"] == "succeeded", job
    restored, = post(web, "init")["jobs"]
    assert restored["id"] == queued["id"] and restored["spec"] == spec
    payload, = web.client.payloads
    assert "web_range" not in payload and "color_space" not in payload
    request = AlphaRequest.from_payload(payload)
    assert request.first_frame == request.last_frame == 1002
    prepared, = request.sources()
    assert list(prepared.parent.glob("*.png")) == [prepared]

    # Compare the actual model input to OCIO's direct camera-to-sRGB transform.
    config = ocio.Config.CreateFromBuiltinConfig("studio-config-v2.2.0_aces-v1.3_ocio-v2.4")

    def reference(source):
        cpu = config.getProcessor(source, "sRGB Encoded Rec.709 (sRGB)").getDefaultCPUProcessor()
        return np.rint(np.array(cpu.applyRGB([v / 255 for v in sample])) * 255)

    with Image.open(prepared) as image:
        assert image.mode == "RGB"
        pixel = image.getpixel((0, 0))
    np.testing.assert_allclose(pixel, reference(space), atol=1)
    assert not np.allclose(pixel, reference("S-Log3 S-Gamut3"), atol=1)


def test_cancel_active_and_queued_and_reject_duplicate_version(web, shot):
    web.client.hold = True
    a, b = shot("A"), shot("B")
    running, pending = post(web, "submit", {"shots": [a, b]})["jobs"]
    assert web.client.started.wait(5)
    post(web, "submit", {"shots": [a]}, expected=400)
    post(web, "cancel", {"id": pending["id"]})
    post(web, "cancel", {"id": running["id"]})
    assert [j["status"] for j in finished(web)] == ["cancelled", "cancelled"]
    assert web.client.cancelled == ["1"] and len(web.client.payloads) == 1


def test_preparation_reuses_only_verified_inputs_and_refresh_skips_cache(web, tmp_path, shot):
    spec = shot(crop_mode="auto", context_padding=0)

    def prepare(action="prepare"):
        post(web, "submit", {"shots": [spec], "action": action})
        result = finished(web)[-1]
        assert result["status"] == "succeeded", result
        return result["result"]

    first = prepare()
    assert first["reused"] == 0 and first["processing_roi"] == [1, 2, 8, 5]
    assert prepare()["reused"] == 2
    Image.new("RGB", (12, 8), "blue").save(tmp_path / "plate.1002.png")
    changed = prepare()
    assert changed["reused"] == 1 and changed["processing_roi"] == [1, 2, 2, 3]
    cached = next(Shot.parse(spec).request.sources())
    cached.write_bytes(b"damaged")
    assert prepare()["reused"] == 1
    assert prepare("refresh")["reused"] == 0
    spec["color_space"] = "Linear Rec.709"
    assert prepare()["reused"] == 0
    assert not web.client.payloads


def test_invalid_specs_and_batch_collisions_are_rejected_before_enqueue(web, shot):
    a, b = shot("A"), shot("B")
    for changes in ({"name": "../B"}, {"version": ".."}, {"name": "a/b"},
                    {"version": "x%04d"}, {"output_root": "relative"}, {"last_frame": 101001},
                    {"source_pattern": "relative.png"}, {"window": 24}, {"seed": str(2**63)},
                    {"name": "A"}, {"crop_mode": "auto", "mask_pattern": str(
                        Shot.parse(a).request.output_dir / "mask.png")}):
        post(web, "submit", {"shots": [a, {**b, **changes}]}, expected=400)
    assert not post(web, "jobs")["jobs"] and not web.client.payloads


def test_overwrite_requires_opt_in_and_never_allows_source_alias(shot):
    spec = shot()
    task = Shot.parse(spec)
    target = task.request.output_dir / "alpha.1001.exr"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"keep")
    token = CancellationToken()
    with pytest.raises(ValueError, match="alpha.1001.exr"):
        task.validate_paths(token, render=True)
    Shot.parse({**spec, "overwrite": True}).validate_paths(token, render=True)
    alias = Shot.parse({**spec, "source_pattern": str(target), "overwrite": True})
    with pytest.raises(KyvenError):
        alias.validate_paths(token, render=True)
    assert target.read_bytes() == b"keep"


def test_missing_frame_and_worker_error_do_not_stop_the_batch(web, shot):
    bad = shot("A", last_frame=1003)
    web.client.errors["1"] = {"message": "No model.", "technical_detail": "Adapter missing.",
                              "suggested_action": "Open Model Manager."}
    post(web, "submit", {"shots": [bad, shot("B"), shot("C")]})
    first, second, third = finished(web)
    assert first["status"] == "failed" and "1003" in first["error"]
    assert second["status"] == "failed"
    assert second["error"] == "No model. Adapter missing. Open Model Manager."
    assert third["status"] == "succeeded" and len(web.client.payloads) == 2
