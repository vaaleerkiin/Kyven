"""Exercise project persistence through independent authenticated browser requests."""
from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection

import pytest
from test_alpha_web import FakeClient, post

from kyven.alpha_web.app import WebServer

FILENAME = "kyven.project.json"


@contextmanager
def _session():
    with WebServer(FakeClient(), port=0) as web:
        thread = threading.Thread(target=web.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        try:
            yield web
            assert post(web, "jobs")["jobs"] == []
            assert not web.client.payloads
        finally:
            web.shutdown()
            thread.join()


def _batch(folder, count=1):
    items = []
    for i in range(count):
        name = f"Шот {i:03d}"
        spec = {
            "source_pattern": str(folder / "plates" / f"{name}.####.exr"),
            "name": name, "version": "v003", "first_frame": 1001, "last_frame": 1080,
            "color_space": "S-Log3 S-Gamut3.Cine", "ocio_config": "", "override": "",
            "frame_hold": 4, "long_edge": 1280, "window": 97, "overlap_percent": 25,
            "fps": 23.976, "seed": "9223372036854775807", "overwrite": False,
            "crop_mode": "manual", "roi": [20, 40, 600, 800], "context_padding": 64,
            "mask_pattern": "",
        }
        items.append({"spec": spec, "frame": 1001 + i})
    return {"items": items, "current": count - 1, "master": -1, "overnight": False,
            "stall_minutes": None}


def test_65_shots_round_trip_across_sessions_without_reading_media_or_starting_jobs(tmp_path):
    folder = tmp_path / "Проект 65"
    root = {"root": str(folder)}
    batch = _batch(tmp_path, 65)
    batch.update(master=3, overnight=True, stall_minutes=60)
    batch["items"][0].update(single=True, renderFrame=1035, id="a" * 32)
    batch["items"][1].update(single=False, done=True, id="b" * 32)
    batch["items"][2]["spec"].update(override=str(tmp_path / "other"), roi=None, crop_mode="full")
    batch["items"][3]["spec"].update(web_id="master", count=80, missing=0, frame_hold=3,
                                     split_enabled=True, split_frames=200, split_overlap=40)
    with _session() as web:
        assert post(web, "init")["project_supported"] is True
        assert post(web, "project/load", root) == {"project": None, "revision": None}
        assert not folder.exists()
        data = {**root, "project": batch, "revision": None}
        post(web, "project/save", data, expected=403, Authorization="")
        assert not folder.exists()
        saved = post(web, "project/save", data)
        path = folder / FILENAME
        assert list(folder.iterdir()) == [path]
        contents = path.read_bytes()
        assert saved == {"revision": hashlib.sha256(contents).hexdigest()}
        assert json.loads(contents) == {"format": "kyven-alpha-web", "version": 1, "project": batch}
        assert web.token.encode() not in contents
        assert not (tmp_path / "other").exists()
    with _session() as reopened:
        assert post(reopened, "project/load", root) == {"project": batch, **saved}
        assert path.read_bytes() == contents


def test_empty_project_is_distinct_from_missing_and_can_be_cleared(tmp_path):
    root = {"root": str(tmp_path)}
    with _session() as web:
        assert post(web, "project/load", root) == {"project": None, "revision": None}
        first = post(web, "project/save", {**root, "project": _batch(tmp_path), "revision": None})
        empty = _batch(tmp_path, 0)
        cleared = post(web, "project/save", {**root, "project": empty, **first})
        assert cleared != first and cleared["revision"]
        assert post(web, "project/load", root) == {**cleared, "project": empty}


def test_two_writers_cannot_replace_the_same_revision(tmp_path):
    root = {"root": str(tmp_path)}
    ready = threading.Barrier(2)
    with _session() as web:
        initial = {**root, "project": _batch(tmp_path), "revision": None}
        saved = post(web, "project/save", initial)
        post(web, "project/save", initial, expected=409)

        def write(count):
            batch = _batch(tmp_path, count)
            body = json.dumps({**root, **saved, "project": batch})
            headers = {"Authorization": f"Bearer {web.token}", "Origin": web.origin,
                       "Content-Type": "application/json"}
            client = HTTPConnection(*web.server_address, timeout=5)
            try:
                ready.wait(timeout=5)
                client.request("POST", "/api/project/save", body, headers)
                response = client.getresponse()
                return response.status, json.loads(response.read()), batch
            finally:
                client.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(write, (2, 3)))
        assert sorted(status for status, _, _ in results) == [200, 409]
        (_, revision, winner), (_, conflict, _) = sorted(results)
        assert conflict["error"] and revision["revision"] != saved["revision"]
        post(web, "project/save", {**initial, **saved}, expected=409)
        assert post(web, "project/load", root) == {**revision, "project": winner}
        assert list(tmp_path.iterdir()) == [tmp_path / FILENAME]


@pytest.mark.parametrize("contents", [
    b"", b'{"partial":', b'{"format":"unrelated","version":1,"project":{}}',
    b'{"format":"kyven-alpha-web","version":999,"project":{}}',
    b'{"format":"kyven-alpha-web","version":1,"project":{"items":"invalid"}}',
])
def test_invalid_or_foreign_file_is_preserved_even_with_matching_revision(tmp_path, contents):
    path = tmp_path / FILENAME
    path.write_bytes(contents)
    root = {"root": str(tmp_path)}
    with _session() as web:
        post(web, "project/load", root, expected=400)
        post(web, "project/save", {**root, "project": _batch(tmp_path),
                                   "revision": hashlib.sha256(contents).hexdigest()}, expected=400)
    assert path.read_bytes() == contents


def test_invalid_batch_cannot_replace_good_project(tmp_path):
    batch = _batch(tmp_path)
    item = batch["items"][0]
    root = {"root": str(tmp_path)}
    with _session() as web:
        saved = post(web, "project/save", {**root, "revision": None, "project": batch})
        for invalid in (
            None, {}, {**batch, "items": {}}, {**batch, "current": True},
            {**batch, "current": 1}, {**batch, "master": -2},
            {**batch, "overnight": "true"}, {**batch, "stall_minutes": False},
            {**batch, "items": [{**item, "frame": "1001"}]},
            {**batch, "items": [{**item, "job": {"status": "queued"}}]},
            {**batch, "items": [{**item, "spec": {}}]},
            {**batch, "items": [{**item, "spec": {**item["spec"], "output_root": "other"}}]},
            {**batch, "token": "private"},
        ):
            post(web, "project/save", {**root, **saved, "project": invalid}, expected=400)
        assert post(web, "project/load", root) == {**saved, "project": batch}


def test_deleted_project_cannot_be_recreated_by_stale_autosave(tmp_path):
    root = {"root": str(tmp_path)}
    data = {**root, "revision": None, "project": _batch(tmp_path)}
    with _session() as web:
        saved = post(web, "project/save", data)
        path = tmp_path / FILENAME
        path.unlink()
        post(web, "project/save", {**data, **saved}, expected=409)
        assert not path.exists()


def test_project_requires_an_absolute_folder_without_parent_traversal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with _session() as web:
        for root in ("", "  ", "relative", str(tmp_path / "child" / ".." / "outside")):
            post(web, "project/load", {"root": root}, expected=400)
            post(web, "project/save", {"root": root, "revision": None,
                                       "project": _batch(tmp_path)}, expected=400)
    assert not list(tmp_path.iterdir())


def test_non_regular_project_path_is_not_replaced(tmp_path):
    root = {"root": str(tmp_path)}
    folder = tmp_path / FILENAME
    folder.mkdir()
    with _session() as web:
        post(web, "project/load", root, expected=400)
        post(web, "project/save", {**root, "revision": None, "project": _batch(tmp_path)}, expected=400)
    assert folder.is_dir() and not list(folder.iterdir())


def test_project_file_cannot_redirect_to_another_folder(tmp_path):
    folder = tmp_path / "batch"
    folder.mkdir()
    with _session() as web:
        saved = post(web, "project/save", {"root": str(tmp_path), "project": _batch(tmp_path),
                                          "revision": None})
        original = tmp_path / FILENAME
        contents = original.read_bytes()
        link = folder / FILENAME
        try:
            link.symlink_to(original)
        except OSError as exc:
            pytest.skip(f"Cannot create a test symlink here: {exc}")
        post(web, "project/load", {"root": str(folder)}, expected=400)
        post(web, "project/save", {"root": str(folder), "project": _batch(tmp_path, 2), **saved},
             expected=400)
    assert link.is_symlink() and original.read_bytes() == contents
