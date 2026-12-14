"""Fault injection at the file boundary, with no mapped drive, model or SMB server required."""
from __future__ import annotations

import hashlib
import logging
import os
import sqlite3
import sys
import tempfile
import threading
from pathlib import Path, PureWindowsPath
from unittest.mock import Mock

import pytest
from PIL import Image

from kyven import atomic_io, cache_layout, cache_manifest, input_index
from kyven.cancellation import CancellationToken
from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import file_sha256
from kyven.ltx_alpha import network_cache, sequence_cache
from kyven.ltx_alpha.request import AlphaRequest
from kyven.ltx_alpha.service import AlphaService
from kyven.segment.providers.registry import ProviderRegistry

sys.path.insert(0, str(Path(__file__).parents[1] / "hosts" / "nuke"))
from kyven_nuke import cache_io, input_cache


def disconnected(code=59):
    exc = OSError("SMB session interrupted")
    exc.winerror = code
    return exc


@pytest.fixture
def share(tmp_path, monkeypatch):
    root, local = tmp_path / "share", tmp_path / "local"
    root.mkdir()
    local.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(local))
    for module in (atomic_io, cache_layout, cache_manifest, input_index, sequence_cache,
                   network_cache, cache_io):
        monkeypatch.setattr(module, "is_windows_share", lambda path: path.is_relative_to(root))
    monkeypatch.setattr(atomic_io, "_wait", Mock())
    return root


@pytest.mark.parametrize("path", [r"\\10.0.3.100\smbshare\shot\v001", r"\\?\UNC\studio\render\a",
                                  "//studio/render/cache/v001"])
def test_unc_and_extended_unc_paths_are_shares(path):
    assert atomic_io.is_windows_share(PureWindowsPath(path))


def test_recovery_progress_and_diagnostics_identify_attempt_code_path_and_traceback(share, caplog):
    token = CancellationToken()
    token.report_progress(.85, "Publishing")
    messages = []
    attempt = Mock(side_effect=[disconnected(59), disconnected(64), disconnected(121), 42])
    with atomic_io.io_context(progress=messages.append), caplog.at_level(logging.WARNING):
        assert atomic_io.retry_share_io(attempt, path=share, action="open input") == 42
    assert [c.args[0] for c in atomic_io._wait.call_args_list] == [.25, .5, 1.]
    for index, code in enumerate((59, 64, 121)):
        assert f"Retry {index+1}/5 open input {share}" in messages[index]
        assert f"WinError {code}" in messages[index]
        assert caplog.records[index].exc_info
    assert "Recovered" in caplog.text and "Traceback" in caplog.text


@pytest.mark.parametrize("code", [2, 3, 5, 67, 87, 112, 123, 1326])
def test_permanent_failures_dont_retry(share, code):
    operation = Mock(side_effect=disconnected(code))
    with pytest.raises(OSError):
        atomic_io.retry_share_io(operation, path=share, action="write")
    operation.assert_called_once()
    atomic_io._wait.assert_not_called()


def test_create_write_read_and_cleanup_reopen_after_failure(share, monkeypatch):
    target = share / "v001" / "frame"
    calls = {}
    for method in ("mkdir", "write_bytes", "open", "unlink"):
        original = getattr(Path, method)

        def fail_once(path, *args, method=method, original=original, **kwargs):
            if path.is_relative_to(share) and method not in calls:
                calls[method] = path
                if method == "write_bytes":
                    original(path, b"partial")
                raise disconnected(64)
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, method, fail_once)
    atomic_io.write_atomic(target, b"complete")
    assert target.read_bytes() == b"complete"
    atomic_io.cleanup(target.parent / "unused.tmp")
    assert set(calls) == {"mkdir", "write_bytes", "open", "unlink"}
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.parametrize("lost_ack", [True, False])
def test_ambiguous_replace_checks_actual_destination_bytes(share, monkeypatch, lost_ack):
    incoming, target = share / "incoming", share / "target"
    target.write_bytes(b"old")
    incoming.write_bytes(b"new")
    real = os.replace

    def replace(src, dst):
        if lost_ack:
            real(src, dst)
        else:
            src.unlink()
        raise disconnected(121)

    monkeypatch.setattr(os, "replace", replace)
    if lost_ack:
        atomic_io.replace_with_retry(incoming, target)
        assert target.read_bytes() == b"new"
    else:
        with pytest.raises(OSError, match="Checksum"):
            atomic_io.replace_with_retry(incoming, target)
        assert target.read_bytes() == b"old"


def test_repeated_short_copy_never_publishes_or_truncates_good_result(share, tmp_path, monkeypatch):
    src = tmp_path / "completed"
    src.write_bytes(b"complete")
    dst = share / "result"
    dst.write_bytes(b"verified old frame")
    calls = []

    def truncated(source, target):
        assert target.parent == dst.parent and target != dst
        calls.append(target)
        target.write_bytes(b"part")

    monkeypatch.setattr(atomic_io.shutil, "copyfile", truncated)
    with pytest.raises(OSError, match="Checksum"):
        cache_layout.copy_atomic(src, dst)
    assert len(calls) == atomic_io._ATTEMPTS
    assert dst.read_bytes() == b"verified old frame" and list(share.iterdir()) == [dst]


def test_empty_source_cannot_replace_valid_frame(share, tmp_path):
    source, target = tmp_path / "empty", share / "frame"
    source.touch()
    target.write_bytes(b"old")
    with pytest.raises(OSError, match="empty file"):
        cache_layout.copy_atomic(source, target)
    assert target.read_bytes() == b"old"


@pytest.mark.parametrize("lost_ack", [True, False])
def test_private_generation_mkdir_only_adopts_its_own_directory(share, tmp_path, monkeypatch, lost_ack):
    destination = share / "generation"
    (tmp_path / "alpha.0001.exr").write_bytes(b"matte")
    digest = hashlib.sha256(b"matte").hexdigest()
    mkdir = Path.mkdir

    def create(path, *args, **kwargs):
        mkdir(path, *args, **kwargs)
        if path == destination and not kwargs.get("exist_ok"):
            raise disconnected()

    def publish():
        network_cache.publish_frames(tmp_path, destination, ["alpha.%04d.exr"], 1,
                                     [digest], "{}", CancellationToken())

    if lost_ack:
        monkeypatch.setattr(Path, "mkdir", create)
        publish()
        assert (destination / "alpha.0001.exr").read_bytes() == b"matte"
        assert (share / "current.json").read_bytes() == b"{}"
    else:
        destination.mkdir()
        with pytest.raises(KyvenError):
            publish()
        assert destination.is_dir() and not list(destination.iterdir())
        assert not (share / "current.json").exists()


def test_retry_cancels_before_second_attempt(tmp_path):
    token = CancellationToken()
    token.report_progress(.91, "Verifying")
    operation = Mock(side_effect=disconnected())
    with token.cache_io(), pytest.raises(KyvenError) as failed:
        def cancel_on_retry():
            token.cancel()
            operation()
        atomic_io.retry_share_io(cancel_on_retry, path=tmp_path, action="commit")
    assert failed.value.code is ErrorCode.CANCELLED
    assert token.progress_snapshot()[0] == .91
    operation.assert_called_once()


def test_nuke_wait_pumps_events_and_cancels_without_calling_the_host_from_worker(tmp_path, monkeypatch):
    host = threading.get_ident()
    events, messages = [], []
    monkeypatch.setattr(cache_io, "is_windows_share", lambda _: True)
    monkeypatch.setattr(cache_io, "_events", lambda: events.append(threading.get_ident()))

    def failing():
        assert threading.get_ident() != host
        raise disconnected(64)

    with cache_io.session(messages.append, lambda: bool(events)), pytest.raises(cache_io.Cancelled):
        cache_io.run(tmp_path, atomic_io.retry_share_io, failing, path=tmp_path, action="read")
    assert set(events) == {host}
    assert messages and f"read {tmp_path}" in messages[0]


def test_smb_preflight_does_not_inherit_health_timeout_or_resubmit(monkeypatch):
    from kyven_nuke import client

    host = client.NukeKyvenClient("http://127.0.0.1:18788", "test", timeout_seconds=1)
    opening = Mock(side_effect=TimeoutError("test"))
    monkeypatch.setattr(client.urllib.request, "urlopen", opening)
    for operation, args, timeout in (
        (host.health, (), 1),
        (host.submit_ltx_alpha, ({"source_pattern": r"\\studio\share\src.%04d.png"},), 60),
        (host.submit_ltx_clean_plate, ({},), 60),
        (host.cancel, ("id",), 1),
    ):
        opening.reset_mock()
        with pytest.raises(client.NukeKyvenClientError):
            operation(*args)
        opening.assert_called_once()
        assert opening.call_args.kwargs["timeout"] == timeout


def test_input_index_ioerr_reopens_stale_batched_connection(share, monkeypatch):
    path = share / "input.png"
    input_index.write(path, {"frame": 1})
    real = sqlite3.connect
    calls = []

    def connect(*args, **kwargs):
        calls.append(args[0])
        if len(calls) == 1:
            raise sqlite3.OperationalError("disk I/O error")
        return real(*args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", connect)
    with input_index.batch():
        assert input_index.read(path) == {"frame": 1}
        input_index.write(path, {"frame": 2})
    assert len(calls) == 2 and not list(share.rglob("*.corrupt-*"))


def test_inaccessible_receipt_is_not_a_cache_miss(share, monkeypatch):
    path = share / "input.png"
    read = Mock(side_effect=disconnected(121))
    monkeypatch.setattr(input_index.sqlite3, "connect", read)
    (share / "_kyven_work").mkdir()
    (share / "_kyven_work/inputs.sqlite3").touch()
    with pytest.raises(OSError):
        input_cache.ready(None, path, 1)
    assert read.call_count == atomic_io._ATTEMPTS


def test_shared_manifest_resumes_after_artifact_disconnect(share, monkeypatch):
    output = share / "frame.png"
    old = b"previous"
    output.write_bytes(old)
    original = atomic_io.shutil.copyfile

    def offline(src, target):
        if target.is_relative_to(share):
            target.write_bytes(b"broken")
            raise disconnected()
        return original(src, target)

    with monkeypatch.context() as patch:
        patch.setattr(atomic_io.shutil, "copyfile", offline)
        with pytest.raises(KyvenError) as failed, cache_manifest.staged_result(
                output, "new", {"score": 1}, [output], check_cancelled=lambda: None) as files:
            Image.new("L", (4, 4), 77).save(files[output])
    assert failed.value.code is ErrorCode.OUTPUT_FAILED
    assert output.read_bytes() == old
    assert cache_manifest.read_valid_manifest(output, "different", [output]) is None
    restored = cache_manifest.read_valid_manifest(output, "new", [output])
    assert restored["metadata"]["score"] == 1
    with Image.open(output) as frame:
        assert frame.getpixel((1, 1)) == 77
    assert not list(Path(tempfile.gettempdir()).rglob(".pending.json"))


@pytest.fixture
def alpha(share, tmp_path, monkeypatch):
    from kyven.ltx_alpha import runtime, service

    cfg = {"source": str(tmp_path), "python": "python", "core": "fixture",
           "assets": {role: {"sha256": role} for role in runtime.FILES}, "library_key": "test"}
    monkeypatch.setattr(service, "configuration", lambda _: cfg)
    for frame in (1, 2):
        Image.new("RGB", (4, 4), "red").save(share / f"source.{frame:04d}.png")
    request = AlphaRequest(share / "source.%04d.png", share / "v001", 1, 2, artist_sequence=True)
    calls = []

    class Worker:
        def generate(self, python, job, token):
            calls.append(job)
            for name in ("source_pattern", "scratch", "stage", "conditioning_cache"):
                assert not Path(job[name]).is_relative_to(share)
            for frame in (1, 2):
                (Path(job["stage"]) / f"alpha.{frame:04d}.exr").write_bytes(f"new {frame}".encode())
            return {}

        def unload(self):
            pass

    registry = ProviderRegistry()
    registry.register(runtime.PROVIDER_ID, Worker)
    return lambda: AlphaService(registry, tmp_path), request, calls


@pytest.mark.parametrize("failure", ["copy", "replace", "manifest", "input_recheck"])
def test_artist_sequence_reconnect_after_exhaustion_without_second_inference(alpha, monkeypatch, failure):
    factory, request, calls = alpha
    first = request.output_dir / "alpha.0001.exr"
    second = request.output_dir / "alpha.0002.exr"
    first.parent.mkdir()
    first.write_bytes(b"old 1")
    second.write_bytes(b"old 2")
    copy, replace, opening = atomic_io.shutil.copyfile, os.replace, Path.open
    attempts = []

    def interrupt():
        attempts.append(1)
        raise disconnected(64)

    def transfer(src, dst):
        if failure == "copy" and src.name == second.name:
            dst.write_bytes(b"partial")
            interrupt()
        return copy(src, dst)

    def commit(src, dst):
        if (failure == "replace" and dst == second) or (
            failure == "manifest" and dst.parent.name == "manifests"
        ):
            interrupt()
        return replace(src, dst)

    def read(path, *args, **kwargs):
        if failure == "input_recheck" and calls and path == next(request.sources()):
            interrupt()
        return opening(path, *args, **kwargs)

    token = CancellationToken()
    with monkeypatch.context() as patch:
        patch.setattr(atomic_io.shutil, "copyfile", transfer)
        patch.setattr(os, "replace", commit)
        patch.setattr(Path, "open", read)
        with pytest.raises(KyvenError, match="Generated frames retained"):
            factory().run(request, token)
    assert len(attempts) == atomic_io._ATTEMPTS
    assert first.read_bytes() == b"old 1" and second.read_bytes() == b"old 2"
    assert not list(request.output_dir.rglob("*.tmp"))
    assert not list(request.output_dir.rglob("*.json"))
    assert len(list(Path(tempfile.gettempdir()).rglob(".pending.json"))) == 1
    result = factory().run(request, CancellationToken())
    assert len(calls) == 1 and result["cached"]
    assert Path(result["output_pattern"] % 1) == first
    assert first.read_bytes() == b"new 1" and second.read_bytes() == b"new 2"
    assert not list(Path(tempfile.gettempdir()).rglob(".pending.json"))
    assert factory().run(request, CancellationToken())["cached"] and len(calls) == 1


def test_manifest_disconnect_does_not_trigger_new_inference(alpha, monkeypatch):
    factory, request, calls = alpha
    factory().run(request, CancellationToken())
    original = Path.read_text

    def offline(path, **kwargs):
        if path.parent.name == "manifests":
            raise disconnected(121)
        return original(path, **kwargs)

    monkeypatch.setattr(Path, "read_text", offline)
    with pytest.raises(OSError):
        factory().run(request, CancellationToken())
    assert len(calls) == 1


def test_offline_during_rollback_keeps_originals_and_replays_after_reconnect(alpha, monkeypatch):
    factory, request, calls = alpha
    root = request.output_dir
    root.mkdir()
    first, second = root / "alpha.0001.exr", root / "alpha.0002.exr"
    first.write_bytes(b"old 1")
    second.write_bytes(b"old 2")
    offline = False
    replace = os.replace

    def commit(source, target):
        nonlocal offline
        if offline and target.is_relative_to(root):
            raise disconnected(64)
        replace(source, target)
        if target == second:
            # The server renamed the frame, then became unavailable before replying.
            offline = True
            raise disconnected(64)

    def unavailable(method):
        def guarded(path, *args, **kwargs):
            if offline and path.is_relative_to(root):
                raise disconnected(64)
            return method(path, *args, **kwargs)
        return guarded

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", commit)
        patch.setattr(Path, "stat", unavailable(Path.stat))
        patch.setattr(Path, "unlink", unavailable(Path.unlink))
        with pytest.raises(KyvenError, match="Generated frames retained"):
            factory().run(request, CancellationToken())
    backups = {path.read_bytes() for path in root.glob(".kyven-*.tmp")}
    assert {b"old 1", b"old 2"} <= backups
    assert not list(root.rglob("*.json"))
    assert factory().run(request, CancellationToken())["cached"]
    assert len(calls) == 1 and first.read_bytes() == b"new 1" and second.read_bytes() == b"new 2"
    assert not list(Path(tempfile.gettempdir()).rglob(".pending.json"))


def test_hash_read_restarts_from_zero(share, monkeypatch):
    source = share / "frame"
    source.write_bytes(b"abcdef")
    original = Path.open
    calls = []

    def interrupted(path, *args, **kwargs):
        stream = original(path, *args, **kwargs)
        calls.append(stream)
        if len(calls) == 1:
            stream.read = Mock(side_effect=[b"abc", disconnected(121)])
        return stream

    monkeypatch.setattr(Path, "open", interrupted)
    assert file_sha256(source, 3) == hashlib.sha256(b"abcdef").hexdigest()
    assert len(calls) == 2 and all(stream.closed for stream in calls)


@pytest.mark.skipif(os.name != "nt", reason="Uses Windows extended-length filenames")
def test_long_unc_names_only_get_an_extended_prefix_for_native_io():
    path = Path(r"\\studio\cache") / ("shot" * 50) / ("alpha" * 9 + ".exr")
    native = atomic_io.native_path(path)
    assert str(native) == "\\\\?\\UNC\\" + str(path)[2:]
    assert atomic_io.native_path(native) == native
    assert path.as_posix().startswith("//studio/cache/")


def test_disconnected_mapping_is_never_an_ordinary_cache_miss(share, monkeypatch):
    def offline(*args):
        exc = FileNotFoundError("unavailable share")
        exc.winerror = 53
        raise exc

    monkeypatch.setattr(Path, "stat", offline)
    with pytest.raises(atomic_io.RetryableIOError, match="WinError 53"):
        atomic_io.file_exists(share / "cached")


def test_lost_mkdir_ack_and_transient_scratch_cleanup(share, monkeypatch):
    mkdir, rmtree = Path.mkdir, atomic_io.shutil.rmtree
    calls = []

    def lost(path, **kwargs):
        mkdir(path, **kwargs)
        if not calls:
            calls.append(path)
            raise disconnected()

    def retry_cleanup(path):
        if len(calls) == 1:
            calls.append(path)
            raise disconnected(121)
        rmtree(path)

    monkeypatch.setattr(Path, "mkdir", lost)
    monkeypatch.setattr(atomic_io.shutil, "rmtree", retry_cleanup)
    with atomic_io.temporary_directory(share, ".test-") as directory:
        assert directory.is_dir()
    assert calls == [directory, directory] and not directory.exists()


def test_server_corruption_after_replace_restores_previous_revision(share, tmp_path, monkeypatch):
    real = os.replace
    calls = []
    output = share / "frame"
    output.write_bytes(b"old")
    source = tmp_path / "source"
    source.write_bytes(b"new")
    monkeypatch.setattr(os, "link", Mock(side_effect=OSError("hard links unavailable")))

    def corrupt(src, dst):
        real(src, dst)
        calls.append(dst)
        if len(calls) == 1:
            dst.write_bytes(b"truncated")

    monkeypatch.setattr(os, "replace", corrupt)
    with pytest.raises(OSError, match="Checksum"):
        cache_layout.copy_atomic(source, output)
    assert output.read_bytes() == b"old"
    assert calls == [output, output] and not list(share.rglob("*.tmp"))


def test_recovery_rejects_damaged_staging_or_changed_inputs(alpha, monkeypatch):
    factory, request, calls = alpha
    first = request.output_dir / "alpha.0001.exr"
    replace = os.replace

    def offline(src, target):
        if target == first:
            raise disconnected()
        replace(src, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", offline)
        with pytest.raises(KyvenError):
            factory().run(request, CancellationToken())
    pending, = Path(tempfile.gettempdir()).rglob(".pending.json")
    (pending.parent / first.name).write_bytes(b"damaged")
    assert not factory().run(request, CancellationToken())["cached"]
    assert first.read_bytes() == b"new 1" and len(calls) == 2
    assert not pending.exists()


def test_recovery_does_not_replace_a_frame_for_another_recipe(alpha, monkeypatch):
    factory, request, calls = alpha
    copy = atomic_io.shutil.copyfile

    def offline(src, target):
        if src.name == "alpha.0001.exr":
            raise disconnected()
        copy(src, target)

    with monkeypatch.context() as patch:
        patch.setattr(atomic_io.shutil, "copyfile", offline)
        with pytest.raises(KyvenError):
            factory().run(request, CancellationToken())
    Image.new("RGB", (4, 4), "blue").save(next(request.sources()))
    assert not factory().run(request, CancellationToken())["cached"]
    assert len(calls) == 2


def test_network_input_refresh_never_exposes_partial_pixels(share, monkeypatch):
    from types import SimpleNamespace

    from test_input_cache import Knob, Node

    writer, node = {"file": Knob("")}, Node()
    target = share / "source.tif"
    target.write_bytes(b"old")
    observed = []

    def render(writer, first, last):
        temporary = Path(writer["file"].value())
        assert not temporary.is_relative_to(share)
        temporary.write_bytes(b"rendered")
        observed.append(target.read_bytes())

    copy = atomic_io.shutil.copyfile

    def interrupt(src, dst):
        if len(observed) == 1:
            dst.write_bytes(b"partial")
            observed.append(target.read_bytes())
            raise disconnected(59)
        copy(src, dst)

    monkeypatch.setattr(atomic_io.shutil, "copyfile", interrupt)
    messages = []
    with cache_io.session(messages.append, lambda: False):
        input_cache.export_input(SimpleNamespace(execute=render), node, writer, 1, target, refresh=True)
        assert input_cache.ready(node, target, 1)
    assert messages and "WinError 59" in messages[0]
    assert observed == [b"old", b"old"]
    assert target.read_bytes() == b"rendered" and Path(writer["file"].value()) == target


def test_native_input_stream_transfers_immediately_and_reuses_verified_frames(share, monkeypatch):
    from types import SimpleNamespace

    from kyven_nuke import node as host
    from test_input_cache import Knob, Node

    from kyven import hashing

    class Writer(dict):
        __hash__ = object.__hash__

    node, writer = Node(), Writer(file=Knob("original"))
    pattern = share / "_kyven_work" / "source" / "source.%04d.tif"
    setup = Mock(return_value=[(writer, pattern)])
    monkeypatch.setattr(input_cache, "_patterns", setup)
    monkeypatch.setattr(host, "_set_status", Mock())
    task = Mock()
    task.isCancelled.return_value = False
    calls, hooks, uploads = [], [], []
    release = threading.Event()
    started = threading.Event()
    current = 42

    def frame(value=None):
        nonlocal current
        if value is not None:
            current = value
        return current

    def render(writers, ranges):
        assert threading.current_thread() is threading.main_thread()
        assert writers == [writer]
        (first, last, step), = ranges
        calls.append((first, last))
        for number in range(first, last + 1, step):
            if number == 2:
                assert started.wait(5), "the first frame waited for more renders"
                release.set()
            frame(number)
            path = Path(writer["file"].value() % number)
            assert not path.is_relative_to(share)
            path.write_bytes(f"pixels {number}".encode())
            hooks[0]()

    nuke = SimpleNamespace(ProgressTask=lambda _: task, executeMultiple=render, frame=frame,
                           thisNode=lambda: writer, addAfterFrameRender=hooks.append,
                           removeAfterFrameRender=hooks.remove)
    copy = atomic_io.shutil.copyfile

    def transfer(src, dst):
        assert threading.current_thread() is not threading.main_thread()
        assert dst.parent == pattern.parent and dst.suffix == ".tmp"
        uploads.append(src.name)
        if src.name == "source.0001.tif" and not started.is_set():
            started.set()
            assert release.wait(5), "transfer blocked the next native render"
            raise disconnected(64)
        return copy(src, dst)

    monkeypatch.setattr(atomic_io.shutil, "copyfile", transfer)
    assert input_cache.prepare_range(nuke, node, 1, 33)
    assert setup.call_count == 1
    assert calls == [(1, 33)]
    assert len(uploads) == 34 and uploads.count("source.0001.tif") == 2
    assert any("WinError 64" in call.args[0] for call in task.setMessage.call_args_list)
    assert not hooks and frame() == 42 and writer["file"].value() == "original"
    assert not list(pattern.parent.glob(".kyven-*"))

    uploads.clear()
    calls.clear()
    if os.name == "nt":
        hashing._file_cache.clear()  # A new session has only the persisted receipts.
    hash_reads = Mock(wraps=hashing._hash)
    monkeypatch.setattr(hashing, "_hash", hash_reads)
    assert input_cache.prepare_range(nuke, node, 1, 33)
    assert not calls and not uploads
    if hashing.file_version(pattern.parent / "source.0001.tif") is not None:
        hash_reads.assert_not_called()
    assert input_cache.prepare_range(nuke, node, 1, 33, refresh=True)
    assert calls == [(1, 33)] and not uploads  # Re-render, skip byte-identical SMB replacements.
    calls.clear()
    damaged = pattern.parent / "source.0012.tif"
    damaged.write_bytes(b"damage")
    assert input_cache.prepare_range(nuke, node, 1, 33)
    assert calls == [(12, 12)] and uploads == [damaged.name]
    assert damaged.read_bytes() == b"pixels 12"

    def incomplete(writers, ranges):
        render(writers, [(1, 1, 1)])
        Path(writer["file"].value() % 2).write_bytes(b"partial")
        # A writer can return without reporting completion for the final file.

    nuke.executeMultiple = incomplete
    with pytest.raises(RuntimeError, match="source.0002.tif"):
        input_cache.prepare_range(nuke, node, 1, 2, refresh=True)
    assert not hooks and frame() == 42 and writer["file"].value() == "original"
    assert input_cache.ready(node, pattern.parent / "source.0001.tif", 1)
    second = pattern.parent / "source.0002.tif"
    assert second.read_bytes() == b"pixels 2" and not input_cache.ready(node, second, 2)


@pytest.mark.skipif(os.name != "nt", reason="Windows directory information")
def test_smb_inventory_multiple_pages_unicode_and_fallback(share, monkeypatch):
    from kyven_nuke import input_range

    from kyven import hashing, windows_inventory

    files = [share / f"Тест 烟 {'a' * 40}.{number:04}.tif" for number in range(384)]
    for path in files:
        path.write_bytes(b"frame")
    (share / "subdirectory").mkdir()
    versions = input_range._inventory(share)
    assert versions[share / "subdirectory"] is None
    assert all(versions[path] == hashing.file_version(path) for path in files)
    # An appliance can support listing but reject FileIdBothDirectoryInfo.
    read = Mock(side_effect=[disconnected(59), disconnected(50)])
    monkeypatch.setattr(windows_inventory, "directory_versions", read)
    assert input_range._inventory(share) == dict.fromkeys(versions)
    assert read.call_count == 2
    read.side_effect = disconnected(5)
    with pytest.raises(OSError):
        input_range._inventory(share)


@pytest.mark.skipif(os.name != "nt", reason="Windows change time and persisted identity")
def test_old_inputs_get_verified_once_and_detect_same_size_damage_after_restart(share, monkeypatch):
    from kyven_nuke import input_range

    from kyven import hashing

    path = share / "source.0012.tif"
    path.write_bytes(b"pixels")
    before = path.stat()
    old = {"frame": 12, "state": {}, "sha256": file_sha256(path)}
    input_index.write(path, old)
    read = Mock(wraps=hashing._hash)
    monkeypatch.setattr(hashing, "_hash", read)

    def reopen():
        hashing._file_cache.clear()
        return input_range._verified([path], input_range._inventory(share))[path]

    upgraded = reopen()
    assert upgraded["verified_version"] and read.call_count == 1
    assert input_index.read(path) == upgraded
    assert reopen() == upgraded and read.call_count == 1
    path.write_bytes(b"damage")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert reopen() is None and read.call_count == 2
    assert input_index.read(path) == upgraded


def test_old_receipt_upgrade_cannot_replace_a_concurrent_refresh(share):
    path = share / "source.0012.tif"
    old = {"frame": 12, "state": {}, "sha256": "a" * 64}
    new = dict(old, sha256="b" * 64)
    input_index.write(path, new)
    input_index.write_many({path: dict(old, verified_version="old")}, previous={path: old})
    assert input_index.read(path) == new


def test_input_stream_can_finish_later_files_before_first_and_preserve_successes(share, tmp_path, monkeypatch):
    from kyven_nuke.input_stream import InputStream

    cache_layout.work_root(share / "source.tif").mkdir()
    release = threading.Event()
    last_done = threading.Event()
    publish = cache_layout.InputPublisher.publish
    targets = [share / f"source.{frame}.tif" for frame in range(12)]

    def stalled(self, source, target):
        if target == targets[0]:
            assert release.wait(5)
            raise OSError("first file failed")
        digest = publish(self, source, target)
        if target == targets[-1]:
            last_done.set()
        return digest

    monkeypatch.setattr(cache_layout.InputPublisher, "publish", stalled)
    with (cache_io.session(lambda _: None, lambda: False), pytest.raises(OSError, match="first file"),
          InputStream(targets[0], 2, lambda: False, lambda _: None).running() as stream):
        for frame, target in enumerate(targets):
            source = tmp_path / target.name
            source.write_bytes(b"pixels")
            stream.send(source, target, frame, {}, None)
            assert len(stream.pending) <= 4
        assert last_done.wait(5)
        release.set()
    assert input_index.read(targets[0]) is None
    assert all(input_index.read(path)["frame"] == n for n, path in enumerate(targets[1:], 1))
    assert not list(share.rglob(".kyven-*"))


def test_stream_cancel_during_retry_keeps_confirmed_frames_and_previous_pixels(share, tmp_path, monkeypatch):
    from kyven_nuke.input_stream import InputStream

    first, second = share / "first.tif", share / "second.tif"
    cache_layout.work_root(first).mkdir()
    second.write_bytes(b"previous")
    stop = threading.Event()
    copy = atomic_io.shutil.copyfile

    def interrupt(src, dst):
        if src.name == second.name:
            dst.write_bytes(b"partial")
            raise disconnected(121)
        return copy(src, dst)

    def report(message):
        assert threading.current_thread() is threading.main_thread()
        assert "WinError 121" in message and second.name in message
        stop.set()

    def backoff(delay):
        assert stop.wait(5)
        for _ in range(100):
            atomic_io.check_cancelled()
            threading.Event().wait(.01)
        pytest.fail("the stream did not forward cancellation")

    monkeypatch.setattr(atomic_io.shutil, "copyfile", interrupt)
    monkeypatch.setattr(atomic_io, "_wait", backoff)
    with (cache_io.session(report, stop.is_set), pytest.raises(cache_io.Cancelled),
          InputStream(first, 1, stop.is_set, lambda _: None).running() as stream):
        for frame, path in enumerate([first, second]):
            source = tmp_path / path.name
            source.write_bytes(b"new")
            stream.send(source, path, frame, {}, None)
    assert first.read_bytes() == b"new" and input_index.read(first)["frame"] == 0
    assert second.read_bytes() == b"previous" and input_index.read(second) is None
    assert not list(share.rglob(".kyven-*"))


def test_smb_batch_failed_replacement_preserves_old_frame_and_indexes_successes(share, tmp_path, monkeypatch):
    from test_input_cache import Node

    node = Node()
    records = []
    for frame in range(4):
        target = share / f"source.{frame}.tif"
        target.write_bytes(b"previous")
        source = tmp_path / target.name
        source.write_bytes(b"rendered")
        records.append((source, target, frame, input_cache._state(node, frame)))
    broken = records[2][1]
    replace = os.replace

    def fail_one(src, dst):
        if dst == broken:
            raise disconnected(59)
        return replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_one)
        with pytest.raises(OSError):
            input_cache.publish_batch(records)
    assert broken.read_bytes() == b"previous"
    assert not input_cache.ready(node, broken, 2)
    assert all(input_cache.ready(node, path, frame) for _, path, frame, _ in records if path != broken)
    input_cache.publish_batch(records)
    assert all(input_cache.ready(node, path, frame) for _, path, frame, _ in records)
    assert not list(share.rglob(".kyven-*"))


def test_cancel_after_partial_input_publication_keeps_completed_receipts(share, tmp_path, monkeypatch):
    from test_input_cache import Node

    token = CancellationToken()
    node = Node()
    records = []
    for frame in range(5):
        source = tmp_path / f"source.{frame}.tif"
        source.write_bytes(b"rendered")
        records.append((source, share / source.name, frame, input_cache._state(node, frame)))
    committed = []
    commit = cache_layout._commit

    def cancel_after_four(changes, *args, **kwargs):
        commit(changes, *args, **kwargs)
        committed.extend(change.target for change in changes)
        if len(committed) == 4:
            token.cancel()

    monkeypatch.setattr(cache_layout, "_commit", cancel_after_four)
    with token.cache_io(), pytest.raises(KyvenError) as failed:
        input_cache.publish_batch(records)
    assert failed.value.code is ErrorCode.CANCELLED
    assert len(committed) == 4
    assert all(input_cache.ready(node, path, frame) for _, path, frame, _ in records[:4])
    assert not records[-1][1].exists()
    assert not list(share.rglob(".kyven-*"))


def test_video_recovery_preserves_numeric_order_and_skips_propagation(share, monkeypatch):
    from test_video_segment import ThresholdVideoProvider

    from kyven.segment import video
    from kyven.segment.models import PointPrompt
    from kyven.segment.video import VideoDirection, VideoSegmentRequest, VideoSegmentService

    monkeypatch.setattr(video, "is_windows_share", lambda p: p.is_relative_to(share))
    for frame in (1, 2):
        Image.new("RGB", (4, 4), "black" if frame == 1 else "white").save(share / f"{frame}.jpg")
    registry = ProviderRegistry()
    worker = ThresholdVideoProvider()
    worker.propagate_video = Mock(wraps=worker.propagate_video)
    registry.register("threshold", lambda: worker)
    request = VideoSegmentRequest(share, share / "mask.%d.png", 1, 2, 1, VideoDirection.BOTH,
                                  provider_id="threshold", points=(PointPrompt(1, 1),),
                                  logits_output_pattern=share / "logits.%d.npz",
                                  trimap_output_pattern=share / "guide.%d.png")
    real = os.replace

    def offline(src, dst):
        if dst == share / "mask.2.png":
            raise disconnected(121)
        real(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", offline)
        with pytest.raises(KyvenError):
            VideoSegmentService(registry).run(request)
    assert not (share / "mask.1.png").exists()
    result = VideoSegmentService(registry).run(request)
    assert worker.propagate_video.call_count == 1 and result.metadata["cache_hit"]
    assert all(path.is_file() for path in request.required_outputs())
    with Image.open(result.outputs[0]) as first, Image.open(result.outputs[1]) as second:
        assert first.getpixel((1, 1)) == 0 and second.getpixel((1, 1)) == 255
