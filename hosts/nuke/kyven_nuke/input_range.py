"""Plan sparse updates and stream completed frames from native Nuke renders."""
from __future__ import annotations

import os
import time
from contextlib import ExitStack
from itertools import groupby

from kyven import input_index
from kyven.atomic_io import parallel_files, remove_file, retry_share_io, temporary_directory
from kyven.cache_layout import scratch_root, work_root
from kyven.hashing import file_sha256, verified_version
from kyven_nuke import cache_io, input_cache
from kyven_nuke.color_management import configure_source_exports
from kyven_nuke.input_stream import InputStream
from kyven_nuke.node import _set_status
from kyven_nuke.project_color import project_io_available


def _inventory(folder):
    if os.name == "nt" and cache_io.is_windows_share(folder):
        from kyven.windows_inventory import directory_versions

        def scan():
            try:
                return directory_versions(folder)
            except OSError as exc:
                # Some appliances only support ordinary directory information.
                if getattr(exc, "winerror", None) not in (1, 50, 87, 120, 124):
                    raise
            except ValueError:
                pass
            return None

        try:
            versions = retry_share_io(scan, path=folder, action="list input identities")
        except FileNotFoundError:
            return {}
        if versions is not None:
            return versions
    return dict.fromkeys(cache_io.entries(folder))


def _verified(paths, present):
    if not paths:
        return {}
    receipts = input_index.read_many(paths)

    def check(path):
        old = receipts.get(path)
        if (present[path] and isinstance(old, dict) and type(old.get("frame")) is int
                and isinstance(old.get("sha256"), str) and len(old["sha256"]) == 64):
            try:
                # Upgrade old receipts only after verifying the file contents.
                digest = old["sha256"]
                if verified_version(path, digest) != present[path] and file_sha256(path, remember=True) != digest:
                    return path, None
                if verified_version(path, digest) == present[path]:
                    return path, dict(old, verified_version=input_cache._stamp(present[path], digest))
            except FileNotFoundError:
                return path, None
        return path, input_cache._verified_receipt(path, receipts)

    verified = {p: receipts[p] for p in paths
                if input_cache.matches_inventory(p, receipts.get(p), present[p])}
    remaining = [path for path in paths if path not in verified]
    upgrades = {}
    for path, receipt in parallel_files(paths[0], check, remaining):
        verified[path] = receipt
        if receipt and path in receipts and receipt != receipts[path]:
            upgrades[path] = receipt
    if upgrades:
        input_index.write_many(upgrades, previous=receipts)
    return verified


def _missing(node, pairs, present, receipts, old_folders, legacy_png, project):
    missing = []
    for index, (frame, path) in enumerate(pairs):
        receipt = receipts.get(path)
        if (receipt and receipt["frame"] == frame
                and receipt.get("state") == input_cache._snapshot_state(node, frame, path, project)):
            continue
        if legacy_png is not None and path not in present:
            legacy = path.with_suffix(".png")
            if legacy in present and input_cache.ready(node, legacy, frame):
                legacy_png[frame] = legacy
                continue
        # A pre-pool JPEG may be reused without evaluating the Nuke graph.
        if (path not in present and path.parent.name == "tracking_pool"
                and any(input_cache.adopt(node, folder / path.name, path, frame) for folder in old_folders)):
            continue
        missing.append(index)
    return tuple(missing)


def _plan(node, patterns, frames, stopped, progress, legacy_png, project):
    parent = patterns[0][1].parent
    present = {}
    for folder in {path.parent for _, path in patterns}:
        present.update(cache_io.run(folder, _inventory, folder))
    old_folders = []
    if parent.name == "tracking_pool":
        old_folders = [p for p in cache_io.entries(parent.parent)
                       if p != parent and "_" in p.name and not p.suffix]
    pending = []
    for start in range(0, len(frames), 64):
        if stopped():
            return None
        batch = frames[start:start + 64]
        if progress is not None:
            progress.setMessage(f"Checking inputs {batch[0]}–{batch[-1]}")
        groups = [[(frame, path.with_name(path.name % frame)) for _, path in patterns]
                  for frame in batch]
        paths = [path for group in groups for _, path in group if path in present]
        receipts = cache_io.run(parent, _verified, paths, present)
        for group in groups:
            if stopped():
                return None
            pending.append(_missing(node, group, present, receipts, old_folders, legacy_png, project))
    return pending


def _qt_png(width, height):
    # Nuke's PNG writer has no compression control. Its bundled Qt can encode
    # the same 8-bit RGB format quickly from a temporary uncompressed TIFF.
    try:
        from PySide6.QtGui import QImage, QImageReader, QImageWriter
    except ImportError:
        try:
            from PySide2.QtGui import QImage, QImageReader, QImageWriter
        except ImportError:
            return None
    if b"tiff" not in QImageReader.supportedImageFormats() or b"png" not in QImageWriter.supportedImageFormats():
        return None
    limit_mb = getattr(QImageReader, "allocationLimit", lambda: 0)()
    if limit_mb > 0 and width * height * 4 > limit_mb * 1024**2:
        return None

    def encode(source, target):
        image = QImage(str(source)).convertToFormat(QImage.Format_RGB888)
        writer = QImageWriter(str(target), b"png")
        # Qt maps 0..100 to zlib levels. 12 selects level 1.
        writer.setCompression(12)
        if image.isNull() or not writer.write(image):
            raise RuntimeError(f"Could not cache {target.name}: {writer.errorString()}")
        remove_file(source)
    return encode


def _runs(frames, pending):
    def key(item):
        index, (frame, missing) = item
        return frame - index, missing

    for (_, missing), run in groupby(enumerate(zip(frames, pending)), key=key):
        if missing:
            first = next(run)[1][0]
            yield missing, range(first, first + 1 + sum(1 for _ in run))


def _render(nuke, node, patterns, missing, frames, send, refresh):
    from kyven_nuke import dlss_node

    writers = {patterns[i][0]: i for i in missing}
    finished = set()
    failure = None

    def frame_finished():
        nonlocal failure
        writer = nuke.thisNode()
        if failure is not None or writer not in writers:
            return
        frame, index = int(nuke.frame()), writers[writer]
        if frame not in frames or (frame, index) in finished:
            return
        try:
            send(frame, index)
            finished.add((frame, index))
        except Exception as exc:
            # Nuke may swallow or translate callback exceptions. Stop rendering
            # and propagate the original transfer error after leaving the hook.
            failure = exc
            if hasattr(nuke, "cancel"):
                nuke.cancel()
            raise

    def unfinished():
        for frame in frames:
            for index in missing:
                if (frame, index) not in finished:
                    pattern = patterns[index][1]
                    yield pattern.with_name(pattern.name % frame)

    nuke.addAfterFrameRender(frame_finished)
    try:
        try:
            dlss_node._suppress_node_callbacks(
                lambda current: nuke.executeMultiple(list(writers), [(frames.start, frames.stop - 1, 1)]))(node)
        finally:
            nuke.removeAfterFrameRender(frame_finished)
        if len(finished) != len(frames) * len(missing):
            raise RuntimeError(f"Nuke did not finish writing {next(unfinished()).name}")
    except Exception:
        if failure is not None and not isinstance(failure, cache_io.Cancelled):
            raise failure
        if refresh:
            # Never reuse stale recipes after an interrupted upstream refresh.
            input_cache.invalidate_many(list(unfinished()))
        if failure is not None:
            raise failure
        raise


def prepare(nuke, node, first, last, refresh, cancelled, progress=None):
    kind = node["kyven_kind"].value() if "kyven_kind" in node.knobs() else ""
    if kind in {"ltx_alpha", "ltx_clean_plate", "ltx_inpaint"} and node.input(0) is None:
        raise ValueError("Connect an RGB plate to Source.")
    patterns = input_cache._patterns(node)
    return render_patterns(nuke, node, patterns, range(first, last + 1), refresh, cancelled,
                           progress, kind=kind)


def render_patterns(nuke, node, patterns, frames, refresh, cancelled, progress, *,
                    kind="", legacy_png=None, start=0, end=100):
    from kyven_nuke import dlss_node

    ltx = kind in {"ltx_alpha", "ltx_clean_plate", "ltx_inpaint"}
    name = node.fullName()

    def status(message):
        if "kyven_status" in node.knobs():
            _set_status(name, message)

    def stopped():
        return (progress is not None and progress.isCancelled()) or (cancelled is not None and cancelled())

    def cancel():
        status("Input caching cancelled. Completed frames are ready to reuse.")
        return False

    if stopped():
        return cancel()
    project = input_cache.project_state(node)
    pending = ([tuple(range(len(patterns)))] * len(frames) if refresh
               else _plan(node, patterns, frames, stopped, progress, legacy_png, project))
    if pending is None or stopped():
        return cancel()
    if not any(pending):
        if progress is not None:
            role = patterns[0][1].parent.name if legacy_png is not None else "cached inputs"
            progress.setMessage(f"Reusing {role} | frames {frames[0]}–{frames[-1]}")
            progress.setProgress(round(end))
        return True
    if not project_io_available(nuke):
        raise RuntimeError("Choose a working OCIO config or Nuke color management in Project Settings and retry.")
    encoder = None
    if kind == "ltx_alpha" and any(0 in missing for missing in pending):
        source = node.input(0)
        configure_source_exports(nuke, node, ("KyvenSourceWrite",))
        if patterns[0][0]["datatype"].value() == "8 bit":
            encoder = _qt_png(source.width(), source.height())
    for folder in {path.parent for _, path in patterns}:
        cache_io.mkdir(folder)
    original_frame = int(nuke.frame())
    try:
        if not hasattr(nuke, "executeMultiple"):
            for frame, missing in zip(frames, pending):
                for i in missing:
                    if stopped():
                        return cancel()
                    writer, pattern = patterns[i]
                    previous = writer["file"].value()
                    try:
                        path = pattern.with_name(pattern.name % frame)
                        input_cache.export_input(nuke, node, writer, frame, path, refresh=True)
                    finally:
                        writer["file"].setValue(previous)
            return True
        with temporary_directory(scratch_root(patterns[0][1]), ".inputs-") as stage, ExitStack() as restore:
            destination = patterns[0][1]
            workers = 4 if cache_io.is_windows_share(destination) else 0
            if workers:
                for root in {work_root(path) for _, path in patterns}:
                    cache_io.mkdir(root)
            if encoder:
                # Bound full-size image buffers on large plates.
                frame_bytes = max(1, source.width() * source.height() * 8)
                workers = min(4, os.cpu_count() or 1, max(1, (128 << 20) // frame_bytes))
            for i, (writer, pattern) in enumerate(patterns):
                file_knob = writer["file"]
                original = file_knob.value()
                restore.callback(file_knob.setValue, (original or pattern.as_posix()) if ltx else original)
                target = stage / pattern.name
                if not ltx:
                    input_cache._configure_writer(nuke, node, writer, target)
                    continue
                if i == 0 and encoder:
                    file_type = writer["file_type"]
                    restore.callback(file_type.setValue, file_type.value())
                    file_type.setValue("tiff")
                    writer["datatype"].setValue("8 bit")
                    writer["compression"].setValue("none")
                    target = target.with_suffix(".tif")
                file_knob.setValue(target.as_posix())

            total = sum(map(len, pending))
            last_update = 0

            def update(saved):
                nonlocal last_update
                if progress is not None and time.monotonic() - last_update > .1:
                    last_update = time.monotonic()
                    progress.setMessage(f"Saved and verified {saved}/{total} inputs")
                    progress.setProgress(round(start + (end - start) * saved / total))

            def send(frame, index):
                pattern = patterns[index][1]
                path = pattern.with_name(pattern.name % frame)
                state = input_cache._snapshot_state(node, frame, path, project)
                stream.send(stage / path.name, path, frame, state, encoder if index == 0 else None)

            with InputStream(destination, workers, stopped, update).running() as stream:
                for missing, run in _runs(frames, pending):
                    if stopped():
                        return cancel()
                    message = f"Caching frames {run.start}–{run.stop - 1}"
                    if progress is not None:
                        progress.setMessage(message)
                    status(message)
                    try:
                        _render(nuke, node, patterns, missing, run, send, refresh)
                    except (RuntimeError, ValueError) as exc:
                        if stopped() or "cancel" in str(exc).lower():
                            return cancel()
                        raise
            if stopped():
                return cancel()
            if progress is not None:
                progress.setProgress(round(end))
        return True
    finally:
        if int(nuke.frame()) != original_frame:
            dlss_node._suppress_node_callbacks(lambda current: nuke.frame(original_frame))(node)
