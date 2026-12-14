"""Plan sparse input updates, then render short native Nuke ranges."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import groupby, islice

from kyven import input_index
from kyven.atomic_io import parallel_files, remove_file, temporary_directory
from kyven.cache_layout import scratch_root
from kyven_nuke import cache_io, input_cache
from kyven_nuke.color_management import configure_source_exports
from kyven_nuke.node import _set_status
from kyven_nuke.project_color import project_io_available


def _verified(paths):
    if not paths:
        return {}
    receipts = input_index.read_many(paths)

    def check(path):
        return path, input_cache._verified_receipt(path, receipts)

    return dict(parallel_files(paths[0], check, paths))


def _missing(node, pairs, present, receipts, old_folders, legacy_png):
    missing = []
    for index, (frame, path) in enumerate(pairs):
        receipt = receipts.get(path)
        if (receipt and receipt["frame"] == frame
                and receipt.get("state") == input_cache._snapshot_state(node, frame, path)):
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


def _plan(node, patterns, frames, stopped, progress, legacy_png):
    parent = patterns[0][1].parent
    present = set()
    for folder in {path.parent for _, path in patterns}:
        present.update(cache_io.entries(folder))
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
        receipts = cache_io.run(parent, _verified, paths)
        for group in groups:
            if stopped():
                return None
            pending.append(_missing(node, group, present, receipts, old_folders, legacy_png))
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


def _batches(frames, pending):
    for missing, run in groupby(zip(frames, pending), key=lambda row: row[1]):
        if missing:
            while batch := list(islice(run, 16)):
                yield missing, range(batch[0][0], batch[-1][0] + 1)


def _publish(transfers, encoder, pool):
    if encoder:
        outputs = [output for output, *_ in transfers if output.name.startswith("source.")]
        list(pool.map(encoder, (p.with_suffix(".tif") for p in outputs), outputs))
    input_cache.publish_batch(transfers)
    for output, *_ in transfers:
        remove_file(output)


def _render(nuke, node, patterns, missing, frames, publish):
    from kyven_nuke import dlss_node

    writers = {patterns[i][0]: i for i in missing}
    records = [(frame, i) for frame in frames for i in missing]
    finished = set()

    def frame_finished():
        writer = nuke.thisNode()
        if writer in writers:
            finished.add((int(nuke.frame()), writers[writer]))

    nuke.addAfterFrameRender(frame_finished)
    try:
        try:
            dlss_node._suppress_node_callbacks(
                lambda current: nuke.executeMultiple(list(writers), [(frames.start, frames.stop - 1, 1)]))(node)
        finally:
            nuke.removeAfterFrameRender(frame_finished)
        if not finished.issuperset(records):
            frame, index = min(set(records) - finished)
            raise RuntimeError(f"Nuke did not finish writing {patterns[index][1].name % frame}")
    except Exception:
        # A cancelled native render can leave a partly written file. Accept only
        # frames whose writer called its after-frame hook.
        publish([record for record in records if record in finished])
        # A Refresh means upstream pixels changed. Never reuse stale recipes
        # for frames whose refresh was cancelled. Leave their bytes untouched.
        for frame, i in set(records) - finished:
            pattern = patterns[i][1]
            input_cache.invalidate(pattern.with_name(pattern.name % frame))
        raise
    publish(records)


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
    pending = ([tuple(range(len(patterns)))] * len(frames) if refresh
               else _plan(node, patterns, frames, stopped, progress, legacy_png))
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
            pool = None
            if encoder:
                # Bound full-size image buffers on large plates. Only Qt's file
                # codecs run on these threads. All Nuke operations stay on the main thread.
                frame_bytes = max(1, source.width() * source.height() * 8)
                workers = min(4, os.cpu_count() or 1, max(1, (128 << 20) // frame_bytes))
                pool = restore.enter_context(ThreadPoolExecutor(max_workers=workers))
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
            # At most one transfer overlaps the next native render. Always drain it
            # before restoring the writers, closing the encoder pool or deleting stage.
            previous = None

            def flush():
                nonlocal previous
                if previous is not None:
                    join, label = previous
                    previous = None
                    try:
                        if progress is not None:
                            progress.setMessage(label)
                    finally:
                        join()

            def publish(records):
                nonlocal previous
                flush()
                if not records:
                    return
                transfers = []
                for frame, i in records:
                    pattern = patterns[i][1]
                    path = pattern.with_name(pattern.name % frame)
                    state = input_cache._snapshot_state(node, frame, path)
                    transfers.append((stage / path.name, path, frame, state))
                label = f"Saving and verifying frames {records[0][0]}–{records[-1][0]}"
                previous = cache_io.submit(patterns[0][1], _publish, transfers, encoder, pool), label

            restore.callback(flush)
            for missing, batch in _batches(frames, pending):
                if stopped():
                    return cancel()
                message = f"Caching frames {batch.start}–{batch.stop - 1}"
                if progress is not None:
                    progress.setMessage(message)
                status(message)
                try:
                    _render(nuke, node, patterns, missing, batch, publish)
                except (RuntimeError, ValueError) as exc:
                    if stopped() or "cancel" in str(exc).lower():
                        return cancel()
                    raise
                if progress is not None:
                    fraction = (batch.stop - frames[0]) / len(frames)
                    progress.setProgress(round(start + .95 * (end - start) * fraction))
            flush()
            if progress is not None:
                progress.setProgress(round(end))
        return True
    finally:
        if int(nuke.frame()) != original_frame:
            dlss_node._suppress_node_callbacks(lambda current: nuke.frame(original_frame))(node)
