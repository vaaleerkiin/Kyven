"""Export the missing LTX input frames in short native Nuke render ranges."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from itertools import groupby, islice
from pathlib import Path
from tempfile import TemporaryDirectory

from kyven import input_index
from kyven.atomic_io import replace_with_retry
from kyven.hashing import cached_file_sha256
from kyven_nuke import input_cache
from kyven_nuke.color_management import configure_source_exports
from kyven_nuke.node import _set_status
from kyven_nuke.project_color import project_io_available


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
        source.unlink()
    return encode


def _batches(frames, pending):
    for missing, run in groupby(zip(frames, pending), key=lambda row: row[1]):
        if missing:
            while batch := list(islice(run, 16)):
                yield missing, range(batch[0][0], batch[-1][0] + 1)


def _publish(node, patterns, stage, records, encoder, pool):
    if encoder:
        outputs = [stage / (patterns[0][1].name % frame) for frame, i in records if i == 0]
        list(pool.map(encoder, (p.with_suffix(".tif") for p in outputs), outputs))
    for frame, i in records:
        path = Path(str(patterns[i][1]) % frame)
        output = stage / path.name
        if not output.is_file() or not output.stat().st_size:
            raise RuntimeError(f"Input export did not create frame {frame}: {path.name}")
        replace_with_retry(output, path)
        input_index.write(path, {"frame": frame, "sha256": cached_file_sha256(path),
                                 "state": input_cache._snapshot_state(node, frame, path)})


def _render(nuke, node, patterns, missing, frames, stage, encoder, pool):
    from kyven_nuke import dlss_node

    writers = {patterns[i][0]: i for i in missing}
    records = [(frame, i) for frame in frames for i in missing]
    for frame, i in records:
        input_cache.invalidate(Path(str(patterns[i][1]) % frame))
    finished = set()

    def frame_finished():
        writer = nuke.thisNode()
        if writer in writers:
            finished.add((int(nuke.frame()), writers[writer]))

    nuke.addAfterFrameRender(frame_finished)
    try:
        dlss_node._suppress_node_callbacks(
            lambda current: nuke.executeMultiple(list(writers), [(frames.start, frames.stop - 1, 1)]))(node)
    except Exception:
        # A cancelled native render can leave a partly written file. Accept only
        # frames whose writer called its after-frame hook.
        _publish(node, patterns, stage, sorted(finished), encoder, pool)
        raise
    finally:
        nuke.removeAfterFrameRender(frame_finished)
    _publish(node, patterns, stage, records, encoder, pool)


def prepare(nuke, node, first, last, refresh, cancelled):
    from kyven_nuke import dlss_node, ltx_alpha_node, ltx_clean_plate_node

    alpha = node["kyven_kind"].value() == "ltx_alpha"
    source = node.input(0)
    if source is None:
        raise ValueError("Connect an RGB plate to Source.")
    patterns = (ltx_alpha_node if alpha else ltx_clean_plate_node).input_patterns(node)
    frames = range(first, last + 1)
    name = node.fullName()
    progress = nuke.ProgressTask("Kyven Cache Frames") if nuke.GUI else None

    def stopped():
        return (progress is not None and progress.isCancelled()) or (cancelled is not None and cancelled())

    def cancel():
        _set_status(name, "Input caching cancelled. Completed frames are ready to reuse.")
        return False

    pending = []
    if progress is not None:
        progress.setMessage("Checking existing input frames")
    for frame in frames:
        if stopped():
            return cancel()
        missing = tuple(i for i, (_, pattern) in enumerate(patterns)
                        if refresh or not input_cache.ready(node, Path(str(pattern) % frame), frame))
        pending.append(missing)
    if not any(pending):
        return True
    if not project_io_available(nuke):
        raise RuntimeError("Choose a working OCIO config or Nuke color management in Project Settings and retry.")
    encoder = None
    if alpha and any(0 in missing for missing in pending):
        configure_source_exports(nuke, node, ("KyvenSourceWrite",))
        if patterns[0][0]["datatype"].value() == "8 bit":
            encoder = _qt_png(source.width(), source.height())
    parent = patterns[0][1].parent
    parent.mkdir(parents=True, exist_ok=True)
    original_frame = int(nuke.frame())
    try:
        with TemporaryDirectory(prefix=".ltx-input-", dir=parent) as tmp, ExitStack() as restore:
            stage = Path(tmp)
            pool = None
            if encoder:
                # Bound full-size image buffers on large plates. Only Qt's file
                # codecs run on these threads. All Nuke operations stay on the main thread.
                frame_bytes = max(1, source.width() * source.height() * 8)
                workers = min(4, os.cpu_count() or 1, max(1, (128 << 20) // frame_bytes))
                pool = restore.enter_context(ThreadPoolExecutor(max_workers=workers))
            for i, (writer, pattern) in enumerate(patterns):
                file_knob = writer["file"]
                restore.callback(file_knob.setValue, file_knob.value() or pattern.as_posix())
                target = stage / pattern.name
                if i == 0 and encoder:
                    file_type = writer["file_type"]
                    restore.callback(file_type.setValue, file_type.value())
                    file_type.setValue("tiff")
                    writer["datatype"].setValue("8 bit")
                    writer["compression"].setValue("none")
                    target = target.with_suffix(".tif")
                file_knob.setValue(target.as_posix())
            for missing, batch in _batches(frames, pending):
                if stopped():
                    return cancel()
                message = f"Caching frames {batch.start}–{batch.stop - 1}"
                if progress is not None:
                    progress.setMessage(message)
                _set_status(name, message)
                try:
                    _render(nuke, node, patterns, missing, batch, stage, encoder, pool)
                except (RuntimeError, ValueError) as exc:
                    if stopped() or "cancel" in str(exc).lower():
                        return cancel()
                    raise
                if progress is not None:
                    progress.setProgress(round((batch.stop - first) * 100 / len(frames)))
        return True
    finally:
        if int(nuke.frame()) != original_frame:
            dlss_node._suppress_node_callbacks(lambda current: nuke.frame(original_frame))(node)
