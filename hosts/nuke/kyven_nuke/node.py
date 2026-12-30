"""Kyven Segment Group node and background job orchestration."""

from __future__ import annotations

import math
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from kyven.atomic_io import file_exists, remove_file, replace_with_retry, retry_share_io
from kyven.segment_resolution import DEFAULT_RESOLUTION, RESOLUTIONS
from kyven_nuke import cache_io, config, frame_range
from kyven_nuke.branding import add_node_branding, title_markup
from kyven_nuke.client import NukeKyvenClientError
from kyven_nuke.color_management import set_data_io
from kyven_nuke.input_cache import current_input, prepare_range, use_input
from kyven_nuke.knob_tools import suspend_callbacks
from kyven_nuke.payload import MODEL_IDS, MODEL_LABELS, segment_payload, segment_video_payload
from kyven_nuke.preferences import default_model_index
from kyven_nuke.runtime import ServerStartCancelled, ensure_server, stop_server

MAX_PROMPT_POINTS = 32
MAX_CORRECTION_FRAMES = 32
OUTPUT_MODES = (
    "Source + Alpha",
    "Alpha",
    "Cutout",
    "Source + Edge Guide",
    "Edge Guide",
    "Bypass",
)
_range_cancellations: set[str] = set()
_range_cancel_lock = threading.RLock()
_busy_lock = threading.RLock()
_cache_identity_lock = threading.RLock()
_active_node_operations: set[str] = set()
_operation_keys_by_name: dict[str, str] = {}
_progress_tasks: dict[str, Any] = {}
_progress_lock = threading.RLock()
_postprocess_lock = threading.RLock()
_postprocess_revisions: dict[str, int] = {}
_confidence_revisions: dict[str, int] = {}
_correction_sync_nodes: set[str] = set()
_roi_sync_nodes: set[str] = set()
_PROCESS_CONTROL_NAMES = (
    "live_mode",
    "process_frame",
    "process_range",
    "improve_prompt",
    "show_fill_context",
)


def _nuke() -> Any:
    import nuke

    return nuke


def _create_group_at_cursor(nuke: Any, name: str) -> Any:
    """Create a Group through Nuke's interactive factory so it uses the graph cursor."""

    create_node = getattr(nuke, "createNode", None)
    if callable(create_node):
        node = create_node("Group", inpanel=False)
        node.setName(name)
        return node
    return nuke.nodes.Group(name=name)


def _job_error_text(job: dict[str, Any]) -> str:
    """Expose unexpected technical detail instead of hiding it behind a generic worker error."""

    error = job.get("error") or {}
    message = str(error.get("message") or job.get("status") or "Unknown error")
    detail = str(error.get("technical_detail") or "").strip()
    if detail and detail not in message:
        return f"{message} | {detail}"
    return message


def _job_timing_text(job: dict[str, Any]) -> str:
    run = float(job.get("run_seconds") or 0.0)
    queued = float(job.get("queue_seconds") or 0.0)
    if run <= 0 and queued <= 0:
        return ""
    return f" | {run:.1f}s run, {queued:.1f}s queued"


def _inside(group: Any, name: str) -> Any:
    group.begin()
    try:
        return _nuke().toNode(name)
    finally:
        group.end()


def _nuke_file_path(path: Path) -> str:
    """Return an absolute path using the separators expected by Nuke file knobs."""
    return cache_io.resolve(path).as_posix()


def _point_knob_name(kind: str, index: int) -> str:
    if kind not in {"positive", "negative"}:
        raise ValueError(f"Unsupported point kind: {kind}")
    return f"{kind}_point" if index == 1 else f"{kind}_point_{index}"


def _point_knob_names(kind: str, count: int) -> list[str]:
    return [_point_knob_name(kind, index) for index in range(1, count + 1)]


def _prompt_defaults(width: float, height: float) -> tuple[list[float], list[float]]:
    return [width / 2.0, height / 2.0], [0.0, 0.0, width, height]


def _point_count(node: Any, kind: str) -> int:
    return int(node[f"{kind}_point_count"].value())


def _knob_value_at(knob: Any, frame: int, dimensions: int = 1) -> Any:
    """Read an animated knob without changing Nuke's current frame."""

    if dimensions == 1:
        try:
            return knob.valueAt(frame)
        except (AttributeError, TypeError):
            return knob.value()
    values = []
    for index in range(dimensions):
        try:
            values.append(float(knob.valueAt(frame, index)))
        except (AttributeError, TypeError):
            current = knob.value()
            return tuple(float(value) for value in current[:dimensions])
    return tuple(values)


def _knob_setting_at(knob: Any, frame: int) -> Any:
    """Sample a scalar setting with the same label or text representation as value()."""
    if hasattr(knob, "enumName"):
        return knob.enumName(int(knob.getValueAt(frame)))
    if hasattr(knob, "evaluate"):
        return knob.evaluate(frame) or ""
    return _knob_value_at(knob, frame)


def _collect_points(node: Any, kind: str, frame: int | None = None) -> list[tuple[float, float]]:
    enabled_knob = node[f"{kind}_enabled"]
    enabled = enabled_knob.value() if frame is None else _knob_value_at(enabled_knob, frame)
    if not bool(enabled):
        return []
    return [
        tuple(node[name].value())
        if frame is None
        else _knob_value_at(node[name], frame, dimensions=2)
        for name in _point_knob_names(kind, _point_count(node, kind))
    ]


def _clamped_bbox_values(
    values: tuple[float, float, float, float], width: float, height: float
) -> tuple[float, float, float, float]:
    """Normalize a Nuke BBox and keep every edge inside the Source canvas."""

    if width <= 0 or height <= 0 or not all(math.isfinite(value) for value in values):
        return (0.0, 0.0, max(0.0, width), max(0.0, height))
    left, right = sorted((float(values[0]), float(values[2])))
    bottom, top = sorted((float(values[1]), float(values[3])))
    left = min(width, max(0.0, left))
    right = min(width, max(0.0, right))
    bottom = min(height, max(0.0, bottom))
    top = min(height, max(0.0, top))
    if right <= left:
        left = min(left, max(0.0, width - 1.0))
        right = min(width, left + 1.0)
    if top <= bottom:
        bottom = min(bottom, max(0.0, height - 1.0))
        top = min(height, bottom + 1.0)
    return (left, bottom, right, top)


def _clamp_bbox_knob(node: Any, knob_name: str, source_index: int) -> None:
    """Clamp the visible BBox knob without recursively re-entering knobChanged."""

    node_name = str(node.fullName())
    if node_name in _roi_sync_nodes or knob_name not in node.knobs():
        return
    source = node.input(source_index)
    if source is None:
        return
    knob = node[knob_name]
    current = tuple(float(value) for value in knob.value())
    clamped = _clamped_bbox_values(current, float(source.width()), float(source.height()))
    if current == clamped:
        return
    _roi_sync_nodes.add(node_name)
    try:
        knob.setValue(list(clamped))
    finally:
        _roi_sync_nodes.discard(node_name)


def _bbox_at(node: Any, frame: int) -> tuple[float, float, float, float]:
    values = _knob_value_at(node["prompt_box"], frame, dimensions=4)
    source = node.input(0)
    if source is None:
        return values
    return _clamped_bbox_values(values, float(source.width()), float(source.height()))


def _start_progress(node_name: str, title: str, message: str) -> None:
    task = _nuke().ProgressTask(title)
    task.setMessage(message)
    task.setProgress(0)
    with _progress_lock:
        _progress_tasks[node_name] = task


def _update_progress(node_name: str, percent: int, message: str) -> None:
    with _progress_lock:
        task = _progress_tasks.get(node_name)
    if task is not None:
        task.setMessage(message)
        task.setProgress(max(0, min(100, int(percent))))


def _progress_cancelled(node_name: str) -> bool:
    with _progress_lock:
        task = _progress_tasks.get(node_name)
    return bool(task is not None and task.isCancelled())


def _finish_progress(node_name: str) -> None:
    with _progress_lock:
        _progress_tasks.pop(node_name, None)


def _format_eta(elapsed: float, progress: float) -> str:
    if progress <= 0.01:
        return "calculating..."
    remaining = max(0, round(elapsed * (1.0 - progress) / progress))
    minutes, seconds = divmod(remaining, 60)
    return f"{minutes}m {seconds:02d}s" if minutes else f"{seconds}s"


def sync_prompt_visibility(node: Any | None = None) -> None:
    """Hide disabled prompt controls and their Viewer handles."""
    nuke = _nuke()
    node = node or nuke.thisNode()
    for kind in ("positive", "negative"):
        enabled = bool(node[f"{kind}_enabled"].value())
        count = _point_count(node, kind)
        for index, name in enumerate(_point_knob_names(kind, MAX_PROMPT_POINTS), start=1):
            if name in node.knobs():
                knob = node[name]
                visible = enabled and index <= count
                knob.setVisible(visible)
                if visible:
                    knob.setFlag(nuke.STARTLINE)
                else:
                    knob.clearFlag(nuke.STARTLINE)
            remove_name = f"remove_{kind}_point_{index}"
            if remove_name in node.knobs():
                remove = node[remove_name]
                if visible and not bool(remove.value()):
                    remove.setValue(True)
                remove.setVisible(visible)
        if f"add_{kind}_point" in node.knobs():
            node[f"add_{kind}_point"].setVisible(enabled)
        if f"remove_{kind}_point" in node.knobs():
            node[f"remove_{kind}_point"].setVisible(False)
    node["prompt_box"].setVisible(bool(node["box_enabled"].value()))
    if "max_hole_area" in node.knobs():
        node["max_hole_area"].setVisible(bool(node["fill_holes"].value()))


def prompt_knob_changed() -> None:
    nuke = _nuke()
    knob = nuke.thisKnob()
    knob_name = knob.name()
    from kyven_nuke.input_cache import scope_changed
    if scope_changed(nuke.thisNode(), knob_name):
        return
    for kind in ("positive", "negative"):
        prefix = f"remove_{kind}_point_"
        if knob_name.startswith(prefix):
            if knob.Class() == "Boolean_Knob" and not bool(knob.value()):
                _defer_ui_action(
                    remove_point,
                    kind,
                    int(knob_name.removeprefix(prefix)),
                    str(nuke.thisNode().fullName()),
                )
            return
    if knob_name.startswith("remove_correction_"):
        if knob.Class() == "Boolean_Knob" and not bool(knob.value()):
            _defer_ui_action(
                remove_correction,
                int(knob_name.removeprefix("remove_correction_")),
                str(nuke.thisNode().fullName()),
            )
        return
    if knob_name.startswith("correction_frame_") and knob_name != "correction_frame_count":
        node = nuke.thisNode()
        node_name = str(node.fullName())
        if node_name not in _correction_sync_nodes:
            _move_correction_frame(
                node,
                int(knob_name.removeprefix("correction_frame_")),
                int(knob.value()),
            )
        return
    if knob_name == "key_frame":
        node = nuke.thisNode()
        node_name = str(node.fullName())
        if node_name not in _correction_sync_nodes:
            _move_primary_key_frame(node, int(knob.value()))
        return
    if knob_name in {
        "positive_enabled",
        "negative_enabled",
        "box_enabled",
        "fill_holes",
    }:
        sync_prompt_visibility(nuke.thisNode())
    node = nuke.thisNode()
    if knob_name in {"cache_root", "roto_name", "cache_version"}:
        _defer_ui_action(_apply_artist_cache_fields, str(node.fullName()))
        return
    if knob_name in {"inputChange", "prompt_box", "box_enabled"}:
        _clamp_bbox_knob(node, "prompt_box", 0)
    if knob_name in {"fill_holes", "max_hole_area"}:
        request_mask_postprocess(node)
    if knob_name == "confidence_width":
        request_confidence_trimap(node)
    from kyven_nuke.live import affects_live_result, request_live_update

    if "kyven_live_frame" in node.knobs() and affects_live_result(knob_name, "segment"):
        node["kyven_live_frame"].setValue(-2147483647)
        request_live_update(node)


def _defer_ui_action(function: Any, *args: Any) -> None:
    """Run structural knob updates after Nuke finishes the current knobChanged callback."""

    if not _nuke().GUI:
        # Terminal Nuke has no UI event loop to receive executeInMainThread.
        function(*args)
        return

    def dispatch() -> None:
        _nuke().executeInMainThread(function, args=args)

    timer = threading.Timer(0.01, dispatch)
    timer.daemon = True
    timer.start()


def request_mask_postprocess(node: Any, delay_seconds: float = 0.18) -> None:
    """Debounce post-process controls without submitting another SAM job."""

    node_name = str(node.fullName())
    with _postprocess_lock:
        revision = _postprocess_revisions.get(node_name, 0) + 1
        _postprocess_revisions[node_name] = revision
    timer = threading.Timer(
        delay_seconds,
        _dispatch_mask_postprocess,
        args=(node_name, revision),
    )
    timer.daemon = True
    timer.start()


def request_confidence_trimap(node: Any, delay_seconds: float = 0.18) -> None:
    node_name = str(node.fullName())
    width = float(node["confidence_width"].value())
    root = _cache_work_root(node)
    with _postprocess_lock:
        revision = _confidence_revisions.get(node_name, 0) + 1
        _confidence_revisions[node_name] = revision

    def dispatch() -> None:
        threading.Thread(
            target=_confidence_trimap_worker,
            args=(node_name, root, width, revision),
            name="kyven-confidence-trimap-preview",
            daemon=True,
        ).start()

    timer = threading.Timer(delay_seconds, dispatch)
    timer.daemon = True
    timer.start()


def _confidence_trimap_worker(
    node_name: str, root: Path, width: float, revision: int
) -> None:
    try:
        logits_files = sorted(root.glob("sam_logits.*.npz"))
        for logits in logits_files:
            with _postprocess_lock:
                if _confidence_revisions.get(node_name) != revision:
                    return
            token = logits.name.removeprefix("sam_logits.").removesuffix(".npz")
            output = root / f"confidence_trimap.{token}.png"
            ensure_server().preview_confidence_trimap(
                {"logits": str(logits), "output": str(output), "confidence_width": width}
            )
        if logits_files:
            _nuke().executeInMainThread(
                _reload_confidence_trimap,
                args=(node_name, f"Confidence trimap updated from cached logits ({len(logits_files)} frame(s))."),
            )
    except Exception as exc:  # noqa: BLE001
        _nuke().executeInMainThread(
            _set_status, args=(node_name, f"Confidence trimap preview failed: {exc}")
        )


def _reload_confidence_trimap(node_name: str, status: str) -> None:
    node = _nuke().toNode(node_name)
    if node is None:
        return
    _sync_confidence_trimap_read(node)
    node["kyven_status"].setValue(status)


def _dispatch_mask_postprocess(node_name: str, revision: int) -> None:
    _nuke().executeInMainThread(_start_mask_postprocess, args=(node_name, revision))


def _start_mask_postprocess(node_name: str, revision: int) -> None:
    nuke = _nuke()
    with _postprocess_lock:
        if _postprocess_revisions.get(node_name) != revision:
            return
    node = nuke.toNode(node_name)
    if node is None:
        return
    if nuke.executing() or bool(node["kyven_busy"].value()):
        timer = threading.Timer(0.2, _dispatch_mask_postprocess, args=(node_name, revision))
        timer.daemon = True
        timer.start()
        return
    root = _cache_work_root(node)
    frames = _cached_postprocess_frames(
        root,
        _public_matte_pattern(node) if _uses_artist_cache(node) else None,
    )
    if not frames:
        node["kyven_status"].setValue(
            "Mask post-process is ready after SAM has created a frame or sequence once."
        )
        return
    fill_holes = bool(node["fill_holes"].value())
    max_hole_area = int(node["max_hole_area"].value())
    node["kyven_status"].setValue(f"Updating mask post-process on {len(frames)} cached frame(s)...")
    threading.Thread(
        target=_mask_postprocess_sequence_worker,
        args=(node_name, revision, frames, fill_holes, max_hole_area),
        name="kyven-mask-postprocess",
        daemon=True,
    ).start()


def _cached_postprocess_frames(
    root: Path,
    public_pattern: Path | None = None,
) -> list[tuple[Path, Path]]:
    """Return every raw/final matte pair from image, range, and tracking caches."""

    pairs: list[tuple[Path, Path]] = []
    for raw in sorted(root.glob("raw_matte.*.png")):
        token = raw.name.removeprefix("raw_matte.")
        output = (
            _path_for_frame(public_pattern, int(token.removesuffix(".png")))
            if public_pattern is not None
            else root / f"matte.{token}"
        )
        pairs.append((raw, output))
    for raw in sorted(root.glob("raw_tracked_matte.*.png")):
        token = raw.name.removeprefix("raw_tracked_matte.")
        pairs.append((raw, root / f"tracked_matte.{token}"))
    return pairs


def _mask_postprocess_sequence_worker(
    node_name: str,
    revision: int,
    frames: list[tuple[Path, Path]],
    fill_holes: bool,
    max_hole_area: int,
) -> None:
    try:
        client = ensure_server(progress_callback=_server_progress(node_name))
        filled_holes = 0
        completed = 0
        for index, (raw_matte_path, matte_path) in enumerate(frames, start=1):
            with _postprocess_lock:
                if _postprocess_revisions.get(node_name) != revision:
                    return
            result = client.preview_mask_postprocess(
                {
                    "source": str(cache_io.resolve(raw_matte_path)),
                    "output": str(cache_io.resolve(matte_path)),
                    "fill_holes": fill_holes,
                    "max_hole_area": max_hole_area,
                }
            )
            filled_holes += int(result.get("filled_holes", 0))
            completed = index
            if index == 1 or index == len(frames) or index % 10 == 0:
                _nuke().executeInMainThread(
                    _set_status,
                    args=(node_name, f"Updating mask post-process: {index}/{len(frames)} frame(s)..."),
                )
        _nuke().executeInMainThread(
            _apply_mask_postprocess_sequence,
            args=(node_name, revision, completed, filled_holes),
        )
    except Exception as exc:  # noqa: BLE001
        _nuke().executeInMainThread(
            _set_status,
            args=(node_name, f"Mask post-process preview failed: {exc}"),
        )


def _apply_mask_postprocess_sequence(
    node_name: str,
    revision: int,
    completed: int,
    filled_holes: int,
) -> None:
    with _postprocess_lock:
        current = _postprocess_revisions.get(node_name)
    if current != revision:
        return
    node = _nuke().toNode(node_name)
    if node is None:
        return
    node.begin()
    try:
        matte = _nuke().toNode("KyvenMatteRead")
        if matte is not None and "reload" in matte.knobs():
            matte["reload"].execute()
    finally:
        node.end()
    node["kyven_status"].setValue(
        f"Mask post-process updated {completed} frame(s) | filled {filled_holes} hole(s)"
    )
    _refresh_node_output(node)


def _set_busy(node_name: str, busy: bool) -> None:
    with _busy_lock:
        operation_key = _operation_keys_by_name.get(node_name, node_name)
        if busy:
            _active_node_operations.add(operation_key)
        else:
            _active_node_operations.discard(operation_key)
        node = _find_operation_node(node_name, operation_key)
        if node is not None and "kyven_busy" in node.knobs():
            node["kyven_busy"].setValue(busy)
            _set_operation_controls(node, busy)
            if not busy and "kyven_job_id" in node.knobs():
                node["kyven_job_id"].setValue("")


def _find_operation_node(node_name: str, operation_key: str) -> Any | None:
    nuke = _nuke()
    node = nuke.toNode(node_name)
    if node is not None:
        knobs = node.knobs()
        identity_name = "kyven_uuid" if "kyven_uuid" in knobs else "cache_uuid"
        node_key = str(node[identity_name].value()) if identity_name in knobs else node_name
        if node_key == operation_key:
            return node
    try:
        candidates = nuke.allNodes(recurseGroups=True)
    except TypeError:
        candidates = nuke.allNodes()
    for candidate in candidates:
        knobs = candidate.knobs()
        for identity_name in ("kyven_uuid", "cache_uuid"):
            if identity_name in knobs and str(candidate[identity_name].value()) == operation_key:
                return candidate
    return None


def _operation_node(node_name: str) -> Any | None:
    with _busy_lock:
        key = _operation_keys_by_name.get(node_name, node_name)
        return _find_operation_node(node_name, key)


def _set_operation_controls(node: Any, busy: bool) -> None:
    knobs = node.knobs()
    controls = _PROCESS_CONTROL_NAMES
    if _uses_artist_cache(node):
        controls += ("cache_root", _artist_cache_name_field(node), "cache_version",
                     "new_cache_version", "cache_frames", "refresh_frames", "delete_node_cache")
    for name in controls:
        knob = knobs.get(name)
        if knob is not None and hasattr(knob, "setEnabled"):
            knob.setEnabled(not busy)
    cancel = knobs.get("cancel")
    if cancel is not None and hasattr(cancel, "setEnabled"):
        cancel.setEnabled(busy)



def _disable_live_for_manual_process(node: Any) -> None:
    """Manual processing takes ownership; Live requires an explicit later opt-in."""
    if "live_mode" in node.knobs():
        knob = node["live_mode"]
        knob.setValue(False)
        if hasattr(knob, "setEnabled"):
            knob.setEnabled(False)


def _begin_node_operation(node: Any) -> bool:
    """Atomically claim one node so duplicate UI/live callbacks cannot overlap."""

    with _busy_lock:
        node_name = str(node.fullName())
        _ensure_unique_cache_uuid(node)
        knobs = node.knobs()
        identity_name = "kyven_uuid" if "kyven_uuid" in knobs else "cache_uuid"
        operation_key = (
            str(node[identity_name].value())
            if identity_name in knobs and str(node[identity_name].value())
            else node_name
        )
        if operation_key in _active_node_operations:
            return False
        _active_node_operations.add(operation_key)
        for stale_name, stale_key in tuple(_operation_keys_by_name.items()):
            if stale_key == operation_key and stale_name != node_name:
                _operation_keys_by_name.pop(stale_name, None)
        _operation_keys_by_name[node_name] = operation_key
        if "kyven_busy" in node.knobs():
            node["kyven_busy"].setValue(True)
        if "kyven_job_id" in node.knobs():
            node["kyven_job_id"].setValue("")
        _set_operation_controls(node, True)
        return True


def add_point(kind: str) -> None:
    nuke = _nuke()
    node = nuke.thisNode()
    count = _point_count(node, kind)
    if count >= MAX_PROMPT_POINTS:
        node["kyven_status"].setValue(f"Maximum {MAX_PROMPT_POINTS} {kind} points reached.")
        return
    new_count = count + 1
    knob = node[_point_knob_name(kind, new_count)]
    correction_frames = sorted(
        _correction_frames(node) | {int(node["key_frame"].value())}
    )
    if count:
        previous_knob = node[_point_knob_name(kind, count)]
        previous = previous_knob.value()
    else:
        previous_knob = None
        source = node.input(0)
        previous = (
            [float(source.width()) / 2.0, float(source.height()) / 2.0]
            if source is not None
            else [0.0, 0.0]
        )
    # Re-enabling a previously removed control must not destroy its animation curve.
    if correction_frames:
        for dimension in range(2):
            try:
                knob.clearAnimated(dimension)
            except (AttributeError, RuntimeError, TypeError):
                pass
            knob.setAnimated(dimension)
        for frame in correction_frames:
            if previous_knob is None:
                values = previous
            else:
                values = [
                    float(previous_knob.valueAt(frame, dimension))
                    for dimension in range(2)
                ]
            knob.setValueAt(float(values[0]) + 20.0, frame, 0)
            knob.setValueAt(float(values[1]) + 20.0, frame, 1)
    else:
        offset = 20.0 if count else 0.0
        knob.setValue([float(previous[0]) + offset, float(previous[1]) + offset])
    node[f"{kind}_point_count"].setValue(new_count)
    sync_prompt_visibility(node)
    node["kyven_status"].setValue(f"Added {kind} point {new_count}.")


def remove_point(
    kind: str,
    index: int | None = None,
    node_name: str | None = None,
) -> None:
    nuke = _nuke()
    node = nuke.toNode(node_name) if node_name else nuke.thisNode()
    if node is None:
        return
    count = _point_count(node, kind)
    if count <= 0:
        return
    index = count if index is None else int(index)
    if not 1 <= index <= count:
        return
    for position in range(index, count):
        target = node[_point_knob_name(kind, position)]
        source = node[_point_knob_name(kind, position + 1)]
        try:
            target.fromScript(source.toScript())
        except (AttributeError, TypeError):
            target.setValue(source.value())
    discarded = node[_point_knob_name(kind, count)]
    try:
        discarded.clearAnimated()
    except (AttributeError, TypeError):
        pass
    node[f"{kind}_point_count"].setValue(count - 1)
    sync_prompt_visibility(node)
    node["kyven_status"].setValue(f"Removed {kind} point {index}.")


def _set_status(node_name: str, status: str) -> None:
    node = _operation_node(node_name)
    if node is not None:
        node["kyven_status"].setValue(status)


def _refresh_node_output(node: Any, *, clear_cache: bool = True) -> None:
    """Invalidate Nuke's cached Read/viewer result after a background cache update."""

    nuke = _nuke()
    clear_ram_cache = getattr(nuke, "clearRAMCache", None)
    if clear_cache and callable(clear_ram_cache):
        clear_ram_cache()
    force_validate = getattr(node, "forceValidate", None)
    if callable(force_validate):
        force_validate()
    redraw = getattr(nuke, "redraw", None)
    if callable(redraw):
        redraw()


def _server_progress(node_name: str):
    """Bridge runtime startup progress onto a node's main-thread Status knob."""

    def report(message: str) -> None:
        _nuke().executeInMainThread(_set_status, args=(node_name, message))

    return report


def _set_matte_read(node: Any, output: str, first: int | None = None, last: int | None = None) -> None:
    nuke = _nuke()
    node.begin()
    try:
        matte = nuke.toNode("KyvenMatteRead")
        if matte is None:
            matte = nuke.nodes.Read(name="KyvenMatteRead", file=output)
            nuke.toNode("KyvenMatteSwitch").setInput(1, matte)
        else:
            matte["file"].setValue(output)
        set_data_io(matte)
        if first is not None and last is not None:
            for knob_name, value in (
                ("first", first),
                ("last", last),
                ("origfirst", first),
                ("origlast", last),
            ):
                if knob_name in matte.knobs():
                    matte[knob_name].setValue(value)
        if "reload" in matte.knobs():
            matte["reload"].execute()
        nuke.toNode("KyvenMatteSwitch")["which"].setValue(1)
    finally:
        node.end()


def _release_segment_matte_file(node_name: str) -> None:
    """Release the internal PNG reader before the worker replaces its frames on Windows."""
    if os.name != "nt":
        return
    node = _operation_node(node_name)
    read = node.node("KyvenMatteRead") if node is not None else None
    if read is None or not read["file"].value():
        return
    previous = _nuke().String_Knob("kyven_previous_matte_file", "")
    previous.setValue(read["file"].value())
    previous.setVisible(False)
    read.addKnob(previous)
    read["file"].setValue("")
    read["reload"].execute()
    read.forceValidate()


def _restore_segment_matte_file(node: Any) -> bool:
    read = node.node("KyvenMatteRead")
    if read is None or "kyven_previous_matte_file" not in read.knobs():
        return False
    previous = read["kyven_previous_matte_file"]
    if not read["file"].value():
        read["file"].setValue(previous.value())
        read["reload"].execute()
    read.removeKnob(previous)
    return True


def _finish_segment_processing(node_name: str) -> None:
    node = _operation_node(node_name)
    try:
        if node is not None:
            _restore_segment_matte_file(node)
    finally:
        _set_busy(node_name, False)


def _trimap_display_path(source: Path, first: int | None, last: int | None) -> Path:
    """Give Nuke a separate sequence so its PNG handles cannot lock worker outputs."""
    from kyven.cache_layout import copy_if_changed

    frames = ([_path_for_frame(source, frame) for frame in range(first, last + 1)]
              if "%04d" in source.name and first is not None and last is not None else [source])
    for slot in range(32):
        directory = source.parent / "trimap_display" / str(slot)
        for frame in frames:
            target = directory / frame.name
            try:
                if cache_io.run(frame, file_exists, frame):
                    cache_io.run(target, copy_if_changed, frame, target)
                elif cache_io.run(target, file_exists, target):
                    cache_io.run(target, remove_file, target)
            except PermissionError as exc:
                # A reader may still hold the previous display generation on Windows.
                if Path(exc.filename2 or exc.filename or "") != target or not target.exists():
                    raise
                break
        else:
            return directory / source.name
    raise PermissionError(f"Nuke still holds the cached trimap previews for {source}")


def _sync_confidence_trimap_read(node: Any) -> None:
    read = node.node("KyvenConfidenceTrimapRead")
    if read is None or not read["file"].value():
        return
    filename = Path(read["file"].value()).name
    source = _cache_work_root(node) / filename
    first, last = int(read["first"].value()), int(read["last"].value())
    if source.is_file() or ("%04d" in filename and source.parent.is_dir()):
        _set_confidence_trimap_read(node, str(source), first, last)


def _set_confidence_trimap_read(
    node: Any, output: str, first: int | None = None, last: int | None = None
) -> None:
    nuke = _nuke()
    output = _nuke_file_path(_trimap_display_path(Path(output), first, last))
    node.begin()
    try:
        read = nuke.toNode("KyvenConfidenceTrimapRead")
        if read is None:
            read = nuke.nodes.Read(name="KyvenConfidenceTrimapRead", file=output)
            nuke.toNode("KyvenConfidenceTrimapSwitch").setInput(1, read)
        else:
            read["file"].setValue(output)
        set_data_io(read)
        if first is not None and last is not None:
            for knob_name in ("first", "last", "origfirst", "origlast"):
                if knob_name in read.knobs():
                    read[knob_name].setValue(first if "first" in knob_name else last)
        if "reload" in read.knobs():
            read["reload"].execute()
        nuke.toNode("KyvenConfidenceTrimapSwitch")["which"].setValue(1)
    finally:
        node.end()


def _apply_result(node_name: str, job: dict[str, Any]) -> None:
    nuke = _nuke()
    node = _operation_node(node_name)
    if node is None:
        return
    if job["status"] == "cancelled":
        node["kyven_status"].setValue("Segmentation cancelled.")
        return
    if job["status"] != "succeeded":
        node["kyven_status"].setValue(f"Failed: {_job_error_text(job)}")
        return
    output = _nuke_file_path(Path(job["result"]["output"]))
    if not (_uses_artist_cache(node) and _load_artist_cache(node, report_status=False)):
        _set_matte_read(node, output)
    frame = int(nuke.frame())
    trimap = _cache_work_root(node) / f"confidence_trimap.{frame:04d}.png"
    if trimap.is_file():
        _set_confidence_trimap_read(node, _nuke_file_path(trimap))
    metadata = job["result"].get("metadata") or {}
    roi = metadata.get("processing_roi")
    suffix = f" | ROI {roi['width']}x{roi['height']}" if roi else ""
    postprocess = metadata.get("postprocess")
    if postprocess and int(postprocess.get("filled_holes", 0)):
        suffix += f" | filled {int(postprocess['filled_holes'])} hole(s)"
    if metadata.get("cache_hit"):
        suffix += " | cache hit"
    suffix += _job_timing_text(job)
    node["kyven_status"].setValue(
        f"Ready - score {float(job['result']['score']):.3f}{suffix}"
    )
    _refresh_node_output(node)


def _apply_video_result(node_name: str, job: dict[str, Any]) -> None:
    node = _operation_node(node_name)
    if node is None:
        return
    if job["status"] == "cancelled":
        node["kyven_status"].setValue("Tracking cancelled.")
        return
    if job["status"] != "succeeded":
        node["kyven_status"].setValue(f"Propagation failed: {_job_error_text(job)}")
        return
    result = job["result"]
    output_pattern = _nuke_file_path(Path(result["output_pattern"]))
    first = int(result["first_frame"])
    last = int(result["last_frame"])
    _set_matte_read(node, output_pattern, first, last)
    trimap_pattern = _cache_work_root(node) / "confidence_trimap.%04d.png"
    if _path_for_frame(trimap_pattern, first).is_file():
        _set_confidence_trimap_read(node, _nuke_file_path(trimap_pattern), first, last)
    metadata = result.get("metadata") or {}
    roi = metadata.get("processing_roi")
    suffix = f" | ROI {roi['width']}x{roi['height']}" if roi else ""
    postprocess = (result.get("metadata") or {}).get("postprocess")
    if postprocess and int(postprocess.get("filled_holes", 0)):
        suffix += f" | filled {int(postprocess['filled_holes'])} hole(s)"
    if metadata.get("key_frame_polished"):
        suffix += f" | seamless key from {metadata['key_frame_polish_source']}"
    node["kyven_status"].setValue(
        f"SAM 2 tracking ready: {first}-{last} ({result['direction']}){suffix}"
    )
    _refresh_node_output(node)


def _submit_and_wait(node_name: str, payload: dict[str, Any]) -> None:
    nuke = _nuke()
    try:
        client = ensure_server(progress_callback=_server_progress(node_name))
        if _range_cancelled(node_name):
            nuke.executeInMainThread(_set_status, args=(node_name, "Processing cancelled."))
            return
        nuke.executeInMainThreadWithResult(_release_segment_matte_file, args=(node_name,))
        job_id = client.submit_segment(payload)
        nuke.executeInMainThread(_set_job_id, args=(node_name, job_id))
        job = client.wait(job_id, cancel_requested=lambda: _range_cancelled(node_name))
        nuke.executeInMainThread(_apply_result, args=(node_name, job))
    except Exception as exc:  # noqa: BLE001 - background boundary must report to the host UI
        nuke.executeInMainThread(_set_status, args=(node_name, f"Failed: {exc}"))
    finally:
        nuke.executeInMainThread(_finish_segment_processing, args=(node_name,))


def _submit_video_and_wait(node_name: str, payload: dict[str, Any]) -> None:
    nuke = _nuke()
    started = time.monotonic()
    cancellation_sent = False
    last_contact = started
    try:
        client = ensure_server(progress_callback=_server_progress(node_name))
        if _range_cancelled(node_name):
            nuke.executeInMainThread(_set_status, args=(node_name, "Tracking cancelled."))
            return
        nuke.executeInMainThreadWithResult(_release_segment_matte_file, args=(node_name,))
        job_id = client.submit_video(payload)
        nuke.executeInMainThread(_set_job_id, args=(node_name, job_id))
        nuke.executeInMainThread(
            _set_status,
            args=(node_name, "SAM 2 is propagating the key-frame mask..."),
        )
        while True:
            try:
                job = client.job(job_id)
                last_contact = time.monotonic()
            except NukeKyvenClientError:
                if time.monotonic() - last_contact > 120.0:
                    raise
                nuke.executeInMainThread(
                    _update_progress,
                    args=(node_name, 25, "Server connection interrupted; recovering result..."),
                )
                time.sleep(0.5)
                continue
            server_progress = float(job.get("progress", 0.0))
            message = str(job.get("progress_message") or "SAM 2 video tracking")
            eta = _format_eta(time.monotonic() - started, server_progress)
            nuke.executeInMainThread(
                _update_progress,
                args=(node_name, 25 + round(server_progress * 74), f"{message} | ETA {eta}"),
            )
            cancelled = nuke.executeInMainThreadWithResult(
                _progress_cancelled,
                args=(node_name,),
            )
            if job["status"] in ("succeeded", "failed", "cancelled"):
                break
            if (cancelled or _range_cancelled(node_name)) and not cancellation_sent:
                client.cancel(job_id)
                cancellation_sent = True
                nuke.executeInMainThread(
                    _set_status,
                    args=(node_name, "Cancelling SAM 2 propagation..."),
                )
            if time.monotonic() - started > 3600.0:
                raise RuntimeError(f"Timed out waiting for Kyven job {job_id}.")
            time.sleep(0.2)
        nuke.executeInMainThread(_apply_video_result, args=(node_name, job))
    except Exception as exc:  # noqa: BLE001 - background boundary must report to the host UI
        nuke.executeInMainThread(_set_status, args=(node_name, f"Propagation failed: {exc}"))
    finally:
        nuke.executeInMainThread(_finish_progress, args=(node_name,))
        nuke.executeInMainThread(_finish_segment_processing, args=(node_name,))


def _range_cancelled(node_name: str) -> bool:
    with _range_cancel_lock:
        return node_name in _range_cancellations


def _set_job_id(node_name: str, job_id: str, status: str = "Segmenting...") -> None:
    node = _operation_node(node_name)
    if node is not None:
        node["kyven_job_id"].setValue(job_id)
        node["kyven_status"].setValue(status)


def _cache_root(node: Any) -> Path:
    root = _cache_root_path(node)
    cache_io.mkdir(root)
    return root


_ARTIST_CACHE_NAME_FIELDS = ("roto_name", "refine_name", "inpaint_name", "dlss_name", "edge_name")


def _artist_cache_name_field(node: Any) -> str | None:
    knobs = node.knobs() if hasattr(node, "knobs") else {}
    if "alpha_name" in knobs and "kyven_kind" in knobs and node["kyven_kind"].value() in {
        "ltx_alpha", "ltx_clean_plate", "ltx_inpaint"
    }:
        return "alpha_name"
    return next((name for name in _ARTIST_CACHE_NAME_FIELDS if name in knobs), None)


def _uses_artist_cache(node: Any) -> bool:
    knobs = node.knobs() if hasattr(node, "knobs") else {}
    return (
        "cache_root" in knobs
        and "cache_version" in knobs
        and _artist_cache_name_field(node) is not None
    )


def _artist_cache_name(node: Any) -> str:
    field = _artist_cache_name_field(node)
    if field is None:
        raise RuntimeError("Enter a cache Name before processing.")
    return _cache_path_component(node[field].value(), "Cache Name")


def _cache_work_root(node: Any) -> Path:
    root = _cache_root(node)
    if not _uses_artist_cache(node):
        return root
    return cache_io.run(root, _prepare_work_root, root)


def _prepare_work_root(root: Path) -> Path:
    work = root / "_kyven_work"
    cache_io.mkdir(work)
    source_root = work / "source"
    cache_io.mkdir(source_root)
    sources = ("source.", "refine_source.", "inpaint_source.")
    internal = ("refine_mask.", "trimap.", "trimap_preview", "inpaint_mask.",
                "inpaint_model_mask.", "inpaint_processed_mask.", "inpaint_patch.")
    # One listing per folder for the old layouts, even on a long shot.
    for parent in (root, work):
        for item in cache_io.entries(parent):
            name = os.path.normcase(item.name)
            try:
                if name.startswith(sources):
                    replace_with_retry(item, source_root / item.name)
                elif parent == root and name.startswith(internal):
                    replace_with_retry(item, work / item.name)
                elif parent == root and name.endswith(".png.kyven.json"):
                    cache_io.mkdir(work / "manifests")
                    replace_with_retry(item, work / "manifests" / item.name)
                elif parent == work and name.startswith("sam2_video_") and item.is_dir():
                    target = source_root / item.name[len("sam2_video_"):]
                    if not target.exists():
                        retry_share_io(item.replace, target)
            except OSError:
                pass  # Legacy migration is best effort.
    return work


def _public_matte_pattern(node: Any) -> Path:
    root = _cache_root_path(node)
    if not _uses_artist_cache(node):
        return root / "matte.%04d.png"
    roto_name = _artist_cache_name(node)
    version = _cache_path_component(node["cache_version"].value(), "Version")
    return root / f"{roto_name}_{version}.%04d.png"


def _sequence_frame_range(pattern: Path) -> tuple[int, int] | None:
    return cache_io.run(pattern, retry_share_io, _scan_frames, pattern,
                        action="list sequence", path=pattern.parent)


def _scan_frames(pattern: Path) -> tuple[int, int] | None:
    prefix, separator, suffix = pattern.name.partition("%04d")
    if not separator or not pattern.parent.is_dir():
        return None
    expression = re.compile(
        f"{re.escape(prefix)}(-?[0-9]+){re.escape(suffix)}"
    )
    frames = []
    for candidate in pattern.parent.iterdir():
        match = expression.fullmatch(candidate.name)
        if match is not None and file_exists(candidate):
            frames.append(int(match.group(1)))
    return (min(frames), max(frames)) if frames else None


def _load_artist_cache(node: Any, *, report_status: bool = True) -> bool:
    """Connect an existing public sequence selected by the three artist fields."""

    try:
        pattern = _public_matte_pattern(node)
    except RuntimeError as exc:
        if report_status:
            node["kyven_status"].setValue(str(exc))
        return False
    frame_range = _sequence_frame_range(pattern)
    if frame_range is None:
        if report_status:
            node["kyven_status"].setValue(
                f"No cached sequence at {_nuke_file_path(pattern)}"
            )
        return False
    first, last = frame_range
    _set_matte_read(node, _nuke_file_path(pattern), first, last)
    work = _cache_work_root(node)
    trimap_pattern = work / "confidence_trimap.%04d.png"
    if _path_for_frame(trimap_pattern, first).is_file():
        _set_confidence_trimap_read(
            node,
            _nuke_file_path(trimap_pattern),
            first,
            last,
        )
    if report_status:
        node["kyven_status"].setValue(
            f"Loaded {pattern.name}: frames {first}-{last}"
        )
        _refresh_node_output(node)
    return True


def _apply_artist_cache_fields(node_name: str) -> None:
    """Apply cache field edits after Nuke completes the knobChanged callback."""

    node = _nuke().toNode(node_name)
    if node is None:
        return
    if "kyven_busy" in node.knobs() and bool(node["kyven_busy"].value()):
        node["kyven_status"].setValue(
            "Cancel the active operation before changing cache."
        )
        return
    if "previous_cache_location" in node.knobs():
        node.removeKnob(node["previous_cache_location"])
    _disconnect_cached_matte(node)
    if "kyven_job_id" in node.knobs():
        node["kyven_job_id"].setValue("")
    if "kyven_live_frame" in node.knobs():
        node["kyven_live_frame"].setValue(-2147483647)
    _load_artist_cache(node)


def _cache_root_path(node: Any) -> Path:
    if _uses_artist_cache(node):
        return _artist_version_path(node["cache_root"].value(), node[_artist_cache_name_field(node)].value(),
                                    node["cache_version"].value())

    _ensure_unique_cache_uuid(node)
    cache_root = config.cache_dir().resolve()
    node_id = str(node["kyven_uuid"].value()).strip()
    if not node_id:
        raise RuntimeError("Kyven node UUID is empty.")
    target = (cache_root / node_id).resolve()
    if target.parent != cache_root:
        raise RuntimeError("Kyven node cache path is outside the configured cache directory.")
    return target


def _artist_version_path(folder: str, name: str, version: str) -> Path:
    if not folder or not folder.strip():
        raise RuntimeError("Choose Cache Folder before caching or processing.")
    root = cache_io.resolve(Path(os.path.expandvars(os.path.expanduser(folder.strip()))))
    target = cache_io.resolve(root / _cache_path_component(name, "Cache Name") / _cache_path_component(version, "Version"))
    if root not in target.parents:
        raise RuntimeError("Kyven cache path is outside the selected Cache Folder.")
    return target


def _reserve_next_version(current: Path) -> str:
    match = re.fullmatch(r"(.*?)([0-9]+)", current.name)
    prefix, number, width = (match[1], int(match[2]), len(match[2])) if match else ("v", 0, 3)
    while True:
        number += 1
        version = f"{prefix}{number:0{width}d}"
        try:
            candidate = current.parent / version
            cache_io.run(candidate, retry_share_io, candidate.mkdir, parents=True, exist_ok=False,
                         action="reserve version")
        except FileExistsError:
            continue
        return version


def _cache_path_component(value: Any, label: str) -> str:
    """Validate one user-visible cache directory component."""

    component = str(value).strip()
    if not component:
        raise RuntimeError(f"Enter {label} before processing.")
    if component in {".", ".."} or any(ord(c) < 32 or c in '<>:"/\\|?*' for c in component):
        raise RuntimeError(f"{label} must be a single valid folder name.")
    if component.endswith((".", " ")):
        raise RuntimeError(f"{label} cannot end with a dot or space.")
    return component


def _ensure_unique_cache_uuid(node: Any) -> bool:
    """Give a copied Kyven Group its own cache before it reads or writes files."""

    with _cache_identity_lock:
        if not hasattr(node, "knobs") or "kyven_uuid" not in node.knobs():
            return False
        node_id = str(node["kyven_uuid"].value()).strip()
        if not node_id:
            node_id = uuid.uuid4().hex
            node["kyven_uuid"].setValue(node_id)
        try:
            node_name = str(node.fullName())
            candidates = _nuke().allNodes("Group", recurseGroups=True)
        except (AttributeError, RuntimeError):
            return False
        duplicate = any(
            str(candidate.fullName()) != node_name
            and "kyven_uuid" in candidate.knobs()
            and str(candidate["kyven_uuid"].value()).strip() == node_id
            for candidate in candidates
        )
        if not duplicate:
            return False

        node["kyven_uuid"].setValue(uuid.uuid4().hex)
        if _uses_artist_cache(node):
            return True
        # A pasted Group can also contain Reads pointing at the original node cache.
        # Disconnect them immediately so it cannot display the other node's result.
        _disconnect_cached_matte(node)
        if "cache_location" in node.knobs():
            node["cache_location"].setValue(str(_cache_root_path(node)))
        elif "cache_folder" in node.knobs():
            node["cache_folder"].setValue(str(_cache_root_path(node)))
        if "kyven_status" in node.knobs():
            node["kyven_status"].setValue("Copied node isolated: a new cache was assigned.")
        return True


def create_read_from_current_matte() -> None:
    """Create a regular Read node for the matte currently connected inside the Group."""
    nuke = _nuke()
    node = nuke.thisNode()
    node.begin()
    try:
        if "ltx_matte_ready" in node.knobs():
            matte = nuke.toNode("LTXAlphaRead") if node["ltx_matte_ready"].value() else None
        else:
            switch = nuke.toNode("KyvenMatteSwitch")
            matte = nuke.toNode("KyvenMatteRead") if switch is not None and int(switch["which"].value()) == 1 else None
        if matte is None:
            nuke.message("Process a frame or range first; this node has no current matte yet.")
            return
        file_path = str(matte["file"].value())
        frame_values = {
            name: int(matte[name].value())
            for name in ("first", "last", "origfirst", "origlast")
            if name in matte.knobs()
        }
    finally:
        node.end()

    read = nuke.nodes.Read(file=file_path)
    set_data_io(read)
    for name, value in frame_values.items():
        if name in read.knobs():
            read[name].setValue(value)
    read["label"].setValue("Kyven cached matte")
    read.setXpos(node.xpos() + 140)
    read.setYpos(node.ypos() + 120)
    node["kyven_status"].setValue(f"Created Result Read: {read.name()}")


def delete_node_cache() -> None:
    """Delete only the cache owned by the current Kyven node."""
    nuke = _nuke()
    node = nuke.thisNode()
    target = _cache_root_path(node)
    if not target.exists():
        node["kyven_status"].setValue("This node cache is already empty.")
        return
    if not nuke.ask(f"Delete this Kyven node cache?\n\n{target}"):
        return

    _disconnect_cached_matte(node)
    try:
        cache_io.run(target, retry_share_io, shutil.rmtree, target)
    except OSError as exc:
        node["kyven_status"].setValue(f"Cache deletion failed: {exc}")
        nuke.message(f"Could not delete this node cache:\n{exc}")
        return
    node["kyven_status"].setValue("This node cache was deleted.")


def create_new_cache_version() -> None:
    """Move the calling Kyven node to a fresh cache without deleting the old one."""

    nuke = _nuke()
    node = nuke.thisNode()
    if "kyven_busy" in node.knobs() and bool(node["kyven_busy"].value()):
        node["kyven_status"].setValue("Cancel the active operation before changing cache.")
        return
    knobs = node.knobs()
    if _uses_artist_cache(node):
        try:
            old_path = _cache_root_path(node)
            next_version = _reserve_next_version(old_path)
        except (RuntimeError, OSError) as exc:
            node["kyven_status"].setValue(str(exc))
            return
        node["cache_version"].setValue(next_version)
        _disconnect_cached_matte(node)
        if "kyven_job_id" in knobs:
            node["kyven_job_id"].setValue("")
        if "kyven_live_frame" in knobs:
            node["kyven_live_frame"].setValue(-2147483647)
        node["kyven_status"].setValue(
            f"Cache version changed to {next_version}. Previous cache preserved: {_nuke_file_path(old_path)}"
        )
        return

    old_id = str(node["kyven_uuid"].value()).strip()
    old_path = config.cache_dir().resolve() / old_id if old_id else None
    new_id = uuid.uuid4().hex
    node["kyven_uuid"].setValue(new_id)
    new_path = (config.cache_dir().resolve() / new_id).resolve()
    retry_share_io(new_path.mkdir, parents=True, exist_ok=False)
    _disconnect_cached_matte(node)
    for cache_knob in ("cache_location", "cache_folder"):
        if cache_knob in node.knobs():
            node[cache_knob].setValue(_nuke_file_path(new_path))
    if "previous_cache_location" in node.knobs():
        node["previous_cache_location"].setValue(
            _nuke_file_path(old_path) if old_path is not None else ""
        )
        node["previous_cache_location"].setVisible(old_path is not None)
    if "kyven_job_id" in node.knobs():
        node["kyven_job_id"].setValue("")
    if "kyven_live_frame" in node.knobs():
        node["kyven_live_frame"].setValue(-2147483647)
    previous = _nuke_file_path(old_path) if old_path is not None else "none"
    node["kyven_status"].setValue(
        f"New empty cache version created. Previous cache preserved: {previous}"
    )


def _disconnect_cached_matte(node: Any) -> None:
    """Disconnect every cached Read type used by any Kyven Group."""
    if "clean_ready" in node.knobs():
        node["clean_ready"].setValue(False)
        for read in ("CleanRGBRead", "CleanSupportRead"):
            cached = node.node(read)
            if cached is not None:
                cached["file"].setValue("")
        return
    if "ltx_matte_ready" in node.knobs():
        node["ltx_matte_ready"].setValue(False)
        node.node("LTXAlphaRead")["file"].setValue("")
        return
    nuke = _nuke()
    node.begin()
    try:
        for switch_name in (
            "KyvenMatteSwitch",
            "KyvenTrimapSwitch",
            "KyvenResultSwitch",
            "KyvenProcessedMaskSwitch",
            "KyvenConfidenceTrimapSwitch",
            "KyvenPatchSwitch",
            "KyvenDlssResultSwitch",
        ):
            switch = nuke.toNode(switch_name)
            if switch is not None and "which" in switch.knobs():
                switch["which"].setValue(0)
        for read_name in (
            "KyvenMatteRead",
            "KyvenTrimapRead",
            "KyvenResultRead",
            "KyvenProcessedMaskRead",
            "KyvenConfidenceTrimapRead",
            "KyvenPatchRead",
        ):
            read = nuke.toNode(read_name)
            if read is not None:
                nuke.delete(read)
    finally:
        node.end()


def delete_all_cache() -> None:
    """Delete the complete Nuke cache while preserving models and server files."""
    nuke = _nuke()
    cache_root = config.cache_dir().resolve()
    expected = (config.runtime_dir().resolve() / "nuke_cache").resolve()
    if cache_root != expected or cache_root.name != "nuke_cache":
        nuke.message(f"Refusing to delete an unexpected cache path:\n{cache_root}")
        return
    if not cache_root.exists():
        nuke.message("The Kyven cache is already empty.")
        return
    if not nuke.ask(
        "Delete ALL Kyven Nuke cache?\n\n"
        f"{cache_root}\n\n"
        "All generated source frames and mattes will be removed. Models are kept."
    ):
        return

    affected = 0
    for candidate in nuke.allNodes("Group", recurseGroups=True):
        if "kyven_uuid" not in candidate.knobs():
            continue
        _disconnect_cached_matte(candidate)
        if "kyven_status" in candidate.knobs():
            candidate["kyven_status"].setValue("All Kyven cache was deleted.")
        affected += 1
    try:
        cache_io.run(cache_root, retry_share_io, shutil.rmtree, cache_root)
    except OSError as exc:
        nuke.message(f"Could not delete all Kyven cache:\n{exc}")
        return
    nuke.message(f"Kyven cache deleted. Updated {affected} Kyven node(s).")


def _cache_paths(node: Any, frame: int) -> tuple[Path, Path, Path]:
    source, raw, matte = _cache_patterns(node)
    return (_path_for_frame(source, frame), _path_for_frame(raw, frame), _path_for_frame(matte, frame))


def _cache_patterns(node: Any) -> tuple[Path, Path, Path]:
    root = _cache_work_root(node)
    return (
        root / "source" / "tracking_pool" / "%05d.jpg",
        root / "raw_matte.%04d.png",
        _public_matte_pattern(node),
    )


def _video_cache_paths(
    node: Any,
    first: int,
    last: int,
) -> tuple[Path, Path, Path, Path]:
    root = _cache_work_root(node)
    frames_dir = root / "source" / "tracking_pool"
    cache_io.mkdir(frames_dir)
    source_pattern = frames_dir / "%05d.jpg"
    raw_output_pattern = (
        root / "raw_matte.%04d.png"
        if _uses_artist_cache(node)
        else root / "raw_tracked_matte.%04d.png"
    )
    output_pattern = (
        _public_matte_pattern(node)
        if _uses_artist_cache(node)
        else root / "tracked_matte.%04d.png"
    )
    return frames_dir, source_pattern, raw_output_pattern, output_pattern


def _path_for_frame(pattern: Path, frame: int) -> Path:
    return pattern.with_name(pattern.name % frame)


def _missing_sequence_frames(pattern: Path, first: int, last: int) -> list[int]:
    """Return exact missing frames without being confused by stale cache files."""

    return [frame for frame in range(first, last + 1) if not _path_for_frame(pattern, frame).is_file()]


def _clear_sequence_frames(pattern: Path, first: int, last: int) -> None:
    """Remove only expected temporary inputs so a failed export cannot reuse stale media."""

    for frame in range(first, last + 1):
        path = _path_for_frame(pattern, frame)
        cache_io.run(path, remove_file, path)


def _has_prompts(node: Any) -> bool:
    return bool(node["positive_enabled"].value() or node["negative_enabled"].value())


def _segment_resolution(node: Any) -> int:
    value = node["process_resolution"].value() if "process_resolution" in node.knobs() else "Auto"
    return DEFAULT_RESOLUTION if value == "Auto" else int(value)


def _payload_for_paths(
    node: Any,
    source: Any,
    source_path: Path,
    raw_matte_path: Path,
    matte_path: Path,
    frame: int,
) -> dict[str, Any]:
    frame_token = matte_path.stem.rsplit(".", 1)[-1]
    work_root = _cache_work_root(node)
    logits_path = work_root / f"sam_logits.{frame_token}.npz"
    trimap_path = work_root / f"confidence_trimap.{frame_token}.png"
    return segment_payload(
        source=str(cache_io.resolve(source_path)),
        output=str(cache_io.resolve(matte_path)),
        raw_output=str(cache_io.resolve(raw_matte_path)),
        logits_output=str(cache_io.resolve(logits_path)),
        trimap_output=str(cache_io.resolve(trimap_path)),
        confidence_width=(
            float(node["confidence_width"].value())
            if "confidence_width" in node.knobs()
            else 1.0
        ),
        model_index=int(node["model"].getValue()),
        profile=str(node["profile"].value()),
        process_resolution=_segment_resolution(node),
        image_width=int(source.width()),
        image_height=int(source.height()),
        positive_points=_collect_points(node, "positive", frame),
        negative_points=_collect_points(node, "negative", frame),
        box_enabled=bool(_knob_value_at(node["box_enabled"], frame)),
        box=_bbox_at(node, frame),
        fill_holes=bool(node["fill_holes"].value()) if "fill_holes" in node.knobs() else False,
        max_hole_area=(
            int(node["max_hole_area"].value()) if "max_hole_area" in node.knobs() else 2_048
        ),
    )


def _reset_prompts(node: Any) -> bool:
    source = node.input(0)
    if source is None:
        return False
    width = float(source.width())
    height = float(source.height())
    center, prompt_box = _prompt_defaults(width, height)
    for kind in ("positive", "negative"):
        for index, name in enumerate(
            _point_knob_names(kind, _point_count(node, kind)),
            start=0,
        ):
            node[name].setValue([center[0] + index * 20.0, center[1] + index * 20.0])
    node["prompt_box"].setValue(prompt_box)
    node["kyven_status"].setValue(f"Prompts reset to input {int(width)}x{int(height)}.")
    return True


def reset_prompts_to_input() -> None:
    nuke = _nuke()
    if not _reset_prompts(nuke.thisNode()):
        nuke.message("Connect the Kyven Segment Source input first.")


def reset_roi_to_input() -> None:
    """Reset only Processing ROI, preserving every point and its animation."""

    nuke = _nuke()
    node = nuke.thisNode()
    source = node.input(0)
    if source is None:
        nuke.message("Connect the Kyven Segment Source input first.")
        return
    width = float(source.width())
    height = float(source.height())
    node["prompt_box"].setValue([0.0, 0.0, width, height])
    node["kyven_status"].setValue(f"Processing ROI reset to {int(width)}x{int(height)}.")


def process_current_frame(node: Any | None = None, live: bool = False) -> None:
    nuke = _nuke()
    node = node or nuke.thisNode()
    source = node.input(0)
    if source is None:
        if not live:
            nuke.message("Kyven Segment requires a Source input.")
        return
    if not _has_prompts(node):
        if not live:
            nuke.message("Enable at least one positive or negative point.")
        return

    frame = int(nuke.frame())
    source_path, raw_matte_path, matte_path = _cache_paths(node, frame)
    payload = _payload_for_paths(node, source, source_path, raw_matte_path, matte_path, frame)

    writer = _inside(node, "KyvenSourceWrite")
    writer["file"].setValue(_nuke_file_path(source_path))
    if not _begin_node_operation(node):
        return
    if not live:
        _disable_live_for_manual_process(node)
    node_name = str(node.fullName())
    with _range_cancel_lock:
        _range_cancellations.discard(node_name)
    node["kyven_status"].setValue("Exporting source frame...")
    try:
        current_input(nuke, node, writer, frame)
    except Exception as exc:  # noqa: BLE001 - host boundary must report useful context
        _set_busy(node.fullName(), False)
        node["kyven_status"].setValue(f"Source export failed: {exc}")
        nuke.message(f"Kyven source export failed:\n{exc}")
        return
    if _range_cancelled(node_name):
        _set_busy(node_name, False)
        node["kyven_status"].setValue("Source export cancelled.")
        return
    if not source_path.is_file():
        _set_busy(node.fullName(), False)
        node["kyven_status"].setValue("Source export failed: PNG was not created.")
        return
    node["kyven_status"].setValue("Starting Kyven server...")
    if "kyven_live_frame" in node.knobs():
        node["kyven_live_frame"].setValue(frame)
    threading.Thread(
        target=_submit_and_wait,
        args=(node.fullName(), payload),
        name="kyven-nuke-submit",
        daemon=True,
    ).start()


def set_key_frame_to_current() -> None:
    nuke = _nuke()
    node = nuke.thisNode()
    frame = int(nuke.frame())
    old_frame = (
        int(node["key_frame_previous"].value())
        if "key_frame_previous" in node.knobs()
        else int(node["key_frame"].value())
    )
    _snapshot_correction_prompts(node, frame)
    if old_frame != frame:
        _remove_point_keyframes_at(node, old_frame)
    node_name = str(node.fullName())
    _correction_sync_nodes.add(node_name)
    try:
        node["key_frame"].setValue(frame)
        if "key_frame_previous" in node.knobs():
            node["key_frame_previous"].setValue(frame)
    finally:
        _correction_sync_nodes.discard(node_name)
    frames = _correction_frames(node)
    frames.discard(old_frame)
    frames.discard(frame)
    _set_correction_frames(node, frames)
    node["kyven_status"].setValue(f"Primary key set to {frame}.")


def _correction_frames(node: Any) -> set[int]:
    if "correction_frame_count" in node.knobs():
        count = int(node["correction_frame_count"].value())
        return {
            int(node[f"correction_frame_{index}"].value())
            for index in range(1, count + 1)
        }
    if "correction_frames" not in node.knobs():
        return set()
    value = str(node["correction_frames"].value()).strip()
    try:
        return {int(item) for item in value.split(",") if item.strip()}
    except ValueError:
        return set()


def _stored_correction_frames(node: Any) -> list[int]:
    value = str(node["correction_frames"].value()).strip()
    try:
        return sorted(int(item) for item in value.split(",") if item.strip())
    except ValueError:
        return []


def _point_keyframe_knobs(node: Any) -> list[Any]:
    return [
        node[name]
        for kind in ("positive", "negative")
        for name in _point_knob_names(kind, MAX_PROMPT_POINTS)
        if name in node.knobs()
    ]


def _remove_point_keyframes_at(node: Any, frame: int) -> None:
    for knob in _point_keyframe_knobs(node):
        for dimension in range(2):
            try:
                knob.removeKeyAt(frame, dimension)
            except (AttributeError, RuntimeError, TypeError):
                try:
                    knob.animation(dimension).removeKey(frame)
                except (AttributeError, RuntimeError, TypeError):
                    continue


def _move_point_keyframes(node: Any, old_frame: int, new_frame: int) -> None:
    if old_frame == new_frame:
        return
    for knob in _point_keyframe_knobs(node):
        for dimension in range(2):
            try:
                value = float(knob.valueAt(old_frame, dimension))
                animated = bool(knob.isAnimated(dimension))
            except (AttributeError, RuntimeError, TypeError):
                continue
            if not animated:
                continue
            try:
                knob.removeKeyAt(old_frame, dimension)
            except (AttributeError, RuntimeError, TypeError):
                try:
                    knob.animation(dimension).removeKey(old_frame)
                except (AttributeError, RuntimeError, TypeError):
                    pass
            knob.setValueAt(value, new_frame, dimension)


def _move_correction_frame(node: Any, index: int, new_frame: int) -> None:
    frames = _stored_correction_frames(node)
    if not 1 <= index <= len(frames):
        return
    old_frame = frames[index - 1]
    if old_frame == new_frame:
        return
    _move_point_keyframes(node, old_frame, new_frame)
    frames[index - 1] = new_frame
    _set_correction_frames(node, set(frames))
    node["kyven_status"].setValue(
        f"Correction and point keyframes moved {old_frame} \u2192 {new_frame}."
    )


def _move_primary_key_frame(node: Any, new_frame: int) -> None:
    old_frame = (
        int(node["key_frame_previous"].value())
        if "key_frame_previous" in node.knobs()
        else new_frame
    )
    if old_frame == new_frame:
        return
    _move_point_keyframes(node, old_frame, new_frame)
    frames = _correction_frames(node)
    frames.discard(old_frame)
    frames.discard(new_frame)
    if "key_frame_previous" in node.knobs():
        node["key_frame_previous"].setValue(new_frame)
    _set_correction_frames(node, frames)
    node["kyven_status"].setValue(
        f"Primary key and point keyframes moved {old_frame} \u2192 {new_frame}."
    )


def _set_correction_frames(node: Any, frames: set[int]) -> None:
    ordered = sorted(frames)
    node["correction_frames"].setValue(",".join(str(frame) for frame in ordered))
    if "correction_frame_count" in node.knobs():
        count = min(len(ordered), MAX_CORRECTION_FRAMES)
        node["correction_frame_count"].setValue(count)
        node_name = str(node.fullName())
        _correction_sync_nodes.add(node_name)
        try:
            _sync_correction_rows(node, ordered[:count])
        finally:
            _correction_sync_nodes.discard(node_name)
    if "correction_frames_display" in node.knobs():
        label = ", ".join(str(frame) for frame in ordered) if ordered else "None"
        node["correction_frames_display"].setValue(f"Correction frames: <b>{label}</b>")


def _sync_correction_rows(node: Any, frames: list[int]) -> None:
    """Update correction rows without removing knobs while the properties panel is open."""

    nuke = _nuke()
    anchor = "set_key_frame"
    for index, frame in enumerate(frames, start=1):
        row_name = f"correction_frame_{index}"
        remove_name = f"remove_correction_{index}"
        if row_name not in node.knobs():
            row = nuke.Int_Knob(row_name, f"Correction {index}")
            _add_knob(nuke, node, row)
        else:
            row = node[row_name]
        row.setValue(frame)
        row.setVisible(True)
        if remove_name in node.knobs() and node[remove_name].Class() != "Boolean_Knob":
            node.removeKnob(node[remove_name])
        if remove_name not in node.knobs():
            remove = _remove_button(
                nuke,
                remove_name,
                f"kyven_nuke.node.remove_correction({index})",
                "Remove this correction frame",
            )
            _add_knob(nuke, node, remove, start_line=False)
        else:
            remove = node[remove_name]
        remove.setLabel("")
        if not bool(remove.value()):
            remove.setValue(True)
        remove.setTooltip("Remove this correction frame")
        remove.setVisible(True)
        _place_knob_after(node, row_name, anchor)
        _place_knob_after(node, remove_name, row_name)
        anchor = remove_name
    _place_knob_after(node, "add_correction", anchor)
    index = len(frames) + 1
    while f"correction_frame_{index}" in node.knobs():
        node[f"correction_frame_{index}"].setVisible(False)
        remove_name = f"remove_correction_{index}"
        if remove_name in node.knobs():
            node[remove_name].setVisible(False)
        index += 1
    _arrange_tracking_controls(node)


def _arrange_tracking_controls(node: Any) -> None:
    if "add_correction" not in node.knobs():
        return
    if "polish_key_frame" in node.knobs():
        _place_knob_after(node, "polish_key_frame", "add_correction")


def _snapshot_correction_prompts(node: Any, frame: int) -> None:
    """Key the current prompt values so each correction retains an independent snapshot."""

    vector_names = [
        *_point_knob_names("positive", _point_count(node, "positive")),
        *_point_knob_names("negative", _point_count(node, "negative")),
    ]
    for name in vector_names:
        knob = node[name]
        values = tuple(knob.value())
        for index, value in enumerate(values):
            try:
                knob.setAnimated(index)
                knob.setValueAt(float(value), frame, index)
            except (AttributeError, TypeError):
                break


def add_current_correction() -> None:
    nuke = _nuke()
    node = nuke.thisNode()
    frame = int(nuke.frame())
    frames = _correction_frames(node)
    if frame == int(node["key_frame"].value()):
        _snapshot_correction_prompts(node, frame)
        node["kyven_status"].setValue(f"Primary key updated at frame {frame}.")
        return
    if frame not in frames and len(frames) >= MAX_CORRECTION_FRAMES:
        node["kyven_status"].setValue(
            f"Maximum {MAX_CORRECTION_FRAMES} correction frames reached."
        )
        return
    _snapshot_correction_prompts(node, frame)
    _set_correction_frames(node, frames | {frame})
    node["kyven_status"].setValue(f"Correction saved at frame {frame}.")


def remove_correction(index: int, node_name: str | None = None) -> None:
    nuke = _nuke()
    node = nuke.toNode(node_name) if node_name else nuke.thisNode()
    if node is None:
        return
    frames = sorted(_correction_frames(node))
    if not 1 <= index <= len(frames):
        return
    removed = frames.pop(index - 1)
    _remove_point_keyframes_at(node, removed)
    _set_correction_frames(node, set(frames))
    node["kyven_status"].setValue(
        f"Correction and point keyframes removed at frame {removed}."
    )


def remove_current_correction() -> None:
    nuke = _nuke()
    node = nuke.thisNode()
    frame = int(nuke.frame())
    frames = _correction_frames(node)
    if frame in frames:
        _remove_point_keyframes_at(node, frame)
        frames.discard(frame)
    _set_correction_frames(node, frames)
    node["kyven_status"].setValue(f"Correction removed at frame {frame}.")


def clear_corrections() -> None:
    node = _nuke().thisNode()
    for frame in _correction_frames(node):
        _remove_point_keyframes_at(node, frame)
    _set_correction_frames(node, set())
    node["kyven_status"].setValue("Correction frames cleared; primary key will still be used.")


def propagate_video(direction: str) -> None:
    nuke = _nuke()
    node = nuke.thisNode()
    source = node.input(0)
    if source is None:
        nuke.message("Kyven Segment requires a Source input.")
        return
    if direction not in {"forward", "backward", "both"}:
        nuke.message(f"Unsupported SAM 2 propagation direction: {direction}")
        return
    first, last = frame_range.resolve(nuke, node)
    key_frame = int(node["key_frame"].value())
    if last < first:
        nuke.message("Kyven frame range requires Last to be greater than or equal to First.")
        return
    if not first <= key_frame <= last:
        nuke.message("Key Frame must be inside Range First/Last.")
        return

    correction_frames = _correction_frames(node) | {key_frame}
    corrections = [
        {
            "frame": frame,
            "positive_points": _collect_points(node, "positive", frame),
            "negative_points": _collect_points(node, "negative", frame),
        }
        for frame in sorted(correction_frames)
        if first <= frame <= last
    ]
    corrections = [
        correction
        for correction in corrections
        if correction["positive_points"] or correction["negative_points"]
    ]
    if not corrections:
        nuke.message("Enable at least one point on a key/correction frame.")
        return
    primary = next(
        (correction for correction in corrections if correction["frame"] == key_frame),
        corrections[0],
    )
    positive_points = primary["positive_points"]
    negative_points = primary["negative_points"]
    roi_enabled = bool(_knob_value_at(node["box_enabled"], key_frame))
    key_roi = _bbox_at(node, key_frame)
    animated_rois: list[tuple[int, tuple[float, float, float, float]]] = []
    if roi_enabled:
        roi_values = [(frame, _bbox_at(node, frame)) for frame in range(first, last + 1)]
        if any(frame_roi != key_roi for _frame, frame_roi in roi_values):
            animated_rois = roi_values

    frames_dir, source_pattern, raw_output_pattern, output_pattern = _video_cache_paths(
        node, first, last
    )
    writer = _inside(node, "KyvenVideoWrite")
    writer["file"].setValue(_nuke_file_path(source_pattern))
    if not _begin_node_operation(node):
        return
    _disable_live_for_manual_process(node)
    total = last - first + 1
    node_name = node.fullName()
    with _range_cancel_lock:
        _range_cancellations.discard(node_name)
    _start_progress(node_name, "Kyven SAM 2 Video Tracking", "Preparing frame export")
    node["kyven_status"].setValue(f"Exporting {total} tracking frames...")
    try:
        if not prepare_range(nuke, node, first, last, cancelled=lambda: _range_cancelled(node_name) or _progress_cancelled(node_name)):
            _finish_progress(node_name)
            _set_busy(node_name, False)
            return

        for index, frame in enumerate(range(first, last + 1), start=1):
            if _range_cancelled(node_name) or _progress_cancelled(node_name):
                node["kyven_status"].setValue(f"Tracking cancelled before frame {frame}.")
                _finish_progress(node_name)
                _set_busy(node_name, False)
                return
            _update_progress(
                node_name,
                2 + round(index / total * 23),
                f"Exporting tracking frame {frame} ({index}/{total})",
            )
            use_input(nuke, node, writer, frame)
        _update_progress(node_name, 25, "Tracking frames exported")
    except Exception as exc:  # noqa: BLE001 - host boundary must report useful context
        _finish_progress(node_name)
        _set_busy(node_name, False)
        node["kyven_status"].setValue(f"Tracking export failed: {exc}")
        nuke.message(f"Kyven tracking export failed:\n{exc}")
        return
    missing = _missing_sequence_frames(source_pattern, first, last)
    if missing:
        _finish_progress(node_name)
        _set_busy(node_name, False)
        node["kyven_status"].setValue(
            f"Tracking export failed: missing frame {missing[0]}."
        )
        return

    payload = segment_video_payload(
        frames_dir=str(cache_io.resolve(frames_dir)),
        output_pattern=str(cache_io.resolve(output_pattern)),
        raw_output_pattern=str(cache_io.resolve(raw_output_pattern)),
        model_index=int(node["model"].getValue()),
        profile=str(node["profile"].value()),
        process_resolution=_segment_resolution(node),
        image_width=int(source.width()),
        image_height=int(source.height()),
        positive_points=positive_points,
        negative_points=negative_points,
        box_enabled=roi_enabled,
        box=key_roi,
        first_frame=first,
        last_frame=last,
        key_frame=key_frame,
        direction=direction,
        polish_key_frame=(
            bool(node["polish_key_frame"].value())
            if "polish_key_frame" in node.knobs()
            else False
        ),
        fill_holes=bool(node["fill_holes"].value()) if "fill_holes" in node.knobs() else False,
        max_hole_area=(
            int(node["max_hole_area"].value()) if "max_hole_area" in node.knobs() else 2_048
        ),
        animated_rois=animated_rois,
        corrections=corrections,
        logits_output_pattern=str(
            cache_io.resolve(_cache_work_root(node) / "sam_logits.%04d.npz")
        ),
        trimap_output_pattern=str(
            cache_io.resolve(_cache_work_root(node) / "confidence_trimap.%04d.png")
        ),
        confidence_width=(
            float(node["confidence_width"].value())
            if "confidence_width" in node.knobs()
            else 1.0
        ),
    )
    node["kyven_status"].setValue("Starting SAM 2 video predictor...")
    threading.Thread(
        target=_submit_video_and_wait,
        args=(node_name, payload),
        name="kyven-sam2-video",
        daemon=True,
    ).start()


def cancel_current_job() -> None:
    nuke = _nuke()
    node = nuke.thisNode()
    node_name = node.fullName()
    with _range_cancel_lock:
        _range_cancellations.add(node_name)
    try:
        nuke.cancel()
    except Exception:  # noqa: BLE001, S110 - there may be no active Nuke render
        pass
    job_id = node["kyven_job_id"].value()
    if not job_id or _is_segment(node):
        node["kyven_status"].setValue("Cancellation requested.")
        return

    def cancel() -> None:
        try:
            ensure_server().cancel(job_id)
            nuke.executeInMainThread(_set_status, args=(node_name, "Cancellation requested."))
        except Exception as exc:  # noqa: BLE001 - background boundary must report to the host UI
            nuke.executeInMainThread(_set_status, args=(node_name, f"Cancel failed: {exc}"))

    threading.Thread(target=cancel, name="kyven-nuke-cancel", daemon=True).start()


def refresh_models() -> None:
    nuke = _nuke()
    node = nuke.thisNode()
    node_name = node.fullName()

    def refresh() -> None:
        try:
            models = [model for model in ensure_server().models() if model.get("task") == "segment"]
            labels = []
            for model in models:
                suffix = "installed" if model["installed"] else "not installed"
                if model["compatible"] is False:
                    suffix += ", VRAM warning"
                labels.append(f"{model['display_name']} [{suffix}]")
            nuke.executeInMainThread(_apply_model_labels, args=(node_name, labels))
        except Exception as exc:  # noqa: BLE001 - background boundary must report to the host UI
            nuke.executeInMainThread(_set_status, args=(node_name, f"Model refresh failed: {exc}"))

    threading.Thread(target=refresh, name="kyven-model-refresh", daemon=True).start()


def _apply_model_labels(node_name: str, labels: list[str]) -> None:
    node = _nuke().toNode(node_name)
    if node is None or not labels:
        return
    previous = int(node["model"].getValue())
    node["model"].setValues(labels)
    node["model"].setValue(min(previous, len(labels) - 1))
    node["kyven_status"].setValue("Model list refreshed.")


def _confirm_server_repair(nuke, reason: str) -> bool:
    prompt = (
        "Repair Kyven Server and start it again?\n\n"
        "Kyven will back up the broken .venv and install the base server dependencies. "
        "Internet access may be required. Models and cached frames stay in place. "
        "Other tools may need their optional components reinstalled in Model Manager.\n\n"
        f"{reason}"
    )
    return bool(nuke.executeInMainThreadWithResult(nuke.ask, args=(prompt,)))


def start_server() -> None:
    nuke = _nuke()
    reports = [_server_control_progress(node) for node in nuke.selectedNodes()
               if "kyven_status" in node.knobs()]

    def report(message: str) -> None:
        for callback in reports:
            callback(message)

    report("Starting Kyven Server...")

    def start() -> None:
        try:
            ensure_server(progress_callback=report, confirm_repair=lambda msg: _confirm_server_repair(nuke, msg))
            report("Kyven Server is ready.")
            nuke.executeInMainThread(nuke.message, args=("Kyven Server is ready.",))
        except ServerStartCancelled as exc:
            report(str(exc))
        except Exception as exc:  # noqa: BLE001 - background boundary must report to the host UI
            report(f"Kyven Server failed: {exc}")
            nuke.executeInMainThread(nuke.message, args=(f"Kyven Server failed: {exc}",))

    threading.Thread(target=start, name="kyven-server-start", daemon=True).start()


def stop_server_from_menu() -> None:
    """Stop the local server or cancel a cold start from Nuke's Tab menu."""
    nuke = _nuke()
    reports = [_server_control_progress(node) for node in nuke.selectedNodes()
               if "kyven_status" in node.knobs()]
    for report in reports:
        report("Stopping Kyven Server...")

    def stop() -> None:
        try:
            stopped = stop_server()
            message = "Kyven Server stopped." if stopped else "Kyven Server is already stopped."
        except Exception as exc:  # noqa: BLE001 - host background boundary.
            message = f"Kyven Server stop failed: {exc}"
        for report in reports:
            report(message)
        nuke.executeInMainThread(nuke.message, args=(message,))

    threading.Thread(target=stop, name="kyven-server-stop", daemon=True).start()


def start_server_for_node() -> None:
    """Start or validate Kyven Server and report through the calling node Status."""

    nuke = _nuke()
    report = _server_control_progress(nuke.thisNode())
    report("Starting Kyven Server...")

    def start() -> None:
        try:
            ensure_server(progress_callback=report, confirm_repair=lambda msg: _confirm_server_repair(nuke, msg))
            report("Kyven Server is ready.")
        except ServerStartCancelled as exc:
            report(str(exc))
        except Exception as exc:  # noqa: BLE001
            report(f"Server start failed: {exc}")

    threading.Thread(target=start, name="kyven-node-server-start", daemon=True).start()


def stop_server_for_node() -> None:
    """Stop the authenticated Kyven Server after explicit artist confirmation."""

    nuke = _nuke()
    node = nuke.thisNode()
    if not nuke.ask("Stop Kyven Server?\n\nActive processing may be interrupted."):
        return
    report = _server_control_progress(node)
    report("Stopping Kyven Server...")

    def stop() -> None:
        try:
            stopped = stop_server()
            message = "Kyven Server stopped." if stopped else "Kyven Server is already stopped."
            report(message)
        except Exception as exc:  # noqa: BLE001
            report(f"Server stop failed: {exc}")

    threading.Thread(target=stop, name="kyven-node-server-stop", daemon=True).start()


def _server_control_progress(node: Any):
    """Idle nodes have no processing registration. Pin status updates to their UUID."""
    name = str(node.fullName())
    knobs = node.knobs()
    identity_name = "kyven_uuid" if "kyven_uuid" in knobs else "cache_uuid"
    identity = str(node[identity_name].value()) if identity_name in knobs else name

    def report(message: str) -> None:
        def apply() -> None:
            nuke = _nuke()
            nuke.root().begin()
            try:
                target = _find_operation_node(name, identity)
                if target is not None:
                    target["kyven_status"].setValue(message)
            finally:
                nuke.root().end()
        _nuke().executeInMainThread(apply)

    return report


def _add_knob(nuke: Any, node: Any, knob: Any, *, start_line: bool = True) -> Any:
    if start_line:
        knob.setFlag(nuke.STARTLINE)
    else:
        knob.clearFlag(nuke.STARTLINE)
    node.addKnob(knob)
    from kyven_nuke.tooltips import node_kind, tooltip_for
    help_text = tooltip_for(knob.name(), node_kind(node))
    if help_text:
        knob.setTooltip(help_text)
    return knob


def _remove_button(nuke: Any, name: str, command: str, tooltip: str) -> Any:
    """Create a compact native square with Nuke's own checked x glyph."""

    del command  # Removal is dispatched centrally from knobChanged.
    knob = nuke.Boolean_Knob(name, "")
    knob.setValue(True)
    knob.setTooltip(tooltip)
    return knob


def _add_section(nuke: Any, node: Any, name: str, title: str) -> None:
    _add_knob(nuke, node, nuke.Text_Knob(name, "", _section_markup(title)))


@suspend_callbacks
def _ensure_double_slider(
    node: Any,
    name: str,
    label: str,
    minimum: float,
    maximum: float,
    default: float | None = None,
) -> Any:
    """Create or upgrade a numeric user knob to a full-width animated slider."""

    nuke = _nuke()
    existing = node[name] if name in node.knobs() else None
    if existing is not None and isinstance(existing, nuke.Double_Knob):
        existing.setLabel(label)
        existing.setRange(minimum, maximum)
        existing.setFlag(nuke.STARTLINE)
        return existing
    value_script = existing.toScript() if existing is not None else ""
    fallback = float(existing.value()) if existing is not None else default
    names = list(node.knobs())
    tail = []
    if existing is not None:
        tail = [node.knobs()[knob_name] for knob_name in names[names.index(name) :]]
        for knob in tail:
            node.removeKnob(knob)
    slider = nuke.Double_Knob(name, label)
    slider.setRange(minimum, maximum)
    slider.setFlag(nuke.STARTLINE)
    if value_script:
        try:
            slider.fromScript(value_script)
        except Exception:  # noqa: BLE001 - fall back to the current scalar value
            if fallback is not None:
                slider.setValue(fallback)
    elif fallback is not None:
        slider.setValue(fallback)
    node.addKnob(slider)
    for knob in tail[1:]:
        node.addKnob(knob)
    return slider


@suspend_callbacks
def _place_knob_after(node: Any, knob_name: str, anchor_name: str) -> None:
    """Move an existing user knob directly after an anchor without recreating controls."""

    names = list(node.knobs())
    if knob_name not in names or anchor_name not in names:
        return
    anchor_index = names.index(anchor_name)
    knob_index = names.index(knob_name)
    if knob_index == anchor_index + 1 or knob_index <= anchor_index:
        return
    tail_names = names[anchor_index + 1 :]
    tail = [node.knobs()[name] for name in tail_names]
    for knob in tail:
        node.removeKnob(knob)
    ordered = [node_knob for node_knob in tail if node_knob.name() == knob_name]
    ordered.extend(node_knob for node_knob in tail if node_knob.name() != knob_name)
    for knob in ordered:
        node.addKnob(knob)


def _section_markup(title: str) -> str:
    return f'<font color="#9fc7e8"><b>{title}</b></font>'


def _restyle_node_ui(node: Any) -> None:
    """Apply current labels and section styling to new or upgraded nodes."""
    nuke = _nuke()
    add_node_branding(node, nuke)
    if "process_resolution" not in node.knobs():
        _add_knob(nuke, node, nuke.Enumeration_Knob(
            "process_resolution", "Process Resolution", ["Auto", *map(str, RESOLUTIONS)],
        ))
        _place_knob_after(node, "process_resolution", "profile")
    _place_knob_after(node, "open_model_manager", "refresh_models")
    sections = {
        "model_section": "MODEL AND PERFORMANCE",
        "positive_section": "POSITIVE POINTS / OBJECT TO KEEP",
        "negative_section": "NEGATIVE POINTS / AREAS TO REMOVE",
        "box_section": "PROCESSING ROI / MODEL CROP",
        "postprocess_section": "MASK POST-PROCESS",
        "processing_section": "PROCESSING",
        "tracking_section": "SAM 2 VIDEO TRACKING",
        "output_section": "OUTPUT",
        "cache_section": "CACHE",
        "status_section": "STATUS",
    }
    for name, title in sections.items():
        if name in node.knobs():
            node[name].setValue(_section_markup(title))
    labels = {
        "refresh_models": "Refresh Models",
        "open_model_manager": "Model Manager...",
        "add_positive_point": "+ Positive Point",
        "remove_positive_point": "- Last Positive",
        "add_negative_point": "+ Negative Point",
        "remove_negative_point": "- Last Negative",
        "reset_prompts": "Reset ROI to Input",
        "cancel": "Cancel",
        "set_key_frame": "Set Current as Key",
        "polish_key_frame": "Seamless Key Frame",
        "create_matte_read": "Create Result Read",
        "delete_node_cache": "Delete Node Cache",
        "delete_all_cache": "Delete All Kyven Cache",
    }
    for name, label in labels.items():
        if name in node.knobs():
            node[name].setLabel(label)
    same_line = {
        "open_model_manager",
        "remove_positive_point",
        "remove_negative_point",
        "range_last",
        "cancel",
        "set_key_frame",
        "delete_node_cache",
    }
    for name in same_line:
        if name in node.knobs():
            node[name].clearFlag(nuke.STARTLINE)
    if "refresh_models" in node.knobs():
        node["refresh_models"].setFlag(nuke.STARTLINE)
    if "delete_all_cache" in node.knobs():
        node["delete_all_cache"].setFlag(nuke.STARTLINE)
    if "polish_key_frame" in node.knobs():
        node["polish_key_frame"].setFlag(nuke.STARTLINE)
    _ensure_processing_layout(node)
    _arrange_tracking_controls(node)
    if "output_help" in node.knobs():
        node["output_help"].setValue(
            "<b>Alpha</b>: mask in RGB + alpha &nbsp; | &nbsp; "
            "<b>Source + Alpha</b>: original RGB, mask in alpha<br>"
            "<b>Cutout</b>: premultiplied foreground<br>"
            "<b>Source + Edge Guide</b>: original RGB, edge guide in alpha<br>"
            "<b>Edge Guide</b>: white object, gray uncertain edge, black background<br>"
            "<b>Bypass</b>: source unchanged"
        )
    if "roi_help" in node.knobs():
        node["roi_help"].setValue(
            "Crops before SAM; points are translated and the matte returns at full size.<br>"
            "The ROI can be animated without changing the output format."
        )
    if "postprocess_help" in node.knobs():
        node["postprocess_help"].setValue(
            "CPU-only preview from the cached raw SAM mask; controls never rerun SAM.<br>"
            "Fills enclosed holes only; <b>0</b> means all hole sizes."
        )
    if "live_help" in node.knobs():
        node["live_help"].setValue(
            "Live updates the current frame when the timeline, points or ROI change.<br>"
            "Manual processing turns Live off."
        )
    from kyven_nuke.tooltips import apply_tooltips
    apply_tooltips(node, "segment")


def _ensure_processing_layout(node: Any) -> None:
    """Migrate old direction buttons and independent-frame range actions to one shot action."""
    from kyven_nuke.input_cache import ensure_controls

    nuke = _nuke()
    for name in ("propagate_forward", "propagate_backward", "propagate_both",
                 "current_processing_label", "range_processing_label"):
        legacy = node.knob(name)
        if legacy is not None:
            node.removeKnob(legacy)
    action = node.knob("process_range")
    if action is None:
        action = nuke.PyScript_Knob("process_range", "Process Frame Range")
        _add_knob(nuke, node, action)
        _place_knob_after(node, "process_range", "process_frame")
    action.setLabel("Process Frame Range")
    action.setCommand("kyven_nuke.node.propagate_video('both')")
    ensure_controls(node)


def _ensure_output_controls(node: Any) -> None:
    """Add the output selector and native Nuke compositing branch to a Segment Group."""
    nuke = _nuke()
    previous_output = str(node["output_mode"].value()) if "output_mode" in node.knobs() else None
    if "output_mode" not in node.knobs():
        _add_section(nuke, node, "output_section", "OUTPUT")
        _add_knob(
            nuke,
            node,
            nuke.Enumeration_Knob("output_mode", "Output", list(OUTPUT_MODES)),
        )
        node["output_mode"].setValue(0)
        help_text = nuke.Text_Knob(
            "output_help",
            "",
            "<b>Alpha</b>: mask in RGB + alpha &nbsp; | &nbsp; "
            "<b>Source + Alpha</b>: original RGB, mask in alpha<br>"
            "<b>Cutout</b>: premultiplied foreground<br>"
            "<b>Source + Edge Guide</b>: original RGB, edge guide in alpha<br>"
            "<b>Edge Guide</b>: white object, gray uncertain edge, black background &nbsp; | &nbsp; "
            "<b>Bypass</b>: source unchanged",
        )
        _add_knob(nuke, node, help_text)
    else:
        previous_output = {
            "Matte": "Alpha",
            "Confidence Trimap": "Edge Guide",
            "Trimap": "Edge Guide",
            "Source + Trimap": "Source + Edge Guide",
            "Alpha Premult": "Cutout",
            "Source (Bypass)": "Bypass",
        }.get(previous_output, previous_output)
        node["output_mode"].setValues(list(OUTPUT_MODES))
        node["output_mode"].setValue(
            OUTPUT_MODES.index(previous_output) if previous_output in OUTPUT_MODES else 0
        )
    if "confidence_width" not in node.knobs():
        width = nuke.Double_Knob("confidence_width", "Confidence Width")
        width.setRange(0.0, 10.0)
        width.setValue(1.0)
        _add_knob(nuke, node, width)
    _place_knob_after(node, "confidence_width", "output_mode")

    node.begin()
    try:
        source = nuke.toNode("Source")
        matte = nuke.toNode("KyvenMatteSwitch")
        output = nuke.toNode("Output")
        if source is None or matte is None or output is None:
            raise RuntimeError("Selected node is not a compatible Kyven Segment Group.")

        matte_rgba = nuke.toNode("KyvenMatteRGBA")
        if matte_rgba is None:
            matte_rgba = nuke.nodes.Copy(name="KyvenMatteRGBA")
        matte_rgba.setInput(0, matte)
        matte_rgba.setInput(1, matte)
        matte_rgba["from0"].setValue("rgba.red")
        matte_rgba["to0"].setValue("rgba.alpha")

        source_alpha = nuke.toNode("KyvenSourceAlpha")
        if source_alpha is None:
            source_alpha = nuke.nodes.Copy(name="KyvenSourceAlpha")
        source_alpha.setInput(0, source)
        source_alpha.setInput(1, matte)
        source_alpha["from0"].setValue("rgba.red")
        source_alpha["to0"].setValue("rgba.alpha")

        cutout = nuke.toNode("KyvenCutout")
        if cutout is None:
            cutout = nuke.nodes.Premult(name="KyvenCutout")
        cutout.setInput(0, source_alpha)

        trimap = nuke.toNode("KyvenConfidenceTrimapSwitch")
        if trimap is None:
            trimap = nuke.nodes.Switch(name="KyvenConfidenceTrimapSwitch")
            trimap.setInput(0, nuke.toNode("KyvenEmptyMatte"))
            trimap["which"].setValue(0)
        trimap_rgba = nuke.toNode("KyvenConfidenceTrimapRGBA")
        if trimap_rgba is None:
            trimap_rgba = nuke.nodes.Copy(name="KyvenConfidenceTrimapRGBA")
        trimap_rgba.setInput(0, trimap)
        trimap_rgba.setInput(1, trimap)
        trimap_rgba["from0"].setValue("rgba.red")
        trimap_rgba["to0"].setValue("rgba.alpha")

        source_trimap = nuke.toNode("KyvenSourceTrimap")
        if source_trimap is None:
            source_trimap = nuke.nodes.Copy(name="KyvenSourceTrimap")
        source_trimap.setInput(0, source)
        source_trimap.setInput(1, trimap)
        source_trimap["from0"].setValue("rgba.red")
        source_trimap["to0"].setValue("rgba.alpha")

        output_switch = nuke.toNode("KyvenOutputSwitch")
        if output_switch is None:
            output_switch = nuke.nodes.Switch(name="KyvenOutputSwitch")
        output_switch.setInput(0, source_alpha)
        output_switch.setInput(1, matte_rgba)
        output_switch.setInput(2, cutout)
        output_switch.setInput(3, source_trimap)
        output_switch.setInput(4, trimap_rgba)
        output_switch.setInput(5, source)
        output_switch["which"].setExpression("parent.output_mode")
        output.setInput(0, output_switch)
    finally:
        node.end()


def _ensure_cache_controls(
    node: Any,
    *,
    name_field: str = "roto_name",
) -> None:
    """Add shared cache versioning and maintenance controls."""
    nuke = _nuke()
    if "cache_section" not in node.knobs():
        _add_section(nuke, node, "cache_section", "CACHE")
    if "cache_location" not in node.knobs() and "cache_folder" not in node.knobs():
        _ensure_artist_cache_fields(node, name_field=name_field)
    if "create_matte_read" not in node.knobs():
        _add_knob(
            nuke,
            node,
            nuke.PyScript_Knob(
                "create_matte_read",
                "Create Result Read",
                "kyven_nuke.node.create_read_from_current_matte()",
            ),
        )
    _ensure_cache_version_control(node)
    if "delete_node_cache" not in node.knobs():
        _add_knob(
            nuke,
            node,
            nuke.PyScript_Knob(
                "delete_node_cache",
                "Delete Node Cache",
                "kyven_nuke.node.delete_node_cache()",
            ),
        )
    artist_layout = _uses_artist_cache(node)
    if not artist_layout and "delete_all_cache" not in node.knobs():
        _add_knob(
            nuke,
            node,
            nuke.PyScript_Knob(
                "delete_all_cache",
                "Delete All Kyven Cache",
                "kyven_nuke.node.delete_all_cache()",
            ),
            start_line=False,
        )


def _ensure_artist_cache_fields(
    node: Any,
    *,
    name_field: str,
    folder_field: str = "cache_root",
) -> None:
    nuke = _nuke()
    if folder_field not in node.knobs():
        cache_root = nuke.File_Knob(folder_field, "Cache Folder")
        cache_root.setValue("")
        cache_root.setTooltip("Choose the directory that will contain this cache.")
        _add_knob(nuke, node, cache_root)
    if name_field not in node.knobs():
        cache_name = nuke.String_Knob(name_field, "Cache Name")
        cache_name.setValue(node.name())
        cache_name.setTooltip("Nodes with the same Name and Version share this cache.")
        _add_knob(nuke, node, cache_name)
    if "cache_version" not in node.knobs():
        cache_version = nuke.String_Knob("cache_version", "Version")
        cache_version.setValue("v001")
        cache_version.setTooltip("Cache version, for example v001.")
        _add_knob(nuke, node, cache_version)


def upgrade_cache_fields(node: Any) -> None:
    """Keep saved fields and Reads while migrating groups with a legacy cache layout."""
    knobs = node.knobs()
    if "map_to_tracks" in knobs and "cache_section" not in knobs:
        from .tracking_node import _section
        _section(node, "cache_section", "CACHE")
        _place_knob_after(node, "cache_section", "set_reference")
        knobs = node.knobs()
    if "cache_section" not in knobs:
        return
    kind = knobs["kyven_kind"].value() if "kyven_kind" in knobs else ""
    names = {"segment": "roto_name", "refine": "refine_name", "inpaint": "inpaint_name",
             "generative_fill": "inpaint_name", "dlss": "dlss_name", "ltx_alpha": "alpha_name",
             "ltx_clean_plate": "alpha_name", "ltx_inpaint": "alpha_name", "edge_extend": "edge_name"}
    folder = "cache_root"
    if "planar" in knobs:
        name = "track_name"
    elif "map_cache" in knobs or "map_to_tracks" in knobs:
        name, folder = "track_name", "map_cache"
    else:
        name = names.get(kind)
    if not name or all(key in knobs for key in (folder, name, "cache_version")):
        return
    _ensure_artist_cache_fields(node, name_field=name, folder_field=folder)
    anchor = "cache_section"
    for key in (folder, name, "cache_version"):
        _place_knob_after(node, key, anchor)
        anchor = key
    for key in ("cache_location", "cache_folder"):
        if key in knobs:
            # These displayed the old UUID cache. Existing Reads keep their paths.
            knobs[key].setVisible(False)
    if "kyven_uuid" in knobs:
        _ensure_cache_version_control(node)


def _ensure_cache_version_control(node: Any) -> None:
    """Add the non-destructive cache rollover button to any Kyven Group."""

    nuke = _nuke()
    artist_layout = _uses_artist_cache(node)
    if artist_layout and "previous_cache_location" in node.knobs():
        node.removeKnob(node["previous_cache_location"])
    elif not artist_layout and "previous_cache_location" not in node.knobs():
        previous = nuke.String_Knob("previous_cache_location", "Previous Cache")
        previous.setFlag(nuke.READ_ONLY)
        previous.setVisible(False)
        _add_knob(nuke, node, previous)
    if "new_cache_version" not in node.knobs():
        _add_knob(
            nuke,
            node,
            nuke.PyScript_Knob(
                "new_cache_version",
                "New Cache Version",
                "from kyven_nuke.node import create_new_cache_version; create_new_cache_version()",
            ),
            start_line=False,
        )
    node["new_cache_version"].setLabel("New Cache Version")
    node["new_cache_version"].setCommand(
        "from kyven_nuke.node import create_new_cache_version; create_new_cache_version()"
    )
    node["new_cache_version"].setTooltip(
        "Create a fresh cache folder for this node. The previous folder is preserved."
    )
    anchor = next(
        (
            name
            for name in ("cache_version", "cache_location", "cache_folder")
            if name in node.knobs()
        ),
        None,
    )
    if anchor is not None and not artist_layout:
        _place_knob_after(node, "previous_cache_location", anchor)
        _place_knob_after(node, "new_cache_version", "previous_cache_location")
    elif anchor is not None:
        _place_knob_after(node, "new_cache_version", anchor)


def _ensure_postprocess_controls(node: Any) -> None:
    """Add safe mask cleanup controls to a Segment node."""
    nuke = _nuke()
    if "fill_holes" not in node.knobs():
        _add_section(nuke, node, "postprocess_section", "MASK POST-PROCESS")
        fill_holes = nuke.Boolean_Knob("fill_holes", "Fill Enclosed Holes")
        fill_holes.setValue(False)
        _add_knob(nuke, node, fill_holes)
        _ensure_double_slider(
            node,
            "max_hole_area",
            "Max Hole Area (px)",
            0,
            100_000,
            2_048,
        )
        _add_knob(
            nuke,
            node,
            nuke.Text_Knob(
                "postprocess_help",
                "",
                "Fills only enclosed black islands; the outer silhouette is unchanged. "
                "Set 0 to fill all enclosed holes.",
            ),
        )
    _ensure_double_slider(node, "max_hole_area", "Max Hole Area (px)", 0, 100_000, 2_048)
    if "postprocess_help" in node.knobs():
        node["postprocess_help"].setValue(
            "CPU-only preview from the cached raw SAM mask; controls never rerun SAM.<br>"
            "Fills enclosed holes only; <b>0</b> means all hole sizes."
        )


def _ensure_live_controls(node: Any, kind: str = "segment") -> None:
    """Add Live state while keeping old nodes upgradeable."""
    nuke = _nuke()
    if "live_mode" not in node.knobs():
        live = nuke.Boolean_Knob("live_mode", "Live Current Frame")
        live.setValue(False)
        _add_knob(nuke, node, live)
    for name, value in (
        ("kyven_kind", kind),
        ("kyven_live_frame", "-2147483647"),
        ("kyven_busy", "0"),
    ):
        if name in node.knobs():
            continue
        if name == "kyven_busy":
            knob = nuke.Boolean_Knob(name, name)
            knob.setValue(False)
        elif name == "kyven_live_frame":
            knob = nuke.Int_Knob(name, name)
            knob.setValue(int(value))
        else:
            knob = nuke.String_Knob(name, name)
            knob.setValue(value)
        knob.setVisible(False)
        knob.clearFlag(nuke.STARTLINE)
        node.addKnob(knob)


def _ensure_model_manager_control(node: Any) -> None:
    nuke = _nuke()
    if "open_model_manager" not in node.knobs():
        _add_knob(
            nuke,
            node,
            nuke.PyScript_Knob(
                "open_model_manager",
                "Model Manager...",
                "kyven_nuke.model_manager.show_model_manager()",
            ),
            start_line=False,
        )


def _ensure_server_controls(node: Any) -> None:
    """Add and position shared server lifecycle controls beside Status."""

    nuke = _nuke()
    if "start_server_control" not in node.knobs():
        _add_knob(
            nuke,
            node,
            nuke.PyScript_Knob(
                "start_server_control",
                "Start Server",
                "kyven_nuke.node.start_server_for_node()",
            ),
        )
    if "stop_server_control" not in node.knobs():
        _add_knob(
            nuke,
            node,
            nuke.PyScript_Knob(
                "stop_server_control",
                "Stop Server",
                "kyven_nuke.node.stop_server_for_node()",
            ),
            start_line=False,
        )
    node["start_server_control"].setCommand(
        "kyven_nuke.node.start_server_for_node()"
    )
    node["stop_server_control"].setCommand(
        "kyven_nuke.node.stop_server_for_node()"
    )
    _place_knob_after(node, "start_server_control", "kyven_status")
    _place_knob_after(node, "stop_server_control", "start_server_control")


def _ensure_correction_controls(node: Any) -> None:
    """Add persistent multi-frame correction controls to new or legacy Segment nodes."""

    nuke = _nuke()
    saved_frames = _correction_frames(node)
    saved_frames.discard(int(node["key_frame"].value()))
    if "key_frame_previous" not in node.knobs():
        previous = nuke.Int_Knob("key_frame_previous", "Previous Key Frame")
        previous.setValue(int(node["key_frame"].value()))
        previous.setVisible(False)
        node.addKnob(previous)
    if "correction_frames" not in node.knobs():
        stored = nuke.String_Knob("correction_frames", "Correction Frames")
        stored.setVisible(False)
        node.addKnob(stored)
    if "correction_frame_count" not in node.knobs():
        count = nuke.Int_Knob("correction_frame_count", "Correction Count")
        count.setVisible(False)
        node.addKnob(count)
    if "add_correction" not in node.knobs():
        _add_knob(
            nuke,
            node,
            nuke.PyScript_Knob(
                "add_correction",
                "+ Correction at Current Frame",
                "kyven_nuke.node.add_current_correction()",
            ),
        )
    else:
        node["add_correction"].setLabel("+ Correction at Current Frame")
        node["add_correction"].setCommand(
            "kyven_nuke.node.add_current_correction()"
        )
    for legacy_name in ("correction_frames_display", "remove_correction", "clear_corrections"):
        if legacy_name in node.knobs():
            node[legacy_name].setVisible(False)
    if "set_key_frame" in node.knobs():
        _place_knob_after(node, "add_correction", "set_key_frame")
    _set_correction_frames(node, saved_frames)


def _ensure_tracking_polish_control(node: Any) -> None:
    """Add the optional neighbour-to-key cleanup pass to new and legacy nodes."""

    nuke = _nuke()
    if "polish_key_frame" not in node.knobs():
        polish = nuke.Boolean_Knob("polish_key_frame", "Seamless Key Frame")
        polish.setValue(False)
        polish.setTooltip(
            "After tracking, seed a fresh SAM 2 chain from the nearest tracked frame "
            "and propagate one frame back to replace the key-frame matte."
        )
        _add_knob(nuke, node, polish)
    if "add_correction" in node.knobs():
        _place_knob_after(node, "polish_key_frame", "add_correction")


def _ensure_point_remove_controls(node: Any) -> None:
    """Add a per-row remove button without recreating animated point knobs."""

    nuke = _nuke()
    for kind in ("positive", "negative"):
        for index, point_name in enumerate(
            _point_knob_names(kind, MAX_PROMPT_POINTS), start=1
        ):
            remove_name = f"remove_{kind}_point_{index}"
            if remove_name in node.knobs() and node[remove_name].Class() != "Boolean_Knob":
                node.removeKnob(node[remove_name])
            if remove_name not in node.knobs():
                _add_knob(
                    nuke,
                    node,
                    _remove_button(
                        nuke,
                        remove_name,
                        f"kyven_nuke.node.remove_point('{kind}', {index})",
                        f"Remove {kind} point {index}",
                    ),
                    start_line=False,
                )
            node[remove_name].setLabel("")
            if not bool(node[remove_name].value()):
                node[remove_name].setValue(True)
            node[remove_name].setTooltip(f"Remove {kind} point {index}")
            _place_knob_after(node, remove_name, point_name)
        legacy = f"remove_{kind}_point"
        if legacy in node.knobs():
            node[legacy].setVisible(False)


def _upgrade_roi_controls(node: Any) -> None:
    """Update legacy prompt-box labels to the Processing ROI terminology."""
    if "box_section" in node.knobs():
        node["box_section"].setValue(_section_markup("PROCESSING ROI / MODEL CROP"))
    if "box_enabled" in node.knobs():
        node["box_enabled"].setLabel("Enable Processing ROI")
    if "prompt_box" in node.knobs():
        node["prompt_box"].setLabel("Processing ROI")
    if "reset_prompts" in node.knobs():
        node["reset_prompts"].setLabel("Reset ROI to Input")
        node["reset_prompts"].setCommand("kyven_nuke.node.reset_roi_to_input()")


def _is_segment(node: Any) -> bool:
    kind = node.knob("kyven_kind")
    return kind.value() == "segment" if kind is not None else node.knob("propagate_forward") is not None


def upgrade_selected_segment_node() -> None:
    """Add current UI and output features to an already-created Kyven Segment node."""
    nuke = _nuke()
    try:
        node = nuke.selectedNode()
    except Exception:  # noqa: BLE001 - Nuke raises when nothing is selected
        nuke.message("Select an existing Kyven Segment node first.")
        return
    if not _is_segment(node):
        nuke.message("Select an existing Kyven Segment node first.")
        return
    try:
        _ensure_output_controls(node)
        _ensure_cache_controls(node)
        _ensure_postprocess_controls(node)
        _ensure_live_controls(node)
        _ensure_model_manager_control(node)
        _ensure_server_controls(node)
        _ensure_correction_controls(node)
        _ensure_tracking_polish_control(node)
        _ensure_point_remove_controls(node)
        _upgrade_roi_controls(node)
        _restyle_node_ui(node)
        sync_prompt_visibility(node)
        from .panel_layout import apply
        apply(node)
        cached_matte = _inside(node, "KyvenMatteRead")
        if cached_matte is not None:
            set_data_io(cached_matte)
    except Exception as exc:  # noqa: BLE001 - host boundary must report useful context
        nuke.message(f"Could not upgrade the selected node:\n{exc}")
        return
    if "kyven_status" in node.knobs():
        node["kyven_status"].setValue(
            "Kyven node upgraded. Process once to create a raw matte for instant post-process."
        )


def repair_segment_nodes() -> None:
    """Isolate copied caches and refresh Segment commands when a script is loaded."""

    nuke = _nuke()
    try:
        groups = nuke.allNodes("Group", recurseGroups=True)
    except Exception:  # noqa: BLE001 - script-load callbacks must never block Nuke
        return
    seen_ids: set[str] = set()
    refine_nodes: list[Any] = []
    for node in groups:
        try:
            knobs = node.knobs()
            if "kyven_uuid" not in knobs:
                continue
            from kyven_nuke.tooltips import apply_tooltips
            apply_tooltips(node)
            _ensure_server_controls(node)
            _ensure_cache_version_control(node)
            node_id = str(node["kyven_uuid"].value()).strip()
            artist_layout = _uses_artist_cache(node)
            if not node_id or node_id in seen_ids:
                node_id = uuid.uuid4().hex
                node["kyven_uuid"].setValue(node_id)
                if not artist_layout:
                    _disconnect_cached_matte(node)
                for cache_knob in ("cache_location", "cache_folder"):
                    if not artist_layout and cache_knob in knobs:
                        node[cache_knob].setValue(str(config.cache_dir().resolve() / node_id))
                if not artist_layout and "kyven_status" in knobs:
                    node["kyven_status"].setValue(
                        "Copied node isolated: a new cache was assigned."
                    )
            seen_ids.add(node_id)
            if "generate_trimap" in knobs:
                refine_nodes.append(node)
            if not _is_segment(node):
                continue
            _ensure_live_controls(node)
            busy = node_id in _active_node_operations
            if not busy:
                _restore_segment_matte_file(node)
                if "kyven_busy" in knobs:
                    node["kyven_busy"].setValue(False)
                if "kyven_job_id" in knobs:
                    node["kyven_job_id"].setValue("")
            _ensure_correction_controls(node)
            _ensure_tracking_polish_control(node)
            _sync_confidence_trimap_read(node)
            _restyle_node_ui(node)
            from .panel_layout import apply
            apply(node)
            _set_operation_controls(node, busy)
        except Exception:  # noqa: BLE001, S112 - one legacy node must not block the script
            continue
    if refine_nodes:
        from kyven_nuke.refine_node import (
            _ensure_refine_output_controls,
            request_trimap_preview,
        )

        for node in refine_nodes:
            _ensure_refine_output_controls(node)
            if node.input(0) is not None:
                request_trimap_preview(node)


def create_segment_node() -> Any:
    nuke = _nuke()
    selected = nuke.selectedNode() if nuke.selectedNodes() else None
    node = _create_group_at_cursor(nuke, "KyvenSegment")
    node_uuid = uuid.uuid4().hex
    node.setInput(0, selected)
    node["label"].setValue("[value kyven_status]")
    node.addKnob(nuke.Tab_Knob("kyven", "Kyven Segment"))
    add_node_branding(node, nuke)
    _add_knob(
        nuke,
        node,
        nuke.Text_Knob(
            "kyven_title",
            "",
            title_markup("Segment", "SAM 2 | Local inference | API 32"),
        ),
    )

    _add_section(nuke, node, "model_section", "MODEL AND PERFORMANCE")
    _add_knob(nuke, node, nuke.Enumeration_Knob("model", "Model", list(MODEL_LABELS)))
    node["model"].setValue(default_model_index("segment", MODEL_IDS))
    _add_knob(
        nuke,
        node,
        nuke.Enumeration_Knob(
            "profile",
            "Memory Profile",
            ["low_memory", "balanced", "quality"],
        ),
    )
    node["profile"].setValue(1)
    _add_knob(
        nuke,
        node,
        nuke.PyScript_Knob(
            "refresh_models",
            "Refresh Models",
            "kyven_nuke.node.refresh_models()",
        ),
        start_line=True,
    )
    _add_knob(
        nuke,
        node,
        nuke.PyScript_Knob(
            "open_model_manager",
            "Model Manager...",
            "kyven_nuke.model_manager.show_model_manager()",
        ),
        start_line=False,
    )

    _add_section(nuke, node, "positive_section", "POSITIVE POINTS (object to keep)")
    _add_knob(nuke, node, nuke.Boolean_Knob("positive_enabled", "Enable Positive Points"))
    node["positive_enabled"].setValue(True)
    positive_count = nuke.Int_Knob("positive_point_count", "Positive Point Count")
    positive_count.setValue(1)
    positive_count.setVisible(False)
    _add_knob(nuke, node, positive_count)
    positive_count.clearFlag(nuke.STARTLINE)
    for index, name in enumerate(_point_knob_names("positive", MAX_PROMPT_POINTS), start=1):
        _add_knob(nuke, node, nuke.XY_Knob(name, f"Positive Point {index}"))
        _add_knob(
            nuke,
            node,
            _remove_button(
                nuke,
                f"remove_positive_point_{index}",
                f"kyven_nuke.node.remove_point('positive', {index})",
                f"Remove positive point {index}",
            ),
            start_line=False,
        )
    _add_knob(
        nuke,
        node,
        nuke.PyScript_Knob(
            "add_positive_point",
            "+ Positive Point",
            "kyven_nuke.node.add_point('positive')",
        ),
    )
    _add_knob(
        nuke,
        node,
        nuke.PyScript_Knob(
            "remove_positive_point",
            "- Last Positive",
            "kyven_nuke.node.remove_point('positive')",
        ),
        start_line=False,
    )

    _add_section(nuke, node, "negative_section", "NEGATIVE POINTS (areas to remove)")
    _add_knob(nuke, node, nuke.Boolean_Knob("negative_enabled", "Enable Negative Points"))
    negative_count = nuke.Int_Knob("negative_point_count", "Negative Point Count")
    negative_count.setValue(1)
    negative_count.setVisible(False)
    _add_knob(nuke, node, negative_count)
    negative_count.clearFlag(nuke.STARTLINE)
    for index, name in enumerate(_point_knob_names("negative", MAX_PROMPT_POINTS), start=1):
        _add_knob(nuke, node, nuke.XY_Knob(name, f"Negative Point {index}"))
        _add_knob(
            nuke,
            node,
            _remove_button(
                nuke,
                f"remove_negative_point_{index}",
                f"kyven_nuke.node.remove_point('negative', {index})",
                f"Remove negative point {index}",
            ),
            start_line=False,
        )
    _add_knob(
        nuke,
        node,
        nuke.PyScript_Knob(
            "add_negative_point",
            "+ Negative Point",
            "kyven_nuke.node.add_point('negative')",
        ),
    )
    _add_knob(
        nuke,
        node,
        nuke.PyScript_Knob(
            "remove_negative_point",
            "- Last Negative",
            "kyven_nuke.node.remove_point('negative')",
        ),
        start_line=False,
    )

    _add_section(nuke, node, "box_section", "PROCESSING ROI / MODEL CROP")
    _add_knob(nuke, node, nuke.Boolean_Knob("box_enabled", "Enable Processing ROI"))
    _add_knob(nuke, node, nuke.BBox_Knob("prompt_box", "Processing ROI"))
    _add_knob(
        nuke,
        node,
        nuke.PyScript_Knob(
            "reset_prompts",
            "Reset ROI to Input",
            "kyven_nuke.node.reset_roi_to_input()",
        ),
    )
    _add_knob(
        nuke,
        node,
        nuke.Text_Knob(
            "roi_help",
            "",
            "Crops frames before SAM; points are translated and the matte returns at full size.",
        ),
    )
    _ensure_postprocess_controls(node)

    _add_section(nuke, node, "processing_section", "PROCESSING")
    _ensure_live_controls(node)
    _add_knob(
        nuke,
        node,
        nuke.Text_Knob(
            "live_help",
            "",
            "When enabled, changing the timeline processes the current frame asynchronously.",
        ),
    )
    _add_knob(
        nuke,
        node,
        nuke.PyScript_Knob(
            "process_frame",
            "Process Current Frame",
            "kyven_nuke.node.process_current_frame()",
        ),
    )
    _add_knob(
        nuke,
        node,
        nuke.PyScript_Knob("cancel", "Cancel", "kyven_nuke.node.cancel_current_job()"),
        start_line=False,
    )
    frame_range.add(nuke, node)
    first = nuke.Int_Knob("range_first", "Range First")
    first.setValue(int(nuke.root().firstFrame()))
    _add_knob(nuke, node, first)
    last = nuke.Int_Knob("range_last", "Range Last")
    last.setValue(int(nuke.root().lastFrame()))
    _add_knob(nuke, node, last, start_line=False)

    _add_section(nuke, node, "tracking_section", "SAM 2 VIDEO TRACKING")
    key_frame = nuke.Int_Knob("key_frame", "Key Frame")
    key_frame.setValue(int(nuke.frame()))
    _add_knob(nuke, node, key_frame)
    _add_knob(
        nuke,
        node,
        nuke.PyScript_Knob(
            "set_key_frame",
            "Set Current as Key",
            "kyven_nuke.node.set_key_frame_to_current()",
        ),
        start_line=False,
    )
    _ensure_correction_controls(node)
    _ensure_tracking_polish_control(node)
    _add_section(nuke, node, "output_section", "OUTPUT")
    _add_knob(
        nuke,
        node,
        nuke.Enumeration_Knob("output_mode", "Output", list(OUTPUT_MODES)),
    )
    node["output_mode"].setValue(0)
    _add_knob(
        nuke,
        node,
        nuke.Text_Knob(
            "output_help",
            "",
            "<b>Alpha</b>: mask in RGB + alpha &nbsp; | &nbsp; "
            "<b>Source + Alpha</b>: original RGB, mask in alpha<br>"
            "<b>Cutout</b>: premultiplied foreground<br>"
            "<b>Source + Edge Guide</b>: original RGB, edge guide in alpha<br>"
            "<b>Edge Guide</b>: white object, gray uncertain edge, black background &nbsp; | &nbsp; "
            "<b>Bypass</b>: source unchanged",
        ),
    )
    internal_id = nuke.String_Knob("kyven_uuid", "UUID")
    internal_id.setValue(node_uuid)
    internal_id.setVisible(False)
    internal_id.clearFlag(nuke.STARTLINE)
    node.addKnob(internal_id)
    _ensure_cache_controls(node)
    _add_section(nuke, node, "status_section", "STATUS")
    status = nuke.String_Knob("kyven_status", "Status")
    status.setFlag(nuke.READ_ONLY)
    status.setValue("Ready")
    _add_knob(nuke, node, status)
    _ensure_server_controls(node)
    job_id = nuke.String_Knob("kyven_job_id", "Job ID")
    job_id.setVisible(False)
    job_id.clearFlag(nuke.STARTLINE)
    node.addKnob(job_id)
    node["knobChanged"].setValue("kyven_nuke.node.prompt_knob_changed()")

    node.begin()
    try:
        source = nuke.nodes.Input(name="Source")
        source["number"].setValue(0)
        black = nuke.nodes.Multiply(name="KyvenEmptyMatte", value=0.0)
        black.setInput(0, source)
        black["channels"].setValue("rgba")
        switch = nuke.nodes.Switch(name="KyvenMatteSwitch")
        switch.setInput(0, black)
        switch["which"].setValue(0)
        nuke.nodes.Output(name="Output")
        writer = nuke.nodes.Write(name="KyvenSourceWrite")
        writer.setInput(0, source)
        writer["file_type"].setValue("png")
        writer["channels"].setValue("rgb")
        video_writer = nuke.nodes.Write(name="KyvenVideoWrite")
        video_writer.setInput(0, source)
        video_writer["file_type"].setValue("jpeg")
        video_writer["channels"].setValue("rgb")
        if "_jpeg_quality" in video_writer.knobs():
            video_writer["_jpeg_quality"].setValue(1.0)
    finally:
        node.end()
    from kyven_nuke.color_management import configure_source_exports
    configure_source_exports(nuke, node, ("KyvenSourceWrite", "KyvenVideoWrite"))
    _ensure_output_controls(node)
    _restyle_node_ui(node)
    _reset_prompts(node)
    _snapshot_correction_prompts(node, int(node["key_frame"].value()))
    sync_prompt_visibility(node)
    _set_operation_controls(node, False)
    from kyven_nuke.tooltips import apply_tooltips
    apply_tooltips(node, "segment")
    from .panel_layout import apply
    apply(node)
    return node
