"""Explicit input snapshots. Nuke export belongs to Cache Frames, never Process."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

from kyven import input_index
from kyven.atomic_io import (
    check_cancelled,
    file_exists,
    io_context,
    remove_file,
    retry_share_io,
    temporary_directory,
)
from kyven.cache_layout import publish_inputs, scratch_root
from kyven.hashing import cached_file_sha256, remember_verified, verified_version
from kyven_nuke import cache_io, frame_range
from kyven_nuke.knob_tools import suspend_callbacks

_EMPTY_DIGEST = hashlib.sha256(b"").hexdigest()


def _receipt(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".input.json")


def project_state(node: Any) -> dict:
    nuke = sys.modules.get("nuke")
    if "kyven_kind" in node.knobs() and nuke is not None and hasattr(nuke, "root"):
        from kyven_nuke.project_color import project_io_available, project_rgb
        return {"project_rgb": list(project_rgb(nuke) or ()) if project_io_available(nuke)
                else ["unavailable"]}
    return {}


def _state(node: Any, frame: int, project: dict | None = None) -> dict:
    # Inpaint exports a processed model mask; these edits invalidate that input snapshot.
    names = ("mask_grow", "mask_threshold", "invert_mask", "preprocess_mask", "input_colorspace",
             "in_colorspace", "generate_trimap")
    from kyven_nuke.node import _knob_value_at
    knobs = node.knobs()
    kind = node["kyven_kind"].value() if "kyven_kind" in knobs else None
    state = {name: _knob_value_at(node[name], frame) for name in names if name in knobs}
    state.update(project_state(node) if project is None else project)
    if "fill_is_mage" in knobs and node["fill_is_mage"].value():
        # Hidden legacy model-mask controls have no effect on Mage exports.
        state.update(mask_grow=0, mask_threshold=0, preprocess_mask=True)
        state["fill_model_mask_contract"] = "mage-input-alpha-positive-v2"
    if "qwen_system_prompt" in knobs:
        state["fill_mask_format_contract"] = "source-coordinate-canvas"
        if "fill_edit_area" in knobs:
            state["fill_edit_area"] = _knob_value_at(node["fill_edit_area"], frame)
        if "fill_uses_alpha" in knobs and node["fill_uses_alpha"].value():
            state.update(mask_grow=0, mask_threshold=0, preprocess_mask=True,
                         fill_model_mask_contract="continuous-sampling-alpha-v1")
        if "fill_expand_sampling" in knobs and not node["fill_is_mage"].value():
            expanded = _knob_value_at(node["fill_expand_sampling"], frame)
            state["fill_expand_sampling"] = expanded
            if not expanded:
                state["mask_grow"] = 0
    if kind in {"refine", "inpaint"}:
        state["mask_input_contract"] = "alpha-only-positive-v1"
        if kind == "refine":
            state["mask_input_contract"] = "alpha-only-cattery-average-v2"
    if kind == "dlss":
        from kyven_nuke.dlss_inputs import snapshot_state
        state["dlss_input"] = snapshot_state(node, frame)
    if kind == "edge_extend":
        packed = "edge_input_mode" in knobs
        if packed:
            state["edge_input_mode"] = node["edge_input_mode"].value()
        state["edge_inputs"] = [node.input(i).fullName() if node.input(i) is not None else ""
                                for i in range(2 if packed else 3)]
        if "temporal_radius" in knobs:
            state["edge_input_contract"] = "rgba-vectors-2" if packed else "rgba-vectors-1"
            flow = node.input(1 if packed else 2)
            if flow is not None and flow.knob("WAFT") is not None:
                state["waft"] = {key: flow[key].toScript() for key in (
                    "use_roi", "roi_box", "roi_padding", "processing", "output_mode", "precision",
                    "grid_cleanup", "cleanup_range", "useGPUIfAvailable", "in_colorspace"
                ) if flow.knob(key) is not None}
    if kind in {"ltx_alpha", "ltx_clean_plate", "ltx_inpaint"}:
        source = node.input(0)
        state["ltx_source"] = source.fullName() if source is not None else ""
    return state


def _snapshot_state(node: Any, frame: int, path: Path, project: dict | None = None) -> dict:
    state = _state(node, frame) if project is None else _state(node, frame, project)
    if "ltx_source" in state and path.name.startswith("crop-alpha."):
        mask = node.input(1)
        state["ltx_mask"] = mask.fullName() if mask is not None else None
    return state


def _stamp(version: tuple, digest: str) -> str:
    return hashlib.sha256(json.dumps([version, digest]).encode()).hexdigest()


def receipt_for(path: Path, frame: int, state: dict, digest: str) -> dict:
    receipt = {"frame": frame, "state": state, "sha256": digest}
    version = verified_version(path, digest)
    if version is not None and all(version):
        receipt["verified_version"] = _stamp(version, digest)
    return receipt


def matches_inventory(path: Path, receipt: dict | None, version: tuple | None) -> bool:
    if not version or not isinstance(receipt, dict) or type(receipt.get("frame")) is not int:
        return False
    digest = receipt.get("sha256")
    if not isinstance(digest, str) or len(digest) != 64 or digest == _EMPTY_DIGEST:
        return False
    if receipt.get("verified_version") != _stamp(version, digest):
        return False
    remember_verified(path, version, digest)
    return True


def _verified_receipt(path: Path, receipts: dict | None = None) -> dict | None:
    try:
        receipt = input_index.read(path) if receipts is None else receipts.get(path)
        if receipt is None:
            receipt = json.loads(retry_share_io(_receipt(path).read_text, encoding="utf-8"))
        if (isinstance(receipt, dict) and type(receipt.get("frame")) is int
                and receipt.get("sha256") != _EMPTY_DIGEST
                and receipt.get("sha256") == cached_file_sha256(path)):
            return receipt
    except (FileNotFoundError, ValueError, TypeError):
        pass
    return None


def ready(node: Any, path: Path, frame: int | None = None) -> bool:
    receipt = cache_io.run(path, _verified_receipt, path)
    return bool(receipt and (frame is None or frame == receipt["frame"])
                and receipt.get("state") == _snapshot_state(node, receipt["frame"], path))


def invalidate(path: Path) -> None:
    def forget() -> None:
        input_index.forget(path)
        remove_file(_receipt(path))
    cache_io.run(path, forget)


def invalidate_many(paths: list[Path]) -> None:
    def forget() -> None:
        with io_context():
            input_index.forget_many(paths)
            present = {p for parent in {path.parent for path in paths} for p in cache_io.entries(parent)}
            for path in paths:
                if _receipt(path) in present:
                    remove_file(_receipt(path))

    if paths:
        cache_io.run(paths[0], forget)


def publish_input(node: Any, output: Path, path: Path, frame: int) -> None:
    record = (output, path, frame, _snapshot_state(node, frame, path))
    cache_io.run(path, publish_batch, [record])


def publish_batch(records: list) -> None:
    sources, details = {}, {}
    for output, path, frame, state in records:
        if not file_exists(output) or not retry_share_io(output.stat).st_size:
            raise RuntimeError(f"Input export did not create frame {frame}: {path.name}")
        sources[path] = output
        details[path] = {"frame": frame, "state": state}
    completed = {}
    try:
        for path, digest in publish_inputs(sources):
            completed[path] = receipt_for(path, digest=digest, **details[path])
    finally:
        # A cancellation must not strand verified frames between rename and receipt.
        # Finish only this bounded index transaction, then honour the cancellation.
        with io_context():
            input_index.write_many(completed)
    check_cancelled()


def adopt(node, legacy, path, frame) -> bool:
    if not ready(node, legacy, frame):
        return False
    publish_input(node, legacy, path, frame)
    return True


def export_input(nuke: Any, node: Any, writer: Any, frame: int, path: Path,
                 refresh: bool = False) -> bool:
    from kyven_nuke.project_color import project_io_available
    if not project_io_available(nuke):
        raise RuntimeError(
            "Nuke could not load the project's OCIO configuration, including raw file I/O. "
            "Choose a working OCIO config or Nuke color management in Project Settings and retry."
        )
    if not refresh and path.parent.name == "tracking_pool" and not cache_io.run(path, file_exists, path):
        # Adopt verified JPEGs from the previous per-range layout without rendering again.
        legacy_paths = cache_io.run(path, retry_share_io,
                                    lambda: list(path.parent.parent.glob(f"*_*/{path.name}")),
                                    action="find legacy inputs", path=path.parent.parent)
        for legacy in legacy_paths:
            if adopt(node, legacy, path, frame):
                return False
    if not refresh and ready(node, path, frame):
        return False
    cache_io.mkdir(path.parent)
    _configure_writer(nuke, node, writer, path)
    from kyven_nuke import dlss_node
    guarded = dlss_node._suppress_node_callbacks(
        lambda current: nuke.execute(writer, frame, frame))
    with temporary_directory(scratch_root(path), ".input-") as directory:
        output = directory / path.name
        writer["file"].setValue(output.as_posix())
        try:
            guarded(node)
        except Exception:
            # Failed upstream refreshes invalidate the recipe, never the existing pixels.
            invalidate(path)
            raise
        finally:
            writer["file"].setValue(path.as_posix())
        publish_input(node, output, path, frame)
    return True


def _configure_writer(nuke: Any, node: Any, writer: Any, path: Path) -> None:
    if hasattr(writer, "name") and writer.name() in {
        "KyvenSourceWrite", "KyvenVideoWrite", "KyvenRefineSourceWrite",
    }:
        from kyven_nuke.color_management import configure_source_exports
        configure_source_exports(nuke, node, (writer.name(),))
    writer["file"].setValue(path.as_posix())
    if hasattr(writer, "knobs"):
        file_type = {".jpg": "jpeg", ".jpeg": "jpeg", ".tif": "tiff", ".tiff": "tiff", ".exr": "exr"}.get(path.suffix.lower())
        if file_type and "file_type" in writer.knobs():
            writer["file_type"].setValue(file_type)
        if path.suffix.lower() in {".tif", ".tiff"} and "compression" in writer.knobs():
            writer["compression"].setValue(0)
        if path.suffix.lower() in {".jpg", ".jpeg"} and "_jpeg_quality" in writer.knobs():
            writer["_jpeg_quality"].setValue(1.0)
        if "raw" in writer.knobs() and writer["raw"].value():
            from kyven_nuke.color_management import set_data_io
            set_data_io(writer)
    if path.suffix.lower() == ".png" and hasattr(writer, "knobs") and "compression" in writer.knobs():
        # A binary crop guide compresses to a small fraction of a full-size frame.
        writer["compression"].setValue(1 if path.name.startswith("crop-alpha.") else 0)


def use_input(nuke: Any, node: Any, writer: Any, frame: int) -> None:
    pattern = str(writer["file"].value())
    path = Path(pattern % frame if "%" in pattern else pattern)
    if not ready(node, path, frame):
        raise RuntimeError(f"Input cache missing or outdated at frame {frame} ({path.name}). "
                           "Click Cache Frames; use Refresh Frames after upstream edits.")



def current_input(nuke: Any, node: Any, writer: Any, frame: int) -> None:
    """Prepare a missing current-frame snapshot; ready snapshots are reused."""
    pattern = str(writer["file"].value())
    path = Path(pattern % frame if "%" in pattern else pattern)
    export_input(nuke, node, writer, frame, path)
    use_input(nuke, node, writer, frame)



def scope_changed(node: Any, knob_name: str) -> bool:
    if knob_name not in {"input_cache_scope", "range_mode"}:
        return False
    update_scope_controls(node)
    return True


@suspend_callbacks
def update_scope_controls(node: Any) -> None:
    """Keep the processing actions in sync with this node family's frame scope."""
    if "input_cache_scope" not in node.knobs():
        return
    fixed_range = _fixed_range(node)
    if fixed_range and node["input_cache_scope"].value() != "Frame Range":
        node["input_cache_scope"].setValue("Frame Range")
    ranged = str(node["input_cache_scope"].value()) == "Frame Range"
    for name in ("process_range", "range_first", "range_last", "first_frame", "last_frame",
                 "range_processing_label"):
        if name in node.knobs():
            node[name].setVisible(ranged)
    frame_range.update(node)
    for name in ("process_frame", "current_processing_label"):
        if name in node.knobs():
            node[name].setVisible(fixed_range or not ranged)
    from kyven_nuke.node import _place_knob_after
    anchor = "live_help" if "live_help" in node.knobs() else "live_mode"
    if not fixed_range:
        _place_knob_after(node, "input_cache_scope", anchor)


def _fixed_range(node: Any) -> bool:
    return ("kyven_kind" in node.knobs()
            and node["kyven_kind"].value() in {"segment", "refine", "dlss"})


@suspend_callbacks
def ensure_controls(node: Any) -> None:
    from kyven_nuke.node import _nuke, _place_knob_after
    nuke = _nuke()
    frame_range.upgrade(nuke, node)
    scopes = ["Frame Range"] if _fixed_range(node) else ["Current Frame", "Frame Range"]
    definitions = [
        ("Enumeration_Knob", "input_cache_scope", "Frame Scope", scopes),
        ("PyScript_Knob", "cache_frames", "Cache Frames", None),
        ("PyScript_Knob", "refresh_frames", "Refresh Frames", None),
    ]
    # Old Input Frames only affected snapshots. Migrate to safe current-frame scope.
    if "frame_scope_version" not in node.knobs():
        marker = nuke.Int_Knob("frame_scope_version", "Frame Scope Version")
        marker.setValue(1)
        marker.setVisible(False)
        node.addKnob(marker)
        if "input_cache_scope" in node.knobs():
            node["input_cache_scope"].setValue("Current Frame")
    for kind, name, label, choices in definitions:
        if name not in node.knobs():
            knob = getattr(nuke, kind)(name, label, choices) if choices else getattr(nuke, kind)(name, label)
            node.addKnob(knob)
        if choices is not None:
            previous = str(node[name].value())
            node[name].setValues(choices)
            node[name].setValue(previous if previous in choices else choices[0])
            node[name].setLabel(label)
        if choices is None:
            refresh = name == "refresh_frames"
            node[name].setCommand("__import__('kyven_nuke.input_cache', fromlist=['cache_frames'])"
                                  f".cache_frames(refresh={refresh})")
        node[name].setTooltip("Prepare a snapshot of input frames without running models. "
                              "Cache adds missing frames; Refresh updates upstream edits. "
                              "Process fills missing inputs automatically; ready frames are reused.")
    for name in ("process_frame", "process_range", "live_mode"):
        if name in node.knobs():
            node[name].setTooltip("Process fills missing input snapshots automatically. Ready frames are reused. "
                                  "Refresh Frames after upstream edits.")
    if "panel_actions" not in node.knobs():
        anchor = "range_last" if "range_last" in node.knobs() else "last_frame"
        for name in ("input_cache_scope", "cache_frames", "refresh_frames"):
            _place_knob_after(node, name, anchor)
            anchor = name
        if _fixed_range(node):
            node["input_cache_scope"].setVisible(False)
            anchor = "live_help" if "live_help" in node.knobs() else "live_mode"
            for name in ("range_processing_label", "range_mode", *frame_range.bounds_names(node),
                         "cache_frames", "refresh_frames", "process_range", "cancel",
                         "current_processing_label", "process_frame"):
                if name in node.knobs():
                    _place_knob_after(node, name, anchor)
                    anchor = name
            node["process_frame"].setFlag(nuke.STARTLINE)
    elif _fixed_range(node):
        node["input_cache_scope"].setVisible(False)
    from kyven_nuke.tooltips import apply_tooltips
    apply_tooltips(node)
    update_scope_controls(node)


def _specs(node: Any, frame: int, first: int, last: int) -> list:
    return [(writer, pattern.with_name(pattern.name % frame)) for writer, pattern in _patterns(node)]


def _patterns(node: Any) -> list:
    """Resolve the version, migrate legacy files and configure the graph once per range."""
    from kyven_nuke import node as segment
    kind = (str(node["kyven_kind"].value()) if "kyven_kind" in node.knobs()
            else "inpaint" if "mask_grow" in node.knobs()
            else "refine" if "generate_trimap" in node.knobs() else "segment")
    inside = segment._inside
    if kind == "edge_extend":
        from kyven_nuke.edge_node import input_patterns
        return input_patterns(node)
    if kind == "ltx_alpha":
        from kyven_nuke.ltx_alpha_node import input_patterns
        return input_patterns(node)
    if kind in {"ltx_clean_plate", "ltx_inpaint"}:
        from kyven_nuke.ltx_clean_plate_node import input_patterns
        return input_patterns(node)
    if kind == "refine":
        from kyven_nuke import refine_node as adapter
        adapter._ensure_input_order(node)
        paths = adapter._cache_patterns(node)
        writers = [inside(node, "KyvenRefineSourceWrite"), inside(node, "KyvenRefineMaskWrite")]
        adapter._configure_export_writers(*writers)
        return list(zip(writers, paths[:2]))
    if kind == "inpaint":
        from kyven_nuke import inpaint_node as adapter
        adapter._ensure_input_order(node)
        adapter._prepare_input_export_graph(node)
        source, mask, model, *_ = adapter._cache_patterns(node)
        specs = [(inside(node, "KyvenInpaintSourceWrite"), source)]
        if adapter.full_frame_selected(node):
            return specs
        specs.append((inside(node, "KyvenInpaintModelMaskWrite"), model))
        if inside(node, "KyvenInpaintCombined") is None:
            specs.append((inside(node, "KyvenInpaintMaskWrite"), mask))
        return specs
    if kind == "dlss":
        from kyven_nuke import dlss_node as adapter
        root = adapter._dlss_cache_root(node) / "_kyven_work" / "inputs"
        settings = adapter._request_settings(node)
        adapter._validate_inputs(node, settings)
        return [(adapter._packed_input_writer(node, settings), root / "input.%04d.exr")]
    source = segment._cache_patterns(node)[0]
    return [(inside(node, "KyvenSourceWrite"), source)]



def prepare_range(nuke: Any, node: Any, first: int, last: int,
                  refresh: bool = False, cancelled=None) -> bool:
    """Shared preparation for the button and Process; never re-export ready inputs."""
    from kyven_nuke.input_range import prepare
    from kyven_nuke.node import _set_status

    if last < first or last - first >= 100000:
        raise RuntimeError("Input cache range must contain 1 to 100000 frames.")
    name = str(node.fullName())
    progress = None
    if getattr(nuke, "GUI", True) and hasattr(nuke, "ProgressTask"):
        progress = nuke.ProgressTask("Kyven Cache Frames")

    def stopped():
        return bool((progress and progress.isCancelled()) or (cancelled and cancelled()))

    def report(message):
        if progress is not None:
            progress.setMessage(message)
        _set_status(name, message)

    with cache_io.session(report, stopped), input_index.batch():
        try:
            return prepare(nuke, node, first, last, refresh, stopped, progress)
        except cache_io.Cancelled:
            _set_status(name, "Input caching cancelled. Completed frames retained.")
            return False


def cache_frames(refresh: bool = False) -> None:
    from kyven_nuke.node import _begin_node_operation, _nuke, _set_busy, _set_status
    nuke = _nuke()
    node = nuke.thisNode()
    name = str(node.fullName())
    if not _begin_node_operation(node):
        return
    try:
        if str(node["input_cache_scope"].value()) == "Current Frame":
            first = last = int(nuke.frame())
        else:
            first, last = frame_range.resolve(nuke, node)
        started = time.perf_counter()
        if prepare_range(nuke, node, first, last, refresh):
            elapsed = time.perf_counter() - started
            _set_status(name, f"Input cache ready {first}-{last} in {elapsed:.2f}s. Process is ready.")
    except Exception as exc:  # noqa: BLE001 - Nuke callback boundary
        _set_status(name, f"Input cache failed: {exc}")
        if "Choose Cache Folder" in str(exc):
            nuke.message(str(exc))
    finally:
        _set_busy(name, False)
