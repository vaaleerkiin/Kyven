"""Nuke adapter for the server-owned LTX Alpha Gen sequence job."""
from __future__ import annotations

import json
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from kyven.atomic_io import file_exists, retry_share_io, write_atomic
from kyven.cache_layout import WAITING_FOR_READ
from kyven.ltx_alpha.request import FRAME_HOLDS
from kyven_nuke import cache_io, cache_reads, frame_range, input_cache, ltx_controls
from kyven_nuke import node as host
from kyven_nuke.branding import add_node_branding
from kyven_nuke.color_management import configure_source_exports, set_data_io
from kyven_nuke.runtime import ensure_server

LTX_TASKS = {
    "ltx_alpha": ("LTX Alpha Gen", "ltx-2.5-alpha-gen"),
    "ltx_clean_plate": ("LTX Clean Plate", "ltx-2.5-clean-plate"),
}


def _cache(node: Any) -> Path:
    return host._cache_root_path(node)


def source_pattern(node: Any) -> Path:
    suffix = "png" if node["kyven_kind"].value() == "ltx_alpha" else "exr"
    return _cache(node) / "_kyven_work" / node["kyven_kind"].value() / f"source.%04d.{suffix}"


def mask_pattern(node: Any) -> Path:
    source = source_pattern(node)
    return source.with_name("crop-alpha.%04d" + source.suffix)


def input_patterns(node: Any) -> list:
    specs = [(node.node("KyvenSourceWrite"), source_pattern(node))]
    if ltx_controls.crop_mode(node) == "Auto Crop by Alpha":
        guide = node.node("LTXMaskOnSource" if node.input(1) is not None else "Source")
        support = node.node("LTXCropSupport")
        if support.input(0) != guide:
            support.setInput(0, guide)
        specs.append((node.node("LTXCropAlphaWrite"), mask_pattern(node)))
    return specs


def input_specs(node: Any, frame: int) -> list:
    return [(writer, Path(str(pattern) % frame)) for writer, pattern in input_patterns(node)]


def ensure_crop_controls(node: Any) -> None:
    """Upgrade saved groups in place, keeping their existing source and Read."""
    nuke = host._nuke()
    if "crop_to_alpha" not in node.knobs():
        crop = nuke.Boolean_Knob("crop_to_alpha", "Crop to Input Alpha")
        crop.setValue(False)
        crop.setTooltip("Use the union of Mask alpha over the range, or Source alpha if Mask is disconnected.")
        host._add_knob(nuke, node, crop)
        host._place_knob_after(node, "crop_to_alpha", "working_size")
    if "context_padding" not in node.knobs():
        host._ensure_double_slider(node, "context_padding", "Context Padding (px)", 0, 1024, 128)
        node["context_padding"].setTooltip("Source pixels to include around the shot's alpha bounds.")
        host._place_knob_after(node, "context_padding", "crop_to_alpha")
    node["context_padding"].setEnabled(bool(node["crop_to_alpha"].value()))
    callback = node["knobChanged"]
    if "crop_to_alpha" not in callback.value():
        callback.setValue(callback.value() + "\nif nuke.thisKnob().name() == 'crop_to_alpha':\n"
                          "    nuke.thisNode()['context_padding'].setEnabled(bool(nuke.thisKnob().value()))")
    if node.node("LTXMaskOnSource") is None or node.node("LTXCropAlphaWrite") is None:
        with node:
            plate = node.node("Source")
            mask = node.node("Mask") or nuke.nodes.Input(name="Mask", number=1)
            if node.node("LTXMaskOnSource") is None:
                # Export a roto drawn in project coordinates on the actual source format.
                copy = nuke.nodes.Copy(name="LTXMaskOnSource", inputs=[plate, mask])
                copy["from0"].setValue("rgba.alpha")
                copy["to0"].setValue("rgba.alpha")
            if node.node("LTXCropAlphaWrite") is None:
                support = nuke.nodes.Expression(name="LTXCropSupport", inputs=[plate],
                                                channel0="rgba.alpha", expr0="a > 0")
                writer = nuke.nodes.Write(name="LTXCropAlphaWrite", inputs=[support], channels="alpha", file_type="png")
                set_data_io(writer)


def ensure_controls(node: Any) -> None:
    ensure_crop_controls(node)
    manager_control(node, "ltx-2.5-alpha-gen")
    if "temporal_overlap" not in node.knobs():
        nuke = host._nuke()
        overlap = nuke.Enumeration_Knob("temporal_overlap", "Temporal Overlap", ["50%", "25%"])
        overlap.setTooltip("Minimum overlap on the latent time grid. 25% can use fewer windows on long shots. "
                           "A range that fits in one window is processed once at either setting.")
        host._add_knob(nuke, node, overlap)
        host._place_knob_after(node, "temporal_overlap", "temporal_window")
    if "frame_hold" not in node.knobs():
        nuke = host._nuke()
        hold = nuke.Enumeration_Knob("frame_hold", "Frame Hold", [f"×{factor}" for factor in FRAME_HOLDS])
        hold.setFlag(nuke.NO_ANIMATION)
        hold.setTooltip("Use ×1 for normal timing. Try ×2 or ×4 for moderate motion and ×8 for fast limbs. "
                        "The model sees exact RGB repeats after the first frame. Higher settings take longer. "
                        "The matte keeps the source timing.")
        host._add_knob(nuke, node, hold)
        host._place_knob_after(node, "frame_hold", "temporal_overlap")
    if node.knob("create_keymix_mask") is None:
        nuke = host._nuke()
        button = nuke.PyScript_Knob(
            "create_keymix_mask", "Create Keymix Mask",
            "from kyven_nuke.ltx_keymix_mask import create_mask\ncreate_mask()",
        )
        button.setTooltip("Create a solid mask linked to Manual ROI without Context Padding. "
                          "Adjust Softness and Erode on the new node.")
        button.clearFlag(nuke.STARTLINE)
        node.addKnob(button)
        host._place_knob_after(node, button.name(), "create_read")
    ltx_controls.ensure(node)


def manager_control(node, model_id):
    if "ltx_model_manager" not in node.knobs():
        nuke = host._nuke()
        node.addKnob(nuke.PyScript_Knob("ltx_model_manager", "Model Manager…",
                     f"__import__('kyven_nuke').show_model_manager('{model_id}')"))
        host._place_knob_after(node, "ltx_model_manager", "kyven_logo")


def bind_output_reads(node, result, reads):
    def inspect():
        first, last = result["first_frame"], result["last_frame"]
        for _, key in reads:
            for frame in range(first, last + 1):
                path = Path(str(result[key]) % frame)
                if not file_exists(path) or retry_share_io(path.stat).st_size == 0:
                    raise RuntimeError(f"Missing or empty output for frame {frame}: {path}")
        return host._sequence_frame_range(Path(result["output_pattern"])) or (first, last)

    # Check every sequence before changing any Read. Keep Nuke calls on this thread.
    name = node.fullName()
    with cache_io.session(lambda msg: host._update_progress(name, 99, msg),
                          lambda: host._progress_cancelled(name) or host._range_cancelled(name)):
        first, last = cache_io.run(Path(result["output_pattern"]), inspect)
    for name, key in reads:
        read = node.node(name)
        for field in ("first", "origfirst"):
            read[field].setValue(first)
        for field in ("last", "origlast"):
            read[field].setValue(last)
        read["file"].setValue(Path(result[key]).as_posix())
        set_data_io(read)
        read["reload"].execute()
    return first, last


def _attach(node: Any, result: dict) -> None:
    bind_output_reads(node, result, (("LTXAlphaRead", "output_pattern"),))
    node["ltx_matte_ready"].setValue(True)
    host._refresh_node_output(node, clear_cache=False)


def _write_job_log(path: Path, record: dict) -> None:
    try:
        data = {**record, "updated_at": datetime.now(timezone.utc).isoformat()}
        write_atomic(path, json.dumps(data, indent=2).encode())
    except OSError:
        logging.getLogger(__name__).exception("Could not write %s", path)


def _submit(name: str, payload: dict, kind: str = "ltx_alpha") -> None:
    nuke = host._nuke()
    label, model_id = LTX_TASKS[kind]
    log_path = Path(payload["source_pattern"]).with_name("last-job.json")
    record = {"node": name, "method": label, "model": model_id,
              "first_frame": payload["first_frame"], "last_frame": payload["last_frame"], "stage": "server connection"}

    def main_thread(function, *args):
        if nuke.GUI:
            return nuke.executeInMainThreadWithResult(function, args=args)
        return function(*args)

    def cancelled() -> bool:
        return host._range_cancelled(name) or host._progress_cancelled(name) or host._operation_node(name) is None

    released = []

    def update(job: dict) -> None:
        msg = job.get("progress_message") or job["status"]
        if msg.startswith("Retry "):
            history = record.setdefault("retries", [])
            if not history or history[-1] != msg:
                history.append(msg)
        if msg.startswith(WAITING_FOR_READ):
            target = Path(msg[len(WAITING_FOR_READ):])
            if target.parent == Path(payload["output_dir"]):
                cache_reads.release(nuke, target, released)
        host._update_progress(name, round(100 * job.get("progress", 0)), msg)
        host._set_status(name, msg)

    def complete(job: dict) -> None:
        node = host._operation_node(name)
        if node is None:
            record["stage"] = "node removed"
            return
        if job["status"] == "succeeded":
            result = job["result"]
            record["stage"] = "Nuke output"
            record["model"] = result.get("model_id", model_id)
            for key in ("output_pattern", "support_pattern", "cached"):
                if key in result:
                    record[key] = result[key]
            if kind != "ltx_alpha":
                from kyven_nuke.ltx_clean_plate_node import attach
                attach(node, result)
            else:
                _attach(node, result)
            source = "Cached" if result["cached"] else "Generated"
            width, height = result["content_size"]
            canvas_w, canvas_h = result["canvas"]
            out_w, out_h = result["source_size"]
            detail = f"{width}×{height} image, {canvas_w}×{canvas_h} canvas, {out_w}×{out_h} EXR"
            windows = result["temporal_windows"]
            detail += f", {windows} temporal window{'s' if windows != 1 else ''}"
            if result.get("empty_guide"):
                detail += ", empty guide used full frame"
            if result.get("empty_mask"):
                detail += ", empty alpha passed Source through"
            first, last = result["first_frame"], result["last_frame"]
            span = f"frame {first}" if first == last else f"frames {first}–{last}"
            host._set_status(name, f"{source} {label} for {span}. {detail}.")
            record["stage"] = "output attached"
        else:
            error = job.get("error") or {}
            record["error"] = error or job["status"]
            host._set_status(name, " ".join(filter(None, (host._job_error_text(job), error.get("suggested_action")))))
            if nuke.GUI and error.get("code") in ("dependency_missing", "model_not_found"):
                from kyven_nuke.model_manager import show_model_manager
                show_model_manager(model_id)

    try:
        client = ensure_server(progress_callback=lambda msg: main_thread(host._set_status, name, msg))
        if main_thread(cancelled):
            record["stage"] = "cancelled before submission"
            return
        record["stage"] = "server job"
        main_thread(host._set_status, name, f"Checking {label} inputs at {payload['source_pattern']}")
        job_id = getattr(client, "submit_" + kind)(payload)
        record["job_id"] = job_id
        main_thread(host._set_job_id, name, job_id, f"{label} queued")
        job = client.wait(job_id, timeout_seconds=None, poll_seconds=0.5,
                          cancel_requested=lambda: main_thread(cancelled),
                          progress_callback=lambda job: main_thread(update, job))
        record["server_status"] = job["status"]
        main_thread(complete, job)
    except Exception as exc:
        logging.getLogger(__name__).exception("%s failed during %s", label, record["stage"])
        record["error"] = str(exc)
        main_thread(host._set_status, name, f"{label} failed during {record['stage']}: {exc}")
    finally:
        try:
            if released:
                main_thread(cache_reads.restore, released)
        finally:
            main_thread(host._finish_progress, name)
            main_thread(host._set_busy, name, False)
            _write_job_log(log_path, record)


def process(current: bool = False) -> None:
    nuke = host._nuke()
    node = nuke.thisNode()
    kind = node["kyven_kind"].value()
    if kind == "ltx_inpaint":
        host._set_status(node.fullName(), "LTX Inpaint was retired. Use Generative Fill for new edits.")
        return
    rgb_output = kind != "ltx_alpha"
    label, _ = LTX_TASKS[kind]
    name = node.fullName()
    if not host._begin_node_operation(node):
        return
    with host._range_cancel_lock:
        host._range_cancellations.discard(name)
    submitted = False
    try:
        if node.input(0) is None:
            raise ValueError("Connect an RGB plate to Source.")
        if not rgb_output:
            ensure_controls(node)
        if kind == "ltx_clean_plate":
            from kyven_nuke.ltx_clean_plate_node import ensure_fill_controls
            ensure_fill_controls(node)
        first, last = (int(nuke.frame()),) * 2 if current else frame_range.resolve(nuke, node)
        if not input_cache.prepare_range(nuke, node, first, last, cancelled=lambda: host._range_cancelled(name)):
            return
        clean = kind == "ltx_clean_plate"
        mode = ltx_controls.crop_mode(node)
        size = node["working_size"].value()
        payload = {"source_pattern": str(source_pattern(node)), "output_dir": str(_cache(node)), "artist_sequence": True,
                   "first_frame": first, "last_frame": last, "fps": float(nuke.root()["fps"].value()),
                   "crop_mode": "full",
                   "window": ltx_controls.window_frames(node), "seed": int(node["seed"].value()),
                   "overlap_percent": int(node["temporal_overlap"].value().rstrip("%")),
                   "long_edge": "native" if size == "Native" else int(size)}
        if kind == "ltx_alpha":
            payload["frame_hold"] = int(node["frame_hold"].value().removeprefix("×"))
        if mode != "Full Frame":
            payload["context_padding"] = round(ltx_controls.padding_knob(node).value())
        if mode == "Auto Crop by Alpha":
            payload.update(crop_mode="alpha" if clean else "auto", mask_pattern=str(mask_pattern(node)))
        if mode == "Manual ROI":
            from math import ceil, floor

            x, y, r, t = node["clean_roi"].value()
            height = node.input(0).height()
            payload.update(crop_mode="manual", roi=[floor(x), height-ceil(t), ceil(r), height-floor(y)])
        if clean:
            payload.update(prompt=node["prompt"].value(), color_match=bool(node["color_match"].value()))
        host._start_progress(name, label, "Starting Kyven Server")
        if nuke.GUI:
            threading.Thread(target=_submit, args=(name, payload, kind), name="kyven-ltx", daemon=True).start()
        else:
            _submit(name, payload, kind)
        submitted = True
    except Exception as exc:  # noqa: BLE001 - Nuke input preparation boundary
        host._set_status(name, f"{label}: {exc}")
    finally:
        if not submitted:
            host._finish_progress(name)
            host._set_busy(name, False)


def create_ltx_alpha_node() -> Any:
    nuke = host._nuke()
    source = next(iter(nuke.selectedNodes()), None)
    node = nuke.nodes.Group()
    node.setName("KyvenLTXAlphaGen", uncollide=True)
    node["tile_color"].setValue(0x26374BFF)
    node.addKnob(nuke.Tab_Knob("kyven", "LTX Alpha Gen"))
    add_node_branding(node, nuke)

    def knob(item: Any, value: Any, tooltip: str = "", hidden: bool = False) -> None:
        node.addKnob(item)
        item.setValue(value)
        if tooltip:
            item.setTooltip(tooltip)
        if hidden:
            item.setVisible(False)

    knob(nuke.String_Knob("kyven_kind"), "ltx_alpha", hidden=True)
    knob(nuke.String_Knob("kyven_uuid"), uuid.uuid4().hex, hidden=True)
    knob(nuke.Boolean_Knob("ltx_matte_ready"), False, hidden=True)
    knob(nuke.String_Knob("kyven_job_id"), "", hidden=True)
    knob(nuke.Boolean_Knob("kyven_busy"), False, hidden=True)
    knob(nuke.Enumeration_Knob("input_cache_scope", "", ["Frame Range"]), "Frame Range", hidden=True)
    knob(nuke.Enumeration_Knob("output_mode", "Output", ["Source + Alpha", "Alpha", "Cutout", "Source"]),
         "Source + Alpha", "Copy the generated alpha onto the original plate, inspect it, or premultiply.")
    knob(nuke.Enumeration_Knob("working_size", "Working Long Edge", ["384", "640", "960", "1280", "1920"]),
         "1920", "Maximum long edge after cropping. Smaller inputs keep native pixels. The model grid adds border padding.")
    knob(nuke.Enumeration_Knob("temporal_window", "Temporal Window", ltx_controls.WINDOW_CHOICES),
         "57", "Frames per overlapping guide and sampling window. The full range shares one noise field.")
    knob(nuke.Int_Knob("seed", "Seed"), 42)
    frame_range.add(nuke, node)
    knob(nuke.Int_Knob("range_first", "First"), int(nuke.root()["first_frame"].value()))
    knob(nuke.Int_Knob("range_last", "Last"), int(nuke.root()["last_frame"].value()))
    frame_range.update(node)
    frame_range.install_map_callback(node)
    host._ensure_artist_cache_fields(node, name_field="alpha_name")
    for key, label, action in (
        ("cache_frames", "Cache Frames", "input_cache.cache_frames()"),
        ("refresh_frames", "Refresh Frames", "input_cache.cache_frames(refresh=True)"),
        ("process_frame", "Process Current Frame", "ltx_alpha_node.process(current=True)"),
        ("process_range", "Process Frame Range", "ltx_alpha_node.process()"),
        ("cancel", "Cancel", "node.cancel_current_job()"),
        ("create_read", "Create Result Read", "node.create_read_from_current_matte()"),
    ):
        module, call = action.split(".", 1)
        command = f"__import__('kyven_nuke.{module}', fromlist=['{module}']).{call}"
        node.addKnob(nuke.PyScript_Knob(key, label, command))
    node["cancel"].setEnabled(False)
    node.addKnob(nuke.Text_Knob("kyven_status", "Status", "Ready"))
    host._ensure_server_controls(node)
    with node:
        plate = nuke.nodes.Input(name="Source", number=0)
        nuke.nodes.Write(name="KyvenSourceWrite", inputs=[plate], file_type="png", channels="rgb")
        read = nuke.nodes.Read(name="LTXAlphaRead", before="black", after="black", on_error="black")
        set_data_io(read)
        copied = nuke.nodes.Copy(name="LTXSourceAlpha", inputs=[plate, read])
        copied["from0"].setValue("rgba.alpha")
        copied["to0"].setValue("rgba.alpha")
        visual = nuke.nodes.Shuffle(name="LTXShowAlpha", inputs=[copied])
        for channel in ("red", "green", "blue", "alpha"):
            visual[channel].setValue("alpha")
        cutout = nuke.nodes.Premult(inputs=[copied])
        output = nuke.nodes.Switch(inputs=[copied, visual, cutout, plate])
        output["which"].setExpression("parent.ltx_matte_ready ? parent.output_mode : 3")
        nuke.nodes.Output(inputs=[output])
    node.setInput(0, source)
    configure_source_exports(nuke, node, ("KyvenSourceWrite",))
    ensure_controls(node)
    if nuke.GUI:
        nuke.show(node)
    return node
