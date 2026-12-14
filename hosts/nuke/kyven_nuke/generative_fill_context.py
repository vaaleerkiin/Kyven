"""Preview the same crop the Fill worker will receive, without loading a model."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from kyven_nuke.knob_tools import suspend_callbacks
from kyven_nuke.node import (
    _begin_node_operation,
    _ensure_double_slider,
    _nuke,
    _operation_node,
    _place_knob_after,
    _set_busy,
    _set_status,
)

SETTINGS = ("inputChange", "model", "profile", "fill_edit_area", "crop_mode", "processing_roi", "context_padding",
            "invert_mask", "mask_grow", "mask_threshold", "fill_mask_overlap", "fill_expand_sampling", "working_size",
            "working_resolution", "mage_focus_small_additions", "fill_mage_detail_pass", "in_colorspace", "prompt")


@dataclass
class _ViewerPreview:
    owner: Any
    overlay: Any
    viewer: Any
    slot: int
    previous: Any
    frame: int


_preview: _ViewerPreview | None = None
_cleanup_registered = False
_preview_updates: dict[str, object] = {}


@suspend_callbacks
def ensure_controls(node: Any) -> None:
    nuke = _nuke()
    padding = _ensure_double_slider(node, "context_padding", "Context Padding (px)", 0, 1024, 256)
    padding.setVisible(str(node["crop_mode"].value()) == "auto")
    if "fill_preview_context" in node.knobs():
        node["fill_preview_context"].setVisible(False)
    if "show_fill_context" not in node.knobs():
        knob = nuke.Boolean_Knob("show_fill_context", "Show Model Context")
        knob.setTooltip("Show the model crop in the Viewer. Green outlines context and orange outlines local detail.")
        node.addKnob(knob)
        knob.setFlag(nuke.STARTLINE)
        _place_knob_after(node, "show_fill_context", "context_padding")
    if "mage_focus_small_additions" not in node.knobs():
        focus = nuke.Boolean_Knob("mage_focus_small_additions", "Auto Crop Small Additions")
        focus.setValue(True)
        focus.setTooltip("For an explicit addition with a small mask, give Mage a closer view of the "
                         "surrounding plate. Turn off to use all of Context Padding.")
        node.addKnob(focus)
        focus.setFlag(nuke.STARTLINE)
        _place_knob_after(node, "mage_focus_small_additions", "context_padding")


def ensure_graph(nuke: Any) -> None:
    """Disconnect the old renderable preview in saved Fill nodes."""
    for name in ("KyvenFillDisplaySwitch", "KyvenFillContextOverlay"):
        old = nuke.toNode(name)
        if old is not None:
            nuke.delete(old)


def _inside(box: tuple[int, int, int, int], inset: int = 0) -> str:
    x0, y0, x1, y1 = box
    return f"x>={x0 + inset}&&x<{x1 - inset}&&y>={y0 + inset}&&y<{y1 - inset}"


def _make_overlay(nuke: Any, source: Any, frame: int, box: tuple, detail: tuple | None) -> Any:
    overlay = nuke.nodes.Expression(name="KyvenModelContextViewer", inputs=[source])
    overlay["hide_input"].setValue(True)
    overlay.setSelected(False)
    inside, inset = _inside(box), _inside(box, 2)
    detail_border = f"({_inside(detail)})&&!({_inside(detail, 2)})" if detail is not None else "0"
    for index, (channel, border, inner_border) in enumerate(zip("rgb", (0.18, 0.9, 0.47), (1.0, 0.65, 0.10))):
        overlay[f"expr{index}"].setValue(
            f"frame!={frame} ? {channel} : (({detail_border}) ? {inner_border} : "
            f"(({inside}) ? (({inset}) ? {channel} : {border}) : {channel}*0.25))"
        )
    return overlay


@suspend_callbacks
def _set_show(node: Any, enabled: bool) -> None:
    if "show_fill_context" in node.knobs():
        node["show_fill_context"].setValue(enabled)


def hide_preview(node: Any | None = None) -> None:
    global _preview
    if node is not None:
        _preview_updates.pop(str(node.fullName()), None)
        _set_show(node, False)
    if _preview is None or (node is not None and _preview.owner != node):
        return
    preview, _preview = _preview, None
    try:
        if preview.viewer.input(preview.slot) == preview.overlay:
            preview.viewer.setInput(preview.slot, preview.previous)
        _set_show(preview.owner, False)
    except (RuntimeError, ValueError):
        pass
    try:
        _nuke().delete(preview.overlay)
    except (RuntimeError, ValueError):
        pass


def _update_viewer_preview() -> None:
    preview = _preview
    if preview is None:
        return
    try:
        if preview.viewer.input(preview.slot) != preview.overlay:
            hide_preview()
        elif preview.frame != int(_nuke().frame()):
            node = preview.owner
            if str(node.fullName()) not in _preview_updates and not node["kyven_busy"].value():
                request_refresh(node)
    except (RuntimeError, ValueError):
        hide_preview()


def _show_in_viewer(nuke: Any, node: Any, frame: int, box: tuple, detail: tuple | None) -> None:
    from kyven_nuke.inpaint_node import SOURCE_INPUT

    global _preview, _cleanup_registered
    window = nuke.activeViewer()
    if window is None:
        raise RuntimeError("Open a Viewer to see the model context.")
    if _preview is not None:
        hide_preview()
    viewer = window.node()
    slot = window.activeInput()
    slot = 0 if slot is None or slot < 0 else slot
    previous = viewer.input(slot)
    parent_name = node.fullName().rpartition(".")[0]
    parent = nuke.toNode(parent_name) if parent_name else nuke.root()
    with parent:
        overlay = _make_overlay(nuke, node.input(SOURCE_INPUT), frame, box, detail)
    try:
        if not viewer.setInput(slot, overlay):
            raise RuntimeError("Use a Viewer in the same Group as Generative Fill.")
        window.activateInput(slot)
    except (RuntimeError, ValueError):
        if viewer.input(slot) == overlay:
            viewer.setInput(slot, previous)
        nuke.delete(overlay)
        raise
    _preview = _ViewerPreview(node, overlay, viewer, slot, previous, frame)
    if not _cleanup_registered:
        nuke.addOnScriptSave(hide_preview)
        nuke.addOnScriptClose(hide_preview)
        if nuke.GUI:
            nuke.addUpdateUI(_update_viewer_preview)
        _cleanup_registered = True


def _signature(node: Any) -> tuple:
    return (node.input(0), node.input(1), *(
        node[name].toScript() for name in SETTINGS if name in node.knobs()
    ))


def _finish(name: str, frame: int, signature: tuple, result: dict, error: str = "") -> None:
    node = _operation_node(name)
    if node is None:
        return
    _set_busy(name, False)
    if not node["show_fill_context"].value():
        return
    from kyven_nuke.inpaint_node import _export_cancelled
    if _export_cancelled(name):
        hide_preview(node)
        _set_status(name, "Context preview cancelled.")
        return
    if frame != int(_nuke().frame()):
        request_refresh(node)
        return
    if signature != _signature(node):
        if name in _preview_updates:
            return
        hide_preview(node)
        _set_status(name, "Context settings changed. Preview the current frame again.")
        return
    if error:
        hide_preview(node)
        _set_status(name, f"Could not preview model context: {error}")
        return
    roi = result["processing_roi"]
    if roi is None:
        hide_preview(node)
        _set_status(name, "The model mask is empty in this processing region.")
        return
    height = roi["source_height"]
    box = (roi["x0"], height - roi["y1"], roi["x1"], height - roi["y0"])
    detail = result.get("detail_roi")
    detail_box = None
    if detail is not None:
        x0, y0, x1, y1 = detail
        detail_box = (
            roi["x0"] + x0, height - roi["y0"] - y1, roi["x0"] + x1, height - roi["y0"] - y0,
        )
    try:
        _show_in_viewer(_nuke(), node, frame, box, detail_box)
    except (RuntimeError, ValueError) as exc:
        hide_preview(node)
        _set_status(name, f"Could not show model context: {exc}")
        return
    _set_show(node, True)
    width, height = result["working_size"]
    status = f"Context {roi['width']}×{roi['height']} | Model canvas {width}×{height}"
    if result.get("focused_addition"):
        status += " | Small addition crop"
    if "reference_max_side" in result:
        status += f" | Reference ≤{result['reference_max_side']} px"
    if "draft_size" in result:
        width, height = result["draft_size"]
        status += f" | Draft {width}×{height}"
    if detail is not None:
        status += f" | Detail crop {x1 - x0}×{y1 - y0}"
    _set_status(name, status)


def frame_payload(nuke: Any, node: Any, frame: int) -> dict:
    from kyven_nuke import generative_fill_node as fill
    from kyven_nuke import inpaint_node as inpaint
    from kyven_nuke.input_cache import _specs, export_input

    name = str(node.fullName())
    for writer, path in _specs(node, frame, frame, frame):
        export_input(nuke, node, writer, frame, path)
        if inpaint._export_cancelled(name):
            raise RuntimeError("Input export cancelled.")
    image, mask, model, output, processed, patch = inpaint._paths(node, frame)
    combined = node.node("KyvenInpaintCombined") is not None
    return fill._payload(node, node.input(inpaint.SOURCE_INPUT), image, image if combined else mask,
                         model, output, processed, patch, "alpha" if combined else "luminance", frame=frame)


def request_refresh(node: Any) -> None:
    if "show_fill_context" not in node.knobs() or not node["show_fill_context"].value():
        return
    name = str(node.fullName())
    ticket = object()
    _preview_updates[name] = ticket
    timer = threading.Timer(.2, lambda: _nuke().executeInMainThread(_apply_refresh, args=(name, ticket)))
    timer.daemon = True
    timer.start()


def _apply_refresh(name: str, ticket: object) -> None:
    if _preview_updates.get(name) is not ticket:
        return
    del _preview_updates[name]
    nuke = _nuke()
    node = nuke.toNode(name)
    if node is None or not node["show_fill_context"].value():
        return
    if nuke.executing() or node["kyven_busy"].value():
        request_refresh(node)
        return
    _request_preview(node)


def toggle_preview() -> None:
    node = _nuke().thisNode()
    if node["show_fill_context"].value():
        # A knob callback cannot execute a Write. Wait until Nuke has
        # returned to its event loop, just as when Context Padding changes.
        request_refresh(node)
    else:
        hide_preview(node)


def _request_preview(node: Any) -> None:
    from kyven_nuke import generative_fill_node as fill
    from kyven_nuke import inpaint_node as inpaint

    nuke = _nuke()
    name = str(node.fullName())
    frame = int(nuke.frame())
    if not inpaint.inputs_connected(node):
        hide_preview(node)
        needed = "Source" if inpaint.full_frame_selected(node) else "Source and Mask"
        _set_status(name, f"Connect {needed} before previewing the model context.")
        return
    if not _begin_node_operation(node):
        hide_preview(node)
        return
    with inpaint._export_cancel_lock:
        inpaint._export_cancellations.discard(name)
    _set_status(name, "Preparing model context preview…")
    try:
        payload = frame_payload(nuke, node, frame)
        if not payload["fill"]["prompt"].strip():
            payload["fill"]["prompt"] = "Preview model context"
        signature = _signature(node)
    except Exception as exc:  # noqa: BLE001 - Nuke export boundary
        _set_busy(name, False)
        hide_preview(node)
        _set_status(name, "Context preview cancelled." if inpaint._export_cancelled(name)
                    else f"Could not preview model context: {exc}")
        return

    def work() -> None:
        try:
            result = fill.ensure_server().preview_fill_context(payload)
        except Exception as exc:  # noqa: BLE001 - backend boundary
            nuke.executeInMainThread(_finish, args=(name, frame, signature, {}, str(exc)))
        else:
            nuke.executeInMainThread(_finish, args=(name, frame, signature, result))

    threading.Thread(target=work, name="kyven-fill-context", daemon=True).start()
