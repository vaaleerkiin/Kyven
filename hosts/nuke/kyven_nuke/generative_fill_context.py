"""Preview the same crop the Fill worker will receive, without loading a model."""

from __future__ import annotations

import threading
from typing import Any

from kyven_nuke.knob_tools import suspend_callbacks
from kyven_nuke.node import (
    _begin_node_operation,
    _nuke,
    _operation_node,
    _place_knob_after,
    _set_busy,
    _set_status,
)

SETTINGS = ("inputChange", "model", "profile", "crop_mode", "processing_roi", "context_padding",
            "invert_mask", "mask_grow", "mask_threshold", "fill_mask_overlap", "working_size",
            "working_resolution", "fill_mage_detail_pass", "in_colorspace", "prompt")


@suspend_callbacks
def ensure_controls(node: Any) -> None:
    nuke = _nuke()
    if "fill_preview_context" not in node.knobs():
        button = nuke.PyScript_Knob("fill_preview_context", "Preview Model Context",
                                   "kyven_nuke.generative_fill_context.toggle_preview()")
        button.setTooltip("Green outlines the model context. Orange outlines a smaller Mage detail pass. "
                          "Click again to hide.")
        node.addKnob(button)
        _place_knob_after(node, "fill_preview_context", "roi_help")
    for knob in (nuke.Boolean_Knob("fill_context_active", ""),
                 nuke.Int_Knob("fill_context_frame", ""),
                 nuke.BBox_Knob("fill_context_box", ""),
                 nuke.Boolean_Knob("fill_detail_context_active", ""),
                 nuke.BBox_Knob("fill_detail_context_box", "")):
        if knob.name() not in node.knobs():
            knob.setVisible(False)
            node.addKnob(knob)


def ensure_graph(nuke: Any, source: Any) -> None:
    overlay = nuke.toNode("KyvenFillContextOverlay") or nuke.nodes.Expression(name="KyvenFillContextOverlay")
    overlay.setInput(0, source)
    inside = ("x>=parent.fill_context_box.x&&x<parent.fill_context_box.r&&"
              "y>=parent.fill_context_box.y&&y<parent.fill_context_box.t")
    inset = ("x>=parent.fill_context_box.x+2&&x<parent.fill_context_box.r-2&&"
             "y>=parent.fill_context_box.y+2&&y<parent.fill_context_box.t-2")
    detail = inside.replace("fill_context_box", "fill_detail_context_box")
    detail_inset = inset.replace("fill_context_box", "fill_detail_context_box")
    detail_border = f"parent.fill_detail_context_active&&({detail})&&!({detail_inset})"
    for index, (channel, border, inner_border) in enumerate(zip("rgb", (0.18, 0.9, 0.47), (1.0, 0.65, 0.10))):
        overlay[f"expr{index}"].setValue(
            f"({detail_border}) ? {inner_border} : (({inside}) ? (({inset}) ? {channel} : {border}) : {channel}*0.25)"
        )
    output = nuke.toNode("KyvenFillDisplaySwitch") or nuke.nodes.Switch(name="KyvenFillDisplaySwitch")
    output.setInput(0, nuke.toNode("KyvenOutputSwitch"))
    output.setInput(1, overlay)
    output["which"].setExpression("parent.fill_context_active && frame == parent.fill_context_frame")
    nuke.toNode("Output").setInput(0, output)


def _signature(node: Any) -> tuple:
    return (node.input(0), node.input(1), *(
        node[name].toScript() for name in SETTINGS if name in node.knobs()
    ))


def _finish(name: str, frame: int, signature: tuple, result: dict, error: str = "") -> None:
    node = _operation_node(name)
    if node is None:
        return
    _set_busy(name, False)
    from kyven_nuke.inpaint_node import _export_cancelled
    if _export_cancelled(name):
        _set_status(name, "Context preview cancelled.")
        return
    if signature != _signature(node) or frame != int(_nuke().frame()):
        _set_status(name, "Context settings changed. Preview the current frame again.")
        return
    if error:
        _set_status(name, f"Could not preview model context: {error}")
        return
    roi = result["processing_roi"]
    if roi is None:
        _set_status(name, "The model mask is empty in this processing region.")
        return
    height = roi["source_height"]
    node["fill_context_box"].setValue([roi["x0"], height - roi["y1"], roi["x1"], height - roi["y0"]])
    detail = result.get("detail_roi")
    node["fill_detail_context_active"].setValue(detail is not None)
    if detail is not None:
        x0, y0, x1, y1 = detail
        node["fill_detail_context_box"].setValue([
            roi["x0"] + x0, height - roi["y0"] - y1, roi["x0"] + x1, height - roi["y0"] - y0,
        ])
    node["fill_context_frame"].setValue(frame)
    node["fill_context_active"].setValue(True)
    width, height = result["working_size"]
    status = f"Context {roi['width']}×{roi['height']} | Model canvas {width}×{height}"
    if "reference_max_side" in result:
        status += f" | Mage reference ≤{result['reference_max_side']} px"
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


def toggle_preview() -> None:
    from kyven_nuke import generative_fill_node as fill
    from kyven_nuke import inpaint_node as inpaint

    nuke = _nuke()
    node = nuke.thisNode()
    name = str(node.fullName())
    frame = int(nuke.frame())
    if node["fill_context_active"].value() and node["fill_context_frame"].value() == frame:
        node["fill_context_active"].setValue(False)
        return
    node["fill_context_active"].setValue(False)
    source = node.input(inpaint.SOURCE_INPUT)
    if source is None or node.input(inpaint.MASK_INPUT) is None:
        _set_status(name, "Connect Source and Mask before previewing the model context.")
        return
    if not _begin_node_operation(node):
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
