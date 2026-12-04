"""Shared LTX properties and a native, Viewer-only crop rectangle."""
from __future__ import annotations

from dataclasses import dataclass

from kyven.ltx_alpha.request import TEMPORAL_WINDOWS, WINDOW_PRESETS, working_content
from kyven_nuke import frame_range
from kyven_nuke import node as host

WINDOW_CHOICES = [*map(str, WINDOW_PRESETS), "Custom"]
SIZE_HELP = ("Small crops stay at native resolution.<br>"
             "Larger crops scale down to fit the long edge you choose<br>and a maximum short edge of 1088 px.")
AREA_TIP = ("Show the crop for the selected range in the Viewer. It includes the mask on every frame "
            "and Context Padding. Keep the node panel open and Viewer overlays on (Q). "
            "For a single frame, set First and Last to that frame.")
WINDOW_TIP = ("Frames per model window. Longer windows need more GPU memory. "
              "Choose Custom for any window from 9 to 993 in steps of 8.")

# DD::Image::Knob flags that are not exposed by every Nuke Python version.
_NEVER_DRAW_HANDLES = 0x0000002000000000
_NO_RERENDER = 0x4000
_NO_UNDO = 0x80000
_areas = {}
_scheduled = set()
_scanning = False


@dataclass
class _MaskRange:
    signature: tuple
    bounds: tuple | None
    frames: list
    inputs: set


def window_frames(node):
    value = node["temporal_window"].value()
    if value != "Custom":
        return int(value)
    requested = int(node["custom_temporal_window"].value())
    return min(TEMPORAL_WINDOWS, key=lambda count: abs(count - requested))


def update_window(node):
    custom = (node["temporal_window"].value() == "Custom"
              and ("fill_method" not in node.knobs() or node["fill_method"].value() != "Auto Remove"))
    node["custom_temporal_window"].setVisible(custom)
    if custom:
        value = window_frames(node)
        if node["custom_temporal_window"].value() != value and not node["custom_temporal_window"].isAnimated():
            node["custom_temporal_window"].setValue(value)


def _mask_bounds(nuke, node, first, last, width, height):
    if last < first or last - first >= 100000:
        raise ValueError("Choose a range of 1 to 100000 frames.")
    guide = node.node("Source")
    if node.input(1) is not None:
        guide = node.node("LTXMaskOnSource") or node.node("CleanExternalMask")
    # Auto Crop examines pixel values. A roto or Expression may have a full
    # bounding box even when only a few of its alpha pixels are positive.
    with node:
        support = nuke.nodes.Expression(inputs=[guide], channel0="rgba.alpha", expr0="a > 0")
        try:
            scan = nuke.nodes.CurveTool(inputs=[support], operation="Auto Crop", channels="rgba.alpha")
            try:
                scan["ROI"].setValue([0, 0, width, height])
                nuke.execute(scan, first, last)
                bounds = None
                boxes = []
                for frame in range(first, last + 1):
                    x, y, r, t = (int(scan["autocropdata"].getValueAt(frame, i)) for i in range(4))
                    box = (x, y, r, t) if r > x and t > y else None
                    boxes.append(box)
                    if box:
                        bounds = (box if bounds is None else
                                  (min(bounds[0], x), min(bounds[1], y), max(bounds[2], r), max(bounds[3], t)))
                return bounds, boxes
            finally:
                nuke.delete(scan)
        finally:
            nuke.delete(support)


def _rectangle(node, box):
    knob = node["ltx_area_bounds"]
    if box is None:
        if not knob.getFlag(_NEVER_DRAW_HANDLES):
            knob.setFlag(_NEVER_DRAW_HANDLES)
        if knob.visible():
            knob.setVisible(False)
    else:
        if tuple(knob.value()) != tuple(box):
            knob.setValue(list(box))
        if knob.getFlag(_NEVER_DRAW_HANDLES):
            knob.clearFlag(_NEVER_DRAW_HANDLES)
        if not knob.visible():
            knob.setVisible(True)


def _upstream(node):
    seen = set()
    todo = [inp for inp in (node.input(0), node.input(1)) if inp is not None]
    while todo:
        current = todo.pop()
        if current not in seen:
            seen.add(current)
            todo.extend(current.dependencies())
            if current.Class() == "Group":
                todo.extend(current.nodes())
    return seen


def _queue_scan(node):
    # Native renders need to run outside knobChanged and updateUI. Coalesce
    # rapid edits and ignore queued work after a group is closed or deleted.
    if node in _scheduled:
        return
    try:
        from PySide6.QtCore import QTimer
    except ImportError:
        from PySide2.QtCore import QTimer
    name = node.fullName()
    _scheduled.add(node)

    def run():
        if node not in _scheduled:
            return
        _scheduled.discard(node)
        if (host._nuke().toNode(name) == node and node.shown() and node["show_area"].value()
                and not node["kyven_busy"].value()):
            refresh(node)
    QTimer.singleShot(100, run)


def _padded(box, width, height, pad):
    if box is None:
        return 0, 0, width, height
    x, y, r, t = box
    return max(0, x-pad), max(0, y-pad), min(width, r+pad), min(height, t+pad)


def _preview(nuke, node, width, height, frame, defer_scan):
    global _scanning
    first, last = frame_range.resolve(nuke, node)
    crop = node["crop_to_alpha"].value()
    mask = None
    if crop:
        signature = (node.input(0), node.input(1), width, height, first, last)
        mask = _areas.get(node)
        if mask is None or mask.signature != signature:
            if defer_scan:
                _queue_scan(node)
                return None, f"<br>Checking the mask on frames {first}–{last}…"
            _scanning = True
            undo = nuke.Undo()
            undo.disable()
            try:
                bounds, boxes = _mask_bounds(nuke, node, first, last, width, height)
            finally:
                undo.enable()
                if int(nuke.frame()) != frame:
                    nuke.frame(frame)
                _scanning = False
            mask = _MaskRange(signature, bounds, boxes, _upstream(node))
            _areas[node] = mask
    pad = round(node["context_padding"].value())
    box = _padded(mask.bounds if mask else None, width, height, pad)
    size = box[2]-box[0], box[3]-box[1]
    detail = ""
    if mask and first <= frame <= last and first != last:
        single = _padded(mask.frames[frame-first], width, height, pad)
        current_size = single[2]-single[0], single[3]-single[1]
        if current_size != size:
            detail += f"<br>This frame’s crop &nbsp; {current_size[0]} × {current_size[1]} px"
    scope = f"Range crop {first}–{last}" if first != last else f"Crop {first}"
    detail += f"<br>{scope} &nbsp; {size[0]} × {size[1]} px"
    if mask and mask.bounds is None and node["kyven_kind"].value() != "ltx_alpha":
        detail += " &nbsp; · &nbsp; Empty mask, no edit"
    else:
        working = working_content(size, int(node["working_size"].value()))
        detail += f" &nbsp; → &nbsp; Model {working[0]} × {working[1]} px"
    return box, detail


def refresh(node, *, defer_scan=False):
    """Read the current format cheaply. Scan mask pixels only on an explicit preview."""
    nuke = host._nuke()
    if _scanning or nuke.executing():
        return
    source = node.input(0)
    state = node["ltx_area_info"]
    text = "Connect Source to see its size."
    box = None
    try:
        if source is not None:
            width, height = source.width(), source.height()
            frame = int(nuke.frame())
            text = f"Frame {frame} · Source {width} × {height} px"
            if node["show_area"].value() and width > 0 and height > 0:
                box, detail = _preview(nuke, node, width, height, frame, defer_scan)
                text += detail
    except (RuntimeError, ValueError) as exc:
        node["show_area"].setValue(False)
        _areas.pop(node, None)
        text += f"<br>Area preview stopped. {exc}"
    if not node["show_area"].value() or source is None:
        _areas.pop(node, None)
    _rectangle(node, box)
    if state.value() != text:
        state.setValue(text)


def _update_panel():
    nuke = host._nuke()
    node = nuke.thisNode()
    if node.shown() and node.knob("ltx_area_info") is not None and not node["kyven_busy"].value():
        refresh(node, defer_scan=True)


def _upstream_changed():
    if not _areas or _scanning:
        return
    nuke = host._nuke()
    changed = nuke.thisNode()
    knob = nuke.thisKnob()
    if knob is None or changed.Class() in {"Root", "Viewer"} or knob.name() in {
        "selected", "xpos", "ypos", "showPanel", "hidePanel", "label", "tile_color",
    }:
        return
    for owner, mask in list(_areas.items()):
        if changed in mask.inputs:
            _areas.pop(owner, None)


def _forget_node():
    node = host._nuke().thisNode()
    _areas.pop(node, None)
    _scheduled.discard(node)


def changed(node, key):
    if node.knob("ltx_area_bounds") is None:
        return
    if key in {"temporal_window", "custom_temporal_window", "fill_method"}:
        update_window(node)
        return
    if key in {"show_area", "inputChange", "crop_to_alpha"}:
        _areas.pop(node, None)
    if key == "show_area" and not node[key].value():
        _rectangle(node, None)
        _scheduled.discard(node)
    if not node["show_area"].value() or host._nuke().GUI:
        refresh(node, defer_scan=True)


def ensure(node):
    nuke = host._nuke()
    window = node["temporal_window"]
    if list(window.values()) != WINDOW_CHOICES:
        window.setValues(WINDOW_CHOICES)  # Existing indices keep the same frame counts.
    window.setTooltip(WINDOW_TIP)
    if node.knob("custom_temporal_window") is None:
        knob = nuke.Int_Knob("custom_temporal_window", "Custom Window (frames)")
        knob.setValue(105)
        knob.setTooltip("Enter a frame count. Nuke uses the nearest valid window from 9 to 993.")
        node.addKnob(knob)
        host._place_knob_after(node, knob.name(), "temporal_window")
    update_window(node)
    if node.knob("ltx_size_help") is None:
        node.addKnob(nuke.Text_Knob("ltx_size_help", "", SIZE_HELP))
        host._place_knob_after(node, "ltx_size_help", "working_size")
    elif node["ltx_size_help"].value() != SIZE_HELP:
        node["ltx_size_help"].setValue(SIZE_HELP)
    node["working_size"].setTooltip(SIZE_HELP.replace("<br>", " "))
    if node.knob("show_area") is None:
        knob = nuke.Boolean_Knob("show_area", "Show Area")
        knob.setFlag(nuke.NO_ANIMATION | _NO_RERENDER)
        knob.setTooltip(AREA_TIP)
        node.addKnob(knob)
        host._place_knob_after(node, "show_area", "crop_to_alpha")
        knob.clearFlag(nuke.STARTLINE)
    if node.knob("ltx_area_info") is None:
        info = nuke.Text_Knob("ltx_area_info", "", "Connect Source to see its size.")
        info.setFlag(_NO_UNDO | _NO_RERENDER | nuke.DO_NOT_WRITE)
        node.addKnob(info)
        host._place_knob_after(node, "ltx_area_info", "show_area")
    if node.knob("ltx_area_bounds") is None:
        box = nuke.BBox_Knob("ltx_area_bounds", "Area Bounds")
        box.setTooltip("Crop corners in source pixels, from the bottom left to the top right.")
        box.setFlag(nuke.READ_ONLY | nuke.NO_ANIMATION | _NO_UNDO | _NO_RERENDER | nuke.DO_NOT_WRITE)
        node.addKnob(box)
        host._place_knob_after(node, "ltx_area_bounds", "ltx_area_info")
        _rectangle(node, None)
    for key in ("cache_frames", "process_frame", "cancel"):
        node[key].setFlag(nuke.STARTLINE)
    node["crop_to_alpha"].setFlag(nuke.STARTLINE)
    node["cache_frames"].setTooltip("Save missing input frames for the selected range. Ready frames are reused.")
    node["refresh_frames"].setTooltip("Save the selected range again after you edit the source or mask.")
    callback = node["knobChanged"]
    if "kyven_nuke.ltx_controls" not in callback.value():
        callback.setValue(callback.value() + "\nif nuke.thisKnob().name() in "
                          "('show_area','crop_to_alpha','inputChange','showPanel','context_padding','working_size',"
                          "'range_mode','range_first','range_last','temporal_window','custom_temporal_window','fill_method'):\n"
                          "    from kyven_nuke.ltx_controls import changed\n"
                          "    changed(nuke.thisNode(), nuke.thisKnob().name())")
    if nuke.GUI and not getattr(nuke, "_kyven_ltx_area_callback", False):
        nuke.addUpdateUI(_update_panel, nodeClass="Group")
        nuke.addKnobChanged(_upstream_changed)
        nuke.addOnDestroy(_forget_node, nodeClass="Group")
        nuke.addOnScriptClose(_areas.clear)
        nuke.addOnScriptClose(_scheduled.clear)
        nuke._kyven_ltx_area_callback = True
    if not node["show_area"].value():
        refresh(node)
