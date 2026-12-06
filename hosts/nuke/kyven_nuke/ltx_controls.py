"""Shared LTX properties and a native, Viewer-only crop rectangle."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor

from kyven.ltx_alpha.request import TEMPORAL_WINDOWS, WINDOW_PRESETS, temporal_workload, working_content
from kyven.minimax_h3.request import WINDOWS as H3_WINDOWS
from kyven_nuke import frame_range
from kyven_nuke import node as host

WINDOW_CHOICES = [*map(str, WINDOW_PRESETS), "Custom"]
CROP_MODES = ["Full Frame", "Auto Crop by Alpha", "Manual ROI"]
H3_WINDOW_CHOICES = list(map(str, H3_WINDOWS))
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
_syncing_crop = set()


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
    if node["kyven_kind"].value() == "minimax_inpaint":
        return
    custom = node["temporal_window"].value() == "Custom"
    node["custom_temporal_window"].setVisible(custom)
    if custom:
        value = window_frames(node)
        if node["custom_temporal_window"].value() != value and not node["custom_temporal_window"].isAnimated():
            node["custom_temporal_window"].setValue(value)


def update_workload(node):
    info = node.knob("ltx_frame_workload")
    if info is None:
        return
    try:
        first, last = frame_range.resolve(host._nuke(), node)
        count = last - first + 1
        hold = int(node["frame_hold"].value().removeprefix("×"))
        overlap = int(node["temporal_overlap"].value().rstrip("%"))
        plan = temporal_workload(count, hold, window_frames(node), overlap)
        padding = f" + {plan.padded_frames - plan.held_frames} padding" if plan.padded_frames != plan.held_frames else ""
        unit = "window" if plan.windows == 1 else "windows"
        text = (f"{count:,} input → {plan.held_frames:,} after hold{padding}<br>"
                f"{plan.windows:,} {unit} × {plan.frames_per_window} = <b>{plan.frames_per_step:,} frames per step</b>")
    except ValueError as exc:
        text = str(exc)
    if info.value() != text:
        info.setValue(text)


def _mask_bounds(nuke, node, first, last, width, height):
    if last < first or last - first >= 100000:
        raise ValueError("Choose a range of 1 to 100000 frames.")
    guide = node.node("Source")
    if node.input(1) is not None:
        guide = node.node("LTXMaskOnSource") or node.node("CleanExternalMask")
    if node.knob("invert_mask") is not None:
        from kyven_nuke.ltx_clean_plate_node import mask_guide
        guide = mask_guide(node)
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


def crop_mode(node):
    if "ltx_crop_mode" in node.knobs():
        return node["ltx_crop_mode"].value()
    if node["kyven_kind"].value() == "ltx_clean_plate":
        return node["clean_crop_mode"].value()
    return CROP_MODES[int(bool(node["crop_to_alpha"].value()))]


def padding_knob(node):
    return node["clean_crop_padding" if node["kyven_kind"].value() == "ltx_clean_plate" else "context_padding"]


def update_crop(node, key):
    mode = node.knob("ltx_crop_mode")
    if mode is None or node in _syncing_crop:
        return
    clean = node["kyven_kind"].value() == "ltx_clean_plate"
    legacy = node["clean_crop_mode" if clean else "crop_to_alpha"]
    _syncing_crop.add(node)
    try:
        if key == legacy.name() and not mode.isAnimated():
            selected = legacy.value() if clean else CROP_MODES[int(bool(legacy.value()))]
            if selected != mode.value():
                mode.setValue(selected)
        elif key == mode.name() and not legacy.isAnimated():
            selected = mode.value() if clean else mode.value() == "Auto Crop by Alpha"
            if legacy.value() != selected:
                legacy.setValue(selected)
        manual = mode.value() == "Manual ROI"
        box = node["clean_roi"]
        if manual and box.getFlag(_NEVER_DRAW_HANDLES):
            box.clearFlag(_NEVER_DRAW_HANDLES)
        elif not manual and not box.getFlag(_NEVER_DRAW_HANDLES):
            box.setFlag(_NEVER_DRAW_HANDLES)
        if box.visible() != manual:
            box.setVisible(manual)
        padding = padding_knob(node)
        cropped = mode.value() != "Full Frame"
        if padding.visible() != cropped:
            padding.setVisible(cropped)
        if padding.enabled() != cropped:
            padding.setEnabled(cropped)
        source = node.input(0)
        if manual and source is not None and not any(box.value()):
            box.setValue([0, 0, source.width(), source.height()])
    finally:
        _syncing_crop.discard(node)


def _ensure_crop_menu(nuke, node):
    clean = node["kyven_kind"].value() == "ltx_clean_plate"
    legacy = node["clean_crop_mode" if clean else "crop_to_alpha"]
    if node.knob("clean_roi") is None:
        box = nuke.BBox_Knob("clean_roi", "Manual ROI")
        box.setFlag(nuke.NO_ANIMATION)
        node.addKnob(box)
        host._place_knob_after(node, box.name(), "working_size")
    if node.knob("ltx_crop_mode") is None:
        mode = nuke.Enumeration_Knob("ltx_crop_mode", "Crop Mode", CROP_MODES)
        node.addKnob(mode)
        host._place_knob_after(node, mode.name(), "working_size")
        if legacy.isAnimated():
            # Old Clean Plate menus used index 1 for Manual and 2 for Auto.
            mode.setExpression("clean_crop_mode == 1 ? 2 : (clean_crop_mode == 2 ? 1 : 0)"
                               if clean else "crop_to_alpha")
        else:
            mode.setValue(legacy.value() if clean else CROP_MODES[int(bool(legacy.value()))])
    legacy.setVisible(False)
    node["ltx_crop_mode"].setTooltip("Use the whole source, the alpha bounds across the range, or a rectangle drawn in the Viewer.")
    node["clean_roi"].setTooltip("Draw a rectangle in source coordinates. Context Padding expands it before processing.")
    padding_knob(node).setTooltip("Extra source pixels around the selected crop, clipped to the source frame.")
    update_crop(node, "showPanel")
    cb = node["knobChanged"]
    if "import update_crop, changed" not in cb.value():
        cb.setValue(cb.value() + "\nif nuke.thisKnob().name() in "
                    f"('ltx_crop_mode', '{legacy.name()}', 'clean_roi', 'inputChange', 'showPanel'):\n"
                    "    from kyven_nuke.ltx_controls import update_crop, changed\n"
                    "    update_crop(nuke.thisNode(), nuke.thisKnob().name())\n"
                    "    changed(nuke.thisNode(), nuke.thisKnob().name())")


def _preview(nuke, node, width, height, frame, defer_scan):
    global _scanning
    first, last = frame_range.resolve(nuke, node)
    mode = crop_mode(node)
    crop = mode == "Auto Crop by Alpha"
    mask = None
    if crop:
        invert = node.knob("invert_mask")
        signature = (node.input(0), node.input(1), width, height, first, last, bool(invert and invert.value()))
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
    pad = round(padding_knob(node).value()) if mode != "Full Frame" else 0
    bounds = mask.bounds if mask else None
    if mode == "Manual ROI":
        x, y, r, t = node["clean_roi"].value()
        bounds = (max(0, floor(x)), max(0, floor(y)), min(width, ceil(r)), min(height, ceil(t)))
        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            return None, "<br>Draw a Manual ROI inside the source frame."
    box = _padded(bounds, width, height, pad)
    size = box[2]-box[0], box[3]-box[1]
    detail = ""
    if mask and first <= frame <= last and first != last:
        single = _padded(mask.frames[frame-first], width, height, pad)
        current_size = single[2]-single[0], single[3]-single[1]
        if current_size != size:
            detail += f"<br>This frame’s crop &nbsp; {current_size[0]} × {current_size[1]} px"
    scope = ("Manual ROI" if mode == "Manual ROI" else "Full frame" if mode == "Full Frame"
             else (f"Range crop {first}–{last}" if first != last else f"Crop {first}"))
    detail += f"<br>{scope} &nbsp; {size[0]} × {size[1]} px"
    if mask and mask.bounds is None and node["kyven_kind"].value() == "minimax_inpaint":
        detail += " &nbsp; · &nbsp; Empty mask, no edit"
    else:
        selected = node["working_size"].value()
        working = size if selected == "Native" else working_content(size, int(selected))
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
        mode = node.knob("ltx_crop_mode")
        if mode is not None and mode.isAnimated():
            update_crop(node, "frame")
        update_workload(node)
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
    if key in {"temporal_window", "custom_temporal_window"}:
        update_window(node)
        return
    if key in {"show_area", "inputChange", "ltx_crop_mode", "crop_to_alpha", "invert_mask"}:
        _areas.pop(node, None)
    if key == "show_area" and not node[key].value():
        _rectangle(node, None)
        _scheduled.discard(node)
    if not node["show_area"].value() or host._nuke().GUI:
        refresh(node, defer_scan=True)


def ensure(node):
    nuke = host._nuke()
    kind = node["kyven_kind"].value()
    full_plate = kind == "ltx_clean_plate"
    minimax = kind == "minimax_inpaint"
    size_help = ("Native keeps the original pixel grid.<br>"
                 "Choose a smaller working size to reduce GPU memory use.") if full_plate else SIZE_HELP
    window = node["temporal_window"]
    choices = H3_WINDOW_CHOICES if minimax else WINDOW_CHOICES
    if list(window.values()) != choices:
        window.setValues(choices)
    window.setTooltip("Start with 22 frames on an 8 GB GPU. Longer windows use more memory." if minimax else WINDOW_TIP)
    if not minimax and node.knob("custom_temporal_window") is None:
        knob = nuke.Int_Knob("custom_temporal_window", "Custom Window (frames)")
        knob.setValue(105)
        knob.setTooltip("Enter a frame count. Nuke uses the nearest valid window from 9 to 993.")
        node.addKnob(knob)
        host._place_knob_after(node, knob.name(), "temporal_window")
    update_window(node)
    if kind == "ltx_alpha":
        if node.knob("ltx_frame_workload") is None:
            info = nuke.Text_Knob("ltx_frame_workload", "Frame workload", "")
            info.setFlag(_NO_UNDO | _NO_RERENDER | nuke.DO_NOT_WRITE)
            info.setTooltip("Process Frame Range: RGB-equivalent frames across all sampler windows in one "
                            "denoising step, including overlap and end padding. One alpha is saved per input frame.")
            node.addKnob(info)
            host._place_knob_after(node, info.name(), "kyven_status")
        update_workload(node)
    if node.knob("ltx_size_help") is None:
        node.addKnob(nuke.Text_Knob("ltx_size_help", "", size_help))
        host._place_knob_after(node, "ltx_size_help", "working_size")
    elif node["ltx_size_help"].value() != size_help:
        node["ltx_size_help"].setValue(size_help)
    node["working_size"].setTooltip(size_help.replace("<br>", " "))
    if node.knob("show_area") is None:
        knob = nuke.Boolean_Knob("show_area", "Show Area")
        knob.setFlag(nuke.NO_ANIMATION | _NO_RERENDER)
        knob.setTooltip(AREA_TIP)
        node.addKnob(knob)
        host._place_knob_after(node, "show_area", "working_size" if full_plate else "crop_to_alpha")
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
    if not full_plate:
        node["crop_to_alpha"].setFlag(nuke.STARTLINE)
    if not minimax:
        from .ltx_alpha_node import LTX_TASKS, manager_control
        if "new_cache_version" not in node.knobs() or "previous_cache_location" in node.knobs():
            host._ensure_cache_version_control(node)
        manager_control(node, LTX_TASKS[kind][1])
        if kind != "ltx_alpha" and node.knob("create_plate_read") is None:
            node.addKnob(nuke.PyScript_Knob("create_plate_read", "Create Result Read",
                         "__import__('kyven_nuke.ltx_clean_plate_node', fromlist=['create_plate_read']).create_plate_read()"))
            host._place_knob_after(node, "create_plate_read", "process_range")
        read = node["create_read" if kind == "ltx_alpha" else "create_plate_read"]
        read.setLabel("Create Result Read")
        read.setTooltip("Create a Nuke Read for the cached result at its source frame numbers.")
        node["output_mode"].setTooltip("Choose the result to display or switch to Source to compare with the input.")
        _ensure_crop_menu(nuke, node)
        node["show_area"].setTooltip("Preview the processing rectangle for the selected range. Keep the panel open and Viewer overlays on (Q).")
        node["temporal_overlap"].setTooltip("Minimum overlap between temporal windows. 25% can use fewer windows on long shots.")
        node["seed"].setTooltip("Random seed used for generation. Reuse it to repeat the same settings.")
        node["ltx_model_manager"].setTooltip("Open Model Manager for this node’s LTX adapter.")
        from .tooltips import COMMON
        for key in ("process_frame", "process_range", "cancel", "cache_root", "range_first",
                    "range_last", "kyven_status", "start_server_control", "stop_server_control"):
            node[key].setTooltip(COMMON[key])
        from .panel_layout import apply
        apply(node)
    else:
        node["cache_frames"].setTooltip("Save missing input frames for the selected range. Ready frames are reused.")
        node["refresh_frames"].setTooltip("Save the selected range again after you edit the source.")
    callback = node["knobChanged"]
    if kind == "ltx_alpha" and "from kyven_nuke.ltx_controls import update_workload" not in callback.value():
        callback.setValue(callback.value() + "\nif nuke.thisKnob().name() in "
                          "('range_mode','range_first','range_last','frame_hold','temporal_overlap','temporal_window',"
                          "'custom_temporal_window','inputChange','showPanel'):\n"
                          "    from kyven_nuke.ltx_controls import update_workload\n"
                          "    update_workload(nuke.thisNode())")
    if "from kyven_nuke.ltx_controls import changed\n" not in callback.value():
        callback.setValue(callback.value() + "\nif nuke.thisKnob().name() in "
                          "('show_area','crop_to_alpha','invert_mask','inputChange','showPanel','context_padding','working_size',"
                          "'range_mode','range_first','range_last','temporal_window','custom_temporal_window'):\n"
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
