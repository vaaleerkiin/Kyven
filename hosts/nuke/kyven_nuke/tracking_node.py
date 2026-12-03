"""Nuke front end and native comp exports for the Kyven trackers."""
from __future__ import annotations

import base64
import cmath
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import nuke

from kyven import input_index
from kyven.atomic_io import replace_with_retry
from kyven_nuke import frame_range

from . import config, input_cache
from .branding import add_node_branding, compact_header
from .color_management import set_data_io, set_interchange_color_io
from .knob_tools import suspend_callbacks
from .node import _add_section, _ensure_artist_cache_fields
from .runtime import _server_environment

POINT_LIMIT = 32
# DD::Image::Knob::NEVER_DRAW_HANDLES is only exposed by the NDK.
NEVER_DRAW_HANDLES = 0x0000002000000000
HANDLES_ANYWAY = 0x00400000


def _button(node, name, label, action, *, new_row=False, tooltip=None):
    command = ("from kyven_nuke import tracking_node; "
               f"tracking_node.invoke(nuke.thisNode(), {action!r})")
    button = nuke.PyScript_Knob(name, label, command)
    if new_row:
        button.setFlag(nuke.STARTLINE)
    else:
        button.clearFlag(nuke.STARTLINE)
    if tooltip:
        button.setTooltip(tooltip)
    node.addKnob(button)


def _section(node, name, title):
    _add_section(nuke, node, name, title)


def _tracker_help_rows(planar):
    return (
        ("process_resolution", "resolution_help",
         "Auto uses the model default. Higher resolutions take longer." if planar else
         "Resolution sets the AI working size and the crop size for Refine."),
        ("area_shapes" if planar else "point_editor", "placement_help",
         "Draw a closed shape on the reference frame. Connect Occlusion to exclude a moving object." if planar else
         "Drag a point in the Viewer to place it. Drag a box edge to resize its pattern."),
        ("next_correction" if planar else "apply_refine", "correction_help",
         "Edit Surface places corners on the reference frame. On other frames it keys drift corrections." if planar else
         "Select a tracked point, then click Refine Track. Apply Refine switches its correction on or off."),
    )


@suspend_callbacks
def _tracker_help(node):
    from .node import _place_knob_after
    changed = False
    for anchor, name, help_text in _tracker_help_rows(node["planar"].value()):
        if anchor in node.knobs() and not node.knob(name):
            hint = nuke.Text_Knob(name, "", help_text)
            hint.setFlag(nuke.STARTLINE | nuke.ENDLINE)
            node.addKnob(hint)
            _place_knob_after(node, name, anchor)
            changed = True
    tips = {
        "reference": "Frame where you draw the shape or place the reference points.",
        "range_mode": "Global uses the project range. Input uses Source. Custom enables First and Last.",
        "tracking_model": "Choose the point tracking model used by AI Hybrid.",
        "roi_mode": "Limit the reference area used to find features. Manual enables a Viewer box.",
        "cache_frames": "Prepare missing input frames in the current cache version.",
        "load_result": "Restore the saved tracks and corrections from this cache version.",
        "export_result": "Create a native Nuke node from the current tracking result.",
    }
    for name, tip in tips.items():
        if node.knob(name):
            node[name].setTooltip(tip)
    return changed


def _frame_defaults(source):
    first, last = (nuke.root().firstFrame(), nuke.root().lastFrame())
    if source is not None:
        first, last = source.firstFrame(), source.lastFrame()
    return int(first), int(last), int(max(first, min(last, nuke.frame())))


def _set_input_range(node):
    if node.input(0) is None:
        raise ValueError("Connect Source to use its frame range.")
    first, last, ref = _frame_defaults(node.input(0))
    node["first"].setValue(first)
    node["last"].setValue(last)
    if not first <= node["reference"].value() <= last:
        node["reference"].setValue(ref)


def _knob(node, knob, value, *, hidden=False):
    node.addKnob(knob)
    knob.setValue(value)
    if hidden:
        knob.setVisible(False)
    return knob


def _xy(node, name, label, value, *, visible=True):
    knob = nuke.XY_Knob(name, label)
    knob.setFlag(nuke.STARTLINE)
    node.addKnob(knob)
    knob.setValue(value[0], 0)
    knob.setValue(value[1], 1)
    knob.setVisible(visible)
    return knob


def create_point_tracker():
    return _create(False)


def create_planar_tracker():
    return _create(True)


TRACKING_MODELS = {"BootsTAPIR": "causal-bootstapir", "TAPNext++": "tapnextpp-256"}


def ensure_tracking_models(node, *, existing=True):
    if existing and "analyze_forward" in node.knobs() and not node["planar"].value():
        _ensure_refine_button(node)
    legacy = node.knob("refine_crop_size")
    if "process_resolution" not in node.knobs():
        from .node import _place_knob_after
        options = ["Auto", "128", "256", "384", "512"]
        previous = str(int(legacy.value())) if legacy is not None else "Auto"
        knob = _knob(node, nuke.Enumeration_Knob("process_resolution", "Process Resolution", options),
                     previous if previous in options else "Auto")
        knob.setTooltip("Working resolution for Track and Refine. Auto uses the model default. "
                        "Refine follows the point with a square crop of this size in source pixels.")
        _place_knob_after(node, "process_resolution", "method")
    if legacy is not None:
        legacy.setVisible(False)
    if "tracking_model" in node.knobs():
        return
    from .node import _place_knob_after
    from .preferences import default_model_index

    knob = nuke.Enumeration_Knob("tracking_model", "AI Model", list(TRACKING_MODELS))
    node.addKnob(knob)
    knob.setValue(0 if existing else default_model_index("tracking", tuple(TRACKING_MODELS.values())))
    _button(node, "tracking_manager", "Model Manager", "tracking_manager")
    if existing:
        _place_knob_after(node, "tracking_model", "method")
        _place_knob_after(node, "tracking_manager", "tracking_model")


def _ensure_refine_button(node):
    from .node import _place_knob_after
    if "refine_track" not in node.knobs():
        _button(node, "refine_track", "Refine Track", "refine_track", new_row=True,
                tooltip="Refine the active point over its solved range using full-resolution source crops.")
        names = list(node.knobs())
        start = names.index("analyze_forward") + 1
        anchor = "refresh_frames" if names[start:start + 2] == ["cache_frames", "refresh_frames"] else "analyze_forward"
        _place_knob_after(node, "refine_track", anchor)
    if "apply_refine" not in node.knobs():
        _knob(node, nuke.Boolean_Knob("apply_refine", "Apply Refine"), True)
        _place_knob_after(node, "apply_refine", "refine_track")
    node["apply_refine"].setTooltip("Apply the saved refinement for the selected point.")
    anchor = "apply_refine"
    for name, title in (("prev_correction", "Previous Edit"), ("next_correction", "Next Edit")):
        if name not in node.knobs():
            _button(node, name, title, name, new_row=name == "prev_correction",
                    tooltip="Jump to a manual correction on the selected point.")
            _place_knob_after(node, name, anchor)
        anchor = name


def _tracker_title(planar):
    title = "PLANAR TRACKER" if planar else "POINT TRACKER"
    detail = "Planar motion | Editable Roto" if planar else "Point tracks | Subpixel refinement"
    return (f'<font size="5" color="#dce9f2"><b>KYVEN / {title}</b></font><br>'
            f'<font color="#91a3b0">{detail}</font>')


def ensure_tracker_header(node, planar):
    if "kyven_title" in node.knobs():
        return
    node.addKnob(nuke.Text_Knob("kyven_title", "",
        _tracker_title(planar)))
    add_node_branding(node, nuke)
    if "observed" in node.knobs():
        node["observed"].setRange(0, 100)
    if "guide_section" in node.knobs():
        from .node import _section_markup
        node["guide_section"].setValue(_section_markup("REFERENCE SURFACE" if planar else "REFERENCE POINTS"))


EXPORT_ACTIONS = {
    "Tracker": "tracker", "CameraTracker": "camera_tracks", "Match-move Transform": "transform",
    "Stabilize Transform": "inverse", "Match-move CornerPin": "cornerpin",
    "Stabilize CornerPin": "stabilize", "Tracked Roto": "roto",
    "Match-move STMap": "stmap", "Stabilize STMap": "unwarp",
}


def _create(planar, *, existing=None):
    source = existing.input(0) if existing else next(iter(nuke.selectedNodes()), None)
    label = "Planar Tracker" if planar else "Point Tracker"
    node = existing or nuke.nodes.Group()
    if existing is None:
        node.setName("KyvenPlanarTracker" if planar else "KyvenPointTracker", uncollide=True)
    node["tile_color"].setValue(0x26374BFF)
    node.addKnob(nuke.Tab_Knob("kyven", "Kyven " + label))
    ensure_tracker_header(node, planar)
    _knob(node, nuke.Boolean_Knob("planar", ""), planar, hidden=True)
    _knob(node, nuke.String_Knob("kyven_kind", ""), "tracking", hidden=True)
    _knob(node, nuke.String_Knob("solution", ""), "", hidden=True)
    _knob(node, nuke.String_Knob("corrections", ""), "", hidden=True)
    _knob(node, nuke.Int_Knob("point_count", ""), 4 if planar else 1, hidden=True)
    _section(node, "model_section", "MODEL AND PERFORMANCE")
    node.addKnob(nuke.Enumeration_Knob("method", "Method", ["Classical", "AI Hybrid"]))
    if planar:
        _knob(node, nuke.Enumeration_Knob("planar_motion", "Motion Model",
              ["Perspective", "Affine", "Similarity", "Translation"]), "Perspective").setTooltip(
                  "Translation tracks position. Similarity adds rotation and uniform scale. "
                  "Affine adds shear and independent scale. Perspective allows a full corner pin.")
    ensure_tracking_models(node, existing=False)
    node["method"].setTooltip("AI Hybrid uses local image tracking and BootsTAPIR on CUDA "
                             "to help recover difficult points. Classical runs on CPU and "
                             "is faster for a quick pass on clear, textured features.")

    _section(node, "guide_section", "REFERENCE SURFACE" if planar else "REFERENCE POINTS")
    first, last, ref = _frame_defaults(source)
    _knob(node, nuke.Int_Knob("reference", "Reference Frame"), ref)
    _button(node, "set_reference", "Set to Current", "reference")
    _button(node, "go_reference", "Go to Reference", "go_reference")
    if planar:
        _knob(node, nuke.Boolean_Knob("auto_fit_mask", "Auto-fit Surface"), True).setFlag(nuke.STARTLINE)
        node["auto_fit_mask"].setTooltip(
            "Place the four surface corners around the reference matte at each solve. Edit Corners switches to manual placement.")
        _button(node, "edit_guide", "Edit Corners", "edit_guide", new_row=True,
                tooltip="Drag the four CornerPin handles on the reference frame.")
        _button(node, "fit_surface", "Fit to Mask", "fit_surface",
                tooltip="Fit the four reference corners to the drawn mask, or to the ROI when no mask is present.")
    if planar:
        link = nuke.Link_Knob("area_shapes", "Track Area")
        node.addKnob(link)
        link.setFlag(HANDLES_ANYWAY)
    else:
        _button(node, "create_area", "Track Area Roto", "area_roto", new_row=True)
        _button(node, "create_occlusion", "Occlusion Roto", "occlusion_roto")
    if not planar:
        _button(node, "seed_area", "Find Points in ROI / Matte", "seed", new_row=True)
        node.addKnob(nuke.Link_Knob("guide_table", "Reference Points"))
        node.knobs()["guide_table"].setVisible(False)
        node.addKnob(nuke.PyCustom_Knob(
            "point_editor", "", "__import__('kyven_nuke.tracking_points', "
            "fromlist=['PointEditor']).PointEditor()"))
        node["point_editor"].setFlag(nuke.STARTLINE | nuke.ENDLINE)
        _xy(node, "viewer_handle", "Point Position", (0, 0), visible=False)
        node.addKnob(nuke.BBox_Knob("viewer_pattern", "Pattern"))
        node["viewer_pattern"].setTooltip("Drag the box to move the point, or its edges to resize.")
        node["viewer_pattern"].setFlag(nuke.KNOB_CHANGED_ALWAYS)
        _knob(node, nuke.BBox_Knob("viewer_search", "Search"), [0, 0, 0, 0], hidden=True)
        _knob(node, nuke.String_Knob("point_windows", ""), "", hidden=True)
        _knob(node, nuke.Int_Knob("active_point", ""), 0, hidden=True)
        _xy(node, "overlay_center", "", (0, 0), visible=False)
        _xy(node, "overlay_pattern", "", (21, 21), visible=False)
        _xy(node, "overlay_search", "", (129, 129), visible=False)
        _knob(node, nuke.Boolean_Knob("overlay_ready", ""), False, hidden=True)
        _knob(node, nuke.Enumeration_Knob("viewer_output", "Output",
                 ["Source", "Point Overlay"]), "Source").setTooltip(
                     "Point Overlay shows every point. Source is the clean render output.")
        _button(node, "show_point_preview", "Show in Viewer", "point_preview")
    editor = node.knobs()["area_shapes" if planar else "point_editor"]
    editor.setTooltip("Draw a closed shape in the Viewer on the reference frame, then track in either direction."
                      if planar else "Drag the center to place a point or its edge to resize. Q toggles Viewer overlays.")
    _knob(node, nuke.Enumeration_Knob("roi_mode", "ROI", ["Full Frame", "Manual"]),
          "Full Frame")
    roi = nuke.BBox_Knob("processing_roi", "Reference ROI")
    roi.setTooltip("Limit reference features and automatic point placement. "
                   "Tracks can move beyond this box after the reference frame.")
    node.addKnob(roi)
    _button(node, "reset_roi", "Fit ROI to Source", "reset_roi")

    _section(node, "range_section", "TRACKING")
    frame_range.add(nuke, node)
    for name, title, frame in (("first", "First", first), ("last", "Last", last)):
        knob = _knob(node, nuke.Int_Knob(name, title), frame)
        if name == "last":
            knob.clearFlag(nuke.STARTLINE)
    frame_range.update(node)
    _button(node, "analyze_back", "← Backward", "backward", new_row=True)
    _button(node, "analyze", "↔ Both Directions", "analyze")
    _button(node, "analyze_forward", "Forward →", "forward")
    _button(node, "cache_frames", "Cache Frames", "cache", new_row=True)
    _button(node, "refresh_frames", "Refresh Frames", "refresh",
            tooltip="Regenerate cached inputs after changing the upstream comp or tracking mattes.")
    if not planar:
        _ensure_refine_button(node)

    if planar:
        _section(node, "shape_editor_section", "SURFACE CORRECTIONS")
        _knob(node, nuke.Boolean_Knob("apply_surface_adjust", "Apply Corrections"), True).setFlag(nuke.STARTLINE)
        _button(node, "adjust_surface", "Edit Surface", "adjust_surface", new_row=True,
                tooltip="Drag a corner in the Viewer. On the reference frame this places the surface for the whole shot. On other frames it keys a drift correction.")
        _button(node, "commit_surface", "Key Correction", "key")
        _button(node, "unkey_surface", "Remove Correction", "unkey")
        _button(node, "prev_correction", "Previous Edit", "prev_correction", new_row=True)
        _button(node, "next_correction", "Next Edit", "next_correction")
        for index in range(4):
            _xy(node, f"seed{index}", f"Corner {index + 1}", (0., 0.), visible=False)
        for index in range(4):
            _xy(node, f"track{index}", f"Adjust {index + 1}", (0., 0.), visible=False)

    _section(node, "native_section", "EXPORT")
    formats = ["Tracker", "Match-move Transform", "Stabilize Transform"]
    if planar:
        formats += ["Match-move CornerPin", "Stabilize CornerPin", "Tracked Roto",
                    "Match-move STMap", "Stabilize STMap"]
    else:
        formats.append("CameraTracker")
    node.addKnob(nuke.Enumeration_Knob("export_type", "Create", formats))
    if planar:
        node["export_type"].setValue("Tracked Roto")
        node["export_type"].setTooltip("Tracked Roto copies your editable reference shapes and applies the solved plane.")
    _button(node, "export_result", "Create Node", "export")
    _button(node, "review_result", "Review Track in Viewer", "review", new_row=True,
            tooltip=("Create a native Tracker with measured and predicted trajectories." if planar
                     else "Show this point tracker and its live tracking handles in the Viewer."))

    _section(node, "cache_section", "CACHE")
    _ensure_artist_cache_fields(node, name_field="track_name", name_label="Track Name",
                                name_default=node.name())
    _button(node, "new_cache_version", "New Cache Version", "new_version")
    _button(node, "load_result", "Load Tracked Result", "load", new_row=True)

    _section(node, "status_section", "STATUS")
    _knob(node, nuke.String_Knob("status", "Status"), "Ready").setFlag(nuke.READ_ONLY)
    observed = _knob(node, nuke.Double_Knob("observed", "Measured (%)"), 0.)
    observed.setRange(0, 100)
    observed.setEnabled(False)
    observed.setTooltip("Percentage of solved positions supported by the image on this frame.")

    if not planar:
        _add_point_boxes(node)
    node.addKnob(nuke.Tab_Knob("advanced", "Advanced"))
    _section(node, "feature_section", "FEATURE SETTINGS")
    if planar:
        _knob(node, nuke.Int_Knob("feature_count", "Points in Region"), 120)
    else:
        _knob(node, nuke.Int_Knob("max_auto_points", "Points to Find"), 16)
        _button(node, "edit_guide", "Open Native Tracker", "edit_guide",
                tooltip="Optional native editing of per-point pattern and search boxes.")
    _knob(node, nuke.Int_Knob("pattern_size", "Pattern Size (px)"), 21).setTooltip(
        "Default pattern width. A native Tracker guide can override it per point.")
    if not planar:
        _knob(node, nuke.Int_Knob("search_size", "Search Size (px)"), 129).setTooltip(
            "Default classical search window. Use a larger window for quick moves.")
    _knob(node, nuke.Int_Knob("coast", "Continue When Hidden"), 5)
    checkpoint = config.models_dir() / "tapir" / "causal_bootstapir_checkpoint.pt"
    _knob(node, nuke.File_Knob("checkpoint", "BootsTAPIR Weights"), checkpoint.as_posix())
    installed = checkpoint if node["tracking_model"].value() == "BootsTAPIR" else checkpoint.with_name("tapnextpp_ckpt.pt")
    node["method"].setValue("AI Hybrid" if installed.is_file() else "Classical")
    if planar:
        _knob(node, nuke.File_Knob("map_cache", "STMap Folder Override"), "")
    if not planar:
        for index in range(POINT_LIMIT):
            _xy(node, f"seed{index}", f"Point {index + 1}", (0., 0.), visible=False)
        _section(node, "adjust_section", "ADJUST SOLVED TRACK")
        _button(node, "key_correction", "Key Correction", "key", new_row=True)
        _button(node, "clear_correction", "Remove Key", "unkey")
        for index in range(POINT_LIMIT):
            _xy(node, f"track{index}", f"Track {index + 1}", (0., 0.), visible=False)
    for action in formats:
        key = EXPORT_ACTIONS[action]
        if key in {"tracker", "camera_tracks", "roto", "cornerpin", "stabilize", "stmap", "unwarp"}:
            knob_name = "export_" + ("camera_tracks" if key == "camera_tracks" else key)
            _button(node, knob_name, action, key)
            node[knob_name].setVisible(False)
    if existing is None:
        with node:
            plate = nuke.nodes.Input(name="Source", number=0)
            for index, name in enumerate(("Occlusion",) if planar else ("Occlusion", "TrackArea"), 1):
                nuke.nodes.Input(name=name, number=index)
            nuke.nodes.Output(inputs=[plate])
    _ensure_cache_writers(node)
    if planar:
        _ensure_planar_area(node)
        node.knobs()["area_shapes"].makeLink("PlanarAreaRoto", "curves")
        # Foundry defines flag 2 on Tab_Knob as TOOLBAR_GROUP (left by default).
        toolbar = nuke.Tab_Knob("surface_toolbar", "Planar Tracker", nuke.TABBEGINGROUP)
        toolbar.setFlag(2)
        node.addKnob(toolbar)
        tools = nuke.Link_Knob("surface_draw_tools", "")
        node.addKnob(tools)
        tools.makeLink("PlanarAreaRoto", "toolbox")
        node.addKnob(nuke.Tab_Knob("surface_toolbar_end", "", nuke.TABENDGROUP))
        # Nuke omits this Tab_Knob type-specific flag when serializing user knobs.
        restore_toolbar = "nuke.thisNode().knobs()['surface_toolbar'].setFlag(2)"
        if restore_toolbar not in node["onCreate"].value():
            node["onCreate"].setValue((node["onCreate"].value() + "\n" + restore_toolbar).strip())
    if not planar:
        _ensure_point_overlay(node)
        _use_pattern_handle(node)
    _tracker_help(node)
    node["knobChanged"].setValue(
        "from kyven_nuke import tracking_node; "
        "tracking_node.update_controls(nuke.thisNode(), nuke.thisKnob())")
    if existing is None and source is not None:
        node.setInput(0, source)
        _center(node)
    if source is not None:
        _reset_roi(node)
    update_controls(node)
    if not planar:
        set_preview_point(node, 0)
    if nuke.GUI and existing is None:
        if not planar and source is not None:
            _show_in_viewer(node)
        else:
            nuke.show(node)
    return node


def _user_controls(node):
    knobs = node.allKnobs()
    start = next(index for index, knob in enumerate(knobs) if knob.name() == "kyven")
    return knobs[start:]


@suspend_callbacks
def _compact_tracking_panel(node):
    """Update saved panel layouts using the existing knobs, including animated controls."""
    knobs = _user_controls(node)
    compact_header(node, nuke)
    changed = False
    for knob in knobs:
        if knob.name().endswith("_section") and knob.Class() == "Text_Knob":
            value = knob.value()
            if value.startswith("<br>"):
                knob.setValue(value[4:])
                changed = True
    help_row = node.knob("guide_help")
    if help_row is not None and help_row.visible():
        editor = node.knobs().get("area_shapes" if node["planar"].value() else "point_editor")
        if editor is not None:
            editor.setTooltip(help_row.value())
            help_row.setVisible(False)
            changed = True
    names = [knob.name() for knob in knobs]
    if "shape_editor_section" in names and "cache_section" in names:
        cache, corrections = names.index("cache_section"), names.index("shape_editor_section")
        if cache < corrections:
            advanced = names.index("advanced")
            for knob in reversed(knobs[cache:]):
                node.removeKnob(knob)
            for knob in knobs[corrections:advanced] + knobs[cache:corrections] + knobs[advanced:]:
                node.addKnob(knob)
            changed = True
    return changed


@suspend_callbacks
def _upgrade_tracker_sections(node):
    """Reorder saved controls without recreating the track handles or Roto links."""
    if node.knob("status_section") or not node.knob("new_cache_version"):
        return False
    from .node import _section_markup

    knobs = _user_controls(node)
    names = [knob.name() for knob in knobs]
    if not {"guide_section", "advanced", "cache_section", "native_section", "status", "observed"} <= set(names):
        return False
    planar = node["planar"].value()
    node["kyven"].setLabel("Kyven Planar Tracker" if planar else "Kyven Point Tracker")
    node["kyven_title"].setValue(_tracker_title(planar))
    if node.knob("auto_fit_mask"):
        node["auto_fit_mask"].setLabel("Auto-fit Surface")
        node["auto_fit_mask"].setFlag(nuke.STARTLINE)
    for name, label in (("analyze_back", "← Backward"), ("analyze", "↔ Both Directions"),
                        ("analyze_forward", "Forward →")):
        node[name].setLabel(label)
    node["new_cache_version"].clearFlag(nuke.STARTLINE)
    by_name = {knob.name(): knob for knob in knobs}
    status = nuke.String_Knob("status", "Status")
    status.setValue(node["status"].value())
    status.setFlag(nuke.READ_ONLY | nuke.STARTLINE)
    by_name.update(status=status, model_section=nuke.Text_Knob("model_section", "", _section_markup("MODEL AND PERFORMANCE")),
                   status_section=nuke.Text_Knob("status_section", "", _section_markup("STATUS")))
    models = [k for k in ("method", "process_resolution", "planar_motion", "tracking_model", "tracking_manager") if k in by_name]
    cache = [k for k in ("cache_section", "cache_root", "track_name", "cache_version", "new_cache_version",
                         "cache_frames", "refresh_frames", "load_result") if k in by_name]
    moved = set(models + cache + ["status", "observed"])
    start = min(names.index(k) for k in moved | {"guide_section"})
    for knob in reversed(knobs[start:]):
        node.removeKnob(knob)
    for name in names[start:]:
        if name == "guide_section":
            for k in ["model_section", *models]:
                node.addKnob(by_name[k])
        if name == "advanced":
            for k in [*cache, "status_section", "status", "observed"]:
                node.addKnob(by_name[k])
        if name not in moved:
            node.addKnob(by_name[name])
    return True


@suspend_callbacks
def _move_cache_buttons_to_tracking(node):
    knobs = _user_controls(node)
    names = [knob.name() for knob in knobs]
    buttons = ("cache_frames", "refresh_frames")
    if not all(name in names for name in ("analyze_forward", *buttons, "load_result")):
        return False
    start = names.index("analyze_forward") + 1
    if tuple(names[start:start + 2]) == buttons:
        return False
    controls = node.knobs()
    tail = knobs[min(start, *(names.index(name) for name in buttons)):]
    ordered = [knob for knob in knobs if knob.name() not in buttons]
    anchor = next(i for i, knob in enumerate(ordered) if knob.name() == "analyze_forward")
    ordered[anchor + 1:anchor + 1] = [controls[name] for name in buttons]
    for knob in reversed(tail):
        node.removeKnob(knob)
    for knob in ordered[len(knobs) - len(tail):]:
        node.addKnob(knob)
    node["load_result"].setFlag(nuke.STARTLINE)
    return True


def upgrade_tracking_ui(node):
    if "planar" not in node.knobs():
        return False
    header_missing = "kyven_title" not in node.knobs() or "tracking_model" not in node.knobs()
    ensure_tracker_header(node, node["planar"].value())
    compacted = _compact_tracking_panel(node)
    ensure_tracking_models(node)
    compacted = _upgrade_tracker_sections(node) or compacted
    compacted = _move_cache_buttons_to_tracking(node) or compacted
    compacted = _tracker_help(node) or compacted
    upgraded_range = "range_mode" not in node.knobs()
    frame_range.upgrade(nuke, node)
    if all(node.knob(k) is not None for k in ("viewer_search", "viewer_pattern", "viewer_handle")):
        return upgrade_point_handle(node) or upgraded_range or header_missing or compacted
    if node["planar"].value() and ("fit_surface" in node.knobs()
                                   and "surface_toolbar" in node.knobs() and "auto_fit_mask" in node.knobs() and "planar_motion" in node.knobs() and node.node("KyvenTrackSourceWrite") is not None):
        if "next_correction" not in node.knobs():
            from .node import _place_knob_after
            for name, label, after in (("prev_correction", "Previous Edit", "unkey_surface"),
                                       ("next_correction", "Next Edit", "prev_correction")):
                _button(node, name, label, name, new_row=name == "prev_correction")
                _place_knob_after(node, name, after)
            node["adjust_surface"].setLabel("Finish Editing" if node["track0"].visible() else "Edit Surface")
            return True
        return upgraded_range or header_missing or compacted
    with parent_graph(node):
        controls = _user_controls(node)
        settings = {knob.name(): knob.toScript() for knob in controls
                    if knob.Class() not in {"Tab_Knob", "Text_Knob", "PyScript_Knob",
                                            "Link_Knob", "PyCustom_Knob", "Table_Knob"}}
        planar = node["planar"].value()
        node["knobChanged"].setValue("")
        for knob in reversed(controls):
            node.removeKnob(knob)
        _create(planar, existing=node)
        for name, value in settings.items():
            if name in node.knobs():
                node[name].fromScript(value)
        result = _read_state(node, "solution", None)
        if result is not None:
            _publish_curves(node, result)
        elif not planar:
            set_preview_point(node, node["active_point"].value())
        update_controls(node)
        frame_range.update(node)
        node["status"].setValue("Controls upgraded. Existing tracks and connections retained.")
        if nuke.GUI:
            nuke.show(node)
    return True


def upgrade_selected_tracking_ui():
    selected = list(nuke.selectedNodes())
    changed = False
    for node in selected:
        changed = upgrade_tracking_ui(node) or changed
    if not changed and nuke.GUI:
        nuke.message("Select a previous Kyven Point Tracker or Planar Tracker.")


def _center(node):
    if node.input(0) is None:
        return
    fmt = node.input(0).format()
    width, height = fmt.width(), fmt.height()
    if node["planar"].value():
        points = [(width * .3, height * .3), (width * .7, height * .3),
                  (width * .7, height * .7), (width * .3, height * .7)]
    else:
        points = [(width * .5, height * .5)]
    for index, point in enumerate(points):
        node[f"seed{index}"].setValue(point[0], 0)
        node[f"seed{index}"].setValue(point[1], 1)


def fit_surface(node):
    source = node.input(0)
    if source is None:
        raise ValueError("Connect Source before fitting the surface.")
    ref = int(node["reference"].value())
    height, width = source.format().height(), source.format().width()
    roi = _reference_roi(node, ref)
    x, y, r, t = ((roi[0], height - roi[3], roi[2], height - roi[1])
                  if roi else (0, 0, width, height))
    margin_x, margin_y = (r - x) * .16, (t - y) * .16
    corners = [[x + margin_x, y + margin_y], [r - margin_x, y + margin_y],
               [r - margin_x, t - margin_y], [x + margin_x, t - margin_y]]
    if _track_input(node, 2) is not None and node.node("AreaMatte") is not None:
        with tempfile.TemporaryDirectory(prefix="kyven-surface-") as tmp:
            folder = Path(tmp)
            path = folder / "mask.png"
            with node:
                writer = nuke.nodes.Write(inputs=[node.node("AreaMatte")], file=path.as_posix(),
                                          file_type="png", channels="rgb", raw=True)
                try:
                    nuke.execute(writer, ref, ref)
                finally:
                    nuke.delete(writer)
            result = _worker({"fit_mask": str(path), "frames": [ref]}, folder,
                             nuke.ProgressTask("Fit Surface to Mask"), 0)
            corners = result["corners"]
        _validate_surface(corners)
    guide = _guide(node)
    for index, point in enumerate(corners):
        knob = guide[f"to{index + 1}"] if guide is not None and guide.Class() == "CornerPin2D" else (
            node[f"seed{index}"])
        for channel, coordinate in enumerate(point):
            if knob.isAnimated(channel):
                knob.setValueAt(coordinate, ref, channel)
            else:
                knob.setValue(coordinate, channel)
    node["status"].setValue("Surface fitted. Drag the corners in the Viewer, then Track Range.")


def _validate_surface(corners):
    if len(corners) != 4 or any(not math.isfinite(value) for point in corners for value in point):
        raise ValueError("Set four valid reference corners. Use Fit Surface to start.")
    corners = [complex(*point) for point in corners]
    edges = [corners[(i + 1) % 4] - point for i, point in enumerate(corners)]
    turns = [(edge.conjugate() * edges[(i + 1) % 4]).imag for i, edge in enumerate(edges)]
    area = abs(sum((point.conjugate() * corners[(i + 1) % 4]).imag
                   for i, point in enumerate(corners))) / 2
    if area < 64 or not (min(turns) > 0 or max(turns) < 0):
        raise ValueError("Surface corners cross, overlap, or enclose too little area. "
                         "Use Fit Surface, then drag the four corners around the insert in order.")


def _add_point(node, step):
    count = int(node["point_count"].value())
    updated = max(1, min(POINT_LIMIT, count + step))
    if updated != count:
        index = max(count, updated) - 1
        knob = node[f"seed{index}"]
        knob.setVisible(step > 0)
        if step > 0:
            previous = node[f"seed{index - 1}"]
            knob.setValue(previous.value(0) + 35., 0)
            knob.setValue(previous.value(1) + 20., 1)
        node["point_count"].setValue(updated)


def _worker(request, folder, progress, first_progress):
    executable = config.python_executable()
    if not executable.is_file():
        raise RuntimeError(f"Kyven Python was not found at {executable}")
    input_path, output_path = folder / "request.json", folder / "result.json"
    input_path.write_text(json.dumps(request), encoding="utf-8")
    env = _server_environment(executable_dir=executable.parent)
    env["PYTHONPATH"] = str(config.root() / "src")
    log_path = folder / "worker.txt"
    frames = request["frames"]
    total = len(frames)
    context = f"{frames[0]}–{frames[-1]}"
    if "coast" in request:
        method = "AI Hybrid" if request.get("checkpoint") else "Classical"
        context = f"{method} | {context} | ref {request['reference']}"
    progress.setMessage(f"Starting worker | {context}")
    completed = 0
    with log_path.open("wb") as log:
        process = subprocess.Popen(
            [str(executable), "-X", "faulthandler", "-m", "kyven.tracking.worker",
             str(input_path), str(output_path)],
            cwd=str(config.root()), env=env, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            with log_path.open("rb") as reader:
                pending = b""
                while True:
                    finished = process.poll() is not None
                    _check_cancel(progress)
                    *lines, pending = (pending + reader.read()).split(b"\n")
                    for raw in lines:
                        line = raw.decode("utf-8", errors="replace").strip()
                        if line.startswith("Frame "):
                            completed += 1
                            progress.setMessage(f"{line} | {completed}/{total} frames\n{context}")
                        elif line.startswith("Stage "):
                            progress.setMessage(f"{line[6:]} | {completed}/{total} frames\n{context}")
                    progress.setProgress(min(99, int(first_progress + (99 - first_progress) * completed / total)))
                    if finished:
                        break
                    time.sleep(.1)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    if process.returncode:
        log = log_path.read_text(encoding="utf-8", errors="replace")
        if log.strip():
            nuke.tprint(log.rstrip())
        details = log.strip().splitlines()[-1] if log.strip() else f"exit code {process.returncode}"
        if details.startswith("ValueError: "):
            raise ValueError(details.removeprefix("ValueError: "))
        raise RuntimeError(f"Tracking worker failed: {details}")
    return json.loads(output_path.read_text(encoding="utf-8"))


class Cancelled(Exception):
    pass


def _check_cancel(progress):
    if progress.isCancelled():
        raise Cancelled


CACHE_WRITERS = (
    (0, "source", "KyvenTrackSourceWrite"),
    (1, "occlusion", "KyvenTrackOcclusionWrite"),
    (2, "region", "KyvenTrackAreaWrite"),
)


def _ensure_cache_writers(node):
    with node:
        for index, role, name in CACHE_WRITERS:
            if node.node(name) is not None:
                continue
            source = node.node(("Source", "Occlusion", "TrackArea")[index])
            if source is None:
                continue
            if index:
                source = nuke.nodes.Expression(name=f"Kyven{role.title()}Alpha", inputs=[source],
                                               expr0="a", expr1="a", expr2="a")
            writer = nuke.nodes.Write(name=name, inputs=[source], file_type="png", channels="rgb")
            writer.setXYpos(170 + index * 160, 180)


def _hide_roto_transform_handles(area):
    # These Roto transforms each supply a separate origin widget in the Viewer.
    for name in ("transform", "toolbar_source_transform_", "source_transform_"):
        area[name].setFlag(NEVER_DRAW_HANDLES)


def _ensure_planar_area(node):
    with node:
        plate = node.node("Source")
        area = node.node("PlanarAreaRoto") or nuke.nodes.Roto(name="PlanarAreaRoto")
        area.setInput(0, plate)
        area["output"].setValue("alpha")
        area["replace"].setValue(True)
        area["premultiply"].setValue("none")
        area["cliptype"].setValue("bbox")
        area["toolbar_hide_transform_type"].setValue(True)
        _hide_roto_transform_handles(area)
        restore_handles = ("from kyven_nuke.tracking_node import _hide_roto_transform_handles\n"
                           "_hide_roto_transform_handles(nuke.thisNode())")
        if restore_handles not in area["onCreate"].value():
            area["onCreate"].setValue((area["onCreate"].value() + "\n" + restore_handles).strip())
        if not area.knob("baked_shape_hash"):
            for name in ("baked_shape_hash", "source_shape_hash"):
                _knob(area, nuke.String_Knob(name), "", hidden=True)
        matte = node.node("AreaMatte") or nuke.nodes.Expression(
            name="AreaMatte", inputs=[area], expr0="a", expr1="a", expr2="a", expr3="a")
        if not node.node("KyvenTrackAreaWrite"):
            nuke.nodes.Write(name="KyvenTrackAreaWrite", inputs=[matte], file_type="png", channels="rgb")
        source = node.node("SourceWithRotoHandles") or nuke.nodes.Copy(
            name="SourceWithRotoHandles", inputs=[plate, area])
        source["channels"].setValue("rgb")
        source["bbox"].setValue("B")
        next(child for child in node.nodes() if child.Class() == "Output").setInput(0, source)
        # Keep a connected legacy matte or guide working when upgrading an existing shot.
        old_input = node.node("TrackArea")
        if old_input and node.input(2) is None and _guide(node) is None:
            nuke.delete(old_input)
        if node.node("AreaView"):
            node.node("AreaView")["which"].clearAnimated()
            node.node("AreaView")["which"].setValue(0)
        _set_spline_color(area)


def _purple_splines(area):
    import nuke.rotopaint as rp

    curves = area["curves"]
    pending = list(curves.rootLayer)
    changed = False
    while pending:
        item = pending.pop()
        if isinstance(item, rp.Layer):
            pending.extend(item)
            continue
        attrs = item.getAttributes()
        for key, value in zip(("ro", "go", "bo", "ao"), (.65, .34, .95, 1.)):
            if abs(attrs.getValue(nuke.frame(), key) - value) > .001:
                attrs.set(key, value)
                changed = True
    if changed:
        curves.changed()


def _set_spline_color(area):
    area["colorOverlay"].setValue([.65, .34, .95, 1.])
    _purple_splines(area)
    area["knobChanged"].setValue(
        "if nuke.thisKnob().name() == 'curves':\n"
        "    from kyven_nuke.tracking_node import _purple_splines\n"
        "    _purple_splines(nuke.thisNode())")


def _shape_hash(area):
    digest = hashlib.sha256(area["curves"].toScript().encode()).hexdigest()
    if area.knob("baked_shape_hash") and digest == area["baked_shape_hash"].value():
        return area["source_shape_hash"].value()
    return digest


def _bake_live_area_motion(node, result):
    area = node.node("PlanarAreaRoto")
    if area is None or area.knob("baked_shape_hash") is None:
        return
    original = _shape_hash(area)
    curves = area["curves"]
    transform = curves.rootLayer.getTransform()
    inverse = _surface_matrix(node, result["reference"]).inverse()
    for row in range(4):
        for col in range(4):
            transform.getExtraMatrixAnimCurve(row, col).removeAllKeys()
    for frame in result["frames"]:
        matrix = _surface_matrix(node, frame) * inverse
        if frame == result["reference"]:
            matrix.makeIdentity()
        for row in range(4):
            for col in range(4):
                transform.getExtraMatrixAnimCurve(row, col).addKey(frame, matrix[4 * col + row])
    curves.changed()
    area["source_shape_hash"].setValue(original)
    area["baked_shape_hash"].setValue(hashlib.sha256(curves.toScript().encode()).hexdigest())


def _track_input(node, index):
    external = node.input(index)
    if index in (1, 2) and external is None:
        roto = node.node("PlanarAreaRoto" if index == 2 else "PlanarOcclusionRoto")
        if roto is not None and len(roto["curves"].rootLayer):
            return roto
    return external


def _add_point_boxes(node):
    for row in range(POINT_LIMIT):
        box = nuke.BBox_Knob(f"point_box{row}", f"Point {row + 1}")
        node.addKnob(box)
        box.setFlag(HANDLES_ANYWAY | nuke.KNOB_CHANGED_ALWAYS)
        box.setVisible(False)


def _use_pattern_handle(node):
    for name in ("viewer_handle", "viewer_search"):
        node[name].setVisible(False)
        node[name].setFlag(NEVER_DRAW_HANDLES)
    for index in range(POINT_LIMIT):
        for prefix in ("seed", "track"):
            node[f"{prefix}{index}"].setFlag(NEVER_DRAW_HANDLES)
    node["viewer_pattern"].setFlag(NEVER_DRAW_HANDLES | nuke.KNOB_CHANGED_ALWAYS)


@suspend_callbacks
def upgrade_point_handle(node):
    from .viewer_captions import plugin_directory
    if node.knob("viewer_pattern") is None or (
            node.knob(f"point_box{POINT_LIMIT - 1}") is not None
            and node.knob("Point1") is None
            and ("point_caption_link" in node.knobs() or not plugin_directory(nuke))
            and node["viewer_pattern"].getFlag(NEVER_DRAW_HANDLES)):
        return False
    for row in range(POINT_LIMIT):
        for name in (f"Point{row + 1}", f"point_box{row}"):
            knob = node.knob(name)
            if knob is not None:
                node.removeKnob(knob)
    knobs = node.allKnobs()
    tail = knobs[next(i for i, knob in enumerate(knobs) if knob.name() == "advanced"):]
    for knob in reversed(tail):
        node.removeKnob(knob)
    _add_point_boxes(node)
    for knob in tail:
        node.addKnob(knob)
    _use_pattern_handle(node)
    _ensure_point_overlay(node)
    set_preview_point(node, node["active_point"].value())
    return True


def _ensure_point_overlay(node):
    with node:
        plate = node.node("Source")
        overlay = node.node("KyvenPointOverlay")
        if overlay is None:
            center = "parent.overlay_center"
            pattern = "parent.overlay_pattern"
            overlay = nuke.nodes.Expression(name="KyvenPointOverlay", inputs=[plate],
                temp_name0="dx", temp_expr0=f"abs(x-{center}.x)",
                temp_name1="dy", temp_expr1=f"abs(y-{center}.y)",
                temp_name2="patternBox",
                temp_expr2=f"(abs(dx-{pattern}.x/2)<0.6 && dy<={pattern}.y/2) || "
                           f"(abs(dy-{pattern}.y/2)<0.6 && dx<={pattern}.x/2)")
        overlay.setInput(0, plate)
        for channel, original in enumerate("rgb"):
            overlay[f"expr{channel}"].setValue(
                f"patternBox ? ({original}*0.24+0.86*0.76) : {original}")
        switch = node.node("KyvenPointPreview")
        if switch is None:
            switch = nuke.nodes.Switch(name="KyvenPointPreview", inputs=[plate, overlay])
            switch["which"].setExpression("parent.viewer_output && parent.overlay_ready")
            node.node("Output1").setInput(0, switch)
        from .viewer_captions import plugin_directory
        directory = plugin_directory(nuke)
        if directory and node.node("KyvenCaptions") is None:
            nuke.pluginAddPath(directory.as_posix())
            captions = nuke.nodes.KyvenPointCaptions(name="KyvenCaptions", inputs=[])
            captions.setInput(0, None)
            for row in range(POINT_LIMIT):
                anchor = captions[f"anchor{row}"]
                for axis, side in enumerate(("r", "t")):
                    anchor.setExpression(f"parent.point_box{row}.{side}", axis)
        if directory and "point_caption_link" not in node.knobs():
            link = nuke.Link_Knob("point_caption_link", "")
            node.addKnob(link)
            link.makeLink("KyvenCaptions", "captions")
            link.setFlag(HANDLES_ANYWAY)



def _update_point_labels(node, count):
    captions = node.node("KyvenCaptions")
    if captions is not None:
        captions["count"].setValue(count)
        node.knobs()["point_caption_link"].setVisible(node["viewer_output"].value() == "Source")
    preview = node.node("KyvenPointPreview")
    if preview is None:
        return
    with node:
        previous = node.node("KyvenPointOverlay")
        for row in range(count):
            name = f"KyvenPointLabel{row + 1}"
            label = node.node(name)
            if label is None:
                label = nuke.nodes.Text2(name=name, inputs=[previous])
                label["message"].setValue(f"Point {row + 1}")
                label["global_font_scale"].setValue(.12)
                label["opacity"].setValue(.85)
                label["yjustify"].setValue("center")
                box = f"parent.point_box{row}"
                for axis, expr in enumerate((f"{box}.r+4", f"{box}.t-9", f"{box}.r+80", f"{box}.t+9")):
                    label["box"].setExpression(expr, axis)
            previous = label
        if preview.input(1) != previous:
            preview.setInput(1, previous)


@suspend_callbacks
def set_preview_point(node, index, *, refresh_tracks=False):
    index = int(index)
    ref = int(node["reference"].value())
    points, patterns, searches = _reference_points(node, ref)
    node["active_point"].setValue(index)
    node["overlay_ready"].setValue(0 <= index < len(points))
    box = node.knob("viewer_pattern")
    if box is not None:
        box.clearAnimated()
    handle = node.knob("viewer_handle")
    if handle is not None:
        handle.setVisible(False)
        if 0 <= index < len(points):
            handle.setValue(points[index])
    for name in ("viewer_pattern", "viewer_search"):
        if node.knob(name) is not None:
            node[name].setVisible(name == "viewer_pattern" and 0 <= index < len(points))
    preview_boxes = []
    for row in range(POINT_LIMIT):
        track = node[f"track{row}"]
        solved = row < len(points) and track.isAnimated()
        track.setVisible(False)
        seed = node[f"seed{row}"]
        if row < len(points) and _guide(node) is not None and _xy_at(seed, ref) != points[row]:
            for axis, value in enumerate(points[row]):
                if seed.isAnimated(axis):
                    seed.setValueAt(value, ref, axis)
                else:
                    seed.setValue(value, axis)
        seed.setVisible(False)
        other = node[f"point_box{row}"]
        other.setVisible(row < len(points))
        if row >= len(points):
            continue
        w, h = patterns[row] if patterns else [node["pattern_size"].value()] * 2
        if solved and (refresh_tracks or not other.isAnimated()):
            other.clearAnimated()
            other.setAnimated()
            keyframes = track.animation(0).keys()
            for key in keyframes:
                frame = key.x
                x, y = _xy_at(track, frame)
                for axis, value in enumerate((x-w/2, y-h/2, x+w/2, y+h/2)):
                    other.setValueAt(value, frame, axis)
        elif not solved:
            if other.isAnimated():
                other.clearAnimated()
            x, y = points[row]
            other.setValue([x-w/2, y-h/2, x+w/2, y+h/2])
        if row != index:
            source = f"track{row}" if solved else f"seed{row}"
            cx, cy = f"parent.{source}.x", f"parent.{source}.y"
            dx, dy = f"abs(x-{cx})", f"abs(y-{cy})"
            preview_boxes.append(f"((abs({dx}-{w/2})<0.6 && {dy}<={h/2}) || "
                                 f"(abs({dy}-{h/2})<0.6 && {dx}<={w/2}))")
    overlay = node.node("KyvenPointOverlay")
    if overlay is not None:
        active_box = ("((abs(dx-parent.overlay_pattern.x/2)<0.6 && dy<=parent.overlay_pattern.y/2) || "
                      "(abs(dy-parent.overlay_pattern.y/2)<0.6 && dx<=parent.overlay_pattern.x/2))")
        overlay["temp_expr2"].setValue(" || ".join([active_box, *preview_boxes]))
        _update_point_labels(node, len(points))
    if not 0 <= index < len(points):
        return
    node["overlay_pattern"].setValue(patterns[index] if patterns else
                                     [node["pattern_size"].value()] * 2)
    node["overlay_search"].setValue(searches[index] if searches else
                                    [node["search_size"].value()] * 2)
    _sync_viewer_boxes(node, points[index])
    center = node["overlay_center"]
    center.clearAnimated()
    result = _read_state(node, "solution", None)
    if node.knob("apply_refine") is not None:
        layers = (result or {}).get("refinements", {})
        if layers and "refine_disabled" not in result:
            result["refine_disabled"] = _disabled_refinements(node, result)
            _write_state(node, "solution", result)
        enabled = index not in _disabled_refinements(node, result or {})
        node["apply_refine"].setEnabled(bool(layers.get(str(index))))
        node["apply_refine"].setValue(enabled)
    solved_count = len(result["points"][0]) if result else 0
    cleared = result.get("cleared", []) if result else []
    if index < solved_count and index not in cleared:
        for channel, axis in enumerate(("x", "y")):
            center.setExpression(f"track{index}.{axis}", channel)
        if box is not None:
            w, h = node["overlay_pattern"].value()
            track = node[f"track{index}"]
            box.setAnimated()
            for frame in result["frames"]:
                x, y = _xy_at(track, frame)
                for channel, value in enumerate((x - w/2, y - h/2, x + w/2, y + h/2)):
                    box.setValueAt(value, frame, channel)
    else:
        center.setValue(points[index])


def _sync_viewer_boxes(node, position):
    x, y = position
    for kind in ("pattern", "search"):
        box = node.knob(f"viewer_{kind}")
        if box is not None:
            w, h = node[f"overlay_{kind}"].value()
            bounds = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
            if list(box.value()) != bounds:
                box.setValue(bounds)


@suspend_callbacks
def resize_viewer_box(node, kind, row=None):
    index = int(node["active_point"].value()) if row is None else row
    definitions = point_definitions(node)
    if not 0 <= index < len(definitions):
        return
    position, pattern, search = definitions[index]
    box = node[f"viewer_{kind}" if row is None else f"point_box{row}"]
    frame = int(nuke.root()["frame"].value())
    left, bottom, right, top = (box.getValueAt(frame, axis) for axis in range(4))
    if row is not None and row != int(node["active_point"].value()):
        set_preview_point(node, row)
    sizes = [max(5, min(255 if kind == "pattern" else 4095, size))
             for size in (right - left, top - bottom)]
    if kind == "pattern":
        position = [(left + right) / 2, (bottom + top) / 2]
        track = node[f"track{index}"]
        if track.isAnimated():
            current = _xy_at(track, frame)
            dx, dy = (a - b for a, b in zip(position, current))
            resized = any(abs(a - b) > 1e-4 for a, b in zip(sizes, pattern))
            if not resized and abs(dx) < 1e-4 and abs(dy) < 1e-4:
                return
            if frame != int(node["reference"].value()) and not resized:
                result = _solved(node)
                if frame in result["frames"]:
                    for channel, value in enumerate(position):
                        track.setValueAt(value, frame, channel)
                    _set_correction(node)
                else:
                    set_preview_point(node, index)
                return
            position = [definitions[index][0][0] + dx, definitions[index][0][1] + dy]
        if position != definitions[index][0]:
            _store_reference_position(node, index, position)
            node["viewer_handle"].setValue(position)
        pattern = sizes
        search = [max(p + 2, s) for p, s in zip(pattern, search)]
    else:
        search = [max(p + 2, s) for p, s in zip(pattern, sizes)]
    if (pattern, search) != definitions[index][1:]:
        windows = [[p, s] for _, p, s in definitions]
        windows[index] = [pattern, search]
        _write_state(node, "point_windows", windows)
        guide = _guide(node)
        if guide is not None:
            table = guide["tracks"]
            ref = int(node["reference"].value())
            rows = [31 * row for row in range(tracker_count(table))
                    if table.getValueAt(ref, 31 * row) > .5]
            for offset, (w, h) in ((12, pattern), (16, search)):
                for col, value in enumerate((-w/2, -h/2, w/2, h/2)):
                    table.setValueAt(value, ref, rows[index] + offset + col)
        node["overlay_pattern"].setValue(pattern)
        node["overlay_search"].setValue(search)
    if node[f"track{index}"].isAnimated() and (position, pattern, search) != definitions[index]:
        change_list_points(node, [index])
    if kind == "pattern" and not node["overlay_center"].isAnimated():
        node["overlay_center"].setValue(position)
    _sync_viewer_boxes(node, position)
    if row is None or not node[f"track{index}"].isAnimated():
        node[f"point_box{index}"].setValue(node["viewer_pattern"].value())


def _cache_sequence(node, index, writer, folder, frames, progress, *, refresh=False,
                    start=0, end=26):
    if _track_input(node, index) is None:
        return []
    folder.mkdir(parents=True, exist_ok=True)
    original = writer["file"].value()
    paths = []
    try:
        with input_index.batch():
            for step, frame in enumerate(frames):
                _check_cancel(progress)
                path = folder / f"{frame:06d}.tif"
                write = refresh or not input_cache.ready(node, path, frame)
                if not refresh and not path.exists():
                    legacy = path.with_suffix(".png")
                    if legacy.is_file() and input_cache.ready(node, legacy, frame):
                        path, write = legacy, False
                action = "Caching" if write else "Reusing"
                progress.setMessage(f"{action} {folder.name} | frame {frame} | {step + 1}/{len(frames)}")
                if write:
                    input_cache.export_input(nuke, node, writer, frame, path, refresh=True)
                progress.setProgress(int(start + (end - start) * (step + 1) / len(frames)))
                paths.append(str(path))
    finally:
        writer["file"].setValue(original)
    return paths


def _xy_at(knob, frame):
    return [knob.getValueAt(frame, channel) for channel in (0, 1)]


def _read_state(node, name, default):
    value = node[name].value()
    return json.loads(base64.urlsafe_b64decode(value)) if value else default


def _write_state(node, name, value):
    data = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    node[name].setValue(base64.urlsafe_b64encode(data).decode())


def _to_raster(point, height):
    return [point[0] - .5, height - .5 - point[1]]


def _from_raster(point, height):
    return [point[0] + .5, height - .5 - point[1]]


def _reset_roi(node):
    source = node.input(0)
    if source is not None:
        fmt = source.format()
        node["processing_roi"].setValue([0, 0, fmt.width(), fmt.height()])


def _reference_roi(node, ref):
    if "roi_mode" not in node.knobs() or node["roi_mode"].value() == "Full Frame":
        return None
    fmt = node.input(0).format()
    x, y, r, t = [node["processing_roi"].getValueAt(ref, axis) for axis in range(4)]
    width, height = fmt.width(), fmt.height()
    bounds = [max(0, math.floor(x)), max(0, math.floor(height - t)),
              min(width, math.ceil(r)), min(height, math.ceil(height - y))]
    if bounds[2] - bounds[0] < 8 or bounds[3] - bounds[1] < 8:
        raise ValueError("Draw a reference ROI at least 8 × 8 pixels inside Source.")
    return bounds


def tracker_count(table):
    return int(table.toScript().split("{", 2)[1].split()[2])


def _guide(node):
    return node.input(3) if node.maxInputs() > 3 else None


def update_controls(node, knob=None):
    if (knob is not None and re.fullmatch(r"track[0-3]", knob.name())
            and node.knob("apply_surface_adjust") and node["apply_surface_adjust"].value()
            and knob.visible() and _read_state(node, "solution", None)):
        _set_correction(node, corner=int(knob.name()[-1]))
        return
    if knob is not None and knob.name() == "apply_surface_adjust":
        enabled = knob.value()
        node["commit_surface"].setEnabled(enabled)
        node["unkey_surface"].setEnabled(enabled)
        node["adjust_surface"].setEnabled(enabled)
        if not enabled:
            node["adjust_surface"].setLabel("Edit Surface")
            for index in range(4):
                node[f"track{index}"].setVisible(False)
        result = _read_state(node, "solution", None)
        if result:
            _publish_curves(node, result)
        return
    if knob is not None and knob.name() == "viewer_output" and "point_caption_link" in node.knobs():
        node.knobs()["point_caption_link"].setVisible(knob.value() == "Source")
        return
    if "tracking_model" in node.knobs() and (knob is None or knob.name() in {"method", "tracking_model"}):
        hybrid = node["method"].value() == "AI Hybrid"
        node["tracking_model"].setEnabled(hybrid)
        if "checkpoint" in node.knobs():
            node["checkpoint"].setVisible(hybrid and node["tracking_model"].value() == "BootsTAPIR")
    if knob is not None and knob.name() == "apply_refine":
        result = _read_state(node, "solution", None)
        row = int(node["active_point"].value())
        if result and result.get("refinements", {}).get(str(row)):
            legacy_disabled = map(int, result["refinements"]) if knob.value() else ()
            disabled = set(result.get("refine_disabled", legacy_disabled))
            if knob.value():
                disabled.discard(row)
            else:
                disabled.add(row)
            result["refine_disabled"] = sorted(disabled)
            _save_result(node, result)
            _write_state(node, "solution", result)
            _publish_curves(node, result)
        return
    if knob is not None and knob.name() == "range_mode":
        frame_range.update(node)
        return
    if knob is not None and (match := re.fullmatch(r"point_box(\d+)", knob.name())):
        resize_viewer_box(node, "pattern", int(match[1]))
        return
    if knob is not None and knob.name() in {"viewer_search", "viewer_pattern"}:
        resize_viewer_box(node, knob.name().removeprefix("viewer_"))
        return
    if knob is not None and knob.name() == "viewer_handle":
        move_reference_handle(node)
        return
    if (knob is not None and re.fullmatch(r"seed\d+", knob.name()) and knob.visible()
            and node.knob("point_editor") is not None and _guide(node) is not None):
        _move_guide_seed(node, int(knob.name()[4:]))
        return
    if node.knob("area_view") and (knob is None or knob.name() == "area_view"):
        if node["area_view"].value() != "Source":
            for i in range(4):
                if node.knob(f"seed{i}"):
                    node[f"seed{i}"].setVisible(False)
        if node["area_view"].value() != "Tracked Area":
            for i in range(4):
                if node.knob(f"track{i}"):
                    node[f"track{i}"].setVisible(False)
        for name, mode in (("area_shapes", "Draw Area"), ("occlusion_shapes", "Draw Occlusion")):
            if name in node.knobs():
                visible = (node["area_view"].value() != "Draw Occlusion" if name == "area_shapes"
                           else node["area_view"].value() == mode)
                node.knobs()[name].setVisible(name == "area_shapes" or visible)
                node.knobs()[name + "_tools"].setVisible(visible)
    if knob is not None and knob.name() not in {"inputChange", "roi_mode"}:
        return
    if node.node("OcclusionSource") is not None:
        node.node("OcclusionSource")["which"].setValue(int(node.input(1) is not None))
    if node.node("AreaSource") is not None:
        node.node("AreaSource")["which"].setValue(int(node.input(2) is not None))
    if "roi_mode" not in node.knobs():
        return
    if (knob is not None and knob.name() == "inputChange" and node.input(0) is not None
            and _guide(node) is None and not node["solution"].value()
            and not any(value for i in range(int(node["point_count"].value()))
                        for value in node[f"seed{i}"].value())):
        _center(node)
        if "active_point" in node.knobs():
            set_preview_point(node, 0)
    manual = node["roi_mode"].value() == "Manual"
    if manual and node.input(0) is not None and node["processing_roi"].value()[2] <= 0:
        _reset_roi(node)
    node["processing_roi"].setVisible(manual)
    node["reset_roi"].setVisible(manual)
    guide = _guide(node)
    link = node.knobs().get("guide_table")
    if link is not None:
        present = guide is not None and guide.Class() == "Tracker4"
        if present:
            link.makeLink(f"root.{guide.fullName()}", "tracks")
        link.setVisible(present and "point_editor" not in node.knobs())


def _show_in_viewer(node):
    if nuke.GUI:
        viewer = nuke.activeViewer()
        if viewer is not None:
            active = viewer.activeInput()
            viewer.node().setInput(max(0, active) if active is not None else 0, node)
        nuke.show(node)


def edit_guide(node, *, fitted=False):
    source = node.input(0)
    if source is None:
        raise ValueError("Connect Source before editing in the Viewer.")
    ref = int(node["reference"].value())
    guide = _guide(node)
    if node["planar"].value():
        if guide is not None:
            points, _, _ = _reference_points(node, ref)
            for index, point in enumerate(points):
                node[f"seed{index}"].setValue(point)
            node.setInput(3, None)
        if not any(value for i in range(4) for value in _xy_at(node[f"seed{i}"], ref)):
            _center(node)
        nuke.frame(ref)
        if node.knob("auto_fit_mask"):
            if not fitted and guide is None and node["auto_fit_mask"].value() and _track_input(node, 2):
                fit_surface(node)
            node["auto_fit_mask"].setValue(False)
        for i in range(4):
            node[f"seed{i}"].setVisible(True)
            node[f"track{i}"].setVisible(False)
        _show_in_viewer(node)
        return node
    if guide is None:
        count = int(node["point_count"].value())
        points = [_xy_at(node[f"seed{i}"], ref) for i in range(count)]
        if not any(value for point in points for value in point):
            _center(node)
            points = [_xy_at(node[f"seed{i}"], ref) for i in range(count)]
        definitions = point_definitions(node)
        guide = native_tracker(node, source, [ref], ref, [points], [[True] * count],
                               pattern_size=node["pattern_size"].value(),
                               search_size=node["search_size"].value(),
                               windows=[(pattern, search) for _, pattern, search in definitions])
        guide.setName("KyvenPointGuide")
        guide["label"].setValue("Reference points and pattern/search boxes")
        if node.maxInputs() < 4:
            with node:
                nuke.nodes.Input(name="Guide", number=3)
        node.setInput(3, guide)
    update_controls(node)
    nuke.frame(ref)
    _show_in_viewer(guide)
    return guide


def _reference_points(node, ref):
    guide = _guide(node)
    planar = node["planar"].value()
    if guide is None:
        count = int(node["point_count"].value())
        windows = (_read_state(node, "point_windows", [])
                   if "point_windows" in node.knobs() else [])
        if count and len(windows) == count:
            patterns, searches = map(list, zip(*windows))
        else:
            patterns = searches = None
        return [_xy_at(node[f"seed{i}"], ref) for i in range(count)], patterns, searches
    if planar and guide.Class() == "CornerPin2D":
        return [_xy_at(guide[f"to{i + 1}"], ref) for i in range(4)], None, None
    if planar or guide.Class() != "Tracker4":
        raise ValueError("Guide must be a CornerPin2D for a plane or Tracker4 for points.")
    table = guide["tracks"]
    indexes = [index * 31 for index in range(tracker_count(table))
               if table.getValueAt(ref, index * 31) > .5]
    if len(indexes) > POINT_LIMIT:
        raise ValueError(f"Enable at most {POINT_LIMIT} tracks in Guide.")
    points, patterns, searches = [], [], []
    for row in indexes:
        values = [table.getValueAt(ref, row + column) for column in range(20)]
        points.append(values[2:4])
        for offset, result in ((12, patterns), (16, searches)):
            left, bottom, right, top = values[offset:offset + 4]
            result.append([abs(right - left), abs(top - bottom)])
    return points, patterns, searches


def point_definitions(node):
    points, patterns, searches = _reference_points(node, int(node["reference"].value()))
    pattern, search = [node["pattern_size"].value()] * 2, [node["search_size"].value()] * 2
    return list(zip(points, patterns or [pattern] * len(points), searches or [search] * len(points)))


@suspend_callbacks
def move_reference_handle(node):
    """Commit a native Viewer drag to the selected reference point."""
    index = int(node["active_point"].value())
    ref = int(node["reference"].value())
    points, _, _ = _reference_points(node, ref)
    if not 0 <= index < len(points):
        return
    position = list(node["viewer_handle"].value())
    if position == points[index] or not all(math.isfinite(value) for value in position):
        return
    _store_reference_position(node, index, position)
    if node[f"track{index}"].isAnimated():
        change_list_points(node, [index])
        node["status"].setValue("Reference point moved. Track again to update this point.")
    else:
        node["overlay_center"].setValue(position)
        _sync_viewer_boxes(node, position)


def _store_reference_position(node, index, position):
    ref = int(node["reference"].value())
    seed = node[f"seed{index}"]
    for channel, coordinate in enumerate(position):
        if seed.isAnimated(channel):
            seed.setValueAt(coordinate, ref, channel)
        else:
            seed.setValue(coordinate, channel)
    guide = _guide(node)
    if guide is not None:
        table = guide["tracks"]
        rows = [31 * row for row in range(tracker_count(table))
                if table.getValueAt(ref, 31 * row) > .5]
        for channel, coordinate in enumerate(position):
            table.setValueAt(coordinate, ref, rows[index] + 2 + channel)


@suspend_callbacks
def _move_guide_seed(node, index):
    _store_reference_position(node, index, list(node[f"seed{index}"].value()))


@suspend_callbacks
def replace_points(node, definitions):
    if len(definitions) > POINT_LIMIT:
        raise ValueError(f"Point Tracker supports {POINT_LIMIT} points.")
    node["point_count"].setValue(len(definitions))
    for index, (point, _, _) in enumerate(definitions):
        knob = node[f"seed{index}"]
        knob.clearAnimated()
        knob.setValue(point)
        knob.setVisible(False)
    if "point_windows" in node.knobs():
        _write_state(node, "point_windows", [[pattern, search] for _, pattern, search in definitions])
    guide = _guide(node)
    if guide is not None:
        ref = int(node["reference"].value())
        _set_tracker_rows(guide, [ref], ref, [[point for point, _, _ in definitions]],
                          [[True] * len(definitions)], 21, 129,
                          windows=[(pattern, search) for _, pattern, search in definitions])


def add_list_point(node):
    points = point_definitions(node)
    fmt = node.input(0).format() if node.input(0) is not None else nuke.root().format()
    if points:
        index = max(0, min(len(points) - 1, int(node["active_point"].value())))
        x, y = points[index][0]
        x = x + 24 if x + 24 < fmt.width() else x - 24
        y = y + 16 if y + 16 < fmt.height() else y - 16
        position = [max(.5, x), max(.5, y)]
    else:
        position = [fmt.width() / 2, fmt.height() / 2]
    points.append((position, [node["pattern_size"].value()] * 2,
                   [node["search_size"].value()] * 2))
    replace_points(node, points)
    set_preview_point(node, len(points) - 1)


def change_list_points(node, rows, *, delete_points=False):
    selected = set(rows)
    if not selected:
        return
    if delete_points:
        points = [definition for i, definition in enumerate(point_definitions(node)) if i not in selected]
        replace_points(node, points)
    result = _read_state(node, "solution", None)
    if result:
        count = len(result["points"][0])
        corrections = _read_state(node, "corrections", {})
        if delete_points:
            keep = [i for i in range(count) if i not in selected]
            if keep:
                disabled = _disabled_refinements(node, result)
                result["refine_disabled"] = [i for i, old in enumerate(keep) if old in disabled]
                if "refinements" in result:
                    layers = result["refinements"]
                    result["refinements"] = {str(i): layers[str(old)] for i, old in enumerate(keep)
                                             if str(old) in layers}
                for key in ("points", "measured"):
                    result[key] = [[frame[i] for i in keep] for frame in result[key]]
                result["edge_support"] = {f: [i for i, old in enumerate(keep) if old in rows]
                                          for f, rows in result.get("edge_support", {}).items()}
                for key in ("points", "pattern_windows", "search_windows"):
                    values = result["signature"].get(key)
                    if values is not None:
                        result["signature"][key] = [values[i] for i in keep]
                result["cleared"] = [index for index, old in enumerate(keep)
                                     if old in result.get("cleared", [])]
                corrections = {frame: [values[i] for i in keep]
                               for frame, values in corrections.items()}
            else:
                result, corrections = None, {}
        else:
            result["refine_disabled"] = sorted(set(_disabled_refinements(node, result)) - selected)
            for offsets in corrections.values():
                for i in selected:
                    if 0 <= i < len(offsets):
                        offsets[i] = None
            corrections = {f: offsets for f, offsets in corrections.items() if any(v is not None for v in offsets)}
            for i in selected:
                result.get("refinements", {}).pop(str(i), None)
            result["cleared"] = sorted(set(result.get("cleared", [])) | (selected & set(range(count))))
        _write_state(node, "solution", result)
        _write_state(node, "corrections", corrections)
        if result is None:
            for index in range(POINT_LIMIT):
                node[f"track{index}"].clearAnimated()
            node["observed"].clearAnimated()
            node["observed"].setValue(0)
        else:
            _publish_curves(node, result)
        _save_result(node, result)
    point_count = len(point_definitions(node))
    set_preview_point(node, min(min(selected), point_count - 1))
    node["status"].setValue("Deleted selected points." if delete_points else "Cleared selected tracks.")


def _active_track_indices(result):
    indices = [index for index in range(len(result["points"][0]))
               if index not in result.get("cleared", [])]
    if not indices:
        raise ValueError("Track at least one point before exporting.")
    return indices


def _cache_path(node):
    if "cache_root" not in node.knobs():
        return None
    path = node["cache_root"].value()
    return cache_namespace(path, node["track_name"].value(), node["cache_version"].value())


def cache_namespace(path, name, version):
    if not path or not str(path).strip():
        raise ValueError("Choose a Cache Folder.")
    fields = [name.strip(), version.strip()]
    if any(not field or field in {".", ".."} or
           re.search(r'[<>:"/\\|?*\x00-\x1f]', field) for field in fields):
        raise ValueError("Use a valid Track Name and Version without path separators.")
    return Path(path).expanduser() / fields[0] / fields[1]


def _inputs(node):
    inputs = [[current.fullName(), current["file"].value() if "file" in current.knobs() else ""]
            if (current := node.input(index)) is not None else None
            for index in range(3)]
    for index, role in ((1, "internal_occlusion"), (2, "internal_area")):
        if node.input(index) is None and (shape := _track_input(node, index)) is not None:
            inputs[index] = [role, _shape_hash(shape)]
    return inputs


def _tracking_inputs(node, frames, ref, overwrite, progress, temporary, *, end=28):
    inputs = _inputs(node)
    external_inputs = [entry if node.input(i) is not None else None for i, entry in enumerate(inputs)]
    root = _cache_path(node)
    if root is None:
        folder = temporary
    else:
        # Editing the internal shape invalidates only the reference matte.
        identity = hashlib.sha256(json.dumps(external_inputs).encode()).hexdigest()[:20]
        folder = root / "_kyven_work" / "inputs" / identity
    _ensure_cache_writers(node)
    result = {}
    offset = 0
    total = sum(1 if index == 2 else len(frames) for index, _, _ in CACHE_WRITERS
                if inputs[index] is not None)
    for (index, role, name), key in zip(CACHE_WRITERS, ("source", "holdout", "region")):
        writer = node.node(name)
        if writer is not None:
            (set_data_io if index else set_interchange_color_io)(writer)
        batch = [ref] if index == 2 else frames
        following = offset + (len(batch) if inputs[index] is not None else 0)
        role_folder = folder / role
        if inputs[index] and external_inputs[index] is None:
            role_folder = role_folder / inputs[index][1]
        refresh_role = overwrite
        if key == "holdout" and node.input(1) is not None:
            # Roto edits keep the same node name and file path. Sample the live
            # external matte for each run without rebuilding the source cache.
            matte = node.input(1)
            expression = "a" if "rgba.alpha" in matte.channels() else "(r+g+b)/3"
            alpha = node.node("KyvenOcclusionAlpha")
            if alpha is not None:
                for channel in range(3):
                    alpha[f"expr{channel}"].setValue(expression)
            refresh_role = True
        paths = _cache_sequence(node, index, writer, role_folder, batch, progress,
                                refresh=refresh_role, start=end * offset / total,
                                end=end * following / total)
        offset = following
        result[key] = (paths[0] if paths else None) if index == 2 else paths
    return result


def cache_frames(node, refresh=False):
    if node.input(0) is None:
        raise ValueError("Connect Source before caching.")
    first, last = frame_range.resolve(nuke, node)
    ref = int(node["reference"].value())
    if not first <= ref <= last:
        raise ValueError("Reference must be inside First and Last.")
    if _cache_path(node) is None:
        raise ValueError("Set the input cache on a current Kyven tracking node.")
    original = nuke.frame()
    progress = nuke.ProgressTask("Kyven Cache Frames")
    try:
        _tracking_inputs(node, list(range(first, last + 1)), ref, refresh, progress, None, end=100)
        node["status"].setValue(f"Cached input frames {first}–{last}.")
        progress.setProgress(100)
    finally:
        nuke.frame(original)


def _save_result(node, result):
    root = _cache_path(node)
    if root is None:
        return
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=root, suffix=".json", delete=False, mode="w",
                                     encoding="utf-8") as file:
        temporary = Path(file.name)
        json.dump({"solution": result, "corrections": _read_state(node, "corrections", {})}, file)
    try:
        replace_with_retry(temporary, root / "tracking.json")
    finally:
        temporary.unlink(missing_ok=True)


def load_result(node):
    path = _cache_path(node) / "tracking.json"
    if not path.is_file():
        raise ValueError("No tracked result exists for this Track Name and Version.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    result = payload["solution"]
    if not result:
        raise ValueError("There are no saved tracks in this version.")
    if result["signature"]["inputs"] != _inputs(node) or (
            result["signature"]["planar"] != node["planar"].value()):
        raise ValueError("The cached result belongs to another source or tracker.")
    node["reference"].setValue(result["reference"])
    _write_state(node, "solution", result)
    _write_state(node, "corrections", payload["corrections"])
    _publish_curves(node, result)
    node["status"].setValue(f"Loaded {len(result['frames'])} tracked frames.")
    return result


@suspend_callbacks
def seed_from_area(node):
    if node.input(0) is None:
        raise ValueError("Connect Source first.")
    ref = int(node["reference"].value())
    roi = _reference_roi(node, ref)
    if node.input(2) is None and roi is None:
        raise ValueError("Draw a Manual ROI or connect a Track Area matte.")
    frame = nuke.frame()
    progress = nuke.ProgressTask("Find Kyven Tracking Points")
    try:
        with tempfile.TemporaryDirectory(prefix="kyven-seed-") as tmp:
            folder = Path(tmp)
            inputs = _tracking_inputs(node, [ref], ref, False, progress, folder)
            request = {"seed": True, "frames": [ref], "roi": roi, **inputs,
                       "limit": max(1, min(POINT_LIMIT, int(node["max_auto_points"].value())))}
            result = _worker(request, folder, progress, 28)
        points = result["points"]
        for index in range(POINT_LIMIT):
            knob = node[f"seed{index}"]
            knob.setVisible(index < len(points))
            if index < len(points):
                knob.clearAnimated()
                for channel, coordinate in enumerate(_from_raster(points[index], result["height"])):
                    knob.setValue(coordinate, channel)
        node["point_count"].setValue(len(points))
        if "point_windows" in node.knobs():
            definitions = [(_from_raster(point, result["height"]),
                            [node["pattern_size"].value()] * 2,
                            [node["search_size"].value()] * 2) for point in points]
            replace_points(node, definitions)
            set_preview_point(node, 0)
        guide = _guide(node)
        if guide is not None and guide.Class() == "Tracker4" and "point_windows" not in node.knobs():
            positions = [_from_raster(point, result["height"]) for point in points]
            _set_tracker_rows(guide, [ref], ref, [positions], [[True] * len(points)],
                              node["pattern_size"].value(), node["search_size"].value())
        node["status"].setValue(f"Found {len(points)} reference points. Use Track Range to track.")
    finally:
        nuke.frame(frame)


def _ai_settings(node):
    value = node["process_resolution"].value()
    settings = {} if value == "Auto" else {"process_resolution": int(value)}
    if node["method"].value() != "AI Hybrid":
        return settings
    model = node["tracking_model"].value() if "tracking_model" in node.knobs() else "BootsTAPIR"
    checkpoint = Path(node["checkpoint"].value()).expanduser()
    if model == "TAPNext++":
        checkpoint = config.models_dir() / "tapir" / "tapnextpp_ckpt.pt"
    if not checkpoint.is_file():
        raise ValueError(f"Open Model Manager and install {model}.")
    return dict(settings, tracking_model=model, checkpoint=str(checkpoint))


def refine_track(node):
    baseline = _read_state(node, "solution", None)
    result = _solved(node)
    row = int(node["active_point"].value())
    if row not in _active_track_indices(result):
        raise ValueError("Select a solved point to refine.")
    frames, ref = result["frames"], result["reference"]
    if (node.input(0) is None or _inputs(node) != result["signature"]["inputs"]
            or int(node["reference"].value()) != ref):
        raise ValueError("Source or reference changed. Track the range again before refining.")
    height = result["shape"][0]
    guide = [_to_raster(_xy_at(node[f"track{row}"], f), height) for f in frames]
    request = dict(_ai_settings(node), refine=True, frames=frames, reference=ref, guide=guide,
                   shape=result["shape"], pattern=point_definitions(node)[row][1])
    progress = nuke.ProgressTask("Kyven Refine Track")
    current = nuke.frame()
    try:
        with tempfile.TemporaryDirectory(prefix="kyven-refine-track-") as work:
            folder = Path(work)
            request.update(_tracking_inputs(node, frames, ref, False, progress, folder))
            refined = _worker(request, folder, progress, 28)
        keys = _read_state(node, "corrections", {})
        baseline.setdefault("refine_disabled", _disabled_refinements(node, baseline))
        layer = baseline.setdefault("refinements", {}).setdefault(str(row), {})
        moved = 0
        verified = 0
        peak_shift = 0.
        peak_frame = ref
        for i, frame in enumerate(frames):
            offsets = keys.get(str(frame), [])
            if not refined["accepted"][i] or (row < len(offsets) and offsets[row] is not None):
                continue
            # Store only the residual so existing interpolated manual offsets apply once.
            point = result["points"][i][row]
            layer[str(frame)] = [p + new - old for p, new, old in
                                        zip(point, refined["points"][i], guide[i])]
            shift = math.dist(refined["points"][i], guide[i])
            verified += 1
            moved += shift >= .1
            if shift > peak_shift:
                peak_shift, peak_frame = shift, frame
        _save_result(node, baseline)
        _write_state(node, "solution", baseline)
        _publish_curves(node, baseline)
        progress.setProgress(100)
        node["status"].setValue(
            f"Point {row + 1} refined | {refined['crop_size']} px crop | {moved} frames moved ≥0.1 px | "
            f"max {peak_shift:.2f} px at {peak_frame} | {verified}/{len(frames)-1} verified"
            + ("" if node["apply_refine"].value() else " | Apply Refine is off"))
        return _visible_result(node, baseline)
    finally:
        nuke.frame(current)


def analyze(node, action="analyze"):
    if node.input(0) is None:
        raise ValueError("Connect Source before tracking.")
    first, last = frame_range.resolve(nuke, node)
    ref = int(node["reference"].value())
    if not first <= ref <= last:
        raise ValueError("Reference must be inside First and Last.")
    fmt = node.input(0).format()
    height = fmt.height()
    if (node.knob("auto_fit_mask") and node["auto_fit_mask"].value()
            and _guide(node) is None and _track_input(node, 2) is not None):
        fit_surface(node)
    coordinates, patterns, searches = _reference_points(node, ref)
    count = len(coordinates)
    if not count:
        raise ValueError("Add at least one reference point.")
    frames = list(range(first if action != "forward" else ref,
                        (last if action != "backward" else ref) + 1))
    planar = node["planar"].value()
    if planar and _guide(node) is None and not any(value for point in coordinates for value in point):
        _center(node)
        coordinates, _, _ = _reference_points(node, ref)
    if planar:
        _validate_surface(coordinates)
        if node.knob("surface_toolbar") and _track_input(node, 2) is None:
            raise ValueError("Draw a closed track area on the reference frame before tracking.")
    request = {"frames": frames, "reference": ref, "planar": planar,
                   "coast": max(0, int(node["coast"].value())),
                   "points": [_to_raster(point, height) for point in coordinates],
                   "roi": _reference_roi(node, ref)}
    if "pattern_size" in node.knobs():
        request["pattern_size"] = [node["pattern_size"].value()] * 2
        if "search_size" in node.knobs():
            request["search_size"] = [node["search_size"].value()] * 2
        request["pattern_windows"] = patterns
        request["search_windows"] = searches
    if planar and "planar_motion" in node.knobs():
        request["planar_motion"] = node["planar_motion"].value()
    if "feature_count" in node.knobs():
        request["feature_count"] = max(4, min(256, int(node["feature_count"].value())))
    previous = _read_state(node, "solution", None)
    request.update(_ai_settings(node))
    progress = nuke.ProgressTask("Kyven Track")
    original_frame = nuke.frame()
    try:
        with tempfile.TemporaryDirectory(prefix="kyven-track-") as tmp:
            folder = Path(tmp)
            request.update(_tracking_inputs(node, frames, ref, False, progress, folder))
            result = _worker(request, folder, progress, 28)
        if result["shape"] != [height, fmt.width()]:
            raise ValueError("The exported Source format differs from the reference format.")
        signature = {key: request.get(key)
                     for key in ("reference", "points", "planar", "checkpoint", "coast",
                                 "roi", "pattern_size", "search_size", "pattern_windows",
                                 "search_windows", "feature_count")}
        if "process_resolution" in request:
            signature["process_resolution"] = request["process_resolution"]
        if planar and request.get("planar_motion", "Perspective") != "Perspective":
            signature["planar_motion"] = request["planar_motion"]
        signature["inputs"] = _inputs(node)
        if request.get("tracking_model") == "TAPNext++":
            signature["tracking_model"] = request["tracking_model"]
        if action != "analyze" and previous and previous.get("signature") == signature and (
                previous["shape"] == result["shape"]):
            cleared = set(previous.get("cleared", []))
            anchor = result["points"][frames.index(ref)]
            records = {
                frame: ([anchor[i] if i in cleared else point for i, point in enumerate(points)],
                        [value and i not in cleared for i, value in enumerate(measured)])
                for frame, points, measured in zip(
                    previous["frames"], previous["points"], previous["measured"])
                if first <= frame <= last
            }
            retained = set(records).difference(frames)
            result["edge_support"].update({
                f: [row for row in rows if row not in cleared]
                for f, rows in previous.get("edge_support", {}).items() if int(f) in retained})
            result["refinements"] = {
                row: {f: pos for f, pos in layer.items() if int(f) in retained}
                for row, layer in previous.get("refinements", {}).items() if int(row) not in cleared}
            result["refine_disabled"] = [i for i in _disabled_refinements(node, previous)
                                         if result["refinements"].get(str(i))]
            records.update(zip(frames, zip(result["points"], result["measured"])))
            result["frames"] = sorted(records)
            result["points"], result["measured"] = map(list, zip(
                *(records[frame] for frame in result["frames"])))
        result["signature"] = signature
        result["reference"] = ref
        result["pixel_aspect"] = fmt.pixelAspect()
        if previous and (previous["signature"]["reference"] != ref
                         or previous["signature"]["points"] != signature["points"]
                         or previous["signature"].get("inputs") != signature["inputs"]
                         or previous["shape"] != result["shape"]):
            node["corrections"].setValue("")
        progress.setMessage(f"Saving tracking curves | {len(result['frames'])} frames")
        _write_state(node, "solution", result)
        _publish_curves(node, result)
        _save_result(node, result)
        if planar:
            for i in range(4):
                node[f"seed{i}"].setVisible(False)
        measured = sum(sum(frame) for frame in result["measured"])
        total = count * len(result["frames"])
        label = "frames with a measured plane" if planar else "measured point samples"
        if planar:
            measured, total = measured // 4, total // 4
        node["status"].setValue(f"{measured}/{total} {label}. Remaining positions are predicted.")
        progress.setProgress(100)
        return result
    finally:
        nuke.frame(original_frame)
        del progress


def _disabled_refinements(node, result):
    if "refine_disabled" in result:
        return result["refine_disabled"]
    layers = result.get("refinements", {})
    return [int(row) for row in layers] if layers and not node["apply_refine"].value() else []


def _visible_result(node, result):
    layers = result.get("refinements")
    if not layers:
        return result
    points = [list(frame) for frame in result["points"]]
    measured = [list(frame) for frame in result["measured"]]
    indices = {str(f): i for i, f in enumerate(result["frames"])}
    disabled = _disabled_refinements(node, result)
    for row, layer in layers.items():
        if int(row) in disabled:
            continue
        for f, position in layer.items():
            points[indices[f]][int(row)] = position
            measured[indices[f]][int(row)] = True
    return dict(result, points=points, measured=measured)


def _surface_positions(result):
    """Project the artist's reference corners through the original solved plane."""
    frames = {f: [_from_raster(p, result["shape"][0]) for p in points]
              for f, points in zip(result["frames"], result["points"])}
    offsets = result.get("surface_reference_offsets")
    if not offsets or not any(offsets):
        return frames
    reference = frames[result["reference"]]

    def quad(points):
        matrix = nuke.math.Matrix4()
        matrix.mapUnitSquareToQuad(*(value for xy in points for value in xy))
        return matrix

    inverse = quad(reference).inverse()
    for frame, points in frames.items():
        matrix = quad(points) * inverse
        placed = list(points)
        for i, offset in enumerate(offsets):
            if offset is None:
                continue
            x, y = (v + d for v, d in zip(reference[i], offset))
            p = matrix * nuke.math.Vector4(x, y, 0, 1)
            if abs(p.w) > 1e-8:
                placed[i] = (p.x / p.w, p.y / p.w)
        frames[frame] = placed
    return frames


@suspend_callbacks
def _publish_curves(node, result):
    result = _visible_result(node, result)
    count = len(result["points"][0])
    observed = node["observed"]
    observed.clearAnimated()
    observed.setAnimated()
    for frame, measured in zip(result["frames"], result["measured"]):
        supported = sum(value for i, value in enumerate(measured)
                        if i not in result.get("cleared", []))
        observed.setValueAt(100 * supported / count, frame)
    corrections = _read_state(node, "corrections", {})
    if node.knob("apply_surface_adjust") and not node["apply_surface_adjust"].value():
        corrections = {}
        result = dict(result, surface_reference_offsets=None)
    surface = _surface_positions(result) if node["planar"].value() else None
    for index in range(4 if node["planar"].value() else POINT_LIMIT):
        knob = node[f"track{index}"]
        knob.clearAnimated()
        has_track = index < count and index not in result.get("cleared", [])
        if node["planar"].value():
            knob.setVisible(has_track and knob.visible())
        else:
            knob.setVisible(has_track and "point_editor" not in node.knobs())
        if has_track:
            knob.setAnimated()
            delta = nuke.XY_Knob("offset", "")
            offsets = {int(f): values[index] for f, values in corrections.items()
                       if index < len(values) and values[index] is not None}
            if offsets:
                for frame in (result["frames"][0], result["reference"], result["frames"][-1]):
                    offsets.setdefault(frame, (0., 0.))
                delta.setAnimated()
                for frame, offset in sorted(offsets.items()):
                    for channel, value in enumerate(offset):
                        delta.setValueAt(value, frame, channel)
            for frame, points in zip(result["frames"], result["points"]):
                position = surface[frame][index] if surface else _from_raster(points[index], result["shape"][0])
                for channel, coordinate in enumerate(position):
                    knob.setValueAt(coordinate + delta.getValueAt(frame, channel), frame, channel)
    pin = node.node("PlanarAreaMatchMove")
    if pin is not None:
        for index in range(4):
            path = node[f"track{index}"]
            pin[f"from{index + 1}"].setValue(_xy_at(path, result["reference"]))
            for axis, component in enumerate(("x", "y")):
                pin[f"to{index + 1}"].setExpression(f"parent.track{index}.{component}", axis)
        pin["disable"].setValue(False)
    if node["planar"].value():
        _bake_live_area_motion(node, result)
    if "active_point" in node.knobs():
        set_preview_point(node, node["active_point"].value(), refresh_tracks=True)


@suspend_callbacks
def _set_correction(node, remove=False, corner=None):
    result = _solved(node)
    frame = int(nuke.root()["frame"].value())
    if frame not in result["frames"]:
        raise ValueError("Choose a frame within the analyzed range.")
    keys = _read_state(node, "corrections", {})
    raw = result["points"][result["frames"].index(frame)]
    offsets = keys.get(str(frame), [None] * len(raw))
    planar = node["planar"].value()
    baseline = _read_state(node, "solution", None)
    indices = range(len(raw)) if planar else [int(node["active_point"].value())]
    if corner is not None:
        indices = [corner]
    positions = _surface_positions(result)[frame] if planar else None
    for index in indices:
        if index >= len(raw) or index < 0 or index in result.get("cleared", []):
            raise ValueError("Select a solved point to edit.")
        initial = _from_raster(raw[index], result["shape"][0])
        current = _xy_at(node[f"track{index}"], frame)
        if planar and frame == result["reference"]:
            placement = baseline.setdefault("surface_reference_offsets", [None] * len(raw))
            placement[index] = None if remove else [a - b for a, b in zip(current, initial)]
            offsets[index] = None
        else:
            origin = positions[index] if planar else initial
            offsets[index] = None if remove else [a - b for a, b in zip(current, origin)]
    if any(offset is not None for offset in offsets):
        keys[str(frame)] = offsets
    else:
        keys.pop(str(frame), None)
    _write_state(node, "corrections", keys)
    if planar and frame == result["reference"]:
        _write_state(node, "solution", baseline)
    _publish_curves(node, baseline)
    _save_result(node, baseline)


def _go_to_correction(node, forward):
    planar = node["planar"].value()
    row = 0 if planar else int(node["active_point"].value())
    result = _read_state(node, "solution", None)
    if not result or row < 0 or row in result.get("cleared", []):
        node["status"].setValue("Select a solved point with manual edits.")
        return
    frames = set(result["frames"])
    edits = _read_state(node, "corrections", {})
    if planar:
        keys = {int(f) for f, offsets in edits.items() if int(f) in frames and any(p is not None for p in offsets)}
        if any(result.get("surface_reference_offsets", [])):
            keys.add(result["reference"])
        keys = sorted(keys)
    else:
        keys = sorted(int(f) for f, offsets in edits.items()
                      if int(f) in frames and row < len(offsets) and offsets[row] is not None
                      and (len(offsets) == 1 or any(v is None for v in offsets) or any(offsets[row])))
    subject = "Surface" if planar else f"Point {row + 1}"
    current = nuke.root()["frame"].value()
    target = (next((f for f in keys if f > current), None) if forward else
              next((f for f in reversed(keys) if f < current), None))
    if target is None:
        direction = "later" if forward else "earlier"
        node["status"].setValue(f"{subject} has no {direction} manual edit.")
    else:
        nuke.frame(target)
        node["status"].setValue(f"{subject} | Manual edit at frame {target}.")


def _solved(node):
    result = _read_state(node, "solution", None)
    if result is None:
        raise ValueError("Analyze a range before exporting.")
    return _visible_result(node, result)


def _attach(export, node, source):
    kind = {"Tracker4": "Tracker", "CornerPin2D": "CornerPin"}.get(export.Class(), export.Class())
    export.setName("Kyven" + kind, uncollide=True)
    export.setInput(0, source)
    _place_export(export, node, 160, 45)
    return export


def _place_export(export, origin, dx, dy):
    x, y = origin.xpos() + dx, origin.ypos() + dy
    obstacles = [node for node in nuke.allNodes() if node != export]
    while any(abs(node.xpos() - x) < 125 and abs(node.ypos() - y) < 45 for node in obstacles):
        y += 60
    export.setXYpos(x, y)


def create_tracking_matte(node, occlusion=False):
    index = 1 if occlusion else 2
    existing = node.input(index)
    if existing is not None:
        if nuke.GUI:
            nuke.show(existing)
        return existing
    child = "PlanarOcclusionRoto" if occlusion else "PlanarAreaRoto"
    if node.node(child) is not None:
        if node.input(0) is None:
            raise ValueError("Connect Source before drawing the track area.")
        if not occlusion and not node["solution"].value():
            nuke.frame(int(node["reference"].value()))
        node["area_view"].setValue("Draw Occlusion" if occlusion else "Draw Area")
        for i in range(4):
            node[f"seed{i}"].setVisible(False)
            node[f"track{i}"].setVisible(False)
        _show_in_viewer(node)
        return node.node(child)
    name = "KyvenOcclusion" if occlusion else "KyvenTrackArea"
    roto = nuke.nodes.Roto(name=name, inputs=[node.input(0)])
    _place_export(roto, node, -160, -45 if occlusion else -115)
    node.setInput(index, roto)
    if nuke.GUI:
        nuke.show(roto)
    return roto


def create_tracker_export(node):
    result = _solved(node)
    indexes = _active_track_indices(result)
    positions = [[_xy_at(node[f"track{i}"], frame) for i in indexes]
                 for frame in result["frames"]]
    enabled = [[node["planar"].value() or measured[i] or i in result.get("edge_support", {}).get(str(f), ())
                for i in indexes] for f, measured in zip(result["frames"], result["measured"])]
    return native_tracker(node, node.input(0), result["frames"], result["reference"],
                          positions, enabled)


def native_tracker(node, source, frames, reference, positions, enabled,
                   pattern_size=21, search_size=129, windows=None):
    tracker = _attach(nuke.nodes.Tracker4(), node, source)
    try:
        _set_tracker_rows(tracker, frames, reference, positions, enabled, pattern_size, search_size,
                          windows)
    except Exception:
        nuke.delete(tracker)
        raise
    return tracker


def _set_tracker_rows(tracker, frames, reference, positions, enabled, pattern_size, search_size,
                      windows=None):
    table = tracker["tracks"]
    # The native Add Track button depends on a panel, so build the table from
    # its own stored schema. This works from the Viewer and in terminal Nuke.
    lines = table.toScript().splitlines(keepends=True)
    schema_end = next(index for index, line in enumerate(lines) if line.strip() == "}")
    header = "".join(lines[:schema_end + 1])
    rows = []
    for index in range(len(positions[0])):
        pattern, search = windows[index] if windows is not None else (
            [pattern_size] * 2, [search_size] * 2)
        pw, ph = (max(3, value) / 2 for value in pattern)
        sw, sh = (max(p + 2, v) / 2 for p, v in zip(pattern, search))
        box = [f"{value:g}" for value in (-pw, -ph, pw, ph, -sw, -sh, sw, sh)]
        x, y = zip(*(frame[index] for frame in positions))
        flags = [int(frame[index]) for frame in enabled]
        columns = [_tracker_curve(frames, flags), f"track{index + 1}",
                   _tracker_curve(frames, x), _tracker_curve(frames, y),
                   "0", "0", "1", "0", "0", *(["0"] * 3), *box, *(["0"] * 11)]
        rows.append("{ " + " ".join(columns) + " }")
    header = re.sub(r"^\{\s*1\s+31\s+\d+\s*\}", f"{{ 1 31 {len(rows)} }}", header, count=1)
    if not table.fromScript(header + "{ " + " ".join(rows) + " }"):
        raise RuntimeError("Nuke could not create the native tracker table.")
    tracker["reference_frame"].setValue(reference)


def _tracker_curve(frames, values):
    pairs = " ".join(f"x{frame} {value:.12g}" for frame, value in zip(frames, values))
    return "{curve " + pairs + "}"


def create_camera_tracks_export(node):
    result = _solved(node)
    tracks = _active_track_indices(result)
    camera = _attach(nuke.nodes.CameraTracker(), node, node.input(0))
    table = camera["userTracks"]
    header = table.toScript().rsplit("{", 1)[0]
    rows = []
    for index in tracks:
        frames = [frame for frame, measured in zip(result["frames"], result["measured"])
                  if measured[index]]
        if not frames:
            continue
        x, y = zip(*(_xy_at(node[f"track{index}"], frame) for frame in frames))
        row = ["1", f"track{index + 1}", _tracker_curve(frames, x), _tracker_curve(frames, y),
               *(["0"] * 9), str(result["reference"]), "0"]
        rows.append("{ " + " ".join(row) + " }")
    header = re.sub(r"\{\s*1\s+15\s+0\s*\}", f"{{ 1 15 {len(rows)} }}", header, count=1)
    if not table.fromScript(header + "{ " + " ".join(rows) + " }"):
        nuke.delete(camera)
        raise RuntimeError("Nuke could not create the CameraTracker user tracks.")
    camera["label"].setValue("User tracks from Kyven")
    return camera


def create_transform_export(node, stabilize=False):
    result = _solved(node)
    tracks = _active_track_indices(result)
    count = len(result["points"][0])
    reference = [complex(*_xy_at(node[f"track{i}"], result["reference"])) for i in range(count)]
    transform = _attach(nuke.nodes.Transform(), node, node.input(0))
    transform["center"].setValue([0, 0])
    for knob in ("translate", "rotate", "scale"):
        transform[knob].setAnimated()
    previous_angle = 0.
    for frame, measured in zip(result["frames"], result["measured"]):
        indexes = [i for i in tracks if measured[i]] or tracks
        src = [reference[i] for i in indexes]
        dst = [complex(*_xy_at(node[f"track{i}"], frame)) for i in indexes]
        src_center, dst_center = sum(src) / len(src), sum(dst) / len(dst)
        spread = sum(abs(point - src_center) ** 2 for point in src)
        gain = (sum((a - src_center).conjugate() * (b - dst_center)
                    for a, b in zip(src, dst)) / spread if spread > 1e-8 else 1 + 0j)
        if abs(gain) < 1e-6:
            gain = 1 + 0j
        translation = dst_center - gain * src_center
        if stabilize:
            translation, gain = -translation / gain, 1 / gain
        angle = math.degrees(cmath.phase(gain))
        angle = previous_angle + (angle - previous_angle + 180) % 360 - 180
        previous_angle = angle
        transform["translate"].setValueAt(translation.real, frame, 0)
        transform["translate"].setValueAt(translation.imag, frame, 1)
        transform["rotate"].setValueAt(angle, frame)
        transform["scale"].setValueAt(abs(gain), frame, 0)
        transform["scale"].setValueAt(abs(gain), frame, 1)
    return transform


def create_cornerpin_export(node, stabilize=False):
    result = _solved(node)
    pin = _attach(nuke.nodes.CornerPin2D(),
                  node, node.input(0))
    for index in range(4):
        fixed = pin[f"{'to' if stabilize else 'from'}{index + 1}"]
        path = pin[f"{'from' if stabilize else 'to'}{index + 1}"]
        origin = _xy_at(node[f"track{index}"], result["reference"])
        for channel in (0, 1):
            fixed.setValue(origin[channel], channel)
            path.setAnimated(channel)
            for frame in result["frames"]:
                path.setValueAt(_xy_at(node[f"track{index}"], frame)[channel], frame, channel)
    return pin


def _freeze_roto_element(element, frame):
    import nuke.rotopaint as rp

    def freeze(curve):
        if curve.getNumberOfKeys() or curve.useExpression:
            value = curve.evaluate(frame)
            curve.useExpression = False
            curve.removeAllKeys()
            curve.constantValue = value

    attrs = element.getAttributes()
    for i in range(len(attrs)):
        freeze(attrs.getCurve(i))
    transform = element.getTransform()
    for get_curve in (transform.getTranslationAnimCurve, transform.getRotationAnimCurve,
                      transform.getScaleAnimCurve, transform.getSkewXAnimCurve,
                      transform.getPivotPointAnimCurve):
        for axis in range(3):
            freeze(get_curve(axis))
    for row in range(4):
        for col in range(4):
            freeze(transform.getExtraMatrixAnimCurve(row, col))
    if isinstance(element, rp.Layer):
        for child in element:
            _freeze_roto_element(child, frame)
    elif isinstance(element, rp.Shape):
        for point in element:
            for handle in (point.center, point.leftTangent, point.rightTangent, point.featherCenter,
                           point.featherLeftTangent, point.featherRightTangent):
                for axis in range(handle.dim):
                    freeze(handle.getPositionAnimCurve(axis))


def _surface_matrix(node, frame):
    matrix = nuke.math.Matrix4()
    corners = [v for i in range(4) for v in _xy_at(node[f"track{i}"], frame)]
    matrix.mapUnitSquareToQuad(*corners)
    return matrix


def create_roto_export(node):
    import nuke.rotopaint as rp

    result = _solved(node)
    area = _track_input(node, 2)
    if area is not None and area.Class() != "Roto":
        raise ValueError("Tracked Roto needs editable shapes. Draw a Track Area or connect a Roto node.")
    roto = _attach(nuke.nodes.Roto(), node, node.input(0))
    curves = roto["curves"]
    if area is not None:
        try:
            curves.fromScript(area["curves"].toScript())
            ref = result["reference"]
            root = curves.rootLayer
            if area.knob("baked_shape_hash"):
                # The editor already owns portable motion keys and any subsequent artist keys.
                roto["replace"].setValue(True)
                curves.changed()
                return roto
            _freeze_roto_element(root, ref)
            drawing = rp.Layer(curves)
            drawing.name = "Track Area"
            drawing.setTransform(root.getTransform())
            children = list(root)
            root.removeAll()
            for child in children:
                drawing.append(child)
            root.append(drawing)
            transform = root.getTransform()
            transform.setIdentity()
            inverse = _surface_matrix(node, ref).inverse()
            for frame in result["frames"]:
                matrix = _surface_matrix(node, frame) * inverse
                if frame == ref:
                    matrix.makeIdentity()
                for row in range(4):
                    for col in range(4):
                        transform.getExtraMatrixAnimCurve(row, col).addKey(frame, matrix[4 * col + row])
            roto["replace"].setValue(True)
            curves.changed()
            return roto
        except Exception:
            nuke.delete(roto)
            raise
    shape = rp.Shape(curves)
    shape.name = "Tracked surface"
    for index in range(4):
        xy = _xy_at(node[f"track{index}"], result["reference"])
        point = rp.ShapeControlPoint(*xy)
        point.center.setPosition(xy)
        for frame in result["frames"]:
            point.center.addPositionKey(frame, _xy_at(node[f"track{index}"], frame))
        shape.append(point)
    curves.rootLayer.append(shape)
    curves.changed()
    return roto


def bake_map(node, stabilize=False):
    result = _solved(node)
    height = result["shape"][0]
    folder = node["map_cache"].value()
    if not folder and _cache_path(node) is not None:
        folder = str(_cache_path(node) / "stmap")
    if not folder:
        raise ValueError("Choose an STMap Folder before baking.")
    target = Path(folder).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="stabilize-" if stabilize else "matchmove-", dir=target))
    frames = result["frames"]
    # Fill stepped ranges when a user has exported separate directional runs.
    frames = list(range(frames[0], frames[-1] + 1))
    positions = [[_to_raster(_xy_at(node[f"track{i}"], frame), height) for i in range(4)]
                 for frame in frames]
    reference = [_to_raster(_xy_at(node[f"track{i}"], result["reference"]), height) for i in range(4)]
    request = {"bake": True, "stabilize": stabilize, "frames": frames, "points": positions,
                   "reference_points": reference, "shape": result["shape"], "output": str(output),
                   "pixel_aspect": result["pixel_aspect"]}
    try:
        with tempfile.TemporaryDirectory(prefix="kyven-map-") as tmp:
            _worker(request, Path(tmp), nuke.ProgressTask("Bake Kyven STMap"), 0)
    except BaseException:
        if output.resolve().parent == target:
            shutil.rmtree(output, ignore_errors=True)
        raise
    read = nuke.nodes.Read(file=(output / "uv.%04d.exr").as_posix(), first=frames[0], last=frames[-1],
                           origfirst=frames[0], origlast=frames[-1])
    read.setName("KyvenRead", uncollide=True)
    _place_export(read, node, 160, 45)
    set_data_io(read)
    return read


def create_stmap_export(node, stabilize=False):
    maps = bake_map(node, stabilize)
    source = node.input(0)
    if not stabilize:
        source = nuke.nodes.FrameHold(inputs=[source], first_frame=_solved(node)["reference"])
        source["label"].setValue("Replace with reference paint or patch")
        _place_export(source, maps, -160, 0)
    warp = nuke.nodes.STMap(inputs=[source, maps], uv="rgba")
    warp.setName("KyvenSTMap", uncollide=True)
    _place_export(warp, maps, 0, 60)
    return warp


@contextmanager
def parent_graph(node):
    """PyScript callbacks execute in the Group. Artist exports belong beside it."""
    parent, _, _ = node.fullName().rpartition(".")
    with nuke.root():
        if parent:
            with nuke.toNode(parent):
                yield
        else:
            yield


def invoke(node, action):
    with parent_graph(node):
        return _invoke(node, action)


def _invoke(node, action):
    try:
        exported = None
        if action == "export":
            action = EXPORT_ACTIONS[node["export_type"].value()]
        if action == "tracking_manager":
            from .model_manager import show_model_manager
            show_model_manager(TRACKING_MODELS[node["tracking_model"].value()])
        elif action == "reference":
            node["reference"].setValue(int(nuke.frame()))
        elif action == "go_reference":
            nuke.frame(int(node["reference"].value()))
        elif action == "adjust_surface":
            _solved(node)
            editing = not node["track0"].visible()
            for i in range(4):
                node[f"seed{i}"].setVisible(False)
                node[f"track{i}"].setVisible(editing)
            node["adjust_surface"].setLabel("Finish Editing" if editing else "Edit Surface")
            _show_in_viewer(node)
        elif action == "edit_guide":
            edit_guide(node)
        elif action == "reset_roi":
            _reset_roi(node)
        elif action in {"cache", "refresh"}:
            cache_frames(node, refresh=action == "refresh")
        elif action == "load":
            load_result(node)
        elif action == "new_version":
            current = _cache_path(node)
            suffix = re.fullmatch(r"v(\d+)", current.name, flags=re.IGNORECASE)
            version = int(suffix[1]) + 1 if suffix else 1
            while (current.parent / f"v{version:03d}").exists():
                version += 1
            node["cache_version"].setValue(f"v{version:03d}")
            _write_state(node, "solution", None)
            _write_state(node, "corrections", {})
            for index in range(4 if node["planar"].value() else POINT_LIMIT):
                node[f"track{index}"].clearAnimated()
                node[f"track{index}"].setVisible(False)
            node["observed"].clearAnimated()
            node["observed"].setValue(0)
            if "active_point" in node.knobs():
                set_preview_point(node, node["active_point"].value())
            node["status"].setValue("New cache version ready. Reference setup retained.")
        elif action == "point_preview":
            set_preview_point(node, node["active_point"].value())
            _show_in_viewer(node)
        elif action == "source_range":
            _set_input_range(node)
        elif action == "center":
            _center(node)
        elif action == "fit_surface":
            fit_surface(node)
            edit_guide(node, fitted=True)
        elif action in {"area_roto", "occlusion_roto"}:
            create_tracking_matte(node, occlusion=action == "occlusion_roto")
        elif action in {"add", "remove"}:
            _add_point(node, 1 if action == "add" else -1)
        elif action == "seed":
            seed_from_area(node)
        elif action in {"analyze", "forward", "backward"}:
            analyze(node, action)
        elif action == "refine_track":
            refine_track(node)
        elif action in {"prev_correction", "next_correction"}:
            _go_to_correction(node, action == "next_correction")
        elif action in {"key", "unkey"}:
            _set_correction(node, remove=action == "unkey")
        elif action == "tracker":
            exported = create_tracker_export(node)
        elif action == "review" and not node["planar"].value():
            _solved(node)
            set_preview_point(node, node["active_point"].value())
            _show_in_viewer(node)
        elif action == "review":
            exported = create_tracker_export(node)
            _show_in_viewer(exported)
        elif action == "camera_tracks":
            exported = create_camera_tracks_export(node)
        elif action in {"transform", "inverse"}:
            exported = create_transform_export(node, stabilize=action == "inverse")
        elif action == "roto":
            exported = create_roto_export(node)
        elif action in {"cornerpin", "stabilize"}:
            exported = create_cornerpin_export(node, stabilize=action == "stabilize")
        elif action in {"stmap", "unwarp"}:
            exported = create_stmap_export(node, stabilize=action == "unwarp")
        if exported is not None:
            node["status"].setValue(f"Created {exported.name()} ({exported.Class()}).")
    except Cancelled:
        node["status"].setValue("Cancelled.")
    except (ValueError, RuntimeError, OSError) as exc:
        node["status"].setValue(str(exc))
        if nuke.GUI:
            nuke.message(str(exc))
        else:
            raise
