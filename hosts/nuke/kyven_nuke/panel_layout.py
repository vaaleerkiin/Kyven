"""Arrange common controls on the main Kyven tab, keeping native knob objects."""
from __future__ import annotations

from html import escape
from textwrap import wrap
from typing import Any

from .branding import logo_markup, title_markup
from .knob_tools import suspend_callbacks


def _update_title(node):
    title = node["kyven"].label().removeprefix("Kyven ")
    if node.knob("tracking_model") is not None:
        detail = (node["tracking_model"].value() if node["method"].value() == "AI Hybrid"
                  else "Classical tracking")
    elif node.knob("model") is not None:
        detail = str(node["model"].value()).split("\t")[-1].split(" (")[0]
        if title in ("Segment", "Refine", "Inpaint"):
            detail += " | API 32"
    else:
        detail = {
            "LTX Alpha Gen": "LTX 2.5 · Alpha Gen adapter",
            "LTX Clean Plate": "LTX 2.5 · Clean Plate adapter",
            "STMap": "Native STMap warp",
            "Tracks to STMap": "Tracker4 · Deformable STMap",
            "STMap to Tracks": "STMap · Tracker4 export",
            "Vector Tracker": "Motion vectors · STMap",
        }.get(title, "")
    text = title_markup(title, detail)
    if node["kyven_title"].value() != text:
        node["kyven_title"].setValue(text)


def _model_changed():
    import nuke

    knob = nuke.thisKnob()
    if knob is not None and knob.name() in ("model", "method", "tracking_model", "showPanel"):
        node = nuke.thisNode()
        if node.knob("kyven_logo") and node.knob("kyven_title") and node.knob("kyven"):
            if node.knob("kyven_kind") and node["kyven_kind"].value() == "minimax_inpaint":
                return
            _update_title(node)


@suspend_callbacks
def apply(node: Any) -> bool:
    import nuke

    from .node import _section_markup
    from .tooltips import COMMON

    knobs = node.knobs()
    if "kyven" not in knobs or ("kyven_kind" in knobs and
                                node["kyven_kind"].value() == "minimax_inpaint"):
        return False
    all_knobs = list(node.allKnobs())
    names = [knob.name() for knob in all_knobs]
    start = names.index("kyven") + 1
    end = next((i for i in range(start, len(names)) if all_knobs[i].Class() == "Tab_Knob"),
               len(names))
    primary = all_knobs[start:end]
    main = {knob.name(): knob for knob in primary}
    if len(main) != len(primary):
        # Preserve ambiguous artist controls when loading a customized group.
        return False
    ordered = []

    def take(*keys):
        for key in keys:
            if key in main:
                ordered.append(main.pop(key))

    def section(key, title):
        knob = main.pop(key, None)
        if knob is None:
            # A user or a secondary tab may already own this name.
            if key in knobs:
                return
            knob = nuke.Text_Knob(key, "", _section_markup(title))
        elif knob.Class() == "Text_Knob":
            knob.setValue(_section_markup(title))
        knob.setFlag(nuke.STARTLINE | nuke.ENDLINE)
        ordered.append(knob)

    if "kyven_logo" in main:
        logo = logo_markup()
        if main["kyven_logo"].value() != logo:
            main["kyven_logo"].setValue(logo)
        main["kyven_logo"].clearFlag(nuke.ENDLINE)
        take("kyven_logo")
    if "kyven_title" not in knobs:
        main["kyven_title"] = nuke.Text_Knob("kyven_title", "", "")
    if "kyven_title" in main:
        main["kyven_title"].clearFlag(nuke.STARTLINE)
        main["kyven_title"].setFlag(nuke.ENDLINE)
        take("kyven_title")
    if any(key in main for key in ("model", "ltx_model_manager", "tracking_model")):
        section("model_section", "MODEL")
        take("model", "fill_edit_area", "fill_operation", "method", "tracking_model", "profile", "working_resolution", "processing_scale",
             "process_resolution", "resolution_help", "planar_motion", "in_colorspace", "refresh_models",
             "open_model_manager", "ltx_model_manager", "tracking_manager", "install_fill_runtime",
             "processing_size", "model_help", "quality_mode", "refinement_steps", "refinement_strength",
             "refinement_scales", "refinement_help")
    if "ltx_size_help" in main:
        if "prompt" in main:
            section("prompt_section", "PROMPT")
            take("prompt")
        section("roi_section", "PROCESSING AREA")
        take("working_size", "ltx_size_help", "ltx_crop_mode", "show_area",
             "ltx_area_info", "ltx_area_bounds", "clean_roi", "clean_crop_padding", "context_padding")
        section("sampling_section", "SAMPLING")
        take("temporal_window", "custom_temporal_window", "temporal_overlap", "frame_hold", "seed",
             "guide_padding", "edge_color_match", "plate_match", "color_match")
    for key in ("roi_section", "box_section"):
        if key in main:
            main[key].setValue(_section_markup("PROCESSING AREA"))
    # Keep tool-specific sections together ahead of the common end of the panel.
    range_keys = ("live_mode", "live_help", "input_cache_scope", "range_processing_label",
                  "range_mode", "range_first", "range_last", "first_frame", "last_frame", "first", "last")
    if "guide_section" not in knobs:
        range_keys += ("reference", "set_reference")
    cache_keys = ("cache_root", "map_cache", "alpha_name", "roto_name", "refine_name", "inpaint_name",
                  "dlss_name", "track_name", "cache_version", "new_cache_version", "cache_frames",
                  "refresh_frames", "load_cache", "load_result", "delete_node_cache", "cache_help")
    action_keys = ("current_processing_label", "process_frame", "process_range", "cancel", "reset_history",
                   "analyze_back", "analyze", "analyze_forward", "bake_mesh", "bake_motion", "bake_smart",
                   "bake_vector_map")
    output_keys = ("output_mode", "output", "viewer_output", "show_point_preview",
                   "fill_method_tip", "confidence_width", "output_help")
    if "fill_result_mask_section" in main:
        output_keys += ("fill_result_mask_section", "fill_blend_margin", "edge_softness", "fill_preview_blend_mask")
    output_keys += ("create_read", "create_plate_read", "create_result_read", "create_matte_read")
    status_keys = ("kyven_status", "status", "observed", "start_server_control", "stop_server_control", "ltx_frame_workload")
    range_heading = "processing_section" if "processing_section" in main else "range_section"
    tail = {*range_keys, *cache_keys, *action_keys, *output_keys, *status_keys, range_heading,
            "cache_section", "output_section", "panel_actions", "status_section"}
    if "roi_mode" in main and "guide_section" in main:
        keys = list(main)
        take(*(key for key in keys[:keys.index("roi_mode")] if key not in tail and key != "roi_section"))
        section("roi_section", "PROCESSING AREA")
        take("roi_mode", "processing_roi", "reset_roi")
    take(*(key for key in list(main) if key not in tail))
    if "range_mode" in main:
        section(range_heading, "FRAME RANGE")
    take(*range_keys)
    if any(key in main for key in action_keys):
        section("panel_actions", "PROCESS")
    take(*action_keys)
    if any(key in main for key in output_keys):
        section("output_section", "OUTPUT")
    take(*output_keys)
    if "cache_root" in main or "map_cache" in main:
        section("cache_section", "CACHE")
    take(*cache_keys)
    if "status" in main or "kyven_status" in main:
        section("status_section", "STATUS")
    take(*status_keys)
    ordered.extend(main.values())

    original = names[start:end]
    wanted = [knob.name() for knob in ordered]
    if wanted != original:
        first = next((i for i, pair in enumerate(zip(wanted, original)) if pair[0] != pair[1]),
                     min(len(original), len(wanted)))
        other_tabs = all_knobs[end:]
        for knob in reversed(primary[first:] + other_tabs):
            node.removeKnob(knob)
        for knob in ordered[first:] + other_tabs:
            node.addKnob(knob)

    for knob in ordered:
        key = knob.name()
        if key.startswith("point_box") and key[9:].isdigit():
            # The editor supplies the numeric fields. Keep native Viewer handles
            # on a single panel row so Nuke adds spacing only once.
            knob.clearFlag(nuke.STARTLINE | nuke.ENDLINE)
            if key == "point_box0":
                knob.setFlag(nuke.STARTLINE)
        if knob.Class() == "Text_Knob" and key.endswith(("_section", "_heading")):
            knob.setFlag(nuke.STARTLINE | nuke.ENDLINE)
        if key.endswith("_help") and knob.Class() == "Text_Knob":
            value = knob.value()
            if len(value) > 68 and "<" not in value:
                knob.setValue("<br>".join(escape(line) for line in wrap(value, width=65)))
    for key in ("cache_frames", "process_frame", "cancel", "start_server_control", "analyze_back",
                "color_match"):
        if key in knobs:
            knobs[key].setFlag(nuke.STARTLINE)
    for key in ("new_cache_version", "refresh_frames", "process_range", "stop_server_control"):
        if key in knobs:
            knobs[key].clearFlag(nuke.STARTLINE)
    maintenance = [knobs[key] for key in ("load_cache", "load_result", "delete_node_cache") if key in original]
    if maintenance:
        maintenance[0].setFlag(nuke.STARTLINE)
    for key in ("create_read", "create_plate_read", "create_result_read", "create_matte_read"):
        if key in knobs:
            knobs[key].setLabel("Create Result Read")
            knobs[key].setFlag(nuke.STARTLINE)
    if "range_mode" in original:
        from .frame_range import bounds_names
        for key, label in zip(bounds_names(node), ("First", "Last")):
            if key in original:
                knobs[key].setLabel(label)
    for key in ("alpha_name", "roto_name", "refine_name", "inpaint_name", "dlss_name", "track_name"):
        if key in knobs:
            knobs[key].setLabel("Cache Name")
            knobs[key].setTooltip("Name of this cache inside Cache Folder. Folder, name and version identify the cached files.")
    folder_key = "cache_root" if "cache_root" in knobs else "map_cache"
    if folder_key in knobs:
        knobs[folder_key].setLabel("Cache Folder")
        knobs[folder_key].setTooltip(COMMON["cache_root"])
    for key in ("cache_version", "new_cache_version", "cache_frames", "refresh_frames"):
        if key in knobs:
            knobs[key].setTooltip(COMMON[key])
    for key in ("open_model_manager", "ltx_model_manager", "tracking_manager"):
        if key in knobs:
            knobs[key].setLabel("Model Manager…")
    for key in ("output_mode", "viewer_output", "output"):
        if key in original:
            knobs[key].setLabel("Output Mode")
    if "vector_section" in knobs and "bake_vector_map" in knobs:
        knobs["vector_section"].setVisible(False)
    if node.knob("kyven_title"):
        _update_title(node)
    if not getattr(nuke, "_kyven_panel_titles_installed", False):
        nuke.addKnobChanged(_model_changed, nodeClass="Group")
        nuke._kyven_panel_titles_installed = True
    return wanted != original
