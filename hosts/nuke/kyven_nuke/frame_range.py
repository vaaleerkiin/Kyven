"""Inclusive processing ranges shared by Kyven's Nuke nodes."""


def add(nuke, node, *, legacy=False):
    if "range_mode" not in node.knobs():
        knob = nuke.Enumeration_Knob("range_mode", "Range", ["Global", "Input", "Custom"])
        node.addKnob(knob)
        knob.setValue("Custom" if legacy else "Global")
        knob.setTooltip("Global follows Project Settings. Input follows the connected Source. "
                        "Custom uses the inclusive First and Last frames below.")


def bounds_names(node):
    knobs = node.knobs()
    if "range_first" in knobs:
        return "range_first", "range_last"
    if "range_section" in knobs and "reference" in knobs:
        return "first", "last"
    return "first_frame", "last_frame"


def resolve(nuke, node):
    knobs = node.knobs()
    mode = node["range_mode"].value() if "range_mode" in knobs else "Custom"
    if mode == "Global":
        root = nuke.root()
        return int(root["first_frame"].value()), int(root["last_frame"].value())
    if mode == "Input":
        source = node.input(int(node.node("Source")["number"].value()))
        if source is None:
            raise ValueError("Connect Source to use the Input frame range.")
        return int(source.firstFrame()), int(source.lastFrame())
    first, last = bounds_names(node)
    return int(node[first].value()), int(node[last].value())


def update(node):
    knobs = node.knobs()
    if "range_mode" not in knobs:
        return
    ranged = "input_cache_scope" not in knobs or node["input_cache_scope"].value() == "Frame Range"
    node["range_mode"].setVisible(ranged)
    custom = ranged and node["range_mode"].value() == "Custom"
    for name in bounds_names(node):
        if name in knobs:
            node[name].setVisible(custom)


def upgrade(nuke, node):
    """Keep the saved endpoints of groups created before Range was introduced."""
    from .node import _place_knob_after

    knobs = node.knobs()
    if "range_mode" in knobs:
        return
    first, _ = bounds_names(node)
    names = list(knobs)
    if first not in names:
        return
    add(nuke, node, legacy=True)
    _place_knob_after(node, "range_mode", names[names.index(first) - 1])
    if "source_range" in knobs:
        node["source_range"].setVisible(False)
    update(node)


def upgrade_loaded():
    import nuke
    from .node import upgrade_cache_fields

    for node in nuke.allNodes("Group", recurseGroups=True):
        knobs = node.knobs()
        if "kyven" in knobs and not ("kyven_kind" in knobs and knobs["kyven_kind"].value() == "minimax_inpaint"):
            upgrade_cache_fields(node)
        if "kyven" in knobs and "planar" in knobs and "guide_section" in knobs:
            from .tracking_node import ensure_tracker_header, ensure_tracking_models
            ensure_tracker_header(node, node["planar"].value())
            ensure_tracking_models(node)
        if "viewer_pattern" in knobs and "point_editor" in knobs and "viewer_handle" in knobs:
            from .tracking_node import upgrade_point_handle
            upgrade_point_handle(node)
        if ("kyven" in knobs and ("input_cache_scope" in knobs or
                                  ("source_range" in knobs and "reference" in knobs))):
            upgrade(nuke, node)
            if "kyven_kind" in knobs and node["kyven_kind"].value() == "refine":
                from .input_cache import ensure_controls
                ensure_controls(node)
            if "kyven_kind" in knobs and node["kyven_kind"].value() == "ltx_alpha":
                from .ltx_alpha_node import ensure_controls
                ensure_controls(node)
            if "kyven_kind" in knobs and node["kyven_kind"].value() == "ltx_inpaint":
                from .ltx_clean_plate_node import ensure_edge_color_control, label_inpaint_beta
                label_inpaint_beta(node)
                ensure_edge_color_control(node)
            if "kyven_kind" in knobs and node["kyven_kind"].value() == "ltx_inpaint":
                from . import ltx_controls
                from .ltx_clean_plate_node import ensure_plate_match_control, upgrade_output_mask
                upgrade_output_mask(node)
                ensure_plate_match_control(node)
                ltx_controls.ensure(node)
            if "kyven_kind" in knobs and node["kyven_kind"].value() == "ltx_clean_plate":
                from . import ltx_controls
                from .ltx_clean_plate_node import ensure_fill_controls
                ensure_fill_controls(node)
                ltx_controls.ensure(node)
            if "kyven_kind" in knobs and node["kyven_kind"].value() == "minimax_inpaint":
                from . import ltx_controls
                from .ltx_clean_plate_node import ensure_minimax_method
                ensure_minimax_method(node)
                ltx_controls.ensure(node)
            if "source_range" in knobs and "planar" not in knobs and not node["knobChanged"].value():
                install_map_callback(node)
        if ("kyven_logo" in knobs and "kyven" in knobs and
                not ("kyven_kind" in knobs and node["kyven_kind"].value() == "minimax_inpaint")):
            from .panel_layout import apply
            apply(node)


def install_map_callback(node):
    node["knobChanged"].setValue(
        "if nuke.thisKnob().name() == 'range_mode':\n"
        "    from kyven_nuke import frame_range\n"
        "    frame_range.update(nuke.thisNode())")
