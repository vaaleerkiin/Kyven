"""Color-management helpers for Nuke data images."""

from __future__ import annotations

from typing import Any

from kyven_nuke.project_color import PROJECT_KNOBS, configure_ocio, project_rgb

# Nuke's Knob::DO_NOT_WRITE flag, also used for project-specific raw I/O defaults.
_DO_NOT_WRITE = 0x0200


def ocio_bridge(nuke: Any, name: str, source: Any) -> Any:
    node = nuke.toNode(name)
    if node is None:
        node = nuke.nodes.OCIOColorSpace(name=name, disable=True)
    node.setInput(0, source)
    return node


def configure_source_exports(nuke: Any, group: Any, writer_names: tuple[str, ...]) -> None:
    """Export model RGB as sRGB using working-space primaries and native transfer."""
    group.begin()
    try:
        writers = [nuke.toNode(name) for name in writer_names]
        if not any(writers):
            return
        bridge = ocio_bridge(nuke, "KyvenWorkingToModelLinear", nuke.toNode("Source"))
        configure_ocio(bridge, project_rgb(nuke))
        encode = nuke.toNode("KyvenEncodeModelSRGB")
        if encode is None:
            encode = nuke.nodes.Colorspace(name="KyvenEncodeModelSRGB", colorspace_in="RGB",
                                           colorspace_out="sRGB")
        encode.setInput(0, bridge)
        for writer in writers:
            if writer is not None:
                writer.setInput(0, encode)
                set_data_io(writer)
    finally:
        group.end()


def refresh_project_color(nuke: Any) -> None:
    """Repair saved graphs and refresh cached readbacks when project color changes."""
    try:
        root = nuke.root()
        groups = nuke.allNodes("Group", group=root, recurseGroups=True)
        detached = nuke.allNodes("OCIOColorSpace", group=root, recurseGroups=True)
    except ValueError:
        # Nuke emits Root changes while closing the previous script, before
        # the replacement Root is attached. The load callback handles it.
        return
    for group in groups:
        kind = group.knob("kyven_kind")
        if kind is None:
            continue
        try:
            if kind.value() == "segment":
                configure_source_exports(nuke, group, ("KyvenSourceWrite", "KyvenVideoWrite"))
            elif kind.value() == "ltx_alpha":
                configure_source_exports(nuke, group, ("KyvenSourceWrite",))
            elif kind.value() in {"ltx_clean_plate", "ltx_inpaint"}:
                from kyven_nuke.ltx_clean_plate_node import configure_color
                configure_color(nuke, group)
            elif kind.value() == "edge_extend":
                from kyven_nuke.edge_node import configure_color
                configure_color(nuke, group)
            elif kind.value() == "fba_edge_test":
                from kyven_nuke.fba_edge_node import configure_color
                configure_color(nuke, group)
            elif kind.value() == "refine":
                configure_source_exports(nuke, group, ("KyvenRefineSourceWrite",))
            elif kind.value() == "inpaint":
                if "qwen_system_prompt" in group.knobs() and "fill_prompt_editor" not in group.knobs():
                    from kyven_nuke.generative_fill_node import ensure_prompt_layout
                    ensure_prompt_layout(group)
                if "qwen_system_prompt" in group.knobs() and (
                    group.node("KyvenFillOutputBounds") is None or group.knob("fill_expand_sampling") is None
                    or group.knob("mage_focus_small_additions") is None
                    or group.knob("fill_edit_area") is None
                    or group["mask_section"].visible()
                ):
                    from kyven_nuke.generative_fill_node import _ensure_fill_graph
                    _ensure_fill_graph(group)
                else:
                    from kyven_nuke.inpaint_node import _configure_color_io
                    _configure_color_io(group)
            elif kind.value() == "dlss":
                from kyven_nuke.dlss_node import _ensure_output_graph
                _ensure_output_graph(group)
            for child in group.nodes():
                if child.Class() in {"Read", "Write"} and child["raw"].value():
                    set_data_io(child)
        except (RuntimeError, ValueError, NameError) as exc:
            nuke.tprint(f"Kyven color update for {group.fullName()}: {exc}")
    for node in detached:
        if node.name().startswith("KyvenDetachedDlssToWorking"):
            from kyven_nuke.dlss_node import configure_result_color
            set_data_io(node.input(0))
            configure_result_color(nuke, node)
        elif node.name().startswith("KyvenDetachedSRGBToWorking"):
            native = node.input(0)
            automatic = native is not None and native["colorspace_out"].value() == "RGB"
            if native is not None:
                set_data_io(native.input(0))
            configure_ocio(node, project_rgb(nuke) if automatic else None, inverse=True)


def install_project_color_callbacks(nuke: Any) -> None:
    if getattr(nuke, "_kyven_project_color_callbacks", False):
        return

    def working_space_changed() -> None:
        knob = nuke.thisKnob()
        if knob is not None and knob.name() in PROJECT_KNOBS:
            refresh_project_color(nuke)

    nuke.addKnobChanged(working_space_changed, nodeClass="Root")
    nuke.addOnScriptLoad(lambda: refresh_project_color(nuke))
    nuke._kyven_project_color_callbacks = True


def set_data_io(node: Any) -> None:
    """Make a Nuke Read or Write bypass OCIO transforms for masks and mattes."""

    if node is None:
        return
    knobs = node.knobs()
    # Nuke can validate the hidden OCIO controls of a Read/Write even for raw
    # files. Rebind those as well when the active config has a data space.
    for name in ("colorspace", "in_colorspace", "out_colorspace", "ocioColorspace"):
        if name not in knobs:
            continue
        knob = node[name]
        try:
            values = knob.values()
        except (AttributeError, TypeError):
            continue
        for value in values:
            key = str(value).partition("\t")[0]
            normalized = "".join(c for c in key.lower() if c.isalnum())
            if normalized == "data" or normalized == "raw" or normalized.endswith("raw"):
                knob.setValue(key)
                break
    if "raw" in knobs:
        node["raw"].setValue(True)
        # A raw file ignores display and view. Saving their current names can
        # trigger an invalid-enum dialog when another OCIO config loads the script.
        for name in ("display", "view"):
            if name in knobs:
                node[name].setFlag(_DO_NOT_WRITE)


def set_interchange_color_io(node: Any) -> None:
    """Choose a texture/input sRGB interchange space for AI image files.

    LaMa consumes ordinary display-encoded 8-bit sRGB pixels. Under ACES, a
    texture/input space is the reversible interchange transform; an Output or
    display sRGB transform is not suitable for a model round trip.
    """

    knobs = node.knobs()
    if "raw" in knobs:
        node["raw"].setValue(False)
    if "colorspace" not in knobs:
        return
    colorspace = node["colorspace"]
    try:
        values = list(colorspace.values())
    except (AttributeError, TypeError):
        values = []
    ranked: list[tuple[int, str]] = []
    for value in values:
        key = str(value).partition("\t")[0]
        normalized = "".join(character for character in key.lower() if character.isalnum())
        if normalized == "utilitysrgbtexture":
            ranked.append((0, key))
        elif "srgb" in normalized and "texture" in normalized and "linear" not in normalized:
            ranked.append((1, key))
        elif normalized == "srgb":
            ranked.append((2, key))
    if ranked:
        colorspace.setValue(min(ranked)[1])


def match_color_io(source: Any, target: Any) -> None:
    """Make a cached color Read invert the exact colorspace used by its Write."""

    source_knobs = source.knobs()
    target_knobs = target.knobs()
    if "raw" in target_knobs:
        target["raw"].setValue(False)
    if "colorspace" not in source_knobs or "colorspace" not in target_knobs:
        return
    source_value = source["colorspace"].value
    value = source_value() if callable(source_value) else source_value
    try:
        target["colorspace"].setValue(value)
    except (TypeError, ValueError):
        return


def configure_ai_color_io(source: Any, targets: tuple[Any, ...], *, linear: bool) -> None:
    """Configure a symmetric Nuke -> model -> Nuke color round trip."""

    if linear:
        set_data_io(source)
        for target in targets:
            if target is not None:
                set_data_io(target)
        return
    set_interchange_color_io(source)
    for target in targets:
        if target is not None:
            match_color_io(source, target)
