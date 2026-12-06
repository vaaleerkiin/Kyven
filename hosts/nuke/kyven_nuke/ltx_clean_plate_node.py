"""Nuke adapters for full Clean Plate and saved LTX Inpaint groups."""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from kyven.ltx_inpaint.request import LtxInpaintRequest
from kyven.minimax_h3.request import EDIT_METHODS, MiniMaxRequest
from kyven_nuke import config, frame_range, ltx_clean_plate_guide, ltx_controls
from kyven_nuke import node as host
from kyven_nuke.branding import add_node_branding
from kyven_nuke.color_management import configure_ocio, project_rgb, set_data_io
from kyven_nuke.ltx_alpha_node import (
    bind_output_reads,
    manager_control,
    mask_pattern,
    source_pattern,
)

PROMPT_HELP = "Describe the background, lighting or camera motion. Leave blank for the default empty scene."


def configure_color(nuke, node):
    pair = project_rgb(nuke)
    configure_ocio(node.node("CleanWorkingTo709"), pair)
    configure_ocio(node.node("Clean709ToWorking"), pair, inverse=True)


def input_patterns(node):
    configure_color(host._nuke(), node)
    if node["kyven_kind"].value() == "ltx_clean_plate" and ltx_controls.crop_mode(node) != "Auto Crop by Alpha":
        return [(node.node("CleanSourceWrite"), source_pattern(node))]
    writer = node.node("CleanMaskWrite")
    guide = mask_guide(node)
    if writer.input(0) != guide:
        writer.setInput(0, guide)
    return [(node.node("CleanSourceWrite"), source_pattern(node)), (writer, mask_pattern(node))]


def mask_guide(node):
    source = node.node("CleanExternalMask" if node.input(1) is not None else "Source")
    invert = node.node("MiniMaxInvertMask")
    if invert is None:
        return source
    if invert.input(0) != source:
        invert.setInput(0, source)
    return invert


def input_specs(node, frame):
    return [(writer, Path(str(pattern) % frame)) for writer, pattern in input_patterns(node)]


def upgrade_output_mask(node):
    # Older groups also masked the copy by Source alpha, hiding valid edits.
    result = node.node("CleanCoveredRGB")
    if result is not None and result["maskChannelInput"].value() in ("alpha", "rgba.alpha"):
        result["maskChannelInput"].setValue("none")


def attach(node, result):
    reads = (("CleanRGBRead", "output_pattern"),)
    if node["kyven_kind"].value() in {"ltx_inpaint", "minimax_inpaint"}:
        bind_output_reads(node, result, (*reads, ("CleanSupportRead", "support_pattern")))
        upgrade_output_mask(node)
    else:
        bind_output_reads(node, result, reads)
        legacy = node.node("CleanCoveredRGB")
        if legacy is not None:
            for child in node.nodes():
                if child.Class() == "Switch" and child.input(1) == legacy:
                    child.setInput(1, node.node("Clean709ToWorking"))
    node["clean_first"].setValue(result["first_frame"])
    node["clean_last"].setValue(result["last_frame"])
    node["clean_ready"].setValue(True)
    host._refresh_node_output(node, clear_cache=False)


def _graph(nuke, node, *, inpaint, minimax=False):
    with node:
        src = nuke.nodes.Input(name="Source", number=0)
        enter = nuke.nodes.OCIOColorSpace(name="CleanWorkingTo709", inputs=[src], disable=True)
        writers = [("CleanSourceWrite", enter, "rgba" if inpaint else "rgb")]
        mask = nuke.nodes.Input(name="Mask" if inpaint else "CropGuide", number=1)
        external = nuke.nodes.Copy(name="CleanExternalMask", inputs=[src, mask])
        external["from0"].setValue("rgba.alpha")
        external["to0"].setValue("rgba.alpha")
        if minimax:
            invert = nuke.nodes.Expression(name="MiniMaxInvertMask", inputs=[src],
                                           channel0="rgba.alpha", expr0="1-a")
            invert["disable"].setExpression("!parent.invert_mask")
        writers.append(("CleanMaskWrite", src, "alpha"))
        for name, inp, channels in writers:
            writer = nuke.nodes.Write(name=name, inputs=[inp], channels=channels, file_type="exr")
            writer["datatype"].setValue("32 bit float")
            writer["compression"].setValue("Zip (16 scanlines)")
            if "autocrop" in writer.knobs():
                writer["autocrop"].setValue(False)
            set_data_io(writer)
        rgb = nuke.nodes.Read(name="CleanRGBRead", before="black", after="black", on_error="black")
        set_data_io(rgb)
        working = nuke.nodes.OCIOColorSpace(name="Clean709ToWorking", inputs=[rgb], disable=True)
        result = working
        if inpaint:
            support = nuke.nodes.Read(name="CleanSupportRead", before="black", after="black", on_error="black")
            set_data_io(support)
            result = nuke.nodes.Copy(name="CleanCoveredRGB", inputs=[src, working, support])
            result["maskChannelMask"].setValue("rgba.alpha")
            for i, channel in enumerate(("red", "green", "blue")):
                result[f"from{i}"].setValue(f"rgba.{channel}")
                result[f"to{i}"].setValue(f"rgba.{channel}")
        switch = nuke.nodes.Switch(inputs=[src, result])
        switch["which"].setExpression("parent.clean_ready && parent.output_mode == 0 && frame >= parent.clean_first && frame <= parent.clean_last")
        nuke.nodes.Output(inputs=[switch])
    configure_color(nuke, node)


def create_ltx_clean_plate_node() -> Any:
    return _create_rgb_node(inpaint=False)


def create_ltx_inpaint_node() -> Any:
    return _create_rgb_node(inpaint=True)


def create_minimax_inpaint_node() -> Any:
    return _create_rgb_node(inpaint=True, minimax=True)


def ensure_minimax_method(node, default="Fun ControlNet"):
    if "minimax_method" in node.knobs():
        return
    knob = host._nuke().Enumeration_Knob("minimax_method", "Edit Method", list(EDIT_METHODS))
    knob.setTooltip("Latent Mask starts from Source and is useful for targeted edits. "
                    "Fun ControlNet uses a masked guide and can suit large background replacements.")
    node.addKnob(knob)
    knob.setValue(default)
    host._place_knob_after(node, "minimax_method", "prompt")


def label_inpaint_beta(node: Any) -> None:
    node["kyven"].setLabel("LTX Inpaint (Beta)")
    if not node["label"].value():
        node["label"].setValue("Beta")
    mode = node.knob("output_mode")
    if mode is not None and mode.values() == ["Inpaint", "Source"]:
        selected = int(mode.getValue())
        mode.setValues(["Inpaint (Beta)", "Source"])
        if not mode.isAnimated() and int(mode.getValue()) != selected:
            mode.setValue(selected)


def ensure_edge_color_control(node: Any) -> None:
    if "edge_color_match" in node.knobs():
        return
    knob = host._ensure_double_slider(node, "edge_color_match", "Edge Color Match", 0, 1, LtxInpaintRequest.edge_color_match)
    knob.setTooltip("Match the patch to clean colors around the alpha. Set to 0 for the original model colors.")
    host._place_knob_after(node, "edge_color_match", "guide_padding")


def ensure_plate_match_control(node: Any) -> None:
    if node["kyven_kind"].value() != "ltx_inpaint" or "plate_match" in node.knobs():
        return
    knob = host._ensure_double_slider(node, "plate_match", "Recover Background", 0, 1, LtxInpaintRequest.plate_match)
    knob.setTooltip("Recover background from aligned, uncovered source frames inside the matte. "
                    "Use 1 for removal and 0 to keep a prompted replacement.")
    host._place_knob_after(node, "plate_match", "edge_color_match")


def update_fill_controls(node):
    """A saved knobChanged callback can run before the group has been upgraded."""
    for key in ("prompt", "temporal_window", "temporal_overlap", "seed"):
        if key in node.knobs():
            node[key].setVisible(True)


def show_fill_manager():
    """Compatibility with the Model Manager button in previously saved groups."""
    from kyven_nuke.model_manager import show_model_manager
    show_model_manager("ltx-2.5-clean-plate")


def ensure_fill_controls(node):
    manager_control(node, "ltx-2.5-clean-plate")
    legacy = node.knob("fill_method")
    if legacy is not None:
        # An artist can change the menu after rendering. Also identify the attached
        # legacy sequences on disk, independently of the last selected menu item.
        if node["clean_ready"].value():
            path = Path(node.node("CleanRGBRead")["file"].value())
            if (legacy.value() != "LTX Clean Plate" or path.name.startswith("inpaint.")
                    or (path.parent / "method.json").is_file()):
                node["clean_ready"].setValue(False)
                node["kyven_status"].setValue("Click Process Current Frame or Process Frame Range to render with LTX Clean Plate.")
        update_fill_controls(node)
        callback = node["knobChanged"]
        script = callback.value()
        handler = ("\n    from kyven_nuke.ltx_clean_plate_node import update_fill_controls"
                   "\n    update_fill_controls(nuke.thisNode())")
        for condition in ("== 'fill_method'", "in ('fill_method', 'clean_guide_language')"):
            script = script.replace(f"\nif nuke.thisKnob().name() {condition}:" + handler, "")
        if script != callback.value():
            callback.setValue(script)
        node.removeKnob(legacy)
        node["ltx_model_manager"].setCommand("__import__('kyven_nuke').show_model_manager('ltx-2.5-clean-plate')")
    nuke = host._nuke()
    for name in ("plate_match", "crop_to_alpha", "context_padding"):
        knob = node.knob(name)
        if knob is not None:
            knob.setVisible(False)
    if node.knob("clean_crop_mode") is None:
        mode = nuke.Enumeration_Knob("clean_crop_mode", "Processing Area",
                                    ["Full Frame", "Manual ROI", "Auto Crop by Alpha"])
        node.addKnob(mode)
        host._place_knob_after(node, mode.name(), "working_size")
        box = nuke.BBox_Knob("clean_roi", "Manual ROI")
        box.setFlag(nuke.NO_ANIMATION)
        node.addKnob(box)
        host._place_knob_after(node, box.name(), mode.name())
        padding = host._ensure_double_slider(node, "clean_crop_padding", "Context Padding (px)", 0, 1024, 128)
        host._place_knob_after(node, padding.name(), box.name())
        callback = node["knobChanged"]
        callback.setValue(callback.value() + "\nif nuke.thisKnob().name() in "
                          "('clean_crop_mode', 'clean_roi', 'clean_crop_padding', 'inputChange'):\n"
                          "    from kyven_nuke.ltx_clean_plate_node import update_crop_controls\n"
                          "    update_crop_controls(nuke.thisNode())")
    update_crop_controls(node)
    prompt = node.knob("prompt")
    if prompt is None:
        prompt = nuke.Multiline_Eval_String_Knob("prompt", "Prompt")
        node.addKnob(prompt)
    prompt.setLabel("Prompt")
    prompt.setTooltip(PROMPT_HELP)
    size = node["working_size"]
    if "Native" not in size.values():
        size.setValues(["Native", *size.values()])
        size.setValue("Native")
    if node.knob("color_match") is None:
        knob = nuke.Boolean_Knob("color_match", "Match Source Color")
        node.addKnob(knob)
        knob.setValue(True)
        knob.setTooltip("Match the full result to Source with a grade smoothed across the selected range.")
        host._place_knob_after(node, "color_match", "prompt")
    ltx_clean_plate_guide.ensure(node)


def update_crop_controls(node):
    if node.knob("ltx_crop_mode") is not None:
        ltx_controls.update_crop(node, "inputChange")
        ltx_controls.changed(node, "clean_crop_mode")
        return
    mode = node["clean_crop_mode"].value()
    box = node["clean_roi"]
    box.setVisible(mode == "Manual ROI")
    node["clean_crop_padding"].setVisible(mode != "Full Frame")
    source = node.input(0)
    if mode == "Manual ROI" and source is not None and not any(box.value()):
        box.setValue([0, 0, source.width(), source.height()])
    if node.knob("ltx_area_info") is not None:
        ltx_controls.changed(node, "clean_crop_mode")


def create_plate_read():
    nuke = host._nuke()
    node = nuke.thisNode()
    if not node["clean_ready"].value():
        nuke.message("Process a frame or range first.")
        return
    cached = node.node("CleanRGBRead")
    parent_name = node.fullName().rpartition(".")[0]
    with nuke.root():
        parent = nuke.toNode(parent_name) if parent_name else nuke.root()
        with parent:
            read = nuke.nodes.Read()
    read["file"].setValue(cached["file"].value())
    for name in ("first", "last", "origfirst", "origlast"):
        read[name].setValue(cached[name].value())
    pair = project_rgb(nuke)
    if pair is None:
        set_data_io(read)
    else:
        read["colorspace"].setValue(pair[1])
    read["label"].setValue(node["kyven"].label())
    read.setXpos(node.xpos() + 140)
    read.setYpos(node.ypos() + 120)
    node["kyven_status"].setValue(f"Created Result Read: {read.name()}")


def _create_rgb_node(*, inpaint: bool, minimax: bool = False) -> Any:
    nuke = host._nuke()
    source = next(iter(nuke.selectedNodes()), None)
    title = "Inpaint" if inpaint else "Clean Plate"
    kind = "ltx_inpaint" if inpaint else "ltx_clean_plate"
    prefix = "LTX"
    if minimax:
        kind, prefix = "minimax_inpaint", "MiniMax H3"
    node = nuke.nodes.Group()
    node.setName(("Kyven" + prefix + title).replace(" ", ""), uncollide=True)
    node["tile_color"].setValue(0x26374BFF)
    node.addKnob(nuke.Tab_Knob("kyven", prefix + " " + title))
    if inpaint and not minimax:
        label_inpaint_beta(node)
    add_node_branding(node, nuke)
    if not minimax:
        manager_control(node, "ltx-2.5-inpaint" if inpaint else "ltx-2.5-clean-plate")

    def add(knob, value, hidden=False):
        node.addKnob(knob)
        knob.setValue(value)
        if hidden:
            knob.setVisible(False)
        return knob

    for key, value in (("kyven_kind", kind), ("kyven_uuid", uuid.uuid4().hex), ("kyven_job_id", "")):
        add(nuke.String_Knob(key), value, True)
    for key in ("kyven_busy", "clean_ready"):
        add(nuke.Boolean_Knob(key), False, True)
    for key in ("clean_first", "clean_last"):
        add(nuke.Int_Knob(key), 0, True)
    add(nuke.Enumeration_Knob("input_cache_scope", "", ["Frame Range"]), "Frame Range", True)
    output_title = "Inpaint (Beta)" if inpaint and not minimax else title
    add(nuke.Enumeration_Knob("output_mode", "Output", [output_title, "Source"]), output_title)
    if inpaint:
        prompt_help = ("Describe what should appear inside the white area. Leave blank for background removal."
                       if minimax else "Describe what should appear inside the alpha. Leave empty to infer from the surrounding shot.")
        add(nuke.Multiline_Eval_String_Knob("prompt", "Prompt"), "").setTooltip(prompt_help)
        default = MiniMaxRequest.guide_padding if minimax else LtxInpaintRequest.guide_padding
        host._ensure_double_slider(node, "guide_padding", "Guide Expansion (px)", 0, 128, default).setTooltip(
            "Hide extra source pixels around the object from the model. Output coverage follows the original alpha.")
        if minimax:
            ensure_minimax_method(node, "Latent Mask")
            invert = add(nuke.Boolean_Knob("invert_mask", "Invert Mask"), False)
            invert.setFlag(nuke.NO_ANIMATION)
            invert.setTooltip("Use a foreground matte to protect the subject while editing the background.")
            add(nuke.Int_Knob("sampling_steps", "Sampling Steps"), MiniMaxRequest.steps).setTooltip(
                "Choose 1–50 steps. More steps take longer. Start with 8 for a preview.")
        else:
            ensure_edge_color_control(node)
            ensure_plate_match_control(node)
        add(nuke.Boolean_Knob("crop_to_alpha", "Crop to Input Alpha"), True).setTooltip(
            "Limit model context to the mask bounds. Output coverage follows the original alpha.")
        host._ensure_double_slider(node, "context_padding", "Context Padding (px)", 0, 1024, 128)
    else:
        add(nuke.Multiline_Eval_String_Knob("prompt", "Prompt"), "").setTooltip(PROMPT_HELP)
    sizes = ["256", "320", "384", "512", "640", "768", "960"] if minimax else ["384", "640", "960", "1280", "1920"]
    add(nuke.Enumeration_Knob("working_size", "Working Long Edge", sizes), "384" if minimax else "1920")
    windows = ltx_controls.H3_WINDOW_CHOICES if minimax else ltx_controls.WINDOW_CHOICES
    add(nuke.Enumeration_Knob("temporal_window", "Temporal Window", windows),
        str(MiniMaxRequest.window) if minimax else ("57" if inpaint else "49"))
    add(nuke.Enumeration_Knob("temporal_overlap", "Temporal Overlap", ["50%", "25%"]), "50%")
    add(nuke.Int_Knob("seed", "Seed"), 42)
    frame_range.add(nuke, node)
    for key, label, root_knob in (("range_first", "First", "first_frame"), ("range_last", "Last", "last_frame")):
        add(nuke.Int_Knob(key, label), int(nuke.root()[root_knob].value()))
    frame_range.update(node)
    frame_range.install_map_callback(node)
    if inpaint:
        cb = node["knobChanged"]
        cb.setValue(cb.value() + "\nif nuke.thisKnob().name() == 'crop_to_alpha':\n"
                    "    nuke.thisNode()['context_padding'].setEnabled(bool(nuke.thisKnob().value()))")
    if minimax:
        add(nuke.File_Knob("cache_root", "Cache Folder"), (config.cache_dir() / kind.replace("_", "-")).as_posix())
        add(nuke.String_Knob("alpha_name", "Plate Name"), node.name())
        add(nuke.String_Knob("cache_version", "Version"), "v001")
    else:
        host._ensure_artist_cache_fields(node, name_field="alpha_name")
    for key, label, module, action in (
        ("cache_frames", "Cache Frames", "input_cache", "cache_frames()"),
        ("refresh_frames", "Refresh Frames", "input_cache", "cache_frames(refresh=True)"),
        ("process_frame", "Process Current Frame", "ltx_alpha_node", "process(current=True)"),
        ("process_range", "Process Frame Range", "ltx_alpha_node", "process()"),
        ("cancel", "Cancel", "node", "cancel_current_job()"),
    ):
        node.addKnob(nuke.PyScript_Knob(key, label, f"__import__('kyven_nuke.{module}', fromlist=['{module}']).{action}"))
    node["cancel"].setEnabled(False)
    node.addKnob(nuke.Text_Knob("kyven_status", "Status", "Ready"))
    host._ensure_server_controls(node)
    if not inpaint:
        ensure_fill_controls(node)
    _graph(nuke, node, inpaint=inpaint, minimax=minimax)
    node.setInput(0, source)
    ltx_controls.ensure(node)
    if nuke.GUI:
        nuke.show(node)
    return node
