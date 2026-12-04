"""Nuke adapter for masked temporal RGB reconstruction on Kyven Server."""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from kyven.ltx_clean_plate.request import FILL_METHODS, FILL_MODELS, CleanPlateRequest
from kyven.ltx_inpaint.request import LtxInpaintRequest
from kyven_nuke import config, frame_range, ltx_clean_plate_guide
from kyven_nuke import node as host
from kyven_nuke.branding import add_node_branding
from kyven_nuke.color_management import configure_ocio, project_rgb, set_data_io
from kyven_nuke.ltx_alpha_node import manager_control, mask_pattern, source_pattern


def configure_color(nuke, node):
    pair = project_rgb(nuke)
    configure_ocio(node.node("CleanWorkingTo709"), pair)
    configure_ocio(node.node("Clean709ToWorking"), pair, inverse=True)


def input_specs(node, frame):
    configure_color(host._nuke(), node)
    writer = node.node("CleanMaskWrite")
    guide = node.node("CleanExternalMask" if node.input(1) is not None else "Source")
    if writer.input(0) != guide:
        writer.setInput(0, guide)
    return [(node.node("CleanSourceWrite"), Path(str(source_pattern(node)) % frame)),
            (writer, Path(str(mask_pattern(node)) % frame))]


def attach(node, result):
    for name, key in (("CleanRGBRead", "output_pattern"), ("CleanSupportRead", "support_pattern")):
        read = node.node(name)
        read["file"].setValue(Path(result[key]).as_posix())
        for field in ("first", "origfirst"):
            read[field].setValue(result["first_frame"])
        for field in ("last", "origlast"):
            read[field].setValue(result["last_frame"])
        set_data_io(read)
        read["reload"].execute()
    node["clean_first"].setValue(result["first_frame"])
    node["clean_last"].setValue(result["last_frame"])
    node["clean_ready"].setValue(True)
    host._refresh_node_output(node, clear_cache=False)


def _graph(nuke, node):
    with node:
        src = nuke.nodes.Input(name="Source", number=0)
        mask = nuke.nodes.Input(name="Mask", number=1)
        external = nuke.nodes.Copy(name="CleanExternalMask", inputs=[src, mask])
        external["from0"].setValue("rgba.alpha")
        external["to0"].setValue("rgba.alpha")
        enter = nuke.nodes.OCIOColorSpace(name="CleanWorkingTo709", inputs=[src], disable=True)
        for name, inp, channels in (("CleanSourceWrite", enter, "rgba"), ("CleanMaskWrite", src, "alpha")):
            writer = nuke.nodes.Write(name=name, inputs=[inp], channels=channels, file_type="exr")
            writer["datatype"].setValue("32 bit float")
            writer["compression"].setValue("Zip (16 scanlines)")
            if "autocrop" in writer.knobs():
                writer["autocrop"].setValue(False)
            set_data_io(writer)
        rgb = nuke.nodes.Read(name="CleanRGBRead", before="black", after="black", on_error="black")
        support = nuke.nodes.Read(name="CleanSupportRead", before="black", after="black", on_error="black")
        for read in (rgb, support):
            set_data_io(read)
        working = nuke.nodes.OCIOColorSpace(name="Clean709ToWorking", inputs=[rgb], disable=True)
        # The server already blended fractional coverage. Only switch the edited pixels back into Nuke.
        result = nuke.nodes.Copy(name="CleanCoveredRGB", inputs=[src, working, support])
        result["maskChannelInput"].setValue("rgba.alpha")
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
    if "plate_match" in node.knobs():
        return
    inpaint = node["kyven_kind"].value() == "ltx_inpaint"
    label = "Recover Background" if inpaint else "Match Source Plate"
    default = LtxInpaintRequest.plate_match if inpaint else CleanPlateRequest.plate_match
    knob = host._ensure_double_slider(node, "plate_match", label, 0, 1, default)
    knob.setTooltip("Recover background from aligned, uncovered source frames inside the matte. "
                    "Use 1 for removal and 0 to keep a prompted replacement.")
    host._place_knob_after(node, "plate_match", "edge_color_match" if inpaint else "prompt")


def fill_method(node):
    label = node["fill_method"].value()
    return next(key for key, name in FILL_METHODS.items() if name == label)


def update_fill_controls(node):
    method = fill_method(node)
    temporal_model = method != "auto"
    for key in ("prompt", "temporal_window", "temporal_overlap", "seed", "plate_match"):
        if key in node.knobs():
            node[key].setVisible(temporal_model)
    if "fill_method_tip" in node.knobs():
        tip = ltx_clean_plate_guide.TIPS[method]
        if node["fill_method_tip"].value() != tip:
            node["fill_method_tip"].setValue(tip)


def show_fill_manager():
    from kyven_nuke.model_manager import show_model_manager
    show_model_manager(FILL_MODELS[fill_method(host._nuke().thisNode())])


def ensure_fill_controls(node, *, new=False):
    if "fill_method" not in node.knobs():
        nuke = host._nuke()
        knob = nuke.Enumeration_Knob("fill_method", "Fill Method", list(FILL_METHODS.values()))
        host._add_knob(nuke, node, knob)
        knob.setValue(FILL_METHODS["auto" if new else "ltx"])
        knob.setTooltip("Auto Remove tracks the background from the mask alone. Include frames that reveal it. "
                        "For a moving surface, try Describe Background and describe what should fill the mask. "
                        "LTX Clean Plate selects the original adapter.")
        host._place_knob_after(node, "fill_method", "output_mode")
    ltx_clean_plate_guide.ensure(node)
    callback = node["knobChanged"]
    previous = callback.value()
    handler = ("    from kyven_nuke.ltx_clean_plate_node import update_fill_controls\n"
               "    update_fill_controls(nuke.thisNode())")
    hook = "if nuke.thisKnob().name() == 'fill_method':\n" + handler
    old_hook = "if nuke.thisKnob().name() in ('fill_method', 'clean_guide_language'):\n" + handler
    updated = previous.replace(old_hook, hook)
    if hook not in updated:
        updated += "\n" + hook
    if updated != previous:
        callback.setValue(updated)
        node["ltx_model_manager"].setCommand(
            "__import__('kyven_nuke.ltx_clean_plate_node', fromlist=['show_fill_manager']).show_fill_manager()")
    update_fill_controls(node)


def _create_rgb_node(*, inpaint: bool) -> Any:
    nuke = host._nuke()
    source = next(iter(nuke.selectedNodes()), None)
    title = "Inpaint" if inpaint else "Clean Plate"
    kind = "ltx_inpaint" if inpaint else "ltx_clean_plate"
    node = nuke.nodes.Group()
    node.setName("KyvenLTX" + title.replace(" ", ""), uncollide=True)
    node["tile_color"].setValue(0x26374BFF)
    node.addKnob(nuke.Tab_Knob("kyven", "LTX " + title))
    if inpaint:
        label_inpaint_beta(node)
    add_node_branding(node, nuke)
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
    output_title = "Inpaint (Beta)" if inpaint else title
    add(nuke.Enumeration_Knob("output_mode", "Output", [output_title, "Source"]), output_title)
    if inpaint:
        add(nuke.Multiline_Eval_String_Knob("prompt", "Prompt"), "").setTooltip(
            "Describe what should appear inside the alpha. Leave empty to infer from the surrounding shot.")
        host._ensure_double_slider(node, "guide_padding", "Guide Expansion (px)", 0, 128, LtxInpaintRequest.guide_padding).setTooltip(
            "Hide extra source pixels around the object from the model. Output coverage follows the original alpha.")
        ensure_edge_color_control(node)
    else:
        add(nuke.Multiline_Eval_String_Knob("prompt", "Empty Scene"), "").setTooltip(
            "Describe what fills the masked region, e.g. a bare oak tabletop with continuous wood grain.")
    ensure_plate_match_control(node)
    add(nuke.Boolean_Knob("crop_to_alpha", "Crop to Input Alpha"), True).setTooltip(
        "Limit model context to the union of the shot's masks. The edit always follows each frame's soft alpha.")
    host._ensure_double_slider(node, "context_padding", "Context Padding (px)", 0, 1024, 128)
    add(nuke.Enumeration_Knob("working_size", "Working Long Edge", ["384", "640", "960", "1280", "1920"]), "1920")
    add(nuke.Enumeration_Knob("temporal_window", "Temporal Window", ["9", "17", "25", "33", "41", "49", "57"]),
        "57" if inpaint else "49")
    add(nuke.Enumeration_Knob("temporal_overlap", "Temporal Overlap", ["50%", "25%"]), "50%")
    add(nuke.Int_Knob("seed", "Seed"), 42)
    frame_range.add(nuke, node)
    for key, label, root_knob in (("range_first", "First", "first_frame"), ("range_last", "Last", "last_frame")):
        add(nuke.Int_Knob(key, label), int(nuke.root()[root_knob].value()))
    frame_range.update(node)
    frame_range.install_map_callback(node)
    cb = node["knobChanged"]
    cb.setValue(cb.value() + "\nif nuke.thisKnob().name() == 'crop_to_alpha':\n"
                "    nuke.thisNode()['context_padding'].setEnabled(bool(nuke.thisKnob().value()))")
    add(nuke.File_Knob("cache_root", "Cache Folder"), (config.cache_dir() / kind.replace("_", "-")).as_posix())
    add(nuke.String_Knob("alpha_name", "Plate Name"), node.name())
    add(nuke.String_Knob("cache_version", "Version"), "v001")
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
        ensure_fill_controls(node, new=True)
    _graph(nuke, node)
    node.setInput(0, source)
    if nuke.GUI:
        nuke.show(node)
    return node
