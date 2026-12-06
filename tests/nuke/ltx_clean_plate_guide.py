"""Verify the Clean Plate controls and migration of saved Nuke groups."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import nuke

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]
from kyven_nuke import frame_range, ltx_alpha_node, ltx_clean_plate_node
from kyven_nuke.color_management import set_data_io


def check_guide(node):
    order = list(node.knobs())
    assert node["clean_guide"].label() == "Guide"
    assert "clean_guide_language" not in order
    assert "fill_method" not in order
    assert order.index("fill_method_tip") == order.index("output_mode") + 1
    assert order.index("clean_guide") > order.index("process_range")
    assert order.index("clean_guide_body") == order.index("clean_guide") + 1
    body = node["clean_guide_body"].value()
    for action in (
        "Connect the clip to Source",
        "Process Frame Range",
        "Match Source Color",
        "Create Result Read",
    ):
        assert action in body
    assert "Справка" not in body
    assert "import update_fill_controls" not in node["knobChanged"].value()
    assert "Both use LTX Clean Plate" in node["fill_method_tip"].value()
    assert node["prompt"].visible() and node["temporal_window"].visible()
    with patch("kyven_nuke.show_model_manager") as manager:
        node["ltx_model_manager"].execute()
        manager.assert_called_once_with("ltx-2.5-clean-plate")


def old_method(node, value):
    menu = nuke.Enumeration_Knob("fill_method", "Fill Method", ["Auto Remove", "Describe Background", "LTX Clean Plate"])
    node.addKnob(menu)
    menu.setValue(value)
    node["ltx_model_manager"].setCommand(
        "__import__('kyven_nuke.ltx_clean_plate_node', fromlist=['show_fill_manager']).show_fill_manager()")
    node["knobChanged"].setValue(
        node["knobChanged"].value() + "\nif nuke.thisKnob().name() == 'fill_method':"
        "\n    from kyven_nuke.ltx_clean_plate_node import update_fill_controls\n    update_fill_controls(nuke.thisNode())")


def check_masked_rgb(folder):
    fmt = nuke.addFormat("64 32 0 0 64 32 1 KyvenCleanMaskTest")
    plate = nuke.nodes.Constant(format=fmt.name())
    plate["color"].setValue([0.25, 0.5, 1.5, 1])
    source = nuke.nodes.Expression(inputs=[plate], channel0="rgba.alpha", expr0="x < 16 ? 0 : (x < 32 ? 0.25 : 1)")
    mask = nuke.nodes.Expression(inputs=[plate], channel0="rgba.alpha", expr0="y < 8 ? 0 : (y < 16 ? 0.5 : 1)")
    support = nuke.nodes.Expression(inputs=[mask], channel0="rgba.alpha", expr0="a > 0")
    # The server already blended the soft band. Use a sentinel outside it to test the mask socket.
    rgb = nuke.nodes.Expression(inputs=[source], channel0="rgba.red", expr0="y < 8 ? 4 : (y < 16 ? 0.625 : 1)")
    result = {"first_frame": 1, "last_frame": 1}
    for key, image, channels in (("output_pattern", rgb, "rgba"), ("support_pattern", support, "alpha")):
        pattern = (folder / (key + ".%04d.exr")).as_posix()
        write = nuke.nodes.Write(inputs=[image], file=pattern, file_type="exr", channels=channels)
        set_data_io(write)
        nuke.execute(write, 1, 1)
        result[key] = pattern
    for create in (ltx_clean_plate_node.create_ltx_inpaint_node,):
        node = create()
        node.setInput(0, source)
        node.setInput(1, mask)
        ltx_clean_plate_node.attach(node, result)
        for x, alpha in ((4.5, 0), (24.5, 0.25), (48.5, 1)):
            for y, red in ((4.5, 0.25), (12.5, 0.625), (24.5, 1)):
                assert node.sample("rgba.red", x, y, frame=1) == red
                assert node.sample("rgba.alpha", x, y, frame=1) == alpha
        nuke.delete(node)
    clean = ltx_clean_plate_node.create_ltx_clean_plate_node()
    clean.setInput(0, source)
    assert clean.node("Mask") is None and clean.node("CleanSupportRead") is None
    assert clean["working_size"].value() == "Native" and clean["color_match"].value()
    ltx_clean_plate_node.attach(clean, {key: result[key] for key in ("first_frame", "last_frame", "output_pattern")})
    assert clean.sample("rgba.red", 4.5, 4.5, frame=1) == 4
    clean["create_plate_read"].execute()
    assert any(read["file"].value() == result["output_pattern"] for read in nuke.allNodes("Read"))
    clean["output_mode"].setValue("Source")
    assert clean.sample("rgba.red", 4.5, 4.5, frame=1) == .25
    nuke.delete(clean)


source = nuke.nodes.Constant()
current = ltx_clean_plate_node.create_ltx_clean_plate_node()
current.setInput(0, source)
check_guide(current)
alpha = ltx_alpha_node.create_ltx_alpha_node()
shared = {
    "kyven_logo", "ltx_model_manager", "output_mode", "working_size", "show_area",
    "ltx_size_help", "ltx_area_info", "ltx_area_bounds", "temporal_window",
    "custom_temporal_window", "temporal_overlap", "seed", "range_mode", "range_first",
    "range_last", "cache_root", "alpha_name", "cache_version", "cache_frames", "refresh_frames",
    "process_frame", "process_range", "cancel", "kyven_status",
}
assert [name for name in current.knobs() if name in shared] == [name for name in alpha.knobs() if name in shared]
assert alpha.knob("prompt") is None and current["prompt"].label() == "Prompt"
assert not current["fill_method_tip"].visible()
nuke.delete(alpha)
current["prompt"].setValue("Ripples moving across the water.")
old_method(current, "LTX Clean Plate")

# Simulate a group saved before there was a Guide tab.
legacy = ltx_clean_plate_node.create_ltx_clean_plate_node()
legacy.setInput(0, source)
old_method(legacy, "Describe Background")
legacy["prompt"].setValue("Dark oak grain")
legacy["range_mode"].setValue("Custom")
legacy["range_first"].setValue(8)
legacy["range_last"].setValue(16)
legacy.addKnob(nuke.Boolean_Knob("crop_to_alpha", "Crop to Input Alpha"))
legacy["crop_to_alpha"].setValue(True)
for name in ("clean_guide_body", "clean_guide", "fill_method_tip"):
    legacy.removeKnob(legacy[name])
legacy.addKnob(nuke.Tab_Knob("artist_tab", "Artist"))
legacy.addKnob(nuke.String_Knob("artist_note", "Notes"))
legacy["artist_note"].setValue("Keep the rim")

# A previously saved bilingual tab should also reopen in English.
translated = ltx_clean_plate_node.create_ltx_clean_plate_node()
old_method(translated, "Auto Remove")
translated["prompt"].setVisible(False)
translated["temporal_window"].setVisible(False)
translated["clean_guide"].setLabel("Guide / Справка")
translated["clean_guide_body"].setValue("Справка")
translated["fill_method_tip"].setValue("Промпт не нужен")
translated.addKnob(
    nuke.Enumeration_Knob("clean_guide_language", "Language / Язык", ["English", "Русский"])
)
translated["clean_guide_language"].setValue("Русский")
translated["knobChanged"].setValue(
    translated["knobChanged"]
    .value()
    .replace("== 'fill_method':", "in ('fill_method', 'clean_guide_language'):")
)
names = [n.name() for n in (current, legacy, translated)]
beta = ltx_clean_plate_node.create_ltx_inpaint_node()
assert beta["kyven"].label() == "LTX Inpaint (Beta)" and beta["label"].value() == "Beta"
assert beta["output_mode"].value() == "Inpaint (Beta)"
beta_name = beta.name()
beta["kyven"].setLabel("LTX Inpaint")
beta["label"].setValue("Artist shot note")
beta["output_mode"].setValues(["Inpaint", "Source"])
beta["output_mode"].setValue("Source")

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
    old_alpha = ltx_alpha_node.create_ltx_alpha_node()
    old_alpha.removeKnob(old_alpha["ltx_crop_mode"])
    old_alpha["crop_to_alpha"].setExpression("frame >= 2")
    old_alpha_name = old_alpha.name()
    current.removeKnob(current["ltx_crop_mode"])
    current["clean_crop_mode"].setValue("Manual ROI")
    current["clean_roi"].setValue([1, 3, 25, 30])
    check_masked_rgb(Path(work))
    for group in (beta,):
        group.node("CleanCoveredRGB")["maskChannelInput"].setValue("rgba.alpha")
    # Keep a genuine old LTX result. A different saved mode or a LaMa
    # publication carrying its method record must be rendered again.
    for group, folder in [(current, "clean"), (translated, "old-auto"), (legacy, "old-description")]:
        target = Path(work) / folder
        target.mkdir()
        group.node("CleanRGBRead")["file"].setValue((target / "clean.%04d.exr").as_posix())
        group["clean_ready"].setValue(True)
    old_menu = ltx_clean_plate_node.create_ltx_clean_plate_node()
    old_method(old_menu, "LTX Clean Plate")
    old_menu.node("CleanRGBRead")["file"].setValue(translated.node("CleanRGBRead")["file"].value())
    old_menu["clean_ready"].setValue(True)
    (Path(work) / "old-auto" / "method.json").write_text("{}")
    old_name = old_menu.name()
    scene = (Path(work) / "shot.nk").as_posix()
    nuke.scriptSaveAs(scene, 1)
    nuke.scriptClear()
    nuke.scriptOpen(scene)
    frame_range.upgrade_loaded()
    frame_range.upgrade_loaded()
    current, legacy, translated = map(nuke.toNode, names)
    old_alpha = nuke.toNode(old_alpha_name)
    assert old_alpha["crop_to_alpha"].hasExpression()
    assert old_alpha["ltx_crop_mode"].getValueAt(1) == 0 and old_alpha["ltx_crop_mode"].getValueAt(2) == 1
    assert current["ltx_crop_mode"].value() == "Manual ROI"
    assert tuple(current["clean_roi"].value()) == (1, 3, 25, 30)
    beta = nuke.toNode(beta_name)
    for group in (beta,):
        assert group.node("CleanCoveredRGB")["maskChannelInput"].value() == "none"
        assert group.node("CleanCoveredRGB")["maskChannelMask"].value() == "alpha"
    assert beta["kyven"].label() == "LTX Inpaint (Beta)" and beta["label"].value() == "Artist shot note"
    assert beta["output_mode"].values() == ["Inpaint (Beta)", "Source"] and beta["output_mode"].value() == "Source"
    for node in (current, legacy, translated):
        check_guide(node)
    assert current["prompt"].value() == "Ripples moving across the water."
    assert legacy.input(0) == current.input(0) and legacy["artist_note"].value() == "Keep the rim"
    assert current["clean_ready"].value() and not legacy["clean_ready"].value()
    assert not translated["clean_ready"].value() and not nuke.toNode(old_name)["clean_ready"].value()
    assert (Path(work) / "old-auto" / "method.json").is_file()
    assert legacy["prompt"].value() == "Dark oak grain"
    assert not legacy["crop_to_alpha"].visible() and frame_range.resolve(nuke, legacy) == (8, 16)
    order = list(legacy.knobs())
    assert order.index("artist_tab") < order.index("artist_note") < order.index("clean_guide")
    legacy["range_mode"].setValue("Input")
    assert not legacy["range_first"].visible()
    assert "clean_guide_language" not in translated["knobChanged"].value()
    assert "Process Current Frame" in translated["kyven_status"].value()
    assert "clean_guide" not in ltx_clean_plate_node.create_ltx_inpaint_node().knobs()
    nuke.scriptClear()
print("LTX Clean Plate guide and saved group migration passed")
