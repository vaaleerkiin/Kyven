"""Verify the Clean Plate controls and migration of saved Nuke groups."""

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import nuke

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]
from kyven_nuke import frame_range, ltx_clean_plate_node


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
        "Match Source Plate",
        "LTX → Inpaint",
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


source = nuke.nodes.Constant()
current = ltx_clean_plate_node.create_ltx_clean_plate_node()
current.setInput(0, source)
check_guide(current)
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
legacy["crop_to_alpha"].setValue(False)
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

with tempfile.TemporaryDirectory() as work:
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
    beta = nuke.toNode(beta_name)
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
    assert not legacy["crop_to_alpha"].value() and frame_range.resolve(nuke, legacy) == (8, 16)
    order = list(legacy.knobs())
    assert order.index("artist_tab") < order.index("artist_note") < order.index("clean_guide")
    legacy["range_mode"].setValue("Input")
    assert not legacy["range_first"].visible()
    assert "clean_guide_language" not in translated["knobChanged"].value()
    assert "Process Current Frame" in translated["kyven_status"].value()
    assert "clean_guide" not in ltx_clean_plate_node.create_ltx_inpaint_node().knobs()
    nuke.scriptClear()
print("LTX Clean Plate guide and saved group migration passed")
