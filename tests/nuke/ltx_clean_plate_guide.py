"""Verify the native help, mode changes and saved-group upgrades without inference."""

import sys
import tempfile
from pathlib import Path

import nuke

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]
from kyven_nuke import frame_range, ltx_clean_plate_node


def check_guide(node):
    order = list(node.knobs())
    assert node["clean_guide"].label() == "Guide"
    assert "clean_guide_language" not in order
    assert order.index("fill_method_tip") == order.index("fill_method") + 1
    assert order.index("clean_guide") > order.index("process_range")
    assert order.index("clean_guide_body") == order.index("clean_guide") + 1
    body = node["clean_guide_body"].value()
    for action in (
        "Connect the clip to Source",
        "Process Frame Range",
        "Describe Background",
        "LTX → Inpaint",
    ):
        assert action in body
    assert "Справка" not in body
    assert node["knobChanged"].value().count("import update_fill_controls") == 1


source = nuke.nodes.Constant()
current = ltx_clean_plate_node.create_ltx_clean_plate_node()
current.setInput(0, source)
check_guide(current)
assert current["fill_method"].value() == "LTX Clean Plate"
assert "Process Current Frame" in current["fill_method_tip"].value()
current["fill_method"].setValue("Describe Background")
assert "small waves" in current["fill_method_tip"].value() and current["prompt"].visible()
current["prompt"].setValue("Ripples moving across the water.")
current["fill_method"].setValue("LTX Clean Plate")
assert "one LTX frame" in current["fill_method_tip"].value()
current["fill_method"].setValue("Auto Remove")
assert "One frame uses LaMa" in current["fill_method_tip"].value() and not current["prompt"].visible()

# Simulate a group saved before there was a Guide tab.
legacy = ltx_clean_plate_node.create_ltx_clean_plate_node()
legacy.setInput(0, source)
legacy["fill_method"].setValue("Describe Background")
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
translated["fill_method"].setValue("Auto Remove")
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
    assert (
        legacy["fill_method"].value() == "Describe Background"
        and legacy["prompt"].value() == "Dark oak grain"
    )
    assert not legacy["crop_to_alpha"].value() and frame_range.resolve(nuke, legacy) == (8, 16)
    order = list(legacy.knobs())
    assert order.index("artist_tab") < order.index("artist_note") < order.index("clean_guide")
    legacy["range_mode"].setValue("Input")
    assert not legacy["range_first"].visible()
    assert "clean_guide_language" not in translated["knobChanged"].value()
    assert translated["fill_method"].value() == "Auto Remove" and "LaMa" in translated["fill_method_tip"].value()
    translated["fill_method"].setValue("Describe Background")
    assert "small waves" in translated["fill_method_tip"].value()
    assert "clean_guide" not in ltx_clean_plate_node.create_ltx_inpaint_node().knobs()
    nuke.scriptClear()
print("English Clean Plate guide, mode changes and saved groups passed")
