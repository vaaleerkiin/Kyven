"""English help displayed in the native Clean Plate properties."""

from kyven_nuke import node as host

TIP = ("Connect the clip to Source. Process Current Frame or Process Frame Range.<br>"
       "Both use LTX Clean Plate.")

GUIDE = (
    "<b>Generate a clean background</b><br>"
    "Connect the clip to Source. Leave Prompt blank or describe the background.<br>"
    "For the whole clip, set Range to Input and click Process Frame Range.<br><br>"
    "<b>Resolution and color</b><br>"
    "Choose Full Frame, Manual ROI or Auto Crop by Alpha in Crop Mode.<br>"
    "Native keeps the original pixels in that area. Crop modes output the generated rectangle.<br>"
    "Match Source Color grades the complete generated shot to the source.<br>"
    "Choose Output Mode → Source to compare. Create Result Read opens the cached RGB EXRs."
)

def ensure(node):
    nuke = host._nuke()
    if "fill_method_tip" not in node.knobs():
        host._add_knob(nuke, node, nuke.Text_Knob("fill_method_tip", "", TIP))
        host._place_knob_after(node, "fill_method_tip", "output_mode")
    elif node["fill_method_tip"].value() != TIP:
        node["fill_method_tip"].setValue(TIP)
    node["fill_method_tip"].setVisible(False)
    if "clean_guide" not in node.knobs():
        node.addKnob(nuke.Tab_Knob("clean_guide", "Guide"))
    elif node["clean_guide"].label() != "Guide":
        node["clean_guide"].setLabel("Guide")
    if "clean_guide_language" in node.knobs():
        node.removeKnob(node["clean_guide_language"])
    if "clean_guide_body" not in node.knobs():
        host._add_knob(nuke, node, nuke.Text_Knob("clean_guide_body", "", GUIDE))
        host._place_knob_after(node, "clean_guide_body", "clean_guide")
    elif node["clean_guide_body"].value() != GUIDE:
        node["clean_guide_body"].setValue(GUIDE)
