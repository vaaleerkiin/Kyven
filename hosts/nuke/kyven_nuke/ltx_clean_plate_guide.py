"""English help displayed in the native Clean Plate properties."""

from kyven_nuke import node as host

TIP = ("Mask the object in white. You can leave Empty Scene blank.<br>"
       "Click Process Current Frame or Process Frame Range. Both use LTX Clean Plate.")

GUIDE = (
    "<b>Remove an object</b><br>"
    "1. Connect the clip to Source and the mask to Mask.<br>"
    "2. In the mask, paint the object white. Leave the rest black.<br>"
    "3. Leave Empty Scene blank or describe the background.<br>"
    "4. For one frame, click Process Current Frame.<br>"
    "For the whole clip, set Range to Input and click Process Frame Range.<br><br>"
    "<b>The camera or the object moves</b><br>"
    "Make the mask follow the object and process the frame range.<br>"
    "Include frames where the background is visible. Leave the mask black there.<br>"
    "Keep Match Source Plate at 1 for a steady background as the mask moves.<br>"
    "For a passing car, include frames where you can see it on either side of the mask.<br><br>"
    "<b>A shadow or outline is still visible</b><br>"
    "Extend the mask over the blurred edge, shadow or reflection.<br>"
    "To keep a passing hand, leave it black in the mask.<br><br>"
    "<b>Water, smoke or cloth moves behind the object</b><br>"
    "In Empty Scene, describe what you want to see,<br>"
    "for example “small waves moving left”. Check the motion on playback.<br><br>"
    "<b>A sign or pattern must match exactly</b><br>"
    "Use a clean frame that shows it. Line it up with your shot.<br><br>"
    "<b>Add or replace an object</b><br>"
    "Use LTX → Inpaint (Beta). Mask the area you want to change.<br>"
    "In Prompt, describe the object you want to see.<br>"
    "Leave Recover Background at 0."
)


def ensure(node):
    nuke = host._nuke()
    if "fill_method_tip" not in node.knobs():
        host._add_knob(nuke, node, nuke.Text_Knob("fill_method_tip", "", TIP))
        host._place_knob_after(node, "fill_method_tip", "output_mode")
    elif node["fill_method_tip"].value() != TIP:
        node["fill_method_tip"].setValue(TIP)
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
