"""English help displayed in the native Clean Plate properties."""

from kyven_nuke import node as host

TIPS = {
    "auto": "One frame uses LaMa. No prompt needed.<br>Use Process Frame Range to recover background visible in other frames.",
    "described": "LTX Inpaint (Beta) fills the mask using your description.<br>For water, try “small waves moving left”.",
    "ltx": "Mask the object in white and click Process Current Frame for one LTX frame.<br>For a shot, click Process Frame Range. You can leave Empty Scene blank.",
}

GUIDE = (
    "<b>Remove an object</b><br>"
    "1. Connect the clip to Source and the mask to Mask.<br>"
    "2. In the mask, paint the object white. Leave the rest black.<br>"
    "3. Choose LTX Clean Plate. You can leave Empty Scene blank.<br>"
    "4. For one frame, click Process Current Frame.<br>"
    "For the whole clip, set Range to Input and click Process Frame Range.<br><br>"
    "<b>The camera or the object moves</b><br>"
    "Choose Auto Remove to use visible background from other frames.<br>"
    "On a single frame this method uses LaMa. Make the mask follow the object.<br>"
    "If the object leaves the shot, include those frames.<br>"
    "Leave the mask black there so Kyven can use that background.<br><br>"
    "<b>A shadow or outline is still visible</b><br>"
    "Extend the mask over the blurred edge, shadow or reflection.<br>"
    "To keep a passing hand, leave it black in the mask.<br><br>"
    "<b>Water, smoke or cloth moves behind the object</b><br>"
    "Choose Describe Background. In Empty Scene, write what<br>"
    "you want to see, for example “small waves moving left”.<br><br>"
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
        host._add_knob(nuke, node, nuke.Text_Knob("fill_method_tip", "", ""))
        host._place_knob_after(node, "fill_method_tip", "fill_method")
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
