"""Make a native Nuke mask linked to an Alpha Gen Manual ROI."""
from __future__ import annotations

from typing import Any

from kyven_nuke import node as host
from kyven_nuke.ltx_controls import _NEVER_DRAW_HANDLES


def _build(nuke: Any, mask: Any, fmt: Any, node: Any) -> None:
    width, height = fmt.width(), fmt.height()
    mask.addKnob(nuke.Tab_Knob("keymix_mask", "Keymix Mask"))
    roi = nuke.BBox_Knob("roi", "Manual ROI")
    roi.setTooltip("Linked to Alpha Gen. Edit the rectangle there.")
    mask.addKnob(roi)
    for index, axis in enumerate("xyrt"):
        roi.setExpression(f"{node.name()}.clean_roi.{axis}", index)
    roi.setFlag(nuke.READ_ONLY | _NEVER_DRAW_HANDLES)
    host._ensure_double_slider(mask, "softness", "Softness (px)", 0, 256, 0).setTooltip(
        "Fade from zero at the eroded edge to solid white inside the rectangle."
    )
    host._ensure_double_slider(mask, "erode", "Erode (px)", 0, 256, 0).setTooltip(
        "Inset all four edges before softening. Negative values cannot expand the mask."
    )
    # Nuke's Expression uses source coordinates even when rendering a proxy.
    # Measure inward from the nearest edge to the pixel center, then feather.
    variables = (
        ("dx", "min(x+0.5-max(0,parent.roi.x),min(width,parent.roi.r)-x-0.5)"),
        ("dy", "min(y+0.5-max(0,parent.roi.y),min(height,parent.roi.t)-y-0.5)"),
        ("dist", "min(dx,dy)-max(0,parent.erode)"),
        ("ramp", "clamp(dist/max(0.0001,parent.softness),0,1)"),
    )
    value = "dist<=0 ? 0 : (parent.softness<=0 ? 1 : ramp*ramp*(3-2*ramp))"
    with mask:
        canvas = nuke.nodes.Constant(name="SourceFormat")
        # A Read can have an unnamed format. Set the dimensions directly so a
        # missing format name cannot silently switch the mask to project size.
        canvas["format"].fromScript(
            f"{width} {height} 0 0 {width} {height} {fmt.pixelAspect()}"
        )
        matte = nuke.nodes.Expression(name="InwardFeather", inputs=[canvas])
        for index, (name, expression) in enumerate(variables):
            matte[f"temp_name{index}"].setValue(name)
            matte[f"temp_expr{index}"].setValue(expression)
        for index in range(4):
            matte[f"expr{index}"].setValue(value)
        nuke.nodes.Output(inputs=[matte])


def create_mask() -> None:
    """Create the mask in the calling Alpha Gen Group's parent graph."""
    nuke = host._nuke()
    node = nuke.thisNode()
    source = node.input(0)
    if source is None or node["ltx_crop_mode"].value() != "Manual ROI":
        node["kyven_status"].setValue("Connect Source and choose Manual ROI to create a Keymix mask.")
        return
    fmt = source.format()
    x, y, r, t = node["clean_roi"].value()
    if min(fmt.width(), r) <= max(0, x) or min(fmt.height(), t) <= max(0, y):
        node["kyven_status"].setValue("Draw a Manual ROI inside the source frame.")
        return

    parent_name = node.fullName().rpartition(".")[0]
    with nuke.root():
        parent = nuke.toNode(parent_name) if parent_name else nuke.root()
        with parent:
            xpos, ypos = node.xpos() + 160, node.ypos() + 60
            neighbors = [n.ypos() for n in parent.nodes() if abs(n.xpos() - xpos) < 125]
            while any(abs(y - ypos) < 45 for y in neighbors):
                ypos += 60
            mask = nuke.nodes.Group()
            mask.setName("KyvenKeymixMask", uncollide=True)
            mask.setXYpos(xpos, ypos)
            mask["tile_color"].setValue(0x26374BFF)
            try:
                _build(nuke, mask, fmt, node)
            except Exception:
                nuke.delete(mask)
                raise
    node["kyven_status"].setValue(f"Connect {mask.name()} to the mask input of Keymix.")
    if nuke.GUI:
        nuke.show(mask)
