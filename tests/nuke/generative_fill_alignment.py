"""Native Nuke identity round trip: coordinates, odd formats and nonzero bbox.

No inference: returned model pixels equal the actual exported sRGB input.
This isolates host placement/transfer errors from intentional model edits.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]
import kyven_nuke  # noqa: F401
import nuke
from kyven_nuke import generative_fill_node as fill
from kyven_nuke import inpaint_node

destination = Path(os.environ["KYVEN_FILL_ALIGNMENT_REPORT"])
destination.parent.mkdir(parents=True, exist_ok=True)
results = []
for width, height, cropped, colorspace, small_mask in [
    (641, 389, False, None, False),
    (641, 389, True, None, False),
    (2048, 1080, False, None, False),
    (641, 389, True, "Error: (Rec.709) not found", True),
]:
    label = f"{width}x{height}" + ("-bbox" if cropped else "") + ("-709" if colorspace else "")
    fmt = nuke.addFormat(f"{width} {height} 0 0 {width} {height} 1 Align{label}")
    base = nuke.nodes.Constant(format=fmt.name())
    source = nuke.nodes.Expression(inputs=[base], expr0="0.05+0.6*x/width",
        expr1="0.04+0.5*y/height", expr2="((floor(x/13)+floor(y/17))%2)*0.55+0.1",
        expr3="0.37")
    if cropped:
        source = nuke.nodes.Crop(inputs=[source], reformat=False)
        source["box"].setValue([17, 11, width-9, height-15])
        source["intersect"].setValue(True)
        assert source.bbox().x() > 0 and source.bbox().y() > 0, str(source.bbox())
    mask_base = base
    if small_mask:
        mask_format = nuke.addFormat("200 150 0 0 200 150 1 SmallFillMask")
        mask_base = nuke.nodes.Constant(format=mask_format.name())
    mask_right, mask_top = (200, 150) if small_mask else (width - 91, height - 59)
    mask = nuke.nodes.Expression(inputs=[mask_base], expr0="0", expr1="0", expr2="0",
        expr3=f"x>73 && x<{mask_right} && y>47 && y<{mask_top}")
    node = fill.create_generative_fill_node()
    node.setInput(inpaint_node.SOURCE_INPUT, source)
    node.setInput(inpaint_node.MASK_INPUT, mask)
    node["edge_softness"].setValue(0)
    node["mask_grow"].setValue(0)
    node["fill_mask_overlap"].setValue(0)
    if colorspace:
        nuke.root()["colorManagement"].setValue("OCIO")
        # Simulate a saved enum value from another project before graph repair.
        transform = node.node("KyvenInputToSRGB")
        transform["knobChanged"].setValue("")
        transform["colorspace_in"].setValue(colorspace)
        fill._ensure_fill_graph(node)
        assert transform["colorspace_in"].value() == "rec709"
        for name in ("KyvenPatchFromSRGB", "KyvenResultFromSRGB"):
            assert node.node(name)["colorspace_out"].value() == "rec709"
        node["in_colorspace"].setValue("sRGB")
        assert node.node("KyvenPatchFromSRGB")["colorspace_out"].value() == "sRGB"
        node["in_colorspace"].setValue("rec709")
        assert node.node("KyvenPatchFromSRGB")["colorspace_out"].value() == "rec709"
    writer = node.node("KyvenInpaintSourceWrite")
    export = destination.parent / f"{label}-input.tif"
    writer["file"].setValue(export.as_posix())
    nuke.execute(writer, 1, 1)
    if small_mask:
        model_writer = node.node("KyvenInpaintModelMaskWrite")
        model_mask = model_writer.input(0)
        assert (model_mask.width(), model_mask.height()) == (width, height)
        assert model_mask.sample("rgba.red", 100, 100) == 1
        assert model_mask.sample("rgba.red", 250, 100) == 0
        assert node.node("KyvenFillPermission").sample("rgba.red", 250, 100) == 0
        model_writer["file"].setValue((destination.parent / "small-mask.tif").as_posix())
        nuke.execute(model_writer, 1, 1)
    # The same exported pixels are the identity prediction. No hand-made patch.
    inpaint_node._set_patch(node, export)
    errors = []
    outside = []
    for y in range(7, height-7, max(1, height//31)):
        for x in range(7, width-7, max(1, width//37)):
            selected = mask.sample("rgba.alpha", x, y) > 0
            for channel in ("rgba.red", "rgba.green", "rgba.blue"):
                error = abs(source.sample(channel, x, y)-node.sample(channel, x, y))
                errors.append(error)
                if not selected:
                    outside.append(error)
            assert abs(node.sample("rgba.alpha", x, y)-source.sample("rgba.alpha", x, y)) < 1e-7
    # One display-encoded 8-bit step can exceed 0.004 in scene-linear RGB.
    # Spatial registration is checked independently on the rendered grid.
    assert max(errors) < 0.009, (label, max(errors))
    assert max(outside) == 0, (label, max(outside))
    for title, image in (("source", source), ("result", node)):
        output = nuke.nodes.Write(inputs=[image], file=(destination.parent / f"{label}-{title}.png").as_posix(), file_type="png")
        output["channels"].setValue("rgb")
        output["datatype"].setValue("16 bit")
        output["raw"].setValue(True)
        nuke.execute(output, 1, 1)
    results.append({"case": label, "max_linear_rgb_error": max(errors), "outside_exact": True,
                    "source_alpha_exact": True, "samples": len(errors)})
destination.write_text(json.dumps(results, indent=2))
print(json.dumps(results), flush=True)
