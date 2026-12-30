"""Run in a fresh Nuke -t process. Offline comparison only, no menu or install changes."""

from pathlib import Path

import nuke

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / ".runtime/waft-edge-pf0061"
OLD = ROOT / ".runtime/fba/NON-COMMERCIAL-TEST"
WIDE = OUT / "wide"
path = (OUT / "PF0061-Review.nk").as_posix()
if nuke.allNodes():
    raise RuntimeError("Run in a clean Nuke terminal process")
root = nuke.root()
root["format"].setValue(nuke.addFormat("1920 1080 1 PF0061_HD").name())
root["first_frame"].setValue(39)
root["last_frame"].setValue(51)
root["fps"].setValue(24000 / 1001)
nuke.frame(45)


def place(node, x: int, y: int, label: str = ""):
    node.setXYpos(x, y)
    node["label"].setValue(label)
    return node


def load(name: str, pattern: Path, x: int, label: str):
    node = nuke.nodes.Read(name=name, file=pattern.as_posix(), first=39, last=51, raw=True)
    return place(node, x, 0, label)


bg = place(nuke.nodes.Constant(name="Review_Background"), -280, 130)
bg["color"].setValue([0.011, 0.024, 0.042, 1])
views = []
for i, (name, pattern, label) in enumerate(
    [
        (
            "Original",
            OLD / "Runner-Premult-NON-COMMERCIAL-TEST.%04d.exr",
            "Original x supplied alpha",
        ),
        ("FBA_TEST", OLD / "Runner-FBA-NON-COMMERCIAL-TEST.%04d.exr", "NON-COMMERCIAL TEST ONLY"),
        ("WAFT_12px", WIDE / "premult.%04d.exr", "WAFT  /  inner band 12 px"),
        ("WAFT_9px", OUT / "premult.%04d.exr", "WAFT  /  inner band 9 px"),
        ("WAFT_Strict", OUT / "strict/premult.%04d.exr", "WAFT  /  protect alpha >= 0.98"),
        ("WAFT_Before", OUT / "before/premult.%04d.exr", "WAFT  /  before rim fix"),
    ]
):
    read = load(name, pattern, 210 * i, label)
    merge = place(
        nuke.nodes.Merge2(inputs=[bg, read], operation="over", name="Over_" + name),
        210 * i,
        220,
        "Viewer " + str(i + 1),
    )
    views.append(merge)
straight = load("Straight", WIDE / "straight.%04d.exr", 1290, "Straight  /  16 px extension")
vectors = load("Vectors", WIDE / "motion.%04d.exr", 1510, "Motion XY / RGB = direct, inward, sum")
plate = load("Plate", ROOT / ".runtime/ltx-pf0061/linear/linear.%04d.exr", 1760, "Source RGB")
with_alpha = place(
    nuke.nodes.Copy(
        inputs=[plate, vectors], from0="rgba.alpha", to0="rgba.alpha", name="PlateWithMatte"
    ),
    1480,
    570,
    "Plate and supplied alpha",
)
for label, layer, offset, xpos in [
    ("Next", "forward", -1, 1390),
    ("Previous", "backward", 1, 1770),
]:
    adjacent = place(
        nuke.nodes.TimeOffset(inputs=[with_alpha], time_offset=offset, name=label + "Frame"),
        xpos,
        700,
        "RGB + A",
    )
    uv = place(
        nuke.nodes.Expression(
            inputs=[vectors],
            name=label + "UV",
            channel0="rgba.red",
            expr0=f"(x+0.5+{layer}.u)/width",
            channel1="rgba.green",
            expr1=f"(y+0.5+{layer}.v)/height",
        ),
        xpos + 165,
        700,
        layer + " to ST",
    )
    place(
        nuke.nodes.STMap(inputs=[adjacent, uv], uv="rgba", name="Sample" + label),
        xpos,
        835,
        "Raw donor demo / before rejection",
    )
roi = place(
    nuke.nodes.Crop(inputs=[plate], name="ProcessingROI"),
    1760,
    142,
    "Adjust box for next offline run",
)
roi["box"].setValue([560, 176, 1104, 832])
context = place(
    nuke.nodes.Crop(inputs=[plate], name="WithContext"), 1970, 262, "Viewer 10 / context for WAFT"
)
context.addKnob(nuke.Tab_Knob("experiment", "Offline experiment"))
pad = nuke.Int_Knob("margin", "Context (px)")
context.addKnob(pad)
pad.setValue(64)
for index, ex in enumerate(
    (
        "max(0,ProcessingROI.box.x-margin)",
        "max(0,ProcessingROI.box.y-margin)",
        "min(1920,ProcessingROI.box.r+margin)",
        "min(1080,ProcessingROI.box.t+margin)",
    )
):
    context["box"].setExpression(ex, index)
button = nuke.PyScript_Knob("save_box", "Export ROI for offline run")
button.setCommand(
    "import json, nuke\nfrom pathlib import Path\n"
    f"Path({(OUT / 'roi.json').as_posix()!r}).write_text(json.dumps(list(nuke.thisNode()['box'].value())))"
)
context.addKnob(button)
viewer = place(nuke.nodes.Viewer(inputs=[*views, straight, vectors, plate, context]), 508, 415)
if "input_process" in viewer.knobs():
    viewer["input_process"].setValue(False)
if "input_number" in viewer.knobs():
    viewer["input_number"].setValue(2)
place(
    nuke.nodes.StickyNote(),
    0,
    -190,
    "PF0061-01   |   Offline review only   |   FBA NON-COMMERCIAL TEST\n"
    "1 Original    2 FBA    3 WAFT 12 px    4 WAFT 9 px    5 Strict    6 Before\n"
    "7 Straight    8 Motion + weights    9 Plate    0 Context. Crop only changes the next exported ROI.",
)
nuke.scriptSaveAs(path, overwrite=1)
nuke.scriptClear()
nuke.scriptOpen(path)
assert list(nuke.toNode("WithContext")["box"].value()) == [496.0, 112.0, 1168.0, 896.0]
for channel in ("forward.u", "forward.v", "backward.u", "backward.v"):
    assert channel in nuke.toNode("Vectors").channels()
for n in (39, 45, 51):
    nuke.frame(n)
    for node in ("Original", "FBA_TEST", "WAFT_12px", "WAFT_Strict", "WAFT_Before"):
        assert nuke.toNode(node).width() == 1920
        assert nuke.toNode(node).sample("alpha", 899.5, 589.5) == nuke.toNode("Straight").sample(
            "alpha", 899.5, 589.5
        )
    for c in ("red", "green", "blue"):
        v = nuke.toNode("Over_WAFT_12px").sample(c, 899.5, 589.5)
        fg = nuke.toNode("WAFT_12px")
        expected = fg.sample(c, 899.5, 589.5) + (
            1 - fg.sample("alpha", 899.5, 589.5)
        ) * nuke.toNode("Review_Background").sample(c, 899.5, 589.5)
        assert abs(v - expected) < 1e-5, (n, c, v, expected)
nuke.frame(45)
for label, layer in [("Next", "forward"), ("Previous", "backward")]:
    uv = nuke.toNode(label + "UV")
    vec = nuke.toNode("Vectors")
    st = nuke.toNode("Sample" + label)
    for x, y in [(899.5, 589.5), (952.5, 594.5), (809.5, 650.5)]:
        for c, ch, dim, pos in [("red", "u", 1920, x), ("green", "v", 1080, y)]:
            assert abs(uv.sample(c, x, y) * dim - pos - vec.sample(layer + "." + ch, x, y)) < 0.001
        print("STMAP", label, x, y, st.sample("alpha", x, y), st.sample("red", x, y))
nuke.toNode("WithContext")["save_box"].execute()
print("REVIEW_OK", path, flush=True)
