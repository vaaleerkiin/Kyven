"""Run in Nuke -t. A moving ROI must not add its own motion to the vectors."""

import tempfile
from pathlib import Path

import nuke

root = Path(__file__).resolve().parents[3]
nuke.pluginAddPath((root / "plugins/Cattery/WAFT").as_posix())


def dimensions(node):
    return node.width(), node.height()


nuke.frame(2)
base = nuke.nodes.Constant(format=nuke.addFormat("960 640 1 TestROI").name())
texture = nuke.nodes.Expression(
    inputs=[base], channel0="rgb", expr0="0.5+0.25*noise(x*.16,y*.16)+0.25*noise(x*.043,y*.043)"
)
pan = nuke.nodes.Transform(inputs=[texture], filter="Impulse")
pan["translate"].setExpression("4*(frame-2)", 0)
pan["translate"].setExpression("-3*(frame-2)", 1)
waft = nuke.nodes.WAFT(inputs=[pan])
waft["processing"].setValue(0)
assert not waft["use_roi"].value()
assert dimensions(waft.node("WorkingResolution")) == (512, 341)
waft["use_roi"].setValue(True)
assert waft["roi_box"].visible()
assert list(waft["roi_box"].value()) == [0, 0, 960, 640]
waft["roi_padding"].setValue(32)
waft["roi_box"].setValue([5, 6, 710, 500])
assert dimensions(waft.node("ROIInput")) == (742, 532)
box = waft["roi_box"]
for i, v in enumerate([145, 128, 745, 480]):
    box.setAnimated(i)
    for t in (1, 2, 3):
        box.setValueAt(v + (t - 2) * [33, 18, 42, 9][i], t, i)
for key in ("ROIInput", "AdjacentROI1", "AdjacentROI2"):
    assert dimensions(waft.node(key)) == (664, 416), key
for key in ("WorkingResolution", "AdjacentResolution1", "AdjacentResolution2"):
    assert dimensions(waft.node(key)) == (512, 320), key
(root / ".runtime").mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=root / ".runtime", ignore_cleanup_errors=True) as temp:
    script = (Path(temp) / "animated.nk").as_posix()
    name = waft.name()
    nuke.scriptSaveAs(script)
    nuke.scriptClear()
    nuke.scriptOpen(script)
    waft = nuke.toNode(name)
    assert waft["roi_box"].isAnimated()
    nuke.frame(2)
    for mode in (1, 0):
        waft["output_mode"].setValue(mode)
        assert dimensions(waft) == (960, 640)
        path = (Path(temp) / f"roi-{mode}.exr").as_posix()
        write = nuke.nodes.Write(
            inputs=[waft], file=path, channels="all", file_type="exr", raw=True
        )
        write["datatype"].setValue("32 bit float")
        nuke.execute(write, 2, 2)
        read = nuke.nodes.Read(file=path, raw=True)
        assert dimensions(read) == (960, 640)
        names = (
            ["smartvector_f01_v01." + k for k in ("n_u", "n_v", "p_u", "p_v")]
            if mode
            else ["forward.u", "forward.v", "backward.u", "backward.v"]
        )
        assert set(names) == set(read.channels()), read.channels()
        for x, y in [(144, 325), (745, 311), (450, 127), (450, 480), (35, 40)]:
            assert all(read.sample(ch, x + 0.5, y + 0.5) == 0 for ch in names), (x, y)
        values = [read.sample(ch, 420.5, 310.5) for ch in names]
        print("CENTER", mode, values, flush=True)
        assert all(abs(v - e) < 1.2 for v, e in zip(values, [4, -3, -4, 3])), values
    nuke.scriptClear()
print("WAFT_ROI_OK")
