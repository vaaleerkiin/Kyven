"""Exercise the actual Nuke node with local PF0061 inputs in an isolated server."""

import socket
import sys
from pathlib import Path

import nuke

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root / "hosts/nuke"), str(root / "src")]
nuke.pluginAddPath((root / "plugins/Cattery/WAFT").as_posix())
from kyven_nuke import edge_node, runtime

out = root / ".runtime/waft-roi-rgba"
out.mkdir(exist_ok=True, parents=True)
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    runtime.PORT = sock.getsockname()[1]
runtime.LEGACY_PORTS = ()
runtime.config.runtime_dir = lambda: out / "test-server"
nuke.root()["format"].setValue(nuke.addFormat("1920 1080 1 PF0061_HD").name())
nuke.root()["first_frame"].setValue(39)
nuke.root()["last_frame"].setValue(51)
nuke.root()["fps"].setValue(24000 / 1001)
nuke.frame(45)
src = nuke.nodes.Read(
    name="Plate",
    file=(root / ".runtime/ltx-pf0061/linear/linear.%04d.exr").as_posix(),
    raw=True,
    first=39,
    last=51,
)
matte = nuke.nodes.Read(
    name="OriginalAlpha",
    file=(
        root / ".runtime/fba/NON-COMMERCIAL-TEST/Runner-Premult-NON-COMMERCIAL-TEST.%04d.exr"
    ).as_posix(),
    raw=True,
    first=39,
    last=51,
)
src.setXYpos(100, 0)
matte.setXYpos(310, 0)
waft = nuke.nodes.WAFT(inputs=[src])
waft.setXYpos(530, 115)
waft["processing"].setValue(3)
waft["output_mode"].setValue(1)
waft["grid_cleanup"].setValue(0)
waft["use_roi"].setValue(True)
waft["roi_box"].setValue([560, 176, 1104, 832])
assert waft["roi_box"].visible()
assert set(waft.channels()) == {"smartvector_f01_v01." + k for k in ("n_u", "n_v", "p_u", "p_v")}, (
    waft.channels()
)
rgba = nuke.nodes.Copy(name="SourceRGBA", inputs=[src, matte], from0="rgba.alpha", to0="rgba.alpha")
rgba.setXYpos(310, 115)
group = edge_node.create_cached()
group.setInput(0, rgba)
group.setInput(1, waft)
group.setXYpos(310, 254)
group["cache_root"].setValue((out / "cache").as_posix())
group["range_mode"].setValue("Input")
group["output_mode"].setValue("Premult RGBA")
print("NODE", group.name(), group["edge_name"].value(), waft.channels(), flush=True)
try:
    for control in ("process_frame", "process_range"):
        group[control].execute()
        msg = group["kyven_status"].value()
        print(control, msg, flush=True)
        assert msg.startswith("Ready |") and "vectors" in msg, msg
        print(group.node("EdgeRead").channels(), flush=True)
finally:
    runtime.stop_server()
bg = nuke.nodes.Constant(name="Background")
bg["color"].setValue([0.011, 0.024, 0.042, 1])
bg.setXYpos(-180, 350)
over = nuke.nodes.Merge2(name="WAFT_Over", inputs=[bg, group], operation="over")
over.setXYpos(310, 440)
original = nuke.nodes.Merge2(name="Original_Over", inputs=[bg, matte], operation="over")
original.setXYpos(-60, 440)
viewer = nuke.nodes.Viewer(inputs=[over, original, group, src, waft])
viewer.setXYpos(310, 565)
note = nuke.nodes.StickyNote(
    label="1   Smart Edge Extend      2   Original      3   RGBA      4   Plate      5   WAFT\nSelect WAFT and view Plate to adjust Processing ROI. Reprocess after changes."
)
note.setXYpos(70, -137)
nuke.frame(45)
name = group.name()
script = (out / "Kyven-Smart-Edge-Extend.nk").as_posix()
nuke.scriptSaveAs(script, overwrite=1)
nuke.scriptClear()
nuke.scriptOpen(script)
group = nuke.toNode(name)
assert group.input(1)["use_roi"].value()
assert list(group.input(1)["roi_box"].value()) == [560, 176, 1104, 832]
assert group.input(1)["roi_box"].visible()
assert group.node("Vectors")["number"].value() == 1
assert group.node("Source")["number"].value() == 0
assert group["edge_input_mode"].value() == "Unpremult"
assert group.node("CleanPlate") is None
for mode in ("Straight RGBA", "Premult RGBA"):
    group["output_mode"].setValue(mode)
    write = nuke.nodes.Write(
        inputs=[group],
        file=(out / (mode + ".%04d.exr")).as_posix(),
        channels="rgba",
        file_type="exr",
        raw=True,
    )
    write["datatype"].setValue("32 bit float")
    nuke.execute(write, 39, 51)
print("LIVE_EDGE_OK", script, flush=True)
