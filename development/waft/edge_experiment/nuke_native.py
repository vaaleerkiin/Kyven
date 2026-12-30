"""Create editable local Nuke examples and render the live NDK operator in -t mode."""

import json
import sys
import time
from pathlib import Path

import nuke

root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root / "hosts/nuke"), str(root / "src")]
nuke.pluginAddPath((root / "hosts/nuke").as_posix())
nuke.pluginAddPath((root / "plugins/Cattery/WAFT").as_posix())
from kyven_nuke import edge_node

out = root / ".runtime/edge-native"
out.mkdir(exist_ok=True, parents=True)


def place(node, x, y):
    node.setXYpos(x, y)
    return node


def example(city):
    nuke.scriptClear()
    first, last, current = (1032, 1036, 1034) if city else (39, 51, 45)
    fmt = "2048 1080 1 City_DCP" if city else "1920 1080 1 PF0061_HD"
    nuke.root()["format"].setValue(nuke.addFormat(fmt).name())
    nuke.root()["first_frame"].setValue(first)
    nuke.root()["last_frame"].setValue(last)
    if not city:
        nuke.root()["fps"].setValue(24000 / 1001)
    nuke.frame(current)

    def read(name, rel, x, y):
        return place(
            nuke.nodes.Read(
                name=name,
                file=(root / ".runtime" / rel).as_posix(),
                first=first,
                last=last,
                raw=True,
            ),
            x,
            y,
        )

    if city:
        folder = Path("edge-city-1034/cache/City1034/v001/_kyven_work/edge_extend")
        plate = source = read("SourceRGBA", folder / "source.%04d.exr", 0, 100)
        vectors = read("WAFT_Vectors", folder / "vectors.%04d.exr", 250, 100)
    else:
        plate = read("Plate", "ltx-pf0061/linear/linear.%04d.exr", 0, -60)
        # The artist's original alpha from the saved Original, no FBA RGB or inference.
        matte = read(
            "OriginalAlpha",
            "fba/NON-COMMERCIAL-TEST/Runner-Premult-NON-COMMERCIAL-TEST.%04d.exr",
            -230,
            -60,
        )
        source = place(
            nuke.nodes.Copy(
                name="SourceRGBA", inputs=[plate, matte], from0="rgba.alpha", to0="rgba.alpha"
            ),
            0,
            100,
        )
        vectors = place(nuke.nodes.WAFT(inputs=[plate]), 250, 100)
        vectors["processing"].setValue(3)
        vectors["output_mode"].setValue(1)
        vectors["grid_cleanup"].setValue(0)
        vectors["use_roi"].setValue(True)
        vectors["roi_box"].setValue([560, 176, 1104, 832])
    original = place(
        nuke.nodes.Premult(name="Original", inputs=[source], channels="rgb"), -230, 260
    )
    live = edge_node.create()
    live.setInput(0, source)
    live.setInput(1, vectors)
    live["output_mode"].setValue("Premult RGBA")
    place(live, 0, 260)
    refine = place(
        nuke.nodes.KyvenSmartEdgeExtend(name="AdjustAlpha", inputs=[source, vectors]), 250, 260
    )
    refine["output_mode"].setValue("Premult RGBA")
    refine["alpha_refine"].setValue(1)
    locked = place(
        nuke.nodes.KyvenSmartEdgeExtend(name="KeepMovingDetail", inputs=[source, vectors]), 490, 260
    )
    locked["output_mode"].setValue("Premult RGBA")
    locked["motion_lock"].setValue(1)
    view = place(nuke.nodes.Viewer(inputs=[live, original, refine, plate, vectors, locked]), 0, 420)
    view.setInput(0, live)
    note = "1   Live / input alpha       2   Original       3   Refine Alpha 1       4   Source       5   Vectors       6   Lock Foreground 1\n"
    note += "Use Output to inspect Repair Mask and Motion Guide."
    if not city:
        note += "   Select WAFT and view 4 to edit its ROI."
    place(nuke.nodes.StickyNote(label=note), -230, -210)
    for n in nuke.selectedNodes():
        n["selected"].setValue(False)
    live["selected"].setValue(True)
    name = live.name()
    path = (out / ("City-Edge-Live.nk" if city else "WAFT-Edge-Live.nk")).as_posix()
    nuke.scriptSaveAs(path, overwrite=1)
    nuke.scriptClear()
    nuke.scriptOpen(path)
    live = nuke.toNode(name)
    assert live.Class() == "KyvenSmartEdgeExtend" and live.input(1) is not None
    assert live["alpha_refine"].value() == 0 and live["output_mode"].value() == "Premult RGBA"
    assert nuke.toNode("AdjustAlpha")["alpha_refine"].value() == 1
    assert nuke.toNode("Viewer1").input(0) == live
    assert nuke.toNode("Viewer1").input(5)["motion_lock"].value() == 1
    tag = "City" if city else "Premult RGBA"
    write = nuke.nodes.Write(
        inputs=[live],
        file=(out / (tag + ".%04d.exr")).as_posix(),
        file_type="exr",
        raw=True,
        channels="rgba",
    )
    write["datatype"].setValue("32 bit float")
    write["autocrop"].setValue(False)
    timings = {}
    for frame in range(first, last + 1):
        tic = time.perf_counter()
        nuke.execute(write, frame, frame)
        timings[frame] = time.perf_counter() - tic
        print(tag, frame, round(timings[frame], 3), flush=True)
    (out / (tag + ".json")).write_text(json.dumps(timings, indent=2))
    nuke.scriptClear()


example(True)
example(False)
