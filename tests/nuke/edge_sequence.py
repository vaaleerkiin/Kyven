"""Render the lossless fixture from test_nuke_edge_runtime in a clean Nuke session."""

import os
import runpy
import sys
from pathlib import Path

import nuke

host = Path(__file__).resolve().parents[2] / "hosts/nuke"
sys.path.insert(0, str(host))
runpy.run_path(str(host / "init.py"))
folder = Path(os.environ["KYVEN_EDGE_FIXTURE"])
nuke.root()["first_frame"].setValue(1001)
nuke.root()["last_frame"].setValue(1003)
nuke.frame(1002)


def read(name):
    return nuke.nodes.Read(
        file=(folder / f"{name}.%04d.exr").as_posix(), first=1001, last=1003, raw=True
    )


def render(node, tag, first=1002, last=1002):
    target = folder / f"{node.Class()}.{tag}.%04d.exr"
    writer = nuke.nodes.Write(
        inputs=[node], file=target.as_posix(), file_type="exr", raw=True, channels="rgba"
    )
    writer["datatype"].setValue("32 bit float")
    nuke.execute(writer, first, last)
    assert not writer.error() and not node.error()
    nuke.delete(writer)


source = read("source")
motion = read("vectors")
for create in (nuke.nodes.KyvenForegroundRecovery, nuke.nodes.KyvenSmartEdgeExtend):
    node = create(inputs=[source])
    node["temporal_radius"].setValue(1)
    render(node, "spatial")
    node.setInput(1, motion)
    render(node, "temporal", 1001, 1003)
    node["output_mode"].setValue("Premult RGBA")
    render(node, "premult")
    node["output_mode"].setValue("Straight RGBA")
    node["use_vectors"].setValue(False)
    render(node, "disabled")
    node["use_vectors"].setValue(True)
    render(node, "repeat")
    if node.Class() == "KyvenForegroundRecovery":
        node.setInput(0, read("cut"))
        render(node, "cut")
        node.setInput(0, source)
        node.setInput(1, read("bad"))
        render(node, "bad")
print("EDGE_SEQUENCE_OK")
