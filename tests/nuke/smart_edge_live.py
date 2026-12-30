"""Nuke 16 -t. Exercise the installed native operator through pixel requests only."""

import sys
import tempfile
from pathlib import Path

import nuke

root = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(root / "hosts/nuke"), str(root / "src")]
from kyven_nuke import edge_node


def forbidden(*args, **kwargs):
    raise AssertionError("Native render attempted to launch the cache backend")


edge_node.ensure_server = forbidden
nuke.root()["first_frame"].setValue(1)
nuke.root()["last_frame"].setValue(5)
nuke.frame(3)
base = nuke.nodes.Constant(format=nuke.addFormat("140 92 1 LiveTest").name())
rgba = nuke.nodes.Expression(
    inputs=[base],
    channel0="rgba.alpha",
    expr0="clamp((92-x)/12,0,1)",
    channel1="rgba.red",
    expr1="2",
    channel2="rgba.green",
    expr2="-.1",
)
node = edge_node.create()
node.setInput(0, rgba)
node.setInput(1, None)
assert node.Class() == "KyvenSmartEdgeExtend" and node.maxInputs() == 2
assert not any(
    node.knob(k) for k in ("cache_root", "process_frame", "process_range", "start_server")
)
assert node["edge_input_mode"].value() == "Unpremult"
assert node["alpha_refine"].value() == 0
assert node["use_vectors"].value()
assert (node.width(), node.height()) == (140, 92)


def pixel(x, channel="red"):
    return node.sample(channel, x + 0.5, 40.5, frame=nuke.frame())


def close(x, expected, tol=1.0e-5):
    assert abs(x - expected) < tol, (x, expected)


close(pixel(35), 2)
close(pixel(35, "green"), -0.1)
close(pixel(86, "alpha"), 0.5)
close(pixel(98), 2)
# A narrow bright stripe reaches the edge across a dark surface. A
# similar-coloured exterior must not cause the stripe to be painted out.
stripe = nuke.nodes.Expression(
    inputs=[rgba], channel0="rgb", expr0="x>82 ? .65 : abs(y-40)<3 ? .49 : .025"
)
node.setInput(0, stripe)
close(pixel(78), 0.49)
close(pixel(78, "alpha"), 1)
assert node.sample("red", 78.5, 28.5, frame=nuke.frame()) < 0.04
node["detail_protect"].setValue(0)
assert pixel(78) < 0.35
node["detail_protect"].setValue(1)
node.setInput(0, rgba)
node["extend_size"].setValue(0)
close(pixel(98), 0)
node["output_mode"].setValue("Premult RGBA")
close(pixel(86), 1)
node.setInput(0, nuke.nodes.Premult(inputs=[rgba], channels="rgb"))
node["edge_input_mode"].setValue("Premult")
node["output_mode"].setValue("Source + Alpha")
close(pixel(86), 2)
node["edge_input_mode"].setValue("Unpremult")
node["output_mode"].setValue("Straight RGBA")
mv = nuke.nodes.AddChannels(inputs=[base], channels="motion")
# A foreground-coloured sample at half coverage, against a darker
# background with different motion. Only the optional refinement may
# change coverage. Without a local vector the matte must pass through.
guided = nuke.nodes.Expression(inputs=[rgba], channel0="rgb", expr0="x<88 ? .4 : .02")
guide = nuke.nodes.Expression(
    inputs=[mv],
    channel0="forward.u",
    expr0="x<88 ? 10 : 1",
    channel1="backward.u",
    expr1="x<88 ? -10 : -1",
)
node.setInput(0, guided)
node.setInput(1, guide)
node["temporal_radius"].setValue(0)
node["output_mode"].setValue("Motion Guide")
assert pixel(86, "green") > 0.5 and pixel(89, "red") > 0.5
node["use_vectors"].setValue(False)
close(pixel(86, "green"), 0)
close(pixel(89, "red"), 0)
node["use_vectors"].setValue(True)
node["output_mode"].setValue("Repair Mask")
close(pixel(35), 0)
assert pixel(89) > 0.5
node["output_mode"].setValue("Alpha")
close(pixel(86), 0.5)
node["alpha_refine"].setValue(1)
assert 0.55 < pixel(86) <= 1
assert 0.55 < pixel(86, "alpha") <= 1
node["use_vectors"].setValue(False)
close(pixel(86, "alpha"), 0.5)
close(pixel(86), 0.5)
node["use_vectors"].setValue(True)
node["motion_lock"].setValue(1)
close(pixel(86), 0.5)
node["output_mode"].setValue("Repair Mask")
close(pixel(86), 0)
assert pixel(89) > 0.5
node["motion_lock"].setValue(0)
node["output_mode"].setValue("Alpha")
close(pixel(95), 0)
close(pixel(35), 1)
node["motion_guide"].setValue(0)
close(pixel(86), 0.5)
node["motion_guide"].setValue(0.85)
node.setInput(1, None)
close(pixel(86), 0.5)
node["alpha_refine"].setValue(0)
node["output_mode"].setValue("Straight RGBA")
# The centre is entirely soft. Only nonzero, cycle-consistent vectors
# to a clean adjacent frame can change it.
soft = nuke.nodes.Constant(format=base["format"].value().name(), color=".30 .30 .30 .50")
clean = nuke.nodes.Constant(format=base["format"].value().name(), color=".12 .12 .12 1")
seq = nuke.nodes.Switch(inputs=[clean, soft])
seq["which"].setExpression("frame==3")
seq = nuke.nodes.FrameRange(inputs=[seq], first_frame=1, last_frame=5)
uv = nuke.nodes.Expression(
    inputs=[mv], channel0="forward.u", expr0="1", channel1="backward.u", expr1="-1"
)
node.setInput(0, seq)
node.setInput(1, uv)
node["temporal_radius"].setValue(0)
close(pixel(45), 0.3)
node["temporal_radius"].setValue(1)
near = pixel(45)
assert 0.12 < near < 0.30, near
node["temporal_radius"].setValue(4)
far = pixel(45)
assert 0.12 < far < near, (near, far)
node["use_vectors"].setValue(False)
close(pixel(45), 0.3)
# An invalid vector stream must never be validated in spatial or source views.
node.setInput(1, rgba)
close(pixel(45), 0.3)
node["output_mode"].setValue("Source + Alpha")
node["use_vectors"].setValue(True)
close(pixel(45), 0.3)
node["output_mode"].setValue("Alpha")
close(pixel(45), 0.5)
node.setInput(1, uv)
node["output_mode"].setValue("Straight RGBA")
close(pixel(45, "alpha"), 0.5)
close(pixel(45), far)
node["temporal_strength"].setValue(0)
close(pixel(45), 0.3)
node["temporal_strength"].setValue(0.85)
uv["expr1"].setValue("20")
close(pixel(45), 0.30)
uv["expr1"].setValue("-1")
close(pixel(45), far)
node["output_mode"].setValue("Alpha")
close(pixel(45), 0.5)
node["output_mode"].setValue("Straight RGBA")
name = node.name()
(root / ".runtime").mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=root / ".runtime", ignore_cleanup_errors=True) as tmp:
    path = (Path(tmp) / "live.nk").as_posix()
    nuke.scriptSaveAs(path)
    # File readers enforce plane request masks. Asking for alpha first must
    # not leave the next RGB request with an empty or under-requested plane.
    plate = (Path(tmp) / "plate.exr").as_posix()
    writer = nuke.nodes.Write(inputs=[rgba], file=plate, file_type="exr", raw=True, channels="rgba")
    nuke.execute(writer, 3, 3)
    node.setInput(0, nuke.nodes.Read(file=plate, raw=True))
    node["use_vectors"].setValue(False)
    close(pixel(86, "alpha"), 0.5)
    close(pixel(35), 2)
    node["output_mode"].setValue("Alpha")
    close(pixel(86), 0.5)
    node["output_mode"].setValue("Straight RGBA")
    close(pixel(35), 2)
    nuke.scriptClear()
    nuke.scriptOpen(path)
    node = nuke.toNode(name)
    nuke.frame(3)
    close(pixel(45), far)
    nuke.frame(1)
    close(pixel(45), 0.12)
    nuke.frame(5)
    close(pixel(45), 0.12)
    nuke.scriptClear()
print("LIVE_SMART_EDGE_OK", near, far)
