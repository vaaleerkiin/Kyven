"""Nuke -t --safe. Round-trip a live two-input graph without a server or model."""

import runpy
import sys
import tempfile
from pathlib import Path

import nuke

root = Path(__file__).resolve().parents[2]
host = root / "hosts" / "nuke"
sys.path.insert(0, str(host))
runpy.run_path(str(host / "init.py"))
from kyven_nuke import edge_node, runtime


def forbidden(*args, **kwargs):
    raise AssertionError("A native edge operator requested the server")


edge_node.ensure_server = runtime.ensure_server = forbidden
nuke.root()["first_frame"].setValue(1)
nuke.root()["last_frame"].setValue(5)
nuke.frame(3)

# Translate an inclined soft edge by (-8, +4) per frame in Nuke coordinates.
# Opaque foreground pulses slightly on frame 3. The backing is much brighter.
fmt = nuke.addFormat("173 93 1 EdgeRoundTrip").name()
clock = nuke.nodes.Constant(format=fmt)
clock["color"].setAnimated(0)
for frame in range(1, 6):
    clock["color"].setValueAt(frame, frame, 0)
u = "(x+8*(r-3)+0.5*(y-40-4*(r-3)))"
rgba = nuke.nodes.Expression(
    inputs=[clock],
    channel0="rgba.alpha",
    expr0=f"clamp((94-{u})/12,0,1)",
    channel1="rgb",
    expr1=f"{u}>=79 ? .65 : r==3 ? .215 : .2",
)
forward = nuke.nodes.Expression(
    inputs=[nuke.nodes.AddChannels(inputs=[nuke.nodes.Constant(format=fmt)], channels="motion")],
    channel0="forward.u",
    expr0="-8",
    channel1="forward.v",
    expr1="4",
)
motion = nuke.nodes.Expression(
    inputs=[forward],
    channel0="backward.u",
    expr0="8",
    expr1="-4",
)
# The short "backward.v" string can leave both components deselected on 16.0.
motion["channel1"].fromScript("-backward.u backward.v")
src = nuke.nodes.FrameRange(inputs=[rgba], first_frame=1, last_frame=5, name="TestPlate")
vec = nuke.nodes.FrameRange(inputs=[motion], first_frame=1, last_frame=5, name="TestMotion")
classes = ("KyvenForegroundRecovery", "KyvenSmartEdgeExtend")
for cls in classes:
    op = getattr(nuke.nodes, cls)(inputs=[src], name=cls + "Test")
    op.setInput(1, vec)
    op["extend_size"].setValue(12)
    op["temporal_radius"].setValue(1)
    op["temporal_strength"].setValue(0.7)


def close(actual, expected):
    assert abs(actual - expected) < 1e-6, (actual, expected)


def check(cls):
    op = nuke.toNode(cls + "Test")
    plate, vectors = nuke.toNode("TestPlate"), nuke.toNode("TestMotion")
    assert op.Class() == cls and op.maxInputs() == 2
    assert op.input(0) == plate and op.input(1) == vectors
    assert op["use_vectors"].value() and op["temporal_radius"].value() == 1
    assert op["extend_size"].value() == 12
    close(op["temporal_strength"].value(), 0.7)
    assert not any(op.knob(k) for k in ("process_frame", "process_range", "start_server"))
    if cls == "KyvenSmartEdgeExtend":
        assert op["alpha_refine"].value() == 0

    def pixel(x=88, channel="red", branch=op):
        return branch.sample(channel, x + 0.5, 40.5)

    channels = ("forward.u", "forward.v", "backward.u", "backward.v")
    assert tuple(pixel(88, c, vectors) for c in channels) == (-8, 4, 8, -4)
    # Request a single alpha channel first, including on the reopened script.
    close(pixel(channel="alpha"), 0.5)
    stable = pixel()
    for x in (34, 79, 84, 88, 91, 94, 100):
        assert pixel(x, "alpha") == pixel(x, "alpha", plate)
    for channel in ("red", "green", "blue"):
        close(pixel(34, channel), pixel(34, channel, plate))
    assert pixel(100, "alpha") == 0 and 0 < pixel(100) < pixel(100, branch=plate)
    op["output_mode"].setValue("Premult RGBA")
    close(pixel(), stable * 0.5)
    close(pixel(100), 0)
    op["output_mode"].setValue("Straight RGBA")

    op["use_vectors"].setValue(False)
    spatial = pixel()
    assert 0 < stable < spatial < pixel(branch=plate), (cls, stable, spatial)
    op.setInput(1, plate)  # Deliberately missing motion channels. Must be ignored.
    close(pixel(), spatial)
    op.setInput(1, None)
    op["use_vectors"].setValue(True)
    close(pixel(), spatial)
    close(pixel(channel="alpha"), 0.5)
    op.setInput(1, vectors)
    close(pixel(), stable)
    assert not op.error()
    return spatial, stable


before = {cls: check(cls) for cls in classes}
(root / ".runtime").mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=root / ".runtime", ignore_cleanup_errors=True) as tmp:
    script = (Path(tmp) / "both.nk").as_posix()
    nuke.scriptSaveAs(script)
    nuke.scriptClear()
    nuke.scriptOpen(script)
    nuke.frame(3)
    for cls in classes:
        after = check(cls)
        for actual, expected in zip(after, before[cls]):
            close(actual, expected)
    nuke.scriptClear()
print("EDGE_ROUNDTRIP_OK", before)
