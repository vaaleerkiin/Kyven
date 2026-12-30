"""Nuke 16 -t --safe. Verify optional WAFT stabilization with synthetic inputs."""

import runpy
import sys
from pathlib import Path

import nuke

host = Path(__file__).resolve().parents[2] / "hosts" / "nuke"
sys.path.insert(0, str(host))
runpy.run_path(str(host / "init.py"))
nuke.root()["first_frame"].setValue(1)
nuke.root()["last_frame"].setValue(5)
nuke.frame(3)


def sequence(op):
    return nuke.nodes.FrameRange(inputs=[op], first_frame=1, last_frame=5)


# The soft edge travels eight pixels per frame. The bright backing contaminates
# the last few opaque pixels as well as the ramp. Only the foreground pulses.
base = nuke.nodes.Constant(format=nuke.addFormat("173 93 1 FGTemporal").name())
# Key the source explicitly so each context has distinct upstream pixels.
clock = nuke.nodes.Constant(format=base["format"].value().name())
clock["color"].setAnimated(0)
for i in range(1, 6):
    clock["color"].setValueAt(i, i, 0)
local_x = "(x-8*(r-3))"
source = nuke.nodes.Expression(
    inputs=[clock],
    channel0="rgba.alpha",
    expr0=f"clamp((94-{local_x})/12,0,1)",
    channel1="rgb",
    expr1=f"{local_x}>=79 ? .65 : r==3 ? .215 : .2",
)
plate = sequence(source)
node = nuke.nodes.KyvenForegroundRecovery(inputs=[plate])
assert node.maxInputs() == 2 and node.input(1) is None
assert node["use_vectors"].value()
assert node["temporal_radius"].value() == 1
assert abs(node["temporal_strength"].value() - 0.65) < 1e-5


def sample(op=node, x=88, channel="red", frame=3):
    # Hold the test timeline at 3. Force an explicit evaluation context for
    # other frames instead of relying on the terminal sample() timeline.
    view = nuke.nodes.TimeOffset(inputs=[op], time_offset=3 - frame)
    try:
        return view.sample(channel, x + 8 * (frame - 3) + 0.5, 40.5)
    finally:
        nuke.delete(view)


def close(actual, expected):
    assert abs(actual - expected) < 1e-6, (actual, expected)


spatial = sample()
donor = sample(frame=2)
assert donor < spatial < sample(plate)
close(sample(plate, 34, frame=2), 0.2)
close(sample(plate, 88, "alpha", frame=2), 0.5)
motion = nuke.nodes.Expression(
    inputs=[nuke.nodes.AddChannels(inputs=[base], channels="motion")],
    channel0="forward.u",
    expr0="8",
    channel1="backward.u",
    expr1="-8",
)
node.setInput(1, sequence(motion))
# Request alpha first. This must not cause a stale or underspecified RGB plane.
assert sample(channel="alpha") == 0.5
stabilized = sample()
assert donor <= stabilized < spatial, (donor, stabilized, spatial)
node["mix"].setValue(0.35)
close(sample(), 0.65 * sample(plate) + 0.35 * stabilized)
node["mix"].setValue(1)
# Visible in straight RGB even at zero alpha, cut off by a downstream Premult.
assert sample(x=100, channel="alpha") == 0
assert 0.15 < sample(x=100) < 0.25
node["extend_size"].setValue(0)
close(sample(x=100), sample(plate, x=100))
node["extend_size"].setValue(16)
assert sample(x=34) == sample(plate, x=34)
for x in (34, 79, 84, 88, 91, 94, 103):
    assert sample(x=x, channel="alpha") == sample(plate, x, "alpha")

node["temporal_strength"].setValue(0.15)
assert stabilized < sample() < spatial
node["temporal_strength"].setValue(0)
close(sample(), spatial)
node["temporal_strength"].setValue(0.65)
node["temporal_radius"].setValue(0)
close(sample(), spatial)
node["temporal_radius"].setValue(1)
node["use_vectors"].setValue(False)
close(sample(), spatial)
node.setInput(1, plate)  # No vector channels. Disabled branches must not pull them.
close(sample(), spatial)
node.setInput(1, sequence(motion))
node["use_vectors"].setValue(True)

# Neither direction passes the round-trip check with a contradictory return flow.
motion["expr1"].setValue("40")
close(sample(), spatial)
motion["expr0"].setValue("0")
motion["expr1"].setValue("0")
close(sample(), spatial)
motion["expr0"].setValue("8")
motion["expr1"].setValue("-8")
close(sample(), stabilized)

# WAFT smart channels are (-backward, -forward) in n, p order.
layer = "smartvector_f01_v01"
if layer not in nuke.layers():
    nuke.Layer(layer, [layer + "." + c for c in ("n_u", "n_v", "p_u", "p_v")])
smart = nuke.nodes.Expression(
    inputs=[nuke.nodes.AddChannels(inputs=[base], channels=layer)],
    channel0=layer + ".p_u",
    expr0="-8",
    channel1=layer + ".n_u",
    expr1="8",
)
node.setInput(1, sequence(smart))
close(sample(), stabilized)
node["output_mode"].setValue("Premult RGBA")
close(sample(), stabilized * 0.5)
close(sample(x=100), 0.0)
node["output_mode"].setValue("RGB Difference")
close(sample(), abs(sample(plate) - stabilized))
assert sample(channel="alpha") == 0.5
node["output_mode"].setValue("Straight RGBA")

# Changing frames 1 and 5 must only affect the center at radius two.
source["expr1"].setValue(f"{local_x}>=79 ? .65 : r==3 ? .215 : .2-.005*(abs(r-3)==2)")
close(sample(), stabilized)
node["temporal_radius"].setValue(2)
wide = sample()
source["expr1"].setValue(f"{local_x}>=79 ? .65 : r==3 ? .215 : .2+.005*(abs(r-3)==2)")
assert sample() > wide, (wide, sample())
reference = sample()
for frame in (5, 1, 4, 2, 3):
    assert sample(channel="alpha", frame=frame) == sample(plate, channel="alpha", frame=frame) == 0.5
    assert 0.15 < sample(frame=frame) < 0.25
close(sample(), reference)
node.setInput(1, None)
close(sample(), spatial)
print("LIVE_FOREGROUND_RECOVERY_MOTION_OK", spatial, stabilized, wide)
