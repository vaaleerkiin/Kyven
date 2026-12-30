"""Nuke 16 -t --safe. Single-input live foreground recovery regression checks."""

import runpy
import sys
import tempfile
from pathlib import Path

import nuke

root = Path(__file__).resolve().parents[2]
host = root / "hosts" / "nuke"
sys.path.insert(0, str(host))
runpy.run_path(str(host / "init.py"))

base = nuke.nodes.Constant(format=nuke.addFormat("137 93 1 FGTest").name())
source = nuke.nodes.Expression(
    inputs=[base],
    channel0="rgba.alpha",
    expr0="clamp((92-x)/12,0,1)",
    channel1="rgba.red",
    expr1="x<35 ? 1.7 : .2",
    channel2="rgba.green",
    expr2="x<35 ? -.03 : x<78 ? .08 : .8",
    channel3="rgba.blue",
    expr3=".04",
)
node = nuke.nodes.KyvenForegroundRecovery(inputs=[source])
assert node.maxInputs() == 2 and node.input(1) is None
assert node["input_mode"].value() == "Unpremult"
assert node["output_mode"].value() == "Straight RGBA"
assert not any(node.knob(k) for k in ("alpha_refine", "cache_root", "process_frame", "start_server"))


def pixel(x, channel="green"):
    return node.sample(channel, x + 0.5, 40.5, frame=nuke.frame())


def close(actual, expected):
    assert abs(actual - expected) < 1e-5, (actual, expected)


close(pixel(86, "alpha"), 0.5)
close(pixel(8, "red"), 1.7)
close(pixel(8), -0.03)
straight = pixel(86)
assert 0.055 < straight < 0.16, straight
assert pixel(98) < 0.15
close(pixel(130), 0.8)
assert pixel(79) < 0.2
node["inner_band"].setValue(0)
close(pixel(79), 0.8)
node["inner_band"].setValue(7)
node["extend_size"].setValue(0)
close(pixel(98), 0.8)
node["extend_size"].setValue(16)
node["output_mode"].setValue("Premult RGBA")
close(pixel(86), straight * 0.5)
close(pixel(98), 0)
node["output_mode"].setValue("RGB Difference")
close(pixel(86), abs(0.8 - straight))
close(pixel(86, "alpha"), 0.5)
node["output_mode"].setValue("Straight RGBA")
node["mix"].setValue(0.5)
close(pixel(86), (0.8 + straight) / 2)
node["mix"].setValue(0)
close(pixel(86), 0.8)
node.setInput(0, nuke.nodes.Premult(inputs=[source], channels="rgb"))
node["input_mode"].setValue("Premult")
close(pixel(86), 0.8)
node["output_mode"].setValue("Premult RGBA")
close(pixel(86), 0.4)
node["mix"].setValue(1)
close(pixel(86, "alpha"), 0.5)
close(pixel(100), 0)
node["input_mode"].setValue("Unpremult")
node["output_mode"].setValue("Straight RGBA")
for alpha in (0, 0.25, 1, 1.15):
    flat = nuke.nodes.Constant(format=base["format"].value().name())
    flat["color"].setValue([1.7, -0.03, 0.125, alpha])
    node.setInput(0, flat)
    close(pixel(10, "alpha"), alpha)
    close(pixel(10), -0.03)
    close(pixel(10, "red"), 1.7)

# Exercise an offset bbox, a partial tile and a boundary at x=1024.
crop = nuke.nodes.Crop(inputs=[source], crop=True)
crop["box"].setValue([10, 4, 116, 87])
node.setInput(0, crop)
assert crop.bbox().x() > 0
close(pixel(86, "alpha"), 0.5)
wide = nuke.nodes.Constant(format=nuke.addFormat("1201 93 1 FGTiles").name())
band = nuke.nodes.Expression(
    inputs=[wide],
    channel0="rgba.alpha",
    expr0="clamp((46-y)/12,0,1)",
    channel1="rgb",
    expr1="y<33 ? .12 : .73",
)
node.setInput(0, band)
close(pixel(1023), pixel(1024))
close(pixel(1024), pixel(300))
close(pixel(1024, "alpha"), 0.5)
node.setInput(0, source)
node["spill_suppression"].setValue(0.65)
name = node.name()
(root / ".runtime").mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(dir=root / ".runtime", ignore_cleanup_errors=True) as tmp:
    path = (Path(tmp) / "live.nk").as_posix()
    nuke.scriptSaveAs(path)
    nuke.scriptClear()
    nuke.scriptOpen(path)
    node = nuke.toNode(name)
    close(node["spill_suppression"].value(), 0.65)
    close(pixel(86, "alpha"), 0.5)
    assert pixel(86) < 0.2
    nuke.scriptClear()
print("LIVE_FOREGROUND_RECOVERY_OK")
