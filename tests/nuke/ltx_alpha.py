"""Verify the LTX Nuke graph, source cache, EXR alpha, and saved readback in Nuke."""
import math
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import nuke

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]
from kyven_nuke import input_cache, ltx_alpha_node
from kyven_nuke.color_management import set_data_io


def sample(node, channel):
    return node.sample("rgba." + channel, 48.5, 24.5, frame=1001)


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
    directory = Path(temp)
    fmt = nuke.addFormat("96 64 0 0 96 64 1 KyvenAlphaSmoke")
    plate = nuke.nodes.Constant(format=fmt.name())
    plate["color"].setValue([2.5, 0.25, 0.5, 0.8])
    node = ltx_alpha_node.create_ltx_alpha_node()
    node.setInput(0, plate)
    assert node["temporal_overlap"].value() == "50%"
    assert node["frame_hold"].value() == "×1"
    node["range_mode"].setValue("Custom")
    node["range_first"].setValue(1001)
    node["range_last"].setValue(1049)
    node["frame_hold"].setValue("×4")
    info = node["ltx_frame_workload"]
    assert "342 frames per step" in info.value(), info.value()
    node["temporal_overlap"].setValue("25%")
    assert "228 frames per step" in info.value(), info.value()
    node["temporal_window"].setValue("Custom")
    node["custom_temporal_window"].setValue(193)
    assert "1 window × 193" in info.value(), info.value()
    node["temporal_window"].setValue("57")
    node["range_last"].setValue(1000)
    assert "Last frame precedes first" in info.value(), info.value()
    node["frame_hold"].setValue("×8")
    node["temporal_overlap"].setValue("25%")
    node["cache_root"].setValue(temp)
    node["range_mode"].setValue("Custom")
    node["range_first"].setValue(1001)
    node["range_last"].setValue(1002)
    nuke.frame(1001)
    assert math.isclose(sample(node, "red"), 2.5)
    assert not node["crop_to_alpha"].value() and node.node("Mask")["number"].value() == 1
    assert input_cache.prepare_range(nuke, node, 1001, 1002)
    source = Path(str(ltx_alpha_node.source_pattern(node)) % 1002)
    guide = Path(str(ltx_alpha_node.mask_pattern(node)) % 1002)
    mtime = source.stat().st_mtime_ns
    assert not guide.exists()
    assert input_cache.prepare_range(nuke, node, 1001, 1002)
    assert source.stat().st_mtime_ns == mtime
    node["crop_to_alpha"].setValue(True)
    assert input_cache.prepare_range(nuke, node, 1001, 1002)
    assert guide.is_file() and source.stat().st_mtime_ns == mtime
    embedded = nuke.nodes.Read(file=guide.as_posix())
    set_data_io(embedded)
    assert math.isclose(sample(embedded, "red"), 1)
    mask_format = nuke.addFormat("192 128 0 0 192 128 1 KyvenAlphaRotoProject")
    guide_plate = nuke.nodes.Constant(format=mask_format.name())
    guide_plate["color"].setValue([1, 1, 1, 0])
    guide_node = nuke.nodes.Expression(inputs=[guide_plate], channel0="rgba.alpha",
                                       expr0="x >= 20 && x < 42 && y >= 7 && y < 24 ? 0.00001 : 0")
    node.setInput(1, guide_node)
    assert not input_cache.ready(node, guide, 1002) and input_cache.ready(node, source, 1002)
    assert input_cache.prepare_range(nuke, node, 1001, 1002)
    external = nuke.nodes.Read(file=guide.as_posix())
    set_data_io(external)
    external["reload"].execute()
    assert (external.width(), external.height()) == (96, 64)
    assert external.sample("rgba.red", 31.5, 15.5, frame=1002) == 1
    assert external.sample("rgba.red", 55.5, 35.5, frame=1002) == 0
    assert source.stat().st_mtime_ns == mtime
    mask = nuke.nodes.Constant(format=fmt.name())
    mask["color"].setValue([0, 0, 0, 0.375])
    pattern = (directory / "alpha.%04d.exr").as_posix()
    writer = nuke.nodes.Write(inputs=[mask], file=pattern, file_type="exr", channels="alpha")
    set_data_io(writer)
    nuke.execute(writer, 1001, 1002)
    ltx_alpha_node._attach(node, {"output_pattern": pattern, "first_frame": 1001, "last_frame": 1002})
    for channel, expected in zip(("red", "green", "blue", "alpha"), (2.5, 0.25, 0.5, 0.375)):
        assert math.isclose(sample(node, channel), expected), (channel, sample(node, channel))
    node["output_mode"].setValue("Alpha")
    assert math.isclose(sample(node, "red"), 0.375)
    node["output_mode"].setValue("Cutout")
    assert math.isclose(sample(node, "red"), 2.5 * 0.375)
    node["create_read"].execute()
    detached = next(read for read in nuke.allNodes("Read") if read["file"].value() == pattern)
    assert detached["first"].value() == 1001 and math.isclose(sample(detached, "alpha"), 0.375)
    scene = (directory / "shot.nk").as_posix()
    name = node.name()
    nuke.scriptSaveAs(scene, 1)
    nuke.scriptClear()
    nuke.scriptOpen(scene)
    saved = nuke.toNode(name)
    assert saved["temporal_overlap"].value() == "25%"
    assert saved["frame_hold"].value() == "×8"
    assert saved["crop_to_alpha"].value() and saved.input(1) is not None
    assert math.isclose(sample(saved, "red"), 2.5 * 0.375)
    # Upgrade a group with the previous single-input layout while a matte is attached.
    saved.setInput(1, None)
    for internal in ("LTXCropAlphaWrite", "LTXCropSupport", "LTXMaskOnSource", "Mask"):
        nuke.delete(saved.node(internal))
    for control in ("context_padding", "crop_to_alpha", "temporal_overlap", "frame_hold", "ltx_frame_workload"):
        saved.removeKnob(saved[control])
    from kyven_nuke import frame_range
    frame_range.upgrade_loaded()
    frame_range.upgrade_loaded()
    assert saved.input(0) is not None and not saved["crop_to_alpha"].value()
    assert saved["temporal_overlap"].value() == "50%"
    assert saved["frame_hold"].value() == "×1"
    assert "9 frames per step" in saved["ltx_frame_workload"].value()
    assert saved.node("Mask")["number"].value() == 1
    assert math.isclose(sample(saved, "red"), 2.5 * 0.375)
    saved["frame_hold"].setValue("×4")
    with patch.object(ltx_alpha_node, "_submit") as submit:
        saved["process_range"].execute()
    _, payload, kind = submit.call_args.args
    assert kind == "ltx_alpha" and payload["frame_hold"] == 4
    assert (payload["first_frame"], payload["last_frame"]) == (1001, 1002)
    nuke.scriptClear()
print("LTX Alpha Gen Nuke checks passed")
