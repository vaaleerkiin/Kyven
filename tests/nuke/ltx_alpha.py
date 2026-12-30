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


def alpha_at(node, x, y):
    return node.sample("rgba.alpha", x + 0.5, y + 0.5, frame=1001)


def check_nested_exports():
    # Export before processing, from inside a Group with an unnamed source format.
    parent = nuke.nodes.Group()
    with parent:
        plate = nuke.nodes.Constant()
        plate["format"].fromScript("75 49 0 0 75 49 1.5")
        node = ltx_alpha_node.create_ltx_alpha_node()
        node.setInput(0, plate)
        node["ltx_crop_mode"].setValue("Manual ROI")
    button = node["create_keymix_mask"]
    before = set(parent.nodes())
    node["clean_roi"].setValue([80, 4, 90, 8])
    button.execute()
    assert set(parent.nodes()) == before and "Manual ROI" in node["kyven_status"].value()
    node["clean_roi"].setValue([-5, 2, 20, 45])
    button.execute()
    first, = set(parent.nodes()) - before
    assert (first.width(), first.height(), first.format().pixelAspect()) == (75, 49, 1.5)
    assert alpha_at(first, 0, 12) == 1 and alpha_at(first, 74, 12) == 0
    first["erode"].setValue(2)
    node.setName("LocalRepair", updateExpressions=True)
    node["clean_roi"].setValue([32, 0, 100, 54])
    button.execute()
    second, = set(parent.nodes()) - before - {first}
    assert first.name() != second.name() and first.ypos() != second.ypos()
    assert alpha_at(first, 0, 12) == 0 and alpha_at(first, 34, 12) == 1
    assert alpha_at(first, 33, 12) == 0 and alpha_at(second, 33, 12) == 1
    assert alpha_at(second, 0, 12) == 0 and alpha_at(second, 74, 12) == 1
    node["clean_roi"].setValue([80, 4, 90, 8])
    assert alpha_at(first, 34, 12) == alpha_at(second, 34, 12) == 0
    nuke.delete(parent)


def check_keymix_mask(node, plate):
    button = node["create_keymix_mask"]
    assert not button.visible()
    node["ltx_crop_mode"].setValue("Manual ROI")
    assert button.visible()
    node["clean_roi"].setValue([16, 8, 72, 48])
    node["context_padding"].setValue(12)
    before = set(nuke.allNodes())
    button.execute()
    mask, = set(nuke.allNodes()) - before
    assert mask.inputs() == 0 and (mask.width(), mask.height()) == (96, 64)
    assert mask["erode"].value() == mask["softness"].value() == 0
    outside = [(15, 24), (72, 24), (48, 7), (48, 48), (15, 7), (72, 48)]
    for x, y in outside:
        assert alpha_at(mask, x, y) == 0
    for x, y in [(16, 8), (71, 47), (48, 24)]:
        assert alpha_at(mask, x, y) == 1

    mix = nuke.nodes.Keymix(inputs=[plate, node, mask], channels="alpha", maskChannel="rgba.alpha")
    mask["erode"].setValue(3)
    assert alpha_at(mask, 18, 24) == 0 and alpha_at(mask, 19, 24) == 1
    mask["softness"].setValue(8)
    assert 0 < alpha_at(mask, 21, 24) < alpha_at(mask, 25, 24) < 1
    assert sample(mix, "alpha") == 0.375 and sample(mix, "red") == 2.5
    assert 0.375 < alpha_at(mix, 22, 24) < alpha_at(plate, 22, 24)
    for x, y in outside:
        assert alpha_at(mask, x, y) == 0 and alpha_at(mix, x, y) == alpha_at(plate, x, y)
    mask["erode"].setValue(64)
    assert sample(mask, "alpha") == 0
    mask["erode"].setValue(-10)
    assert all(alpha_at(mask, x, y) == 0 for x, y in outside)
    mask["softness"].setValue(100)
    assert all(alpha_at(mask, x, y) == 0 for x, y in outside)
    mask["softness"].setValue(8)
    mask["erode"].setValue(0)
    node["clean_roi"].setValue([0, 0, 10, 10])
    assert sample(mask, "alpha") == 0 and 0 < alpha_at(mask, 5, 5) <= 1
    node["clean_roi"].setValue([16, 8, 72, 48])
    assert sample(mask, "alpha") == 1 and alpha_at(mask, 5, 5) == 0
    node["ltx_crop_mode"].setValue("Auto Crop by Alpha")
    assert not button.visible()
    return mask.name()


check_nested_exports()
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
    directory = Path(temp)
    fmt = nuke.addFormat("96 64 0 0 96 64 1 KyvenAlphaSmoke")
    plate = nuke.nodes.Constant(format=fmt.name())
    plate["color"].setValue([2.5, 0.25, 0.5, 0.8])
    node = ltx_alpha_node.create_ltx_alpha_node()
    node.setInput(0, plate)
    assert node.knob("create_keymix_mask") is not None
    assert not node["create_keymix_mask"].visible()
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
    mask_name = check_keymix_mask(node, plate)
    node["create_read"].execute()
    detached = next(read for read in nuke.allNodes("Read") if read["file"].value() == pattern)
    assert detached["first"].value() == 1001 and math.isclose(sample(detached, "alpha"), 0.375)
    scene = (directory / "shot.nk").as_posix()
    name = node.name()
    nuke.scriptSaveAs(scene, 1)
    nuke.scriptClear()
    nuke.scriptOpen(scene)
    saved = nuke.toNode(name)
    exported = nuke.toNode(mask_name)
    assert exported["softness"].value() == 8
    saved["ltx_crop_mode"].setValue("Manual ROI")
    assert sample(exported, "alpha") == 1 and alpha_at(exported, 15, 24) == 0
    saved["clean_roi"].setValue([2, 4, 30, 45])
    assert sample(exported, "alpha") == 0 and alpha_at(exported, 15, 24) == 1
    saved["ltx_crop_mode"].setValue("Auto Crop by Alpha")
    assert saved["temporal_overlap"].value() == "25%"
    assert saved["frame_hold"].value() == "×8"
    assert saved["crop_to_alpha"].value() and saved.input(1) is not None
    assert math.isclose(sample(saved, "red"), 2.5 * 0.375)
    # Upgrade a group with the previous single-input layout while a matte is attached.
    saved.setInput(1, None)
    for internal in ("LTXCropAlphaWrite", "LTXCropSupport", "LTXMaskOnSource", "Mask"):
        nuke.delete(saved.node(internal))
    for control in ("context_padding", "crop_to_alpha", "temporal_overlap", "frame_hold",
                    "ltx_frame_workload", "create_keymix_mask"):
        saved.removeKnob(saved[control])
    from kyven_nuke import frame_range
    frame_range.upgrade_loaded()
    frame_range.upgrade_loaded()
    assert sum(k.name() == "create_keymix_mask" for k in saved.allKnobs()) == 1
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
