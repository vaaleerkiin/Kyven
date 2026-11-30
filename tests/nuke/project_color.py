"""Nuke 16 terminal test for the full Kyven project-color contract."""
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]

import nuke
import PyOpenColorIO as ocio

import kyven_nuke
from kyven_nuke import dlss_node, inpaint_node, refine_node
from kyven_nuke.color_management import install_project_color_callbacks, project_rgb, set_data_io
from kyven_nuke.input_cache import export_input
from kyven_nuke.project_color import project_io_available


def sample_rgb(node):
    return tuple(node.sample(f"rgba.{channel}", 12.5, 12.5)
                 for channel in ("red", "green", "blue"))


def close(actual, expected, tolerance=0.00015):
    assert all(math.isclose(a, b, abs_tol=tolerance) for a, b in zip(actual, expected)), (
        actual, expected,
    )


def encode(value):
    return 12.92 * value if value < .0031308 else 1.055 * value ** (1 / 2.4) - .055


install_project_color_callbacks(nuke)
nuke.pluginAddPath(str(ROOT / "plugins/Cattery/WAFT"))
root = nuke.root()
const = nuke.nodes.Constant(format=nuke.addFormat("32 32 1 KyvenColor").name())
rgb = (.31, .12, .08)
const["color"].setValue([*rgb, .41])
segment = kyven_nuke.create_segment_node()
refine = kyven_nuke.create_refine_node()
inpaint = kyven_nuke.create_inpaint_node()
fill = kyven_nuke.create_generative_fill_node()
dlss_node._schedule_live = lambda node: None
dlss = kyven_nuke.create_dlss_node()
waft = nuke.createNode("WAFT", inpanel=False)
for node in (segment, dlss, waft):
    node.setInput(0, const)
refine.setInput(refine_node.SOURCE_INPUT, const)
for node in (inpaint, fill):
    node.setInput(inpaint_node.SOURCE_INPUT, const)

srgb_sources = [
    segment.node("KyvenEncodeModelSRGB"), refine.node("KyvenEncodeModelSRGB"),
    inpaint.node("KyvenInputToSRGB"), fill.node("KyvenInputToSRGB"),
    waft.node("Colorspace1"),
]
nuke_default_path = None
for name in (
    "nuke-default", "aces_1.2", "fn-nuke_cg-config-v1.0.0_aces-v1.3_ocio-v2.1",
    "fn-nuke_studio-config-v1.0.0_aces-v1.3_ocio-v2.1",
):
    root["colorManagement"].setValue("OCIO")
    root["OCIO_config"].setValue(name)
    working, linear, path, _ = project_rgb(nuke)
    if name == "nuke-default":
        nuke_default_path = path
    cpu = ocio.Config.CreateFromFile(path).getProcessor(working, linear).getDefaultCPUProcessor()
    expected = cpu.applyRGB(rgb)
    if "aces" in name:
        assert abs(expected[0] - rgb[0]) > .05
    for source in srgb_sources:
        close(sample_rgb(source), tuple(map(encode, expected)))
        actual_alpha = source.sample("rgba.alpha", 12.5, 12.5)
        source_alpha = const.sample("rgba.alpha", 12.5, 12.5)
        assert actual_alpha == source_alpha, (source.fullName(), actual_alpha, source_alpha)
    close(sample_rgb(dlss.node("KyvenDlssRGBTo709")), expected)

    # Check the browser-independent graph readback using float model values.
    generated = nuke.nodes.Constant(format=const.format().name())
    generated["color"].setValue([*map(encode, expected), .41])
    for group in (inpaint, fill):
        group.setInput(inpaint_node.MASK_INPUT, generated)
        with group:
            decode = nuke.toNode("KyvenResultFromSRGB")
            decode.setInput(0, nuke.toNode("Mask"))
            close(sample_rgb(nuke.toNode("KyvenResultToWorking")), rgb)

# Explicit model-source overrides retain symmetrical built-in transfer.
fill["in_colorspace"].setValue("rec709")
assert fill.node("KyvenWorkingToModelLinear")["disable"].value()
assert fill.node("KyvenResultToWorking")["disable"].value()
fill["in_colorspace"].setValue("RGB")

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
    directory = Path(temporary)
    working, linear, config_path, _ = project_rgb(nuke)
    config = ocio.Config.CreateFromFile(config_path)
    to_working = config.getProcessor(linear, working).getDefaultCPUProcessor()
    tagged = nuke.nodes.ModifyMetaData(inputs=[const])
    tagged["metadata"].fromScript("{set exr/kyvenRgbSpace linear-rec709}")
    sequence = directory / "dlss.%04d.exr"
    writer = nuke.nodes.Write(inputs=[tagged], file=sequence.as_posix(), file_type="exr")
    writer["channels"].setValue("rgba")
    writer["datatype"].setValue("32 bit float")
    writer["metadata"].setValue("all metadata")
    set_data_io(writer)
    nuke.execute(writer, 1, 1)
    writer.setInput(0, const)
    nuke.execute(writer, 2, 2)
    read = dlss.node("KyvenDlssRead")
    read["file"].setValue(sequence.as_posix())
    for key in ("first", "origfirst", "last", "origlast"):
        read[key].setValue(1 if "first" in key else 2)
    set_data_io(read)
    restore_sequence = directory / "restored.%04d.exr"
    writer["file"].setValue(restore_sequence.as_posix())
    writer.setInput(0, dlss)
    dlss.node("KyvenDlssResultSwitch")["which"].setValue(1)
    nuke.execute(writer, 1, 2)
    for frame, expected in ((1, to_working.applyRGB(rgb)), (2, rgb)):
        restored_frame = nuke.nodes.Read(file=restore_sequence.as_posix() % frame)
        set_data_io(restored_frame)
        close(sample_rgb(restored_frame), expected)
        assert restored_frame.sample("rgba.alpha", 12.5, 12.5) == const.sample("rgba.alpha", 12.5, 12.5)
        nuke.delete(restored_frame)
    dlss.node("KyvenDlssResultSwitch")["which"].setValue(0)
    read["file"].setValue("")

    root["workingSpaceLUT"].setValue(linear)
    for source in srgb_sources:
        close(sample_rgb(source), tuple(map(encode, rgb)))
    root["workingSpaceLUT"].setValue(working)

    # The colorspace exists in the menu but requires a missing file.
    missing = ocio.Config.CreateFromFile(project_rgb(nuke)[2])
    working = ocio.ColorSpace(name="Broken working")
    working.setTransform(ocio.FileTransform(src="missing.cube"), ocio.COLORSPACE_DIR_TO_REFERENCE)
    missing.addColorSpace(working)
    missing.setRole("scene_linear", "Broken working")
    custom = directory / "config.ocio"
    custom.write_text(missing.serialize(), encoding="utf-8")
    root["customOCIOConfigPath"].setValue(custom.as_posix())
    root["OCIO_config"].setValue("custom")
    assert project_rgb(nuke) is None
    for source in srgb_sources:
        close(sample_rgb(source), tuple(map(encode, rgb)))
        assert not source.error(), source.fullName()
    assert dlss.node("KyvenDlssRGBTo709")["disable"].value()
    segment_writer = segment.node("KyvenSourceWrite")
    if not project_io_available(nuke):
        try:
            export_input(nuke, segment, segment_writer, 1, directory / "broken.png")
        except RuntimeError as error:
            assert "Project Settings" in str(error)
        else:
            raise AssertionError("This OCIO config leaves Nuke without any raw I/O LUTs")
    root["customOCIOConfigPath"].setValue(Path(nuke_default_path).as_posix())
    assert project_io_available(nuke)
    assert project_rgb(nuke) is None
    export_input(nuke, segment, segment_writer, 1, directory / "fallback.png")
    cached = nuke.nodes.Read(file=(directory / "fallback.png").as_posix())
    set_data_io(cached)
    close(sample_rgb(cached), tuple(map(encode, rgb)), tolerance=.005)
    assert not cached.error()

root["colorManagement"].setValue("Nuke")
for source in srgb_sources:
    close(sample_rgb(source), tuple(map(encode, rgb)))
print("Project color: native, four OCIO configs, missing LUT fallback and all Kyven nodes", flush=True)
