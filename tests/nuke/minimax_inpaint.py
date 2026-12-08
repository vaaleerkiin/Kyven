"""Run in terminal Nuke to exercise the installed H3 node's real graph and callbacks."""
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import nuke

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]
from kyven_nuke import create_minimax_inpaint_node, frame_range, input_cache, ltx_alpha_node
from kyven_nuke.color_management import set_data_io
from kyven_nuke.ltx_clean_plate_node import attach, input_patterns

format_name = nuke.addFormat("64 48 0 0 64 48 1 KyvenH3Test").name()
source = nuke.nodes.Constant(format=format_name)
source["color"].setValue([.125, .25, .375, .25])
mask = nuke.nodes.Expression(inputs=[source], channel0="rgba.alpha", expr0="x >= 16 && x < 48")
node = create_minimax_inpaint_node()
node.setInput(0, source)
node.setInput(1, mask)
assert node["kyven_kind"].value() == "minimax_inpaint"
assert node["temporal_window"].values() == ["5", "22", "39", "56", "73", "90", "107", "124"]
assert node["temporal_window"].value() == "22" and node["working_size"].value() == "384"
assert node["minimax_method"].value() == "Latent Mask"
assert node.input(1) == mask and "fill_method" not in node.knobs()
assert not node["cache_root"].value()

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
    node["cache_root"].setValue(work)
    assert len(input_patterns(node)) == 2
    node["range_mode"].setValue("Custom")
    node["range_first"].setValue(1)
    node["range_last"].setValue(2)
    node["prompt"].setValue("Blue fabric")
    node["sampling_steps"].setValue(8)
    with patch.object(ltx_alpha_node, "_submit") as submit:
        node["process_range"].execute()
        _, payload, kind = submit.call_args.args
    assert kind == "minimax_inpaint" and payload["prompt"] == "Blue fabric" and payload["steps"] == 8
    assert payload["edit_method"] == "latent_mask"
    assert payload["first_frame"] == 1 and payload["last_frame"] == 2 and payload["window"] == 22
    assert all(Path(payload[key] % i).is_file() for key in ("source_pattern", "mask_pattern") for i in (1, 2))
    node["invert_mask"].setValue(True)
    assert input_cache.ready(node, Path(payload["source_pattern"] % 1), 1)
    assert not input_cache.ready(node, Path(payload["mask_pattern"] % 1), 1)
    guide = input_patterns(node)[1][0].input(0)
    assert guide.sample("rgba.alpha", 8.5, 12.5, frame=1) == 1
    assert guide.sample("rgba.alpha", 24.5, 12.5, frame=1) == 0
    node["invert_mask"].setValue(False)

    # Feed the production output graph with a bright patch, restricted through its binary support read.
    output = Path(work) / "rgb.%04d.exr"
    support = Path(work) / "support.%04d.exr"
    patch_rgb = nuke.nodes.Expression(inputs=[source], channel0="rgba.red", expr0="0.75")
    for image, path, channels in ((patch_rgb, output, "rgba"), (mask, support, "alpha")):
        write = nuke.nodes.Write(inputs=[image], file=path.as_posix(), file_type="exr", channels=channels)
        set_data_io(write)
        nuke.execute(write, 1, 2)
    attach(node, {"output_pattern": str(output), "support_pattern": str(support), "first_frame": 1, "last_frame": 2})
    assert abs(node.sample("rgba.red", 8.5, 12.5, frame=1) - .125) < 1e-6
    assert abs(node.sample("rgba.red", 24.5, 12.5, frame=1) - .75) < 1e-6
    assert abs(node.sample("rgba.alpha", 24.5, 12.5, frame=1) - .25) < 1e-6
    node["output_mode"].setValue("Source")
    assert abs(node.sample("rgba.red", 24.5, 12.5, frame=1) - .125) < 1e-6
    node["output_mode"].setValue("Inpaint")
    name = node.name()
    scene = (Path(work) / "minimax.nk").as_posix()
    nuke.scriptSaveAs(scene, 1)
    nuke.scriptClear()
    nuke.scriptOpen(scene)
    frame_range.upgrade_loaded()
    reopened = nuke.toNode(name)
    assert reopened["prompt"].value() == "Blue fabric" and reopened["clean_ready"].value()
    assert abs(reopened.sample("rgba.red", 24.5, 12.5, frame=1) - .75) < 1e-6
    nuke.scriptClear()

print("MiniMax H3 Nuke node passed")
