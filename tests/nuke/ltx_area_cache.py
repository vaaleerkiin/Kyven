"""Exercise range previews, sparse snapshots, and extended LTX windows in Nuke."""
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import nuke

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]
from kyven_nuke import frame_range, input_cache, ltx_alpha_node, ltx_clean_plate_node, ltx_controls

fmt = nuke.addFormat("192 96 0 0 192 96 1 KyvenLTXAreaTest")
plate = nuke.nodes.Constant(format=fmt.name())
plate["color"].setValue([0.75, 0.125, 0.5, 0.0])
mask = nuke.nodes.Expression(inputs=[plate], channel0="rgba.alpha",
                             expr0="frame != 1 && x >= frame*32 && x < frame*32+4 && y >= 7 && y < 22 ? 0.00001 : -0.5")
factories = (ltx_alpha_node.create_ltx_alpha_node, ltx_clean_plate_node.create_ltx_clean_plate_node,
             ltx_clean_plate_node.create_ltx_inpaint_node)
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
    for create in factories:
        node = create()
        node.setInput(0, plate)
        node.setInput(1, mask)
        node["cache_root"].setValue(temp)
        node["range_mode"].setValue("Custom")
        node["range_first"].setValue(1)
        node["range_last"].setValue(3)
        node["context_padding"].setValue(8)
        node["crop_to_alpha"].setValue(True)
        nuke.frame(2)
        assert not node["show_area"].value()
        ltx_controls.refresh(node)
        assert "192 × 96" in node["ltx_area_info"].value()
        before = node.sample("rgba.red", 55.5, 7.5)
        node["show_area"].setValue(True)
        ltx_controls.refresh(node)
        assert tuple(node["ltx_area_bounds"].value()) == (56, 0, 108, 30)
        assert "52 × 30" in node["ltx_area_info"].value()
        assert "20 × 30" in node["ltx_area_info"].value()
        assert not node["ltx_area_bounds"].getFlag(ltx_controls._NEVER_DRAW_HANDLES)
        assert node.sample("rgba.red", 55.5, 7.5) == before
        assert not list(ltx_alpha_node.source_pattern(node).parent.glob("source.*"))
        with patch.object(ltx_controls, "_mask_bounds", side_effect=AssertionError("Unnecessary mask scan")):
            nuke.frame(3)
            node["context_padding"].setValue(2)
            ltx_controls.refresh(node)
            assert tuple(node["ltx_area_bounds"].value()) == (62, 5, 102, 24)
            assert "Frame 3" in node["ltx_area_info"].value()
        node.setInput(1, None)
        ltx_controls.refresh(node)
        assert tuple(node["ltx_area_bounds"].value()) == (0, 0, 192, 96)
        node["show_area"].setValue(False)
        ltx_controls.refresh(node)
        assert node["ltx_area_bounds"].getFlag(ltx_controls._NEVER_DRAW_HANDLES)
        assert not node["ltx_area_bounds"].visible()
        assert all(node[k].getFlag(nuke.STARTLINE) for k in ("cache_frames", "process_frame", "cancel"))

        node.setInput(1, mask)
        node["temporal_window"].setValue("Custom")
        node["custom_temporal_window"].setValue(100)
        ltx_controls.update_window(node)
        assert ltx_controls.window_frames(node) == 97
        node["custom_temporal_window"].setValue(257)
        original_execute = nuke.executeMultiple
        with patch.object(nuke, "executeMultiple", wraps=original_execute) as render:
            assert input_cache.prepare_range(nuke, node, 1, 3)
            assert render.call_count == 1
            src = ltx_alpha_node.source_pattern(node)
            masks = ltx_alpha_node.mask_pattern(node)
            sentinel = (Path(str(src) % 1).stat().st_mtime_ns, Path(str(masks) % 2).stat().st_mtime_ns)
            Path(str(src) % 2).unlink()
            assert input_cache.prepare_range(nuke, node, 1, 3)
            assert len(render.call_args.args[0]) == 1 and render.call_args.args[1] == [(2, 2, 1)]
            assert sentinel == (Path(str(src) % 1).stat().st_mtime_ns, Path(str(masks) % 2).stat().st_mtime_ns)
            assert input_cache.prepare_range(nuke, node, 1, 3) and render.call_count == 2
        if node["kyven_kind"].value() == "ltx_clean_plate":
            with patch.object(ltx_alpha_node, "ensure_server") as connect:
                client = connect.return_value
                client.submit_ltx_clean_plate.return_value = "single-frame-test"
                result = {"first_frame": 3, "last_frame": 3, "source_size": (192, 96), "content_size": (192, 96),
                          "canvas": (192, 96), "output_pattern": str(src), "support_pattern": str(masks),
                          "temporal_windows": 1, "cached": False}
                client.wait.return_value = {"status": "succeeded", "result": result}
                node["process_frame"].execute()
                sent = client.submit_ltx_clean_plate.call_args.args[0]
                assert sent["fill_method"] == "ltx" and sent["first_frame"] == sent["last_frame"] == 3
                assert "LTX Clean Plate for frame 3." in node["kyven_status"].value()
                assert all(node.node("CleanRGBRead")[key].value() == 3 for key in ("first", "last"))
                report = src.with_name("last-job.json")
                job = json.loads(report.read_text())
                assert job["stage"] == "output attached" and job["model"] == "ltx-2.5-clean-plate"
                assert job["job_id"] == "single-frame-test" and "error" not in job
                support = node.node("CleanSupportRead")["file"].value()
                result["support_pattern"] = str(masks.with_name("missing.%04d.exr"))
                node["process_frame"].execute()
                job = json.loads(report.read_text())
                assert job["server_status"] == "succeeded" and job["stage"] == "Nuke output"
                assert "missing.0003.exr" in job["error"] and "missing.0003.exr" in node["kyven_status"].value()
                assert node.node("CleanSupportRead")["file"].value() == support
        with patch.object(ltx_alpha_node, "_submit") as submit:
            node["process_range"].execute()
            _, sent, task = submit.call_args.args
            assert (sent["window"], sent["first_frame"], sent["last_frame"]) == (257, 1, 3)
            if task == "ltx_clean_plate":
                assert sent["fill_method"] == "ltx" and node.knob("fill_method") is None
        if node["kyven_kind"].value() == "ltx_alpha":
            def cancel_after_first(writers, ranges, execute=original_execute):
                start = ranges[0][0]
                execute(writers, [(start, start, 1)])
                raise RuntimeError("Render cancelled")

            with patch.object(nuke, "executeMultiple", side_effect=cancel_after_first):
                assert not input_cache.prepare_range(nuke, node, 1, 3, refresh=True)
            assert all(input_cache.ready(node, Path(str(pattern) % 1), 1) for pattern in (src, masks))
            assert not input_cache.ready(node, Path(str(src) % 2), 2)
            assert input_cache.prepare_range(nuke, node, 1, 3)
        node["temporal_window"].setValue("41")
        node["temporal_window"].setValues(["9","17","25","33","41","49","57"])
        frame_range.upgrade_loaded()
        assert node["temporal_window"].value() == "41" and "193" in node["temporal_window"].values()
        nuke.delete(node)
    nuke.scriptClear()
print("LTX crop, cache and window checks passed")
