"""Exercise range previews, sparse snapshots, and extended LTX windows in Nuke."""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import nuke

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]
from kyven_nuke import frame_range, input_cache, ltx_alpha_node, ltx_clean_plate_node, ltx_controls

from kyven.cache_layout import WAITING_FOR_READ, publish_files

fmt = nuke.addFormat("192 96 0 0 192 96 1 KyvenLTXAreaTest")
plate = nuke.nodes.Constant(format=fmt.name())
plate["color"].setValue([0.75, 0.125, 0.5, 0.0])
mask = nuke.nodes.Expression(inputs=[plate], channel0="rgba.alpha",
                             expr0="frame != 1 && x >= frame*32 && x < frame*32+4 && y >= 7 && y < 22 ? 0.00001 : -0.5")
factories = (ltx_alpha_node.create_ltx_alpha_node, ltx_clean_plate_node.create_ltx_clean_plate_node)
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
    for create in factories:
        node = create()
        node.setInput(0, plate)
        assert node["cache_root"].value() == "" and node["alpha_name"].value() == node.name()
        assert node["cache_version"].value() == "v001"
        with patch.object(nuke, "message"), patch.object(ltx_alpha_node, "_submit") as submit:
            for action in ("cache_frames", "refresh_frames", "process_frame", "new_cache_version"):
                node[action].execute()
                assert "Cache Folder" in node["kyven_status"].value(), (node.name(), action)
                assert not node["kyven_busy"].value() and node["cache_version"].value() == "v001"
            submit.assert_not_called()
        node["cache_root"].setValue(temp)
        previous = ltx_alpha_node._cache(node)
        previous.mkdir(parents=True)
        (previous.parent / "v002").mkdir()
        node["new_cache_version"].execute()
        assert node["cache_version"].value() == "v003"
        assert ltx_alpha_node._cache(node).is_dir() and previous.is_dir()
        node["cache_version"].setValue("v001")
        node["cache_root"].setValue(str(Path(temp) / "manual-roi-check"))
        menu = node["ltx_crop_mode"]
        window = node["temporal_window"].value()
        node["temporal_window"].setValue("Custom")
        assert node["custom_temporal_window"].visible()
        node["temporal_window"].setValue(window)
        assert not node["custom_temporal_window"].visible()
        assert menu.label() == "Crop Mode" and list(menu.values()) == ["Full Frame", "Auto Crop by Alpha", "Manual ROI"]
        default = menu.value()
        names = list(node.knobs())
        sections = ["range_section", "panel_actions", "output_section", "cache_section", "status_section"]
        assert sorted(sections, key=names.index) == sections
        assert not node["clean_roi"].visible() and node["alpha_name"].label() == "Cache Name"
        menu.setValue("Manual ROI")
        node["clean_roi"].setValue([32, 8, 84, 36])
        assert node["clean_roi"].visible()
        ltx_controls.padding_knob(node).setValue(2)
        node["show_area"].setValue(True)
        ltx_controls.refresh(node)
        assert tuple(node["ltx_area_bounds"].value()) == (30, 6, 86, 38)
        with patch.object(ltx_alpha_node, "_submit") as submit:
            node["process_frame"].execute()
            sent = submit.call_args.args[1]
            assert (sent["crop_mode"], sent["roi"], sent["context_padding"]) == ("manual", [32, 60, 84, 88], 2)
            assert Path(sent["output_dir"]) == ltx_alpha_node._cache(node) and sent["artist_sequence"]
            assert node["kyven_uuid"].value() not in Path(sent["source_pattern"]).parts
            assert "mask_pattern" not in sent
        ltx_alpha_node.host._finish_progress(node.fullName())
        ltx_alpha_node.host._set_busy(node.fullName(), False)
        menu.setValue(default)
        assert not node["clean_roi"].visible()
        node["show_area"].setValue(False)
        if node["kyven_kind"].value() == "ltx_clean_plate":
            node["cache_root"].setValue(temp)
            nuke.frame(3)
            node["show_area"].setValue(True)
            ltx_controls.refresh(node)
            assert "Full frame" in node["ltx_area_info"].value()
            assert tuple(node["ltx_area_bounds"].value()) == (0, 0, 192, 96)
            assert input_cache.prepare_range(nuke, node, 1, 3)
            src = ltx_alpha_node.source_pattern(node)
            assert not Path(str(ltx_alpha_node.mask_pattern(node)) % 3).exists()
            with patch.object(ltx_alpha_node, "ensure_server") as connect:
                client = connect.return_value
                client.submit_ltx_clean_plate.return_value = "single-frame-test"
                public = ltx_alpha_node._cache(node) / "clean.%04d.exr"
                for f in (2, 3):
                    shutil.copyfile(str(src) % f, str(public) % f)
                result = {"first_frame": 3, "last_frame": 3, "source_size": (192, 96), "content_size": (192, 96),
                          "canvas": (192, 96), "output_pattern": str(public),
                          "temporal_windows": 1, "cached": False}
                client.wait.return_value = {"status": "succeeded", "result": result}
                node["process_frame"].execute()
                sent = client.submit_ltx_clean_plate.call_args.args[0]
                assert sent["long_edge"] == 1920 and sent["first_frame"] == sent["last_frame"] == 3
                assert sent["color_match"] and "mask_pattern" not in sent and "plate_match" not in sent
                assert "LTX Clean Plate for frame 3." in node["kyven_status"].value()
                assert [node.node("CleanRGBRead")[key].value() for key in ("first", "last")] == [2, 3]
                assert [node[key].value() for key in ("clean_first", "clean_last")] == [2, 3]
                report = src.with_name("last-job.json")
                job = json.loads(report.read_text())
                assert job["stage"] == "output attached" and job["model"] == "ltx-2.5-clean-plate"
                assert job["job_id"] == "single-frame-test" and "error" not in job
                if os.name == "nt":
                    detached = nuke.nodes.Read(file=public.as_posix(), first=2, last=3, raw=True)
                    assert detached.sample("rgba.red", 10, 10) > .5
                    replacement = src.with_name("replacement.exr")
                    black = nuke.nodes.Constant(format=fmt.name())
                    writer = nuke.nodes.Write(inputs=[black], file=replacement.as_posix(), file_type="exr")
                    nuke.execute(writer, 3, 3)
                    target = Path(str(public) % 3)
                    def publish_update(_job_id, *, progress_callback, replacement=replacement,
                                       target=target, result=result, **kwargs):
                        def unlock(path):
                            progress_callback({"status": "running", "progress": .99,
                                               "progress_message": WAITING_FOR_READ + str(path)})
                        publish_files([(replacement, target)], on_locked=unlock)
                        return {"status": "succeeded", "result": result}
                    client.wait.side_effect = publish_update
                    node["process_frame"].execute()
                    assert "LTX Clean Plate for frame 3." in node["kyven_status"].value(), node["kyven_status"].value()
                    assert detached["file"].value() == public.as_posix()
                    assert node.node("CleanRGBRead")["file"].value()
                    assert detached.sample("rgba.red", 10, 10) < .001
                    assert Path(str(public) % 2).is_file()
                    client.wait.side_effect = None
                previous = node.node("CleanRGBRead")["file"].value()
                result["output_pattern"] = str(src.with_name("missing.%04d.exr"))
                node["process_frame"].execute()
                job = json.loads(report.read_text())
                assert job["server_status"] == "succeeded" and job["stage"] == "Nuke output"
                assert "missing.0003.exr" in job["error"] and "missing.0003.exr" in node["kyven_status"].value()
                assert node.node("CleanRGBRead")["file"].value() == previous
            node["clean_crop_mode"].setValue("Manual ROI")
            node["clean_roi"].setValue([32, 8, 84, 36])
            node["clean_crop_padding"].setValue(0)
            ltx_controls.refresh(node)
            assert tuple(node["ltx_area_bounds"].value()) == (32, 8, 84, 36)
            with patch.object(ltx_alpha_node, "_submit") as submit:
                node["process_frame"].execute()
                sent = submit.call_args.args[1]
                assert sent["crop_mode"] == "manual" and sent["roi"] == [32, 60, 84, 88]
                assert "mask_pattern" not in sent
            ltx_alpha_node.host._finish_progress(node.fullName())
            ltx_alpha_node.host._set_busy(node.fullName(), False)
            node.setInput(1, mask)
            node["clean_crop_mode"].setValue("Auto Crop by Alpha")
            ltx_controls.refresh(node)
            with patch.object(ltx_alpha_node, "_submit") as submit:
                node["process_frame"].execute()
                sent = submit.call_args.args[1]
                assert sent["crop_mode"] == "alpha" and Path(sent["mask_pattern"] % 3).is_file()
            ltx_alpha_node.host._finish_progress(node.fullName())
            ltx_alpha_node.host._set_busy(node.fullName(), False)
            nuke.delete(node)
            continue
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
        with patch.object(ltx_alpha_node, "_submit") as submit:
            node["process_range"].execute()
            _, sent, task = submit.call_args.args
            assert (sent["window"], sent["first_frame"], sent["last_frame"]) == (257, 1, 3)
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
