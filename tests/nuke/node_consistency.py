"""Compare shared host contracts across all Kyven node families, without inference."""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]
import kyven_nuke  # noqa: F401
import nuke
from kyven_nuke import dlss_node, frame_range, generative_fill_node, inpaint_node, refine_node
from kyven_nuke import node as segment
from kyven_nuke.branding import logo_markup
from kyven_nuke.panel_layout import apply

destination = Path(os.environ["KYVEN_NODE_CONSISTENCY_REPORT"])
fmt = nuke.addFormat("48 32 0 0 48 32 1 NodeConsistency")
base = nuke.nodes.Constant(format=fmt.name())
source = nuke.nodes.Expression(inputs=[base], expr0="x/64-0.25", expr1="y/64+1",
                                expr2="0.12345679", expr3="0.37")
mask = nuke.nodes.Expression(inputs=[base], expr0="0", expr1="0", expr2="0",
                              expr3="x>10 && x<35 && y>8 && y<24")
factories = [
    ("Segment", segment.create_segment_node),
    ("Refine", refine_node.create_refine_node),
    ("Inpaint", inpaint_node.create_inpaint_node),
    ("Generative Fill", generative_fill_node.create_generative_fill_node),
    ("DLSS", dlss_node.create_dlss_node),
]
records = []
for kind, create in factories:
    for selected in nuke.selectedNodes():
        selected.setSelected(False)
    current = create()
    assert not apply(current), (kind, "fresh panel order should already be canonical")
    assert current["cache_root"].value() == "" and current["cache_version"].value() == "v001", kind
    assert current[segment._artist_cache_name_field(current)].value() == current.name(), kind
    names = list(current.knobs())
    cache_controls = ("cache_section", "cache_root", segment._artist_cache_name_field(current),
                      "cache_version", "new_cache_version", "cache_frames", "refresh_frames")
    assert sorted(cache_controls, key=names.index) == list(cache_controls), kind
    assert "<br>" in current["kyven_title"].value(), kind
    if kind == "Segment":
        current["kyven_logo"].setValue('<img src="legacy.png" width="48" height="48">')
        apply(current)
        assert current["kyven_logo"].value() == logo_markup()
        model = current["model"]
        old = model.value()
        model.setValue(model.values()[0])
        assert model.value().split(" (")[0] in current["kyven_title"].value()
        model.setValue(old)
    if kind == "Refine":
        title = current["kyven_title"].value()
        refine_node._ensure_refine_output_controls(current)
        assert current["kyven_title"].value() == title
    source_input = int(current.node("Source")["number"].value())
    current.setInput(source_input, source)
    if current.node("Mask") is not None:
        current.setInput(int(current.node("Mask")["number"].value()), mask)
    if "live_mode" in current.knobs():
        current["live_mode"].setValue(False)
    for name in ("kyven_uuid", "cache_root", "cache_version", "kyven_status",
                 "start_server_control", "stop_server_control", "process_frame", "cancel"):
        assert name in current.knobs(), (kind, name)
    modes = list(current["output_mode"].values())
    bypass = next(label for label in modes if label in {"Source", "Bypass", "Source (Bypass)"})
    current["output_mode"].setValue(bypass)
    for x, y in ((2.5, 3.5), (24.5, 16.5), (45.5, 27.5)):
        for channel in ("rgba.red", "rgba.green", "rgba.blue", "rgba.alpha"):
            assert current.sample(channel, x, y) == source.sample(channel, x, y), (kind, channel)
    fixed_range = kind in {"Segment", "Refine", "DLSS"}
    if fixed_range:
        assert current["input_cache_scope"].value() == "Frame Range", kind
        assert not current["input_cache_scope"].visible(), kind
        assert current["process_frame"].visible(), kind
        assert current["process_range"].visible(), kind
        names = list(current.knobs())
        assert names.index("process_frame") < names.index("process_range") < names.index("cancel") < names.index("cache_frames"), kind
    else:
        assert current["input_cache_scope"].value() == "Current Frame", kind
        assert current["process_frame"].visible() and not current["process_range"].visible(), kind
        current["input_cache_scope"].setValue("Frame Range")
        assert current["process_range"].visible() and not current["process_frame"].visible(), kind
    names = list(current.knobs())
    sections = [key for key in names if key in {"processing_section", "panel_actions", "output_section",
                                                 "cache_section", "status_section"}]
    assert sections == ["processing_section", "panel_actions", "output_section", "cache_section", "status_section"], kind
    assert current["range_mode"].visible() and current["range_mode"].value() == "Global", kind
    first, last = frame_range.bounds_names(current)
    assert not current[first].visible(), kind
    current["range_mode"].setValue("Custom")
    assert current[first].visible() and current[last].visible(), kind
    current[first].setValue(-4)
    current[last].setValue(12)
    current["range_mode"].setValue("Input")
    limited = nuke.nodes.FrameRange(inputs=[source], first_frame=3, last_frame=7)
    current.setInput(source_input, limited)
    assert frame_range.resolve(nuke, current) == (3, 7), kind
    limited["last_frame"].setValue(8)
    assert frame_range.resolve(nuke, current) == (3, 8), kind
    current.setInput(source_input, source)
    current["range_mode"].setValue("Custom")
    assert frame_range.resolve(nuke, current) == (-4, 12), kind
    from kyven_nuke.input_cache import ensure_controls
    ensure_controls(current)
    assert current["input_cache_scope"].value() == "Frame Range", kind
    if not fixed_range:
        current["input_cache_scope"].setValue("Current Frame")
        assert not current["process_range"].visible() and current["process_frame"].visible(), kind
    assert segment._begin_node_operation(current), kind
    assert not current["process_frame"].enabled() and current["cancel"].enabled(), kind
    assert all(not current[key].enabled() for key in cache_controls[1:]), kind
    if kind == "Segment":
        name = current.fullName()
        assert not current["process_range"].enabled()
        # This test already runs on Nuke's main thread. Terminal Nuke has no
        # GUI event loop to receive the worker's queued callbacks.
        def on_main(callback, args=()):
            return callback(*args)
        with (patch.object(segment, "ensure_server") as connect, patch.object(nuke, "cancel"),
              patch.object(nuke, "executeInMainThread", on_main),
              patch.object(nuke, "executeInMainThreadWithResult", on_main)):
            client = connect.return_value
            def submit_video(_payload, node=current):
                node["cancel"].execute()
                return "segment-cancel-test"
            client.submit_video.side_effect = submit_video
            client.job.side_effect = [{"status": "running"}, {"status": "cancelled"}]
            segment._submit_video_and_wait(name, {})
            client.cancel.assert_called_once_with("segment-cancel-test")
        assert current["kyven_status"].value() == "Tracking cancelled."
        assert current["process_range"].enabled() and not current["cancel"].enabled()
    segment._set_busy(current.fullName(), False)
    assert current["process_frame"].enabled() and not current["cancel"].enabled(), kind
    assert all(current[key].enabled() for key in cache_controls[1:]), kind
    records.append({"kind": kind, "name": current.name(), "uuid": current["kyven_uuid"].value(),
                    "source_input": source_input, "bypass": bypass, "source_exact": True,
                    "cache_controls": True, "server_controls": True, "busy_controls": True})
assert len({item["uuid"] for item in records}) == len(records)
graph = destination.with_suffix(".nk")
legacy = nuke.toNode(records[0]["name"])
legacy.removeKnob(legacy["cache_root"])
legacy.addKnob(nuke.String_Knob("cache_location", "Cache Folder"))
legacy["cache_location"].setValue("legacy-uuid-cache")
configured = nuke.toNode(records[1]["name"])
configured["cache_root"].setValue(destination.parent.as_posix())
configured["refine_name"].setValue("artist-selected")
legacy.removeKnob(legacy["process_range"])
for side in ("forward", "backward", "both"):
    legacy.addKnob(nuke.PyScript_Knob("propagate_" + side, side))
if os.name == "nt":
    published = destination.with_name("published.0001.png")
    replacement = destination.with_name("replacement.png")
    writer = nuke.nodes.Write(inputs=[source], file=published.as_posix())
    nuke.execute(writer, 1, 1)
    segment._set_matte_read(legacy, published.as_posix(), 1, 1)
    read = legacy.node("KyvenMatteRead")
    segment._release_segment_matte_file(legacy.fullName())
    assert not read["file"].value()
    replacement.write_bytes(published.read_bytes())
    os.replace(replacement, published)
    segment._finish_segment_processing(legacy.fullName())
    assert read["file"].value() == published.as_posix()
    assert "kyven_previous_matte_file" not in read.knobs()
    segment._release_segment_matte_file(legacy.fullName())
    legacy["kyven_busy"].setValue(True)
    segment._set_operation_controls(legacy, True)
nuke.scriptSaveAs(graph.as_posix(), overwrite=1)
nuke.scriptClear()
nuke.scriptOpen(graph.as_posix())
segment.repair_segment_nodes()
frame_range.upgrade_loaded()
for item in records:
    current = nuke.toNode(item["name"])
    if item["kind"] == "Segment":
        assert current["cache_root"].value() == "" and not current["cache_location"].visible()
        assert all(current.knob("propagate_" + side) is None for side in ("forward", "backward", "both"))
        assert current["process_range"].visible() and "propagate_video('both')" in current["process_range"].command()
        if os.name == "nt":
            assert current.node("KyvenMatteRead")["file"].value() == published.as_posix()
            assert current["process_range"].enabled() and not current["cancel"].enabled()
    if item["kind"] == "Refine":
        assert current["cache_root"].value() == destination.parent.as_posix()
        assert current["refine_name"].value() == "artist-selected"
    assert frame_range.resolve(nuke, current) == (-4, 12)
    assert current["kyven_uuid"].value() == item["uuid"]
    assert current["output_mode"].value() == item["bypass"]
    assert not current["kyven_busy"].value()
    assert current.node("Source")["number"].value() == item["source_input"]
    item["reopened"] = True
destination.write_text(json.dumps({"ok": True, "nodes": records}, indent=2))
print(json.dumps(records), flush=True)
