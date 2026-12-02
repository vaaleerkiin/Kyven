"""Run with Nuke -t on the synthetic tracking fixtures."""
import os
import sys
from pathlib import Path

import nuke

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]
from kyven_nuke import tracking_maps_node as maps
from kyven_nuke import tracking_node as tracking

folder = Path(os.environ["KYVEN_TRACKING_TEST"])
source = nuke.nodes.Read(file=(folder / "plate.%04d.png").as_posix(), first=1, last=9)
holdout = nuke.nodes.Read(file=(folder / "holdout.%04d.png").as_posix(), first=1, last=9)
source["selected"].setValue(True)
planar = tracking.create_planar_tracker()
from kyven_nuke import frame_range
assert planar["range_mode"].value() == "Global"
nuke.root()["last_frame"].setValue(17)
assert frame_range.resolve(nuke, planar) == (int(nuke.root().firstFrame()), 17)
planar["range_mode"].setValue("Input")
assert frame_range.resolve(nuke, planar) == (1, 9)
planar["range_mode"].setValue("Custom")
assert planar["first"].visible()
assert planar["method"].value() == ("AI Hybrid" if Path(planar["checkpoint"].value()).is_file() else "Classical")
planar["method"].setValue("Classical")
assert planar.input(0) == source
planar["cache_root"].setValue((folder / "cache").as_posix())
planar.setInput(1, holdout)
planar["first"].setValue(1)
planar["last"].setValue(9)
planar["reference"].setValue(2)
planar["map_cache"].setValue((folder / "maps").as_posix())
positions = [(55.5, 65.5), (244.5, 65.5), (244.5, 155.5), (55.5, 155.5)]
for index, xy in enumerate(positions):
    planar[f"seed{index}"].setValue(xy[0], 0)
    planar[f"seed{index}"].setValue(xy[1], 1)
planar["edit_guide"].execute()
assert planar.input(3).Class() == "CornerPin2D"
assert tracking._xy_at(planar.input(3)["to1"], 2) == list(positions[0])
planar["cache_frames"].execute()
assert not any(item.Class() == "Write" for item in nuke.allNodes())
assert planar.node("KyvenTrackSourceWrite").Class() == "Write"
cached = list(tracking._cache_path(planar).rglob("source/*.tif"))
assert len(cached) == 9
timestamps = [path.stat().st_mtime_ns for path in cached]
result = tracking.analyze(planar)
assert [path.stat().st_mtime_ns for path in cached] == timestamps
planar["refresh_frames"].execute()
assert [path.stat().st_mtime_ns for path in cached] != timestamps
writer = planar.node("KyvenTrackSourceWrite")
assert writer["file_type"].value() == "tiff" and writer["compression"].value() == "none"
assert writer["datatype"].value() == "8 bit"
legacy_folder = folder / "legacy-inputs"
legacy_png = legacy_folder / "000002.png"
writer["file_type"].setValue("png")
tracking.input_cache.export_input(nuke, planar, writer, 2, legacy_png)
legacy_stamp = legacy_png.stat().st_mtime_ns
adopted = tracking._cache_sequence(planar, 0, writer, legacy_folder, [2, 3],
                                   nuke.ProgressTask("Test mixed input formats"))
assert [Path(path).suffix for path in adopted] == [".png", ".tif"]
assert legacy_png.stat().st_mtime_ns == legacy_stamp
assert result["measured"][3:6] == [[False] * 4] * 3, result["measured"]
for frame in (1, 2, 3, 7, 8, 9):
    expected = (frame - 2) * 1.25
    actual = tracking._xy_at(planar["track0"], frame)[0] - positions[0][0]
    assert abs(actual - expected) < .35, (frame, actual, expected)
pin = tracking.create_cornerpin_export(planar)
stabilize = tracking.create_cornerpin_export(planar, stabilize=True)
assert abs(pin["to1"].getValueAt(8, 0) - 63) < .35
assert abs(stabilize["from1"].getValueAt(8, 0) - 63) < .35
tracker = tracking.create_tracker_export(planar)
assert abs(tracker["tracks"].getValueAt(8, 2) - 63) < .35
before = set(nuke.allNodes())
children = len(planar.nodes())
planar["export_type"].setValue("Match-move CornerPin")
planar["export_result"].execute()
created = set(nuke.allNodes()) - before
assert len(created) == 1 and next(iter(created)).Class() == "CornerPin2D"
assert len(planar.nodes()) == children
assert abs(tracking.create_transform_export(planar)["translate"].getValueAt(8, 0) - 7.5) < .1
inverse_transform = tracking.create_transform_export(planar, stabilize=True)
assert abs(inverse_transform["translate"].getValueAt(8, 0) + 7.5) < .1
roto = tracking.create_roto_export(planar)
assert nuke.sample(roto, "rgba.alpha", 130.5, 95.5) > .9
assert nuke.sample(roto, "rgba.alpha", 20.5, 20.5) < .1
apply_native = tracking.create_stmap_export(planar)
stabilize_native = tracking.create_stmap_export(planar, stabilize=True)
assert apply_native.Class() == stabilize_native.Class() == "STMap"
assert apply_native.input(0)["first_frame"].value() == 2
assert stabilize_native.input(0) == source
uv = apply_native.input(1)
inverse_uv = stabilize_native.input(1)
for frame in (2, 8):
    assert uv.metadata("input/filename", frame).endswith(f"uv.{frame:04d}.exr")
assert inverse_uv.metadata("input/filename", 8).endswith("uv.0008.exr")
def mapped_frame(sequence, frame):
    # nuke.sample uses the terminal context, which may reuse another frame on a
    # freshly added Read. The metadata above separately verifies the sequence.
    return nuke.nodes.Read(file=sequence.metadata("input/filename", frame), raw=True)


uv_ref = mapped_frame(uv, 2)
uv_current = mapped_frame(uv, 8)
inverse_current = mapped_frame(inverse_uv, 8)
assert abs(nuke.sample(uv_ref, "rgba.red", 120.5, 80.5) * 320 - 120.5) < .03
assert abs(nuke.sample(uv_ref, "rgba.green", 120.5, 80.5) * 200 - 80.5) < .03
assert abs(nuke.sample(uv_current, "rgba.red", 120.5, 80.5) * 320 - 113) < .35
assert abs(nuke.sample(inverse_current, "rgba.red", 120.5, 80.5) * 320 - 128) < .35
plate_ref = nuke.nodes.Read(file=(folder / "plate.0002.png").as_posix())
warp = nuke.nodes.STMap(inputs=[plate_ref, uv_ref], uv="rgba")
for x, y in ((120.5, 80.5), (30.5, 155.5), (285.5, 39.5)):
    assert abs(nuke.sample(warp, "rgba.red", x, y) - nuke.sample(
        plate_ref, "rgba.red", x, y)) < .003

mesh = maps.create_track_to_map()
mesh.setInput(0, source)
anchors = [(35.5, 35.5), (258.5, 35.5), (258.5, 165.5), (35.5, 165.5), (140.5, 99.5)]
mesh_frames = [1, 2, 3]
mesh_positions = [[(x + dx, y + dy) for (x, y), (dx, dy) in zip(
    anchors, [(frame - 1, 0)] * 4 + [(3.5 * (frame - 1), -0.75 * (frame - 1))])]
    for frame in mesh_frames]
mesh_tracker = tracking.native_tracker(mesh, source, mesh_frames, 1, mesh_positions, [[True]*5]*3)
mesh.setInput(1, mesh_tracker)
mesh["range_mode"].setValue("Custom")
for name, value in (("first", 1), ("last", 3), ("reference", 1)):
    mesh[name].setValue(value)
mesh["map_cache"].setValue((folder / "maps").as_posix())
maps.bake_mesh(mesh)
mesh_at_3 = mapped_frame(mesh.node("MatchMoveCache"), 3)
assert abs(nuke.sample(mesh_at_3, "rgba.red", 147.5, 98.5) * 320 - 140.5) < .15
assert nuke.sample(mesh_at_3, "rgba.alpha", 14.5, 15.5) == 0
standalone = maps.create_stmap_node()
opaque = nuke.nodes.Expression(inputs=[plate_ref], expr3="1")
standalone.setInput(0, opaque)
standalone.setInput(1, mesh_at_3)
standalone.setInput(2, inverse_current)
standalone["reference"].setValue(2)
assert nuke.sample(standalone, "rgba.alpha", 120.5, 80.5) > .95
assert nuke.sample(standalone, "rgba.alpha", 14.5, 15.5) == 0
standalone["direction"].setValue("Stabilize")
assert nuke.sample(standalone, "rgba.alpha", 14.5, 15.5) > .95
standalone.setInput(1, uv)
standalone["range_mode"].setValue("Custom")
standalone["first"].setValue(2)
standalone["last"].setValue(8)
standalone["map_cache"].setValue((folder / "maps").as_posix())
computed_inverse = mapped_frame(maps.bake_inverse(standalone), 8)
assert abs(nuke.sample(computed_inverse, "rgba.red", 120.5, 80.5) * 320 - 128) < .15
recover = maps.create_map_to_track()
recover.setInput(0, source)
recover.setInput(1, mesh)
recover["range_mode"].setValue("Custom")
for name, value in (("first", 1), ("last", 3), ("reference", 1)):
    recover[name].setValue(value)
recover["seed0"].setValue([140.5, 99.5])
roundtrip = maps.map_to_tracks(recover)
assert abs(roundtrip["tracks"].getValueAt(3, 2) - 147.5) < .1
assert abs(roundtrip["tracks"].getValueAt(3, 3) - 98) < .1
if os.environ.get("KYVEN_TEST_WAFT"):
    vector = maps.create_vector_tracker()
    vector.setInput(0, source)
    vector["range_mode"].setValue("Custom")
    vector["first"].setValue(2)
    vector["last"].setValue(3)
    vector["reference"].setValue(2)
    vector["map_cache"].setValue((folder / "maps").as_posix())
    motion = maps.bake_vectors(vector, "bake_motion")
    smart = maps.bake_vectors(vector, "bake_smart")
    vector_uv = maps.bake_vectors(vector, "bake_vector_map")
    assert "forward.u" in motion.channels() and "backward.v" in motion.channels()
    assert "smartvector_f01_v01.n_u" in smart.channels()
    vector_map = mapped_frame(vector_uv, 3)
    assert nuke.sample(vector_map, "rgba.alpha", 120.5, 80.5) > .95
    assert abs(nuke.sample(vector_map, "rgba.red", 120.5, 80.5) * 320 - 119.25) < .6
for node in nuke.selectedNodes():
    node["selected"].setValue(False)
source["selected"].setValue(True)
point = tracking.create_point_tracker()
point["range_mode"].setValue("Custom")
point["method"].setValue("Classical")
point["cache_root"].setValue((folder / "cache").as_posix())
point.setInput(1, holdout)
point["first"].setValue(1)
point["last"].setValue(9)
point["reference"].setValue(2)
point["seed0"].setValue(110.5, 0)
point["seed0"].setValue(100.5, 1)
point["roi_mode"].setValue("Manual")
point["processing_roi"].setValue([60, 55, 180, 155])
point["edit_guide"].execute()
guide = point.input(3)
assert guide.Class() == "Tracker4"
assert point["guide_table"].Class() == "Table_Knob"
assert tracking._reference_points(point, 2) == ([[110.5, 100.5]], [[21., 21.]], [[129., 129.]])
track = tracking.analyze(point)
assert [row[0] for row in track["measured"][3:6]] == [False] * 3
point_tracker = tracking.create_tracker_export(point)
table = point_tracker["tracks"]
assert abs(table.getValueAt(8, 2) - 118.) < .35
assert table.getValueAt(5, 0) == 0
assert table.getValueAt(7, 0) == 1
camera_tracks = tracking.create_camera_tracks_export(point)
assert abs(camera_tracks["userTracks"].getValueAt(8, 2) - 118.) < .35
if checkpoint := os.environ.get("KYVEN_TAPIR_CHECKPOINT"):
    point["method"].setValue("AI Hybrid")
    point["checkpoint"].setValue(checkpoint)
    hybrid = tracking.analyze(point)
    assert [row[0] for row in hybrid["measured"]] == [
        True, True, True, False, False, False, True, True, True]
if os.environ.get("KYVEN_TEST_TAPNEXT"):
    point["method"].setValue("AI Hybrid")
    point["tracking_model"].setValue("TAPNext++")
    assert not point["checkpoint"].visible()
    assert point["process_resolution"].value() == "Auto"
    point["process_resolution"].setValue("128")
    hybrid = tracking.analyze(point)
    assert hybrid["signature"]["tracking_model"] == "TAPNext++"
    assert hybrid["signature"]["process_resolution"] == 128
    sample = hybrid["frames"].index(8)
    hybrid["points"][sample][0][0] += 3
    tracking._write_state(point, "solution", hybrid)
    tracking._publish_curves(point, hybrid)
    before = tracking._xy_at(point["track0"], 8)[0]
    point["refine_track"].execute()
    assert "128 px crop" in point["status"].value()
    after = tracking._xy_at(point["track0"], 8)[0]
    assert before - after > 2 and abs(after - 118.) < .35
    assert abs(point["overlay_center"].getValueAt(8, 0) - after) < .001
    tracking.load_result(point)
    assert abs(tracking._xy_at(point["track0"], 8)[0] - after) < .001
    for enabled, expected in ((False, before), (True, after)):
        point["apply_refine"].setValue(enabled)
        # Terminal Nuke does not dispatch interactive knobChanged events consistently.
        tracking.update_controls(point, point["apply_refine"])
        assert abs(tracking._xy_at(point["track0"], 8)[0] - expected) < .001
        assert abs(point["overlay_center"].getValueAt(8, 0) - expected) < .001
        bounds = point["viewer_pattern"]
        assert abs((bounds.getValueAt(8, 0) + bounds.getValueAt(8, 2)) / 2 - expected) < .001
        assert abs(tracking.create_tracker_export(point)["tracks"].getValueAt(8, 2) - expected) < .001
    assert [row[0] for row in hybrid["measured"]] == [
        True, True, True, False, False, False, True, True, True]
nuke.frame(8)
old = tracking._xy_at(planar["track0"], 8)[0]
planar["track0"].setValueAt(old + 2, 8, 0)
tracking._set_correction(planar)
assert abs(tracking._xy_at(planar["track0"], 8)[0] - old - 2) < .001
assert planar["observed"].getValueAt(5) == 0
assert planar["observed"].getValueAt(8) == 100
script = folder / "tracking.nk"
nuke.scriptSaveAs(str(script), overwrite=1)
nuke.scriptClear()
nuke.scriptOpen(script.as_posix())
restored = nuke.toNode("KyvenPlanarTracker")
assert tracking._solved(restored)["reference"] == 2
assert abs(tracking._xy_at(restored["track0"], 8)[0] - 65) < .35
assert all(restored[f"seed{i}"].visible() for i in range(4))
restored_point = nuke.toNode("KyvenPointTracker")
assert not restored_point["seed0"].visible() and not restored_point["seed5"].visible()
restored_point["solution"].setValue("")
restored_point["load_result"].execute()
assert tracking._solved(restored_point)["reference"] == 2
assert restored_point.input(3).Class() == "Tracker4"
assert restored_point["guide_table"].Class() == "Table_Knob"
area = nuke.toNode("KyvenSurfaceRoto")
restored_point.setInput(2, area)
restored_point["max_auto_points"].setValue(8)
tracking.seed_from_area(restored_point)
assert restored_point["point_count"].value() == 8
assert restored_point["seed7"].visible()
assert not restored_point["seed8"].visible()
assert tracking.tracker_count(restored_point.input(3)["tracks"]) == 8
assert all(60 <= p[0] <= 180 and 55 <= p[1] <= 155
           for p in tracking._reference_points(restored_point, 2)[0])
assert nuke.toNode("KyvenCameraTracks")["userTracks"].getValueAt(8, 2) > 117.5
restored_mesh = nuke.toNode("KyvenTrackToSTMap")
assert restored_mesh.node("MatchMoveCache").metadata("input/filename", 3).endswith("uv.0003.exr")
assert nuke.toNode("KyvenSTMap")["baked_inverse"].value()
group = nuke.nodes.Group(name="TrackerExportContext")
with group:
    inside = tracking.create_point_tracker()
    result = tracking._solved(restored_point)
    tracking._write_state(inside, "solution", result)
    tracking._publish_curves(inside, result)
outside_count = len(nuke.allNodes())
inside["export_result"].execute()
assert len(nuke.allNodes()) == outside_count
assert any(child.Class() == "Tracker4" for child in group.nodes())
assert all(child.Class() != "Tracker4" for child in inside.nodes())
inside.removeKnob(inside["cache_root"])
inside.removeKnob(inside["overlay_ready"])
inside.removeKnob(inside["viewer_handle"])
inside["range_mode"].setValue("Custom")
inside["first"].setValue(-7)
inside.removeKnob(inside["range_mode"])
assert tracking.upgrade_tracking_ui(inside)
assert inside["range_mode"].value() == "Custom" and inside["first"].value() == -7
assert tracking._solved(inside) == result
fresh = tracking.create_point_tracker()
fresh["range_mode"].setValue("Custom")
fresh["method"].setValue("Classical")
fresh.setInput(0, nuke.toNode("Read1"))
fresh["cache_root"].setValue((folder / "cache").as_posix())
fresh["track_name"].setValue("PointList")
fresh["first"].setValue(2)
fresh["last"].setValue(3)
fresh["reference"].setValue(2)
tracking.replace_points(fresh, [([110.5, 100.5], [21, 21], [65, 65]),
                                ([150.5, 80.5], [25, 21], [81, 65])])
class ProgressCapture:
    def __init__(self, title):
        self.messages = []
        self.percentages = []

    def setMessage(self, value):
        self.messages.append(value)

    def setProgress(self, value):
        self.percentages.append(value)

    def isCancelled(self):
        return False


capture = ProgressCapture("Kyven Track")
original_progress = nuke.ProgressTask
try:
    nuke.ProgressTask = lambda title: capture
    tracking.analyze(fresh)
    tracking.analyze(fresh)
finally:
    nuke.ProgressTask = original_progress
assert any("Reusing source" in message for message in capture.messages)
assert any("2/2 frames" in message and "points measured" in message and "Classical" in message
           for message in capture.messages), capture.messages
assert capture.percentages[-1] == 100
fresh["show_point_preview"].execute()
assert fresh["viewer_output"].value() == "Source"
fresh["viewer_output"].setValue("Point Overlay")
nuke.frame(2)
plate = fresh.input(0)
for channel, x, y, color, weight in (("rgba.red", 121.5, 100.5, .86, .76),
                                     ("rgba.red", 163.5, 80.5, .86, .76),
                                     ("rgba.red", 110.5, 100.5, 0, 0),
                                     ("rgba.blue", 143.5, 100.5, 0, 0),
                                     ("rgba.blue", 150.5, 80.5, 0, 0)):
    original = nuke.sample(plate, channel, x, y)
    expected = original * (1 - weight) + color * weight
    actual = nuke.sample(fresh, channel, x, y)
    assert abs(actual - expected) < .035, (channel, x, y, actual, expected)
fresh["viewer_output"].setValue("Source")
assert abs(nuke.sample(fresh, "rgba.red", 110.5, 100.5) -
           nuke.sample(fresh.input(0), "rgba.red", 110.5, 100.5)) < .001
original_box = fresh["viewer_pattern"].value()
track = fresh["track0"]
assert track.visible() and not track.getFlag(tracking.NEVER_DRAW_HANDLES)
nuke.frame(3)
travelled = [fresh["viewer_pattern"].getValueAt(3, axis) for axis in range(4)]
assert abs(travelled[0] - original_box[0]) > .5
for axis in (0, 1):
    assert abs((travelled[axis] + travelled[axis+2]) / 2 - track.getValueAt(3, axis)) < 1e-4
tracking.set_preview_point(fresh, 1)
assert track.visible() and fresh["track1"].visible()
assert fresh["point_box0"].visible() and not fresh["point_box1"].visible()
assert abs(fresh["point_box0"].getValueAt(3, 0) - (track.getValueAt(3, 0) - 10.5)) < .001
tracking.set_preview_point(fresh, 0)
@tracking.suspend_callbacks
def key_box(node, bounds, frame):
    for axis, value in enumerate(bounds):
        node["viewer_pattern"].setValueAt(value, frame, axis)


key_box(fresh, [v + d for v, d in zip(travelled, (1, 2, 1, 2))], 3)
tracking.resize_viewer_box(fresh, "pattern")
assert abs(track.getValueAt(3, 0) - (travelled[0] + travelled[2]) / 2 - 1) < 1e-4
assert not tracking._solved(fresh).get("cleared")
nuke.frame(2)
key_box(fresh, [v + d for v, d in zip(original_box, (2, -3, 2, -3))], 2)
tracking.resize_viewer_box(fresh, "pattern")
assert tracking.point_definitions(fresh)[0] == ([112.5, 97.5], [21, 21], [65, 65])
assert len(tracking.point_definitions(fresh)) == 2
assert tracking._solved(fresh)["cleared"] == [0]
tracking.set_preview_point(fresh, 1)
assert fresh["seed0"].visible() and fresh["track1"].visible()
assert fresh["point_box0"].visible()
assert abs(fresh["point_box0"].getValueAt(3, 0) - (fresh["seed0"].value()[0] - 10.5)) < .001
assert not fresh["track0"].visible() and not fresh["seed1"].visible()
assert tracking.load_result(fresh)["cleared"] == [0]
exported = tracking.create_tracker_export(fresh)
assert tracking.tracker_count(exported["tracks"]) == 1
tracking.change_list_points(fresh, [0], delete_points=True)
assert tracking.point_definitions(fresh)[0][0] == [150.5, 80.5]
assert len(tracking._solved(fresh)["points"][0]) == 1
tracking.add_list_point(fresh)
assert len(tracking.point_definitions(fresh)) == 2
old_cache = tracking._cache_path(fresh)
fresh["new_cache_version"].execute()
assert tracking._cache_path(fresh) != old_cache
assert (old_cache / "tracking.json").is_file()
assert len(tracking.point_definitions(fresh)) == 2
fresh["cache_frames"].execute()
assert tracking._cache_path(fresh).is_dir()
assert not any(item.Class() == "Write" for item in nuke.allNodes())
tracking.set_preview_point(fresh, 0)
assert not fresh["viewer_handle"].visible() and not fresh["viewer_search"].visible()
assert fresh["viewer_pattern"].visible()
assert list(fresh["viewer_handle"].value()) == [150.5, 80.5]
assert fresh["viewer_pattern"].Class() == "BBox_Knob"
assert list(fresh["viewer_pattern"].value()) == [138, 70, 163, 91]
fresh["viewer_pattern"].setValue(165, 2)
assert tracking.point_definitions(fresh)[0][1] == [27, 21]
assert list(fresh["viewer_pattern"].value()) == [138, 70, 165, 91]
assert fresh.maxInputs() == 3
before = set(nuke.allNodes())
fresh["viewer_handle"].setValue([154.5, 81.5])
assert tracking.point_definitions(fresh)[0][0] == [154.5, 81.5]
assert set(nuke.allNodes()) == before
tracking.set_preview_point(fresh, 1)
assert list(fresh["viewer_handle"].value()) == tracking.point_definitions(fresh)[1][0]
tracking.set_preview_point(restored_point, 0)
x, y = restored_point["viewer_handle"].value()
ref = int(restored_point["reference"].value())
nuke.frame(ref)
box = [restored_point["viewer_pattern"].getValueAt(ref, axis) for axis in range(4)]
key_box(restored_point, [v + d for v, d in zip(box, (1, 2, 1, 2))], ref)
tracking.resize_viewer_box(restored_point, "pattern")
assert tracking.point_definitions(restored_point)[0][0] == [x + 1, y + 2]
repaired_plane = tracking.create_planar_tracker()
repaired_plane["range_mode"].setValue("Custom")
repaired_plane.setInput(0, plate)
repaired_plane["cache_root"].setValue((folder / "cache").as_posix())
repaired_plane["track_name"].setValue("InvalidSurface")
repaired_plane["first"].setValue(2)
repaired_plane["last"].setValue(3)
repaired_plane["reference"].setValue(2)
for index, xy in enumerate(((40, 40), (160, 160), (40, 160), (160, 40))):
    repaired_plane[f"seed{index}"].setValue(xy)
try:
    tracking.analyze(repaired_plane)
except ValueError as exc:
    assert "Fit Surface" in str(exc)
else:
    raise AssertionError("Crossed corners must fail before rendering inputs")
assert not tracking._cache_path(repaired_plane).exists()
repaired_plane["fit_surface"].execute()
tracking._validate_surface(tracking._reference_points(repaired_plane, 2)[0])
print("KYVEN_TRACKING_NUKE_PASSED", flush=True)
