"""Native Nuke nodes for warping, converting and baking tracking maps."""
from __future__ import annotations

import tempfile
from pathlib import Path

import nuke

from kyven.cache_layout import scratch_root
from kyven_nuke import cache_io, cache_reads, frame_range
from kyven_nuke.node import _sequence_frame_range

from . import tracking_node as tracking
from .branding import add_node_branding
from .color_management import set_data_io


def _group(name, title):
    node = nuke.nodes.Group()
    node.setName(name, uncollide=True)
    node["tile_color"].setValue(0x26374BFF)
    node.addKnob(nuke.Tab_Knob("kyven", title))
    add_node_branding(node, nuke)
    return node


def _input(name, index):
    return nuke.nodes.Input(name=name, number=index)


def _control(node, name, label, value):
    return tracking._knob(node, nuke.Int_Knob(name, label), int(value))


def _button(node, name, label, *, new_row=False, tooltip=None):
    callback = ("from kyven_nuke import tracking_maps_node; "
                f"tracking_maps_node.invoke(nuke.thisNode(), {name!r})")
    button = nuke.PyScript_Knob(name, label, callback)
    if new_row:
        button.setFlag(nuke.STARTLINE)
    else:
        button.clearFlag(nuke.STARTLINE)
    if tooltip:
        button.setTooltip(tooltip)
    node.addKnob(button)


def _range_controls(node, source):
    tracking._section(node, "range_section", "FRAME RANGE")
    first, last, ref = tracking._frame_defaults(source)
    frame_range.add(nuke, node)
    for name, label, value in (("first", "First", first), ("last", "Last", last),
                               ("reference", "Reference Frame", ref)):
        knob = _control(node, name, label, value)
        if name == "last":
            knob.clearFlag(nuke.STARTLINE)
    frame_range.update(node)
    frame_range.install_map_callback(node)
    _button(node, "set_reference", "Set Reference to Current")
    tracking._section(node, "cache_section", "CACHE")
    from .node import _ensure_artist_cache_fields
    _ensure_artist_cache_fields(node, name_field="track_name", folder_field="map_cache")
    node.addKnob(nuke.Text_Knob("status", "Status", "Ready"))


def _range(node):
    first, last = frame_range.resolve(nuke, node)
    ref = int(node["reference"].value())
    if not first <= ref <= last:
        raise ValueError("Reference must be inside First and Last.")
    return list(range(first, last + 1)), ref


def _finish(node, source):
    node.setInput(0, source)
    from .panel_layout import apply
    apply(node)
    if nuke.GUI:
        nuke.show(node)
    return node


def _clear_outside(warp, uv):
    zero = nuke.nodes.Multiply(inputs=[warp], channels="rgba", value=0.)
    return nuke.nodes.Keymix(inputs=[zero, warp, uv], channels="rgba", maskChannel="rgba.alpha")


def create_stmap_node():
    source = next(iter(nuke.selectedNodes()), None)
    node = _group("KyvenSTMap", "STMap")
    tracking._section(node, "warp_section", "WARP")
    node.addKnob(nuke.Enumeration_Knob("direction", "Direction", ["Match-move", "Stabilize"]))
    tracking._knob(node, nuke.Boolean_Knob("hold", "Hold Source at Reference"), True)
    tracking._knob(node, nuke.Boolean_Knob("coverage", "Use Map Alpha"), True).setTooltip(
        "Zero alpha is an unmapped pixel. Turn off for RGB-only UV maps.")
    filter_knob = nuke.Link_Knob("image_filter", "Filter")
    node.addKnob(filter_knob)
    node.addKnob(nuke.Text_Knob("directions", "",
                              "Connect match-move UV. For Stabilize, connect an inverse map or bake it."))
    node.addKnob(nuke.Tab_Knob("inverse_settings", "Reference & Inverse"))
    _range_controls(node, source)
    tracking._knob(node, nuke.Boolean_Knob("baked_inverse", "Use Baked Inverse"), False)
    _control(node, "tear", "Tear Threshold (px)", 64).setTooltip(
        "Reject UV jumps across different surfaces. Zero disables the check.")
    _button(node, "invert_uv", "Bake Inverse from Match-move UV", new_row=True)
    with node:
        plate, forward, inverse = _input("Source", 0), _input("MatchMoveUV", 1), _input("StabilizeUV", 2)
        held = nuke.nodes.FrameHold(inputs=[plate])
        held["first_frame"].setExpression("parent.reference")
        held["disable"].setExpression("!parent.hold || parent.direction")
        alternate = nuke.nodes.Read(name="BakedInverse")
        inverse_choice = nuke.nodes.Switch(inputs=[inverse, alternate])
        inverse_choice["which"].setExpression("parent.baked_inverse")
        uv = nuke.nodes.Switch(inputs=[forward, inverse_choice])
        uv["which"].setExpression("parent.direction")
        warp = nuke.nodes.STMap(name="Warp", inputs=[held, uv], uv="rgba")
        masked = _clear_outside(warp, uv)
        masked["disable"].setExpression("!parent.coverage")
        unmasked = nuke.nodes.Switch(inputs=[warp, masked])
        unmasked["which"].setExpression("parent.coverage")
        nuke.nodes.Output(inputs=[unmasked])
    node.knobs()["image_filter"].makeLink("Warp", "filter")
    return _finish(node, source)


def create_track_to_map():
    source = next(iter(nuke.selectedNodes()), None)
    node = _group("KyvenTrackToSTMap", "Tracks to STMap")
    _range_controls(node, source)
    tracking._section(node, "deform_section", "DEFORMATION")
    tracking._knob(node, nuke.Boolean_Knob("predicted", "Include Disabled Tracks"), False)
    node.addKnob(nuke.Enumeration_Knob("direction", "Direction", ["Match-move", "Stabilize"]))
    node.addKnob(nuke.Enumeration_Knob("output", "Output", ["UV Map", "Warped Source"]))
    node.addKnob(nuke.Text_Knob("help", "", "Connect a Tracker4 with at least three reference tracks."))
    _button(node, "bake_mesh", "Bake Deformable STMap", new_row=True)
    with node:
        plate, _ = _input("Source", 0), _input("Tracker", 1)
        match = nuke.nodes.Read(name="MatchMoveCache")
        inverse = nuke.nodes.Read(name="StabilizeCache")
        uv = nuke.nodes.Switch(inputs=[match, inverse])
        uv["which"].setExpression("parent.direction")
        held = nuke.nodes.FrameHold(inputs=[plate])
        held["first_frame"].setExpression("parent.reference")
        held["disable"].setExpression("parent.direction")
        warp = nuke.nodes.STMap(inputs=[held, uv], uv="rgba")
        choice = nuke.nodes.Switch(inputs=[uv, _clear_outside(warp, uv)])
        choice["which"].setExpression("parent.output")
        nuke.nodes.Output(inputs=[choice])
    return _finish(node, source)


def _cache_root(node):
    if "map_cache" not in node.knobs():
        from .node import _ensure_artist_cache_fields
        _ensure_artist_cache_fields(node, name_field="track_name", folder_field="map_cache")
    path = node["map_cache"].value()
    if "track_name" in node.knobs():
        return tracking.cache_namespace(path, node["track_name"].value(),
                                        node["cache_version"].value())
    if not path:
        raise ValueError("Choose a cache folder.")
    return cache_io.resolve(Path(path).expanduser())


def _cache_folder(node, prefix):
    root = _cache_root(node)
    return tempfile.TemporaryDirectory(prefix=prefix, dir=scratch_root(root / "result.exr"))


def _connect_read(node, path, frames):
    frames = _sequence_frame_range(path) or frames
    set_data_io(node)
    node["file"].fromUserText(f"{path.as_posix()} {frames[0]}-{frames[-1]}")
    for name, value in (("first", frames[0]), ("last", frames[-1]),
                        ("origfirst", frames[0]), ("origlast", frames[-1])):
        node[name].setValue(value)
    node["disable"].setValue(False)
    node["reload"].execute()
    return node


def bake_mesh(node):
    source, tracker = node.input(0), node.input(1)
    if source is None or tracker is None or tracker.Class() != "Tracker4":
        raise ValueError("Connect Source and a native Tracker4 exported from the track.")
    frames, ref = _range(node)
    fmt = source.format()
    table = tracker["tracks"]
    count = int(table.toScript().split("{", 2)[1].split()[2])
    if count < 3:
        raise ValueError("The connected Tracker4 needs at least three tracks.")
    permit = node["predicted"].value()
    indexes = [index for index in range(count) if permit or table.getValueAt(ref, 31 * index) > .5]
    if len(indexes) < 3:
        raise ValueError("At least three tracks must be enabled on the reference frame.")
    positions = [[tracking._to_raster([table.getValueAt(frame, 31 * index + channel)
                                     for channel in (2, 3)], fmt.height()) for index in indexes]
                 for frame in frames]
    flags = [[permit or table.getValueAt(frame, 31 * index) > .5 for index in indexes]
             for frame in frames]
    root = _cache_root(node)
    progress = nuke.ProgressTask("Bake Kyven Deformable STMap")
    with _cache_folder(node, "mesh-") as tmp:
        cache = Path(tmp)
        copies = []
        for stabilize, name in ((False, "matchmove"), (True, "stabilize")):
            request = {"bake": True, "mesh": True, "stabilize": stabilize, "frames": frames,
                       "points": positions, "enabled": flags,
                       "reference_points": positions[frames.index(ref)],
                       "shape": [fmt.height(), fmt.width()], "pixel_aspect": fmt.pixelAspect(),
                       "output": str(cache / name)}
            tracking._worker(request, cache, progress, 0)
            copies.extend((cache / name / f"uv.{frame:04d}.exr", root / f"{name}.{frame:04d}.exr") for frame in frames)
        cache_reads.publish(nuke, copies, progress)
    _connect_read(node.node("MatchMoveCache"), root / "matchmove.%04d.exr", frames)
    _connect_read(node.node("StabilizeCache"), root / "stabilize.%04d.exr", frames)
    node["status"].setValue(f"Baked {len(frames)} frames from {len(indexes)} tracks.")
    return root


def create_map_to_track():
    source = next(iter(nuke.selectedNodes()), None)
    node = _group("KyvenSTMapToTracks", "STMap to Tracks")
    _range_controls(node, source)
    node.addKnob(nuke.Tab_Knob("points", "Points"))
    _control(node, "point_count", "Points", 1).setVisible(False)
    tracking._knob(node, nuke.Boolean_Knob("alpha", "Use Map Alpha"), True)
    _control(node, "tear", "Tear Threshold (px)", 64)
    _button(node, "add", "Add Point", new_row=True)
    _button(node, "remove", "Remove Last Point")
    _button(node, "map_to_tracks", "Create Tracker", new_row=True,
            tooltip="Recover point positions and create a native Tracker4.")
    for index in range(tracking.POINT_LIMIT):
        tracking._xy(node, f"seed{index}", f"Point {index + 1}", (0., 0.), visible=index == 0)
    with node:
        plate, _ = _input("Source", 0), _input("UVMap", 1)
        nuke.nodes.Output(inputs=[plate])
    _finish(node, source)
    if source is not None:
        fmt = source.format()
        node["seed0"].setValue([fmt.width() / 2., fmt.height() / 2.])
    return node


def _write(owner, input_name, path, frames):
    with owner:
        source = owner.node(input_name) if input_name else owner.node("Output1").input(0)
        writer = owner.node("KyvenMapWrite")
        if writer is None:
            writer = nuke.nodes.Write(name="KyvenMapWrite", file_type="exr", channels="all",
                                      datatype="32 bit float")
            writer["autocrop"].setValue(False)
            set_data_io(writer)
        writer.setInput(0, source)
    original = writer["file"].value()
    writer["file"].setValue(path.as_posix())
    try:
        nuke.execute(writer, frames[0], frames[-1])
    finally:
        writer["file"].setValue(original)


def bake_inverse(node):
    source = node.input(1)
    if source is None:
        raise ValueError("Connect the MatchMoveUV input.")
    frames, _ = _range(node)
    root = _cache_root(node)
    progress = nuke.ProgressTask("Invert Kyven UV")
    original_frame = nuke.frame()
    try:
        with _cache_folder(node, "inverse-") as tmp:
            work = Path(tmp)
            _write(node, "MatchMoveUV", work / "input.%04d.exr", frames)
            request = {"invert_uv": True, "frames": frames,
                       "paths": [str(work / f"input.{frame:04d}.exr") for frame in frames],
                       "alpha": node["coverage"].value(), "tear": max(0, node["tear"].value()),
                       "output": str(work), "pixel_aspect": source.format().pixelAspect()}
            tracking._worker(request, work, progress, 35)
            cache_reads.publish(nuke, [(work / f"uv.{frame:04d}.exr", root / f"inverse.{frame:04d}.exr") for frame in frames], progress)
    finally:
        nuke.frame(original_frame)
    node["baked_inverse"].setValue(True)
    node["status"].setValue(f"Baked {len(frames)} inverse UV frames.")
    return _connect_read(node.node("BakedInverse"), root / "inverse.%04d.exr", frames)


def map_to_tracks(node):
    uv = node.input(1)
    if uv is None:
        raise ValueError("Connect a red/green UV sequence to UVMap.")
    frames, ref = _range(node)
    height = uv.format().height()
    count = int(node["point_count"].value())
    progress = nuke.ProgressTask("Recover Kyven Tracks from UV")
    original_frame = nuke.frame()
    try:
        with _cache_folder(node, "uv-tracks-") as tmp:
            folder = Path(tmp)
            progress.setMessage("Exporting float UV input")
            _write(node, "UVMap", folder / "uv.%04d.exr", frames)
            request = {"track_uv": True, "frames": frames, "reference": ref,
                       "paths": [str(folder / f"uv.{frame:04d}.exr") for frame in frames],
                       "points": [tracking._to_raster(tracking._xy_at(node[f"seed{i}"], ref),
                                                      height) for i in range(count)],
                       "alpha": node["alpha"].value(), "tear": max(0, node["tear"].value())}
            result = tracking._worker(request, folder, progress, 35)
        positions = [[tracking._from_raster(point, height) for point in frame]
                     for frame in result["points"]]
        node["status"].setValue(f"Exported {count} points over {len(frames)} frames.")
        return tracking.native_tracker(node, node.input(0), frames, ref, positions, result["measured"])
    finally:
        nuke.frame(original_frame)


def create_vector_tracker():
    source = next(iter(nuke.selectedNodes()), None)
    node = _group("KyvenVectorTracker", "Vector Tracker")
    _range_controls(node, source)
    tracking._section(node, "vector_section", "VECTORS AND STMAP")
    node.addKnob(nuke.Enumeration_Knob("output", "Output",
                                     ["Plate", "Motion Vectors", "Smart Vectors", "STMap"]))
    _button(node, "bake_motion", "Bake Motion Vectors", new_row=True)
    _button(node, "bake_smart", "Bake Smart Vectors")
    _button(node, "bake_vector_map", "Bake Reference STMap", new_row=True)
    node.addKnob(nuke.Tab_Knob("advanced", "Advanced"))
    tracking._knob(node, nuke.Boolean_Knob("quality", "Full Resolution"), False).setTooltip(
        "Analyze at the Source resolution. Uses more GPU memory.")
    tracking._knob(node, nuke.Boolean_Knob("micro", "Preserve Fine Motion"), True).setTooltip(
        "Bypass WAFT grid smoothing so local changes can survive.")
    threshold = tracking._knob(node, nuke.Double_Knob("consistency", "Round-trip Error (px)"), 2.)
    threshold.setTooltip("Reject pixels where forward and backward vectors disagree. Zero disables the check.")
    try:
        with node:
            plate = _input("Source", 0)
            _input("Occlusion", 1)
            branches = []
            for name, mode in (("Motion", "Motion Vectors"), ("Smart", "Smart Vectors")):
                flow = nuke.createNode("WAFT", inpanel=False)
                flow.setName(name)
                flow.setInput(0, plate)
                flow["processing"].setExpression("parent.quality ? 3 : 1")
                flow["grid_cleanup"].setExpression("parent.micro ? 0 : 1")
                flow["output_mode"].setValue(mode)
                branches.append(flow)
            uv = nuke.nodes.Read(name="ReferenceMap")
            choice = nuke.nodes.Switch(inputs=[plate, *branches, uv])
            choice["which"].setExpression("parent.output")
            nuke.nodes.Output(inputs=[choice])
    except Exception:
        nuke.delete(node)
        raise
    return _finish(node, source)


def bake_vectors(node, action):
    if node.input(0) is None:
        raise ValueError("Connect Source.")
    frames, ref = _range(node)
    mode = {"bake_motion": "Motion Vectors", "bake_smart": "Smart Vectors",
            "bake_vector_map": "STMap"}[action]
    root = _cache_root(node)
    name = {"Motion Vectors": "motion", "Smart Vectors": "smart", "STMap": "uv"}[mode]
    path = root / (name + ".%04d.exr")
    before = node["output"].value()
    original_frame = nuke.frame()
    try:
        with _cache_folder(node, "vectors-") as tmp:
            work = Path(tmp)
            stage = work / path.name
            progress = nuke.ProgressTask("Compose Kyven Vector STMap") if mode == "STMap" else None
            if mode == "STMap":
                progress.setMessage("Rendering adjacent motion vectors")
                node["output"].setValue("Motion Vectors")
                _write(node, None, work / "flow.%04d.exr", frames)
                tracking._ensure_cache_writers(node)
                matte_writer = node.node("KyvenTrackOcclusionWrite")
                if matte_writer is not None:
                    set_data_io(matte_writer)
                holdout = tracking._cache_sequence(node, 1, matte_writer, work / "occlusion",
                                                   frames, progress)
                request = {"vector_map": True, "frames": frames, "reference": ref,
                           "paths": [str(work / f"flow.{frame:04d}.exr") for frame in frames],
                           "output": str(work), "holdout": holdout,
                           "pixel_aspect": node.input(0).format().pixelAspect(),
                           "consistency": max(0., node["consistency"].value())}
                tracking._worker(request, work, progress, 35)
            else:
                node["output"].setValue(mode)
                _write(node, None, stage, frames)
            cache_reads.publish(nuke, [(work / (stage.name % f), root / (path.name % f)) for f in frames], progress)
        if mode == "STMap":
            _connect_read(node.node("ReferenceMap"), path, frames)
    finally:
        node["output"].setValue(before)
        nuke.frame(original_frame)
    read = nuke.nodes.Read(name="KyvenVectorCache")
    tracking._place_export(read, node, 160, 45)
    node["status"].setValue(f"Baked {mode} over {len(frames)} frames.")
    return _connect_read(read, path, frames)


def invoke(node, action):
    with tracking.parent_graph(node):
        return _invoke(node, action)


def _invoke(node, action):
    try:
        if action == "set_reference":
            node["reference"].setValue(int(nuke.frame()))
        elif action == "source_range":
            tracking._set_input_range(node)
        elif action == "bake_mesh":
            bake_mesh(node)
        elif action == "map_to_tracks":
            map_to_tracks(node)
        elif action == "invert_uv":
            bake_inverse(node)
        elif action in {"add", "remove"}:
            tracking._add_point(node, 1 if action == "add" else -1)
        elif action.startswith("bake_"):
            bake_vectors(node, action)
    except tracking.Cancelled:
        node["status"].setValue("Cancelled.")
    except (ValueError, RuntimeError, OSError) as exc:
        node["status"].setValue(str(exc))
        if nuke.GUI:
            nuke.message(str(exc))
        else:
            raise
