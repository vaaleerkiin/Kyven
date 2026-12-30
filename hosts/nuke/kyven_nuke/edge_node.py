"""Native Smart Edge Extend and compatibility callbacks for saved cache groups."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any

from kyven_nuke import cache_reads, frame_range, input_cache, panel_layout
from kyven_nuke import node as host
from kyven_nuke.branding import add_node_branding
from kyven_nuke.color_management import set_data_io
from kyven_nuke.project_color import configure_ocio, project_rgb
from kyven_nuke.runtime import ensure_server

TITLE = "Smart Edge Extend"


def configure_color(nuke: Any, node: Any) -> None:
    pair = project_rgb(nuke)
    for name in ("EdgeSource709", "EdgeBackground709"):
        if node.node(name) is not None:
            configure_ocio(node.node(name), pair)
    configure_ocio(node.node("EdgeToWorking"), pair, inverse=True)


def input_patterns(node: Any) -> list:
    modern = node.knob("temporal_radius") is not None
    packed = node.knob("edge_input_mode") is not None
    inlet = "RGB" if modern and not packed else "Source"
    source = node.input(0)
    if source is None:
        raise ValueError(f"Connect the original plate or LTX Source + Alpha to {inlet}.")
    # Older saved groups have an independent Alpha input before Vectors or CleanPlate.
    alpha = None if packed else node.input(1)
    if packed and not {"rgba.red", "rgba.green", "rgba.blue", "rgba.alpha"} <= set(
        source.channels()
    ):
        raise ValueError(
            "Source needs RGBA. Copy the matte into rgba.alpha before Smart Edge Extend."
        )
    if not packed and "rgba.alpha" not in (alpha or source).channels():
        raise ValueError(f"Connect Alpha or supply {inlet} with rgba.alpha.")
    configure_color(host._nuke(), node)
    folder = host._cache_root_path(node) / "_kyven_work" / "edge_extend"
    bridge = node.node("EdgeSource709")
    if not packed:
        guide = node.node("UseExternalAlpha" if alpha is not None else inlet)
        if bridge.input(0) != guide:
            bridge.setInput(0, guide)
    patterns = [(node.node("EdgeSourceWrite"), folder / "source.%04d.exr")]
    if modern:
        vectors = node.input(1 if packed else 2)
        if alpha is not None and (source.width(), source.height()) != (
            alpha.width(),
            alpha.height(),
        ):
            raise ValueError("RGB and Alpha must have the same dimensions.")
        if (
            vectors is not None
            and node["temporal_radius"].value()
            and node["temporal_strength"].value()
        ):
            available = set(vectors.channels())
            smart = {"smartvector_f01_v01." + key for key in ("n_u", "n_v", "p_u", "p_v")}
            motion = {"forward.u", "forward.v", "backward.u", "backward.v"}
            if not (smart <= available or motion <= available):
                raise ValueError(
                    "Vectors needs WAFT Smart Vectors or both forward/backward motion layers."
                )
            if (source.width(), source.height()) != (vectors.width(), vectors.height()):
                raise ValueError("Vectors must be in the full RGB format.")
            patterns.append((node.node("EdgeVectorsWrite"), folder / "vectors.%04d.exr"))
    elif node.input(2) is not None:
        patterns.append((node.node("EdgeBackgroundWrite"), folder / "clean.%04d.exr"))
    return patterns


def _attach(node: Any, pattern: Path) -> None:
    bounds = host._sequence_frame_range(pattern)
    if not bounds:
        raise ValueError(f"No Smart Edge Extend results in {pattern.parent}")
    read = node.node("EdgeRead")
    read["file"].setValue(pattern.as_posix())
    for key, value in zip(("first", "last"), bounds):
        read[key].setValue(value)
        read["orig" + key].setValue(value)
        node["edge_" + key].setValue(value)
    set_data_io(read)
    read["reload"].execute()
    node["edge_ready"].setValue(True)
    host._refresh_node_output(node, clear_cache=False)


def load_cache() -> None:
    node = host._nuke().thisNode()
    try:
        _attach(node, host._cache_root_path(node) / "edge.%04d.exr")
        node["kyven_status"].setValue("Loaded straight RGBA from cache.")
    except (OSError, ValueError, RuntimeError) as exc:
        node["kyven_status"].setValue(str(exc))


def _payload(paths: dict, settings: dict, frame: int, bounds: tuple[int, int]) -> dict:
    def path_at(key, n):
        path = paths[key]
        return str(path.with_name(path.name % n))

    data = {key: path_at(key, frame) for key in paths if key != "vectors"}
    if "temporal_radius" not in settings:
        return {**data, **settings}
    radius = settings["temporal_radius"]
    start, end = max(bounds[0], frame - radius), min(bounds[1], frame + radius)
    window = {
        "frames": [],
        "center": 0,
        "strength": settings["temporal_strength"],
        "preserve_core": settings["preserve_core"],
        "inner_band": settings["inner_band"],
    }
    if "vectors" in paths and end > start:
        window["center"] = frame - start
        window["frames"] = [
            [path_at("source", n), path_at("vectors", n)] for n in range(start, end + 1)
        ]
    return {**data, "radius": settings["radius"], "temporal": window}


def _run(
    name: str, first: int, last: int, paths: dict, settings: dict, bounds: tuple[int, int]
) -> None:
    nuke = host._nuke()
    released = []

    def main(fn, *args):
        if nuke.GUI:
            return nuke.executeInMainThreadWithResult(fn, args=args)
        return fn(*args)

    def stopped():
        return (
            host._progress_cancelled(name)
            or host._range_cancelled(name)
            or host._operation_node(name) is None
        )

    def update(job, frame):
        message = job.get("progress_message") or job["status"]
        progress = (frame - first + job.get("progress", 0)) / (last - first + 1)
        host._update_progress(name, round(100 * progress), f"Frame {frame} | {message}")

    def finish(method):
        node = host._operation_node(name)
        if node is not None:
            _attach(node, paths["output"])
            host._set_status(name, f"Ready | {first}–{last} | {method} | {settings['radius']} px")

    try:
        client = ensure_server(progress_callback=lambda msg: main(host._set_status, name, msg))
        for frame in range(first, last + 1):
            if main(stopped):
                main(host._set_status, name, "Cancelled. Completed frames remain in the cache.")
                return
            payload = _payload(paths, settings, frame, bounds)
            # Windows locks open EXRs. Suspend just the matching Reads until publication.
            if Path(payload["output"]).is_file():
                main(cache_reads.release, nuke, Path(payload["output"]), released)
            job_id = client.submit_edge_extend(payload)
            main(host._set_job_id, name, job_id, f"Recovering edge colour | {frame} of {last}")
            job = client.wait(
                job_id,
                timeout_seconds=None,
                poll_seconds=0.15,
                cancel_requested=lambda: main(stopped),
                progress_callback=lambda j, f=frame: main(update, j, f),
            )
            if job["status"] != "succeeded":
                hint = (job.get("error") or {}).get("suggested_action", "")
                main(host._set_status, name, f"Frame {frame} | {host._job_error_text(job)} {hint}")
                return
        main(finish, job["result"]["metadata"]["method"])
    except Exception as exc:  # noqa: BLE001 - report worker failures to the artist
        main(host._set_status, name, f"{TITLE} failed. {exc}")
    finally:
        try:
            if released:
                main(cache_reads.restore, released)
        finally:
            main(host._finish_progress, name)
            main(host._set_busy, name, False)


def process(current: bool = True) -> None:
    nuke = host._nuke()
    node = nuke.thisNode()
    name = node.fullName()
    if not host._begin_node_operation(node):
        return
    with host._range_cancel_lock:
        host._range_cancellations.discard(name)
    started = False
    try:
        first, last = (int(nuke.frame()),) * 2 if current else frame_range.resolve(nuke, node)
        patterns = input_patterns(node)
        paths = {"source": patterns[0][1], "output": host._cache_root_path(node) / "edge.%04d.exr"}
        settings = {"radius": int(node["extend_size"].value())}
        bounds = (first, last)
        if node.knob("temporal_radius") is not None:
            settings.update(
                temporal_radius=int(node["temporal_radius"].value()),
                temporal_strength=float(node["temporal_strength"].value()),
                preserve_core=float(node["preserve_core"].value()),
                inner_band=int(node["inner_band"].value()),
            )
            if len(patterns) == 2:
                paths["vectors"] = patterns[1][1]
                if current:
                    # Process Current Frame still needs the neighbouring input images.
                    left, right = frame_range.resolve(nuke, node)
                    for i in range(2 if node.knob("edge_input_mode") is not None else 3):
                        image = node.input(i)
                        if image is not None and image.firstFrame() < image.lastFrame():
                            left = max(left, int(image.firstFrame()))
                            right = min(right, int(image.lastFrame()))
                    r = settings["temporal_radius"]
                    bounds = (
                        (max(first - r, left), min(last + r, right))
                        if left <= first <= right
                        else (first, last)
                    )
        else:
            # Saved groups created before Vectors retain their CleanPlate contract.
            if len(patterns) == 2:
                paths["background"] = patterns[1][1]
            settings["ai_assist"] = bool(node["ai_assist"].value())
        if not input_cache.prepare_range(
            nuke, node, *bounds, cancelled=lambda: host._range_cancelled(name)
        ):
            return
        args = (name, first, last, paths, settings, bounds)
        if nuke.GUI:
            host._start_progress(name, TITLE, "Connecting to Kyven Server")
            threading.Thread(target=_run, args=args, name="kyven-edge", daemon=True).start()
        else:
            _run(*args)
        started = True
    except Exception as exc:  # noqa: BLE001 - Nuke callback boundary
        host._set_status(name, f"{TITLE} | {exc}")
    finally:
        if not started:
            host._finish_progress(name)
            host._set_busy(name, False)


def _graph(nuke, node):
    with node:
        rgba = nuke.nodes.Input(name="Source", number=0)
        vectors = nuke.nodes.Input(name="Vectors", number=1)
        source = nuke.nodes.Unpremult(name="StraightSource", inputs=[rgba], channels="rgb")
        source["disable"].setExpression("parent.edge_input_mode==0")
        bridge = nuke.nodes.OCIOColorSpace(name="EdgeSource709", inputs=[source], disable=True)
        for name, image, channels in (("Source", bridge, "rgba"), ("Vectors", vectors, "all")):
            writer = nuke.nodes.Write(
                name=f"Edge{name}Write", inputs=[image], channels=channels, file_type="exr"
            )
            writer["datatype"].setValue("32 bit float")
            writer["autocrop"].setValue(False)
            set_data_io(writer)
        read = nuke.nodes.Read(name="EdgeRead", before="black", after="black")
        set_data_io(read)
        working = nuke.nodes.OCIOColorSpace(name="EdgeToWorking", inputs=[read], disable=True)
        # Keep the original working-space core exact even after an OCIO round trip.
        nuke.Layer("kyvenCore", ["kyvenCore.alpha"])
        core = nuke.nodes.Copy(
            name="CoreMask", inputs=[read, read], from0="kyvenCore.alpha", to0="rgba.red"
        )
        restore = nuke.nodes.Expression(
            name="ProtectCore",
            inputs=[core],
            channel0="rgba.alpha",
            expr0="r>0.5 ? 1 : (a>0 ? 1-parent.edge_mix : 0)",
        )
        mix = nuke.nodes.Keymix(inputs=[working, source, restore], channels="rgb")
        straight = nuke.nodes.Copy(inputs=[mix, read], from0="rgba.alpha", to0="rgba.alpha")
        premult = nuke.nodes.Premult(inputs=[straight], channels="rgb")
        matte = nuke.nodes.Shuffle(inputs=[read])
        for channel in ("red", "green", "blue", "alpha"):
            matte[channel].setValue("alpha")
        compare = nuke.nodes.Copy(inputs=[source, read], from0="rgba.alpha", to0="rgba.alpha")
        out = nuke.nodes.Switch(inputs=[straight, premult, matte, compare, rgba])
        out["which"].setExpression(
            "parent.edge_ready && frame>=parent.edge_first && frame<=parent.edge_last ? parent.output_mode : 4"
        )
        result = nuke.nodes.Remove(inputs=[out], operation="keep", channels="rgba")
        nuke.nodes.Output(inputs=[result])
    configure_color(nuke, node)


def create() -> Any:
    """Create the live NDK operator, without starting a service or exporting input frames."""
    nuke = host._nuke()
    from kyven_nuke.viewer_captions import plugin_directory

    folder = plugin_directory(nuke, "KyvenSmartEdgeExtend")
    if folder is None:
        raise RuntimeError("Install the native KyvenSmartEdgeExtend plug-in for this Nuke version.")
    if folder.as_posix() not in nuke.pluginPath():
        nuke.pluginAddPath(folder.as_posix())
    return nuke.createNode("KyvenSmartEdgeExtend", inpanel=nuke.GUI)


def create_cached() -> Any:
    """Build the previous graph for regression tests of legacy scripts."""
    nuke = host._nuke()
    selected = next(iter(nuke.selectedNodes()), None)
    node = nuke.nodes.Group(name="KyvenSmartEdgeExtend", tile_color=0x235851FF)
    try:
        node.addKnob(nuke.Tab_Knob("kyven", TITLE))
        add_node_branding(node, nuke)

        def knob(item, value, tip="", hidden=False):
            node.addKnob(item)
            item.setValue(value)
            if tip:
                item.setTooltip(tip)
            if hidden:
                item.setVisible(False)
            return item

        knob(nuke.String_Knob("kyven_kind"), "edge_extend", hidden=True)
        knob(nuke.String_Knob("kyven_uuid"), uuid.uuid4().hex, hidden=True)
        knob(nuke.String_Knob("kyven_job_id"), "", hidden=True)
        for name in ("kyven_busy", "edge_ready"):
            knob(nuke.Boolean_Knob(name), False, hidden=True)
        for name in ("edge_first", "edge_last"):
            knob(nuke.Int_Knob(name), 0, hidden=True)
        knob(
            nuke.Enumeration_Knob("input_cache_scope", "", ["Frame Range"]),
            "Frame Range",
            hidden=True,
        )
        node.addKnob(
            nuke.Text_Knob(
                "input_help",
                "",
                "Source: RGBA with your matte. Optional Vectors: WAFT or motion EXR.",
            )
        )
        knob(
            nuke.Enumeration_Knob("edge_input_mode", "Input Mode", ["Unpremult", "Premult"]),
            "Unpremult",
            "Unpremult uses straight RGB as supplied. For RGB already multiplied by alpha, "
            "choose Premult to divide once before processing. Reprocess after changing this.",
        ).setFlag(nuke.NO_ANIMATION)
        radius = knob(
            nuke.Int_Knob("extend_size", "Extend Size (px)"),
            16,
            "Extend straight colour beyond the matte. Set 0 for edge recovery only. Reprocess after changes.",
        )
        radius.setRange(0, 256)
        radius.setFlag(nuke.NO_ANIMATION)
        for control, value, lower, upper, tip in (
            (
                nuke.Int_Knob("temporal_radius", "Temporal Radius"),
                2,
                0,
                4,
                "Number of neighbours on each side within the selected range. Zero disables vectors.",
            ),
            (
                nuke.Double_Knob("temporal_strength", "Temporal Strength"),
                0.85,
                0,
                1,
                "Maximum contribution of verified neighbouring colours. Zero uses spatial recovery.",
            ),
            (
                nuke.Double_Knob("preserve_core", "Preserve Core"),
                0.98,
                0.9,
                1,
                "Alpha threshold for the protected opaque interior. Alpha is always copied intact.",
            ),
            (
                nuke.Int_Knob("inner_band", "Inner Band (px)"),
                12,
                0,
                24,
                "Allow RGB repair this far inside the opaque edge. Zero protects every core pixel.",
            ),
        ):
            item = knob(control, value, tip + " Reprocess after changes.")
            item.setRange(lower, upper)
            item.setFlag(nuke.NO_ANIMATION)
        knob(
            nuke.Double_Knob("edge_mix", "Edge Mix"),
            1.0,
            "Live blend on the repaired edge. Zero restores the original visible RGB.",
        ).setRange(0, 1)
        knob(
            nuke.Enumeration_Knob(
                "output_mode",
                "Output",
                ["Straight RGBA", "Premult RGBA", "Alpha", "Source + Alpha"],
            ),
            "Straight RGBA",
            "Straight keeps extended colour at zero alpha. Premultiply once before an Over.",
        )
        frame_range.add(nuke, node)
        for bound in ("first", "last"):
            knob(
                nuke.Int_Knob("range_" + bound, bound.title()),
                int(nuke.root()[bound + "_frame"].value()),
            )
        frame_range.update(node)
        host._ensure_artist_cache_fields(node, name_field="edge_name")
        for key, title, action in (
            ("process_frame", "Process Current Frame", "edge_node.process()"),
            ("process_range", "Process Frame Range", "edge_node.process(current=False)"),
            ("cancel", "Cancel", "node.cancel_current_job()"),
            ("cache_frames", "Cache Frames", "input_cache.cache_frames()"),
            ("refresh_frames", "Refresh Frames", "input_cache.cache_frames(refresh=True)"),
            ("load_cache", "Load Cache", "edge_node.load_cache()"),
        ):
            module, call = action.split(".", 1)
            command = f"__import__('kyven_nuke.{module}', fromlist=['{module}']).{call}"
            node.addKnob(nuke.PyScript_Knob(key, title, command))
        node["cancel"].setEnabled(False)
        node.addKnob(
            nuke.Text_Knob("kyven_status", "Status", "Choose Cache Folder and process a frame.")
        )
        host._ensure_server_controls(node)
        _graph(nuke, node)
        node.setInput(0, selected)
        panel_layout.apply(node)
        frame_range.install_map_callback(node)
        if nuke.GUI:
            nuke.show(node)
        return node
    except Exception:
        nuke.delete(node)
        raise
