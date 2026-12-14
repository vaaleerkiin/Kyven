"""Kyven Inpaint Nuke Group and LaMa orchestration."""

from __future__ import annotations

import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from kyven.atomic_io import replace_with_retry
from kyven_nuke import cache_io, cache_reads, frame_range
from kyven_nuke.branding import add_node_branding, title_markup
from kyven_nuke.client import NukeKyvenClientError
from kyven_nuke.color_management import configure_ocio, ocio_bridge, project_rgb, set_data_io
from kyven_nuke.input_cache import current_input, prepare_range, use_input
from kyven_nuke.node import (
    _add_knob,
    _add_section,
    _artist_cache_name,
    _begin_node_operation,
    _cache_root,
    _cache_root_path,
    _cache_work_root,
    _clamp_bbox_knob,
    _create_group_at_cursor,
    _defer_ui_action,
    _disable_live_for_manual_process,
    _disconnect_cached_matte,
    _ensure_artist_cache_fields,
    _ensure_cache_version_control,
    _ensure_double_slider,
    _ensure_live_controls,
    _ensure_server_controls,
    _finish_progress,
    _inside,
    _job_error_text,
    _job_timing_text,
    _knob_setting_at,
    _knob_value_at,
    _missing_sequence_frames,
    _nuke,
    _nuke_file_path,
    _operation_node,
    _place_knob_after,
    _progress_cancelled,
    _refresh_node_output,
    _sequence_frame_range,
    _server_progress,
    _set_busy,
    _set_operation_controls,
    _set_status,
    _start_progress,
    _update_progress,
    _uses_artist_cache,
)
from kyven_nuke.payload import INPAINT_MODEL_IDS, INPAINT_MODEL_LABELS, inpaint_payload
from kyven_nuke.preferences import default_model_index
from kyven_nuke.project_color import (
    colorspace_has_error as _colorspace_has_error,  # noqa: F401 - compatibility
)
from kyven_nuke.project_color import native_input_space
from kyven_nuke.runtime import ensure_server

INPAINT_OUTPUT_MODES = (
    "Result",
    "Result + Mask Alpha",
    "Result Premult",
    "Generated Patch",
    "Difference",
    "Source",
)
CATTERY_DEFAULT_INPUT_COLORSPACE = "Linear"
CATTERY_MODEL_COLORSPACE = "sRGB"
MASK_INPUT = 0
SOURCE_INPUT = 1
_export_cancellations: set[str] = set()
_export_cancel_lock = threading.RLock()


def _export_cancelled(node_name: str) -> bool:
    with _export_cancel_lock:
        requested = node_name in _export_cancellations
    return requested or _progress_cancelled(node_name)


def _wire_patch_over_source(merge: Any, patch: Any, source: Any) -> None:
    """Wire Nuke Merge2 as foreground A over background B.

    Merge2 input 0 is B (background) and input 1 is A (foreground).
    Reversing them makes the opaque Source hide the generated patch entirely.
    """

    merge.setInput(0, source)
    merge.setInput(1, patch)


def _wire_generated_patch(copy: Any, result: Any, mask: Any) -> None:
    """Expose live-source RGB with the model mask copied into alpha."""

    copy.setInput(0, result)
    copy.setInput(1, mask)


def _set_colorspace(node: Any, knob_name: str, value: str) -> None:
    if node is None or knob_name not in node.knobs():
        return
    try:
        node[knob_name].setValue(value)
    except (TypeError, ValueError):
        return


_COLOR_CALLBACK = (
    'if nuke.thisKnob().name() == "colorspace_in":\n'
    '    kyven_nuke.inpaint_node.sync_native_color_transforms()'
)


def sync_native_color_transforms() -> None:
    """Update both inverse transforms after an internal Colorspace edit."""
    nuke = _nuke()
    _configure_color_io(nuke.thisGroup())


def _input_colorspace(node: Any) -> str:
    input_transform = _inside(node, "KyvenInputToSRGB")
    if input_transform is None or "colorspace_in" not in input_transform.knobs():
        return CATTERY_DEFAULT_INPUT_COLORSPACE
    return str(input_transform["colorspace_in"].value())


def _configure_color_read(read: Any) -> None:
    # The explicit Colorspace nodes own the transform, exactly like Cattery
    # LaMa. Cache files themselves are always raw sRGB model pixels.
    set_data_io(read)


def _configure_color_io(node: Any) -> None:
    """Encode model sRGB and return generated RGB to the input's working space."""

    source_writer = _inside(node, "KyvenInpaintSourceWrite")
    if source_writer is None:
        return
    input_transform = _inside(node, "KyvenInputToSRGB")
    if input_transform is None:
        return
    callback = input_transform.knob("knobChanged")
    if callback is not None and callback.value() != _COLOR_CALLBACK:
        callback.setValue(_COLOR_CALLBACK)
    selected = native_input_space(_nuke(), input_transform)
    _set_colorspace(input_transform, "colorspace_out", CATTERY_MODEL_COLORSPACE)
    for name in ("KyvenResultFromSRGB", "KyvenPatchFromSRGB"):
        transform = _inside(node, name)
        _set_colorspace(transform, "colorspace_in", CATTERY_MODEL_COLORSPACE)
        _set_colorspace(transform, "colorspace_out", selected)
    set_data_io(source_writer)
    for name in ("KyvenResultRead", "KyvenPatchRead"):
        read = node.node(name)
        if read is not None:
            set_data_io(read)
    nuke = _nuke()
    pair = project_rgb(nuke) if selected == "RGB" else None
    node.begin()
    try:
        entering = ocio_bridge(nuke, "KyvenWorkingToModelLinear", nuke.toNode("Source"))
        input_transform.setInput(0, entering)
        active = configure_ocio(entering, pair)
        inverse = []
        for kind in ("Result", "Patch"):
            transform = nuke.toNode(f"Kyven{kind}FromSRGB")
            switch = nuke.toNode(f"Kyven{kind}Switch")
            if transform is not None and switch is not None:
                bridge = ocio_bridge(nuke, f"Kyven{kind}ToWorking", transform)
                inverse.append(bridge)
                active = configure_ocio(bridge, pair, inverse=True) and active
                # A switch only uses input 1 when a cached result is attached.
                if switch.input(1) is not None:
                    switch.setInput(1, bridge)
        if not active:
            for bridge in (entering, *inverse):
                configure_ocio(bridge, None)
    finally:
        node.end()


def _ensure_input_order(node: Any) -> None:
    """Keep Source on the left connector and Mask on the right without swapping media."""

    old_source = node.input(0)
    old_mask = node.input(1)
    needs_migration = False
    node.begin()
    try:
        source = _nuke().toNode("Source")
        mask = _nuke().toNode("Mask")
        if source is not None and mask is not None:
            needs_migration = int(source["number"].value()) == 0
            source["number"].setValue(SOURCE_INPUT)
            mask["number"].setValue(MASK_INPUT)
    finally:
        node.end()
    if needs_migration:
        node.setInput(MASK_INPUT, old_mask)
        node.setInput(SOURCE_INPUT, old_source)


def _paths(node: Any, frame: int) -> tuple[Path, Path, Path, Path, Path, Path]:
    root = _cache_work_root(node) if _uses_artist_cache(node) else _cache_root(node)
    source_root = root / "source" if _uses_artist_cache(node) else root
    cache_io.mkdir(source_root)
    output = (
        Path(str(_inpaint_public_pattern(node)) % frame)
        if _uses_artist_cache(node)
        else root / f"inpaint_result.{frame:04d}.png"
    )
    return (
        source_root / f"inpaint_source.{frame:04d}.tif",
        root / f"inpaint_mask.{frame:04d}.tif",
        root / f"inpaint_model_mask.{frame:04d}.tif",
        output,
        root / f"inpaint_processed_mask.{frame:04d}.png",
        root / f"inpaint_patch.{frame:04d}.png",
    )


def _inpaint_public_pattern(node: Any) -> Path:
    root = _cache_root_path(node)
    name = _artist_cache_name(node)
    version = str(node["cache_version"].value()).strip()
    pattern = root / f"{name}_{version}.%04d.png"
    if root.is_dir():
        for legacy in root.glob("inpaint_result.*.png"):
            token = legacy.name.removeprefix("inpaint_result.")
            try:
                cache_io.run(legacy, replace_with_retry, legacy, root / f"{name}_{version}.{token}")
            except OSError:
                pass
    return pattern


def _load_inpaint_cache(node: Any, *, report_status: bool = True) -> bool:
    try:
        pattern = _inpaint_public_pattern(node)
    except RuntimeError as exc:
        if report_status:
            _set_status(str(node.fullName()), str(exc))
        return False
    frame_range = _sequence_frame_range(pattern)
    if frame_range is None:
        if report_status:
            _set_status(
                str(node.fullName()),
                f"No cached sequence at {_nuke_file_path(pattern)}",
            )
        return False
    first, last = frame_range
    work = _cache_work_root(node)
    _set_result(node, pattern, first, last)
    processed = work / "inpaint_processed_mask.%04d.png"
    patch = work / "inpaint_patch.%04d.png"
    if Path(str(processed) % first).is_file():
        _set_processed_mask(node, processed, first, last)
    if Path(str(patch) % first).is_file():
        _set_patch(node, patch, first, last)
    if report_status:
        _set_status(
            str(node.fullName()),
            f"Loaded {pattern.name}: frames {first}-{last}",
        )
        _refresh_node_output(node)
    return True


def _apply_inpaint_cache_fields(node_name: str) -> None:
    node = _nuke().toNode(node_name)
    if node is None:
        return
    if "kyven_busy" in node.knobs() and bool(node["kyven_busy"].value()):
        _set_status(node_name, "Cancel the active operation before changing cache.")
        return
    if "previous_cache_location" in node.knobs():
        node.removeKnob(node["previous_cache_location"])
    _disconnect_cached_matte(node)
    if "kyven_job_id" in node.knobs():
        node["kyven_job_id"].setValue("")
    if "kyven_live_frame" in node.knobs():
        node["kyven_live_frame"].setValue(-2147483647)
    _load_inpaint_cache(node)


def _payload(node: Any, source: Any, source_path: Path, mask_path: Path, model_mask_path: Path, output_path: Path, processed_mask_path: Path, patch_path: Path, mask_channel: str, *, model_id: str | None = None, frame: int | None = None) -> dict[str, Any]:
    frame = int(_nuke().frame()) if frame is None else frame
    knobs = node.knobs()

    def value(name: str, default: Any = None) -> Any:
        return _knob_setting_at(knobs[name], frame) if name in knobs else default

    return inpaint_payload(
        source=str(cache_io.resolve(source_path)), mask=str(cache_io.resolve(mask_path)), model_mask=str(cache_io.resolve(model_mask_path)), output=str(cache_io.resolve(output_path)), mask_output=str(cache_io.resolve(processed_mask_path)), patch_output=str(cache_io.resolve(patch_path)),
        model_index=int(node["model"].getValueAt(frame)), model_id=model_id, profile=str(value("profile")),
        image_width=int(source.width()), image_height=int(source.height()),
        crop_mode=str(value("crop_mode")), roi=tuple(_knob_value_at(node["processing_roi"], frame, dimensions=4)),
        context_padding=int(value("context_padding")), mask_grow=int(value("mask_grow")),
        edge_color_match=float(value("edge_color_match", 1.0)), edge_softness=float(value("edge_softness", 6.0)),
        mask_threshold=float(value("mask_threshold")),
        invert_mask=bool(value("invert_mask")), mask_channel=mask_channel, processing_size=0,
        preprocess_mask=bool(value("preprocess_mask")),
        quality_mode="refined" if value("quality_mode") == "Refined" else "standard",
        refinement_steps=int(value("refinement_steps", 15)),
        refinement_strength=float(value("refinement_strength", 1.0)),
        refinement_scales=int(value("refinement_scales", 3)),
    )


def _set_result(node: Any, path: Path, first: int | None = None, last: int | None = None) -> None:
    nuke = _nuke()
    node.begin()
    try:
        read = nuke.toNode("KyvenResultRead")
        if read is None:
            read = nuke.nodes.Read(name="KyvenResultRead", file=_nuke_file_path(path))
            nuke.toNode("KyvenResultSwitch").setInput(1, read)
        else:
            read["file"].setValue(_nuke_file_path(path))
        _configure_color_read(read)
        if first is not None and last is not None:
            for name, value in (("first", first), ("last", last), ("origfirst", first), ("origlast", last)):
                if name in read.knobs(): read[name].setValue(value)
        if "reload" in read.knobs(): read["reload"].execute()
        nuke.toNode("KyvenResultSwitch")["which"].setValue(1)
    finally:
        node.end()
    _ensure_inpaint_preview_graph(node)


def _set_processed_mask(node: Any, path: Path, first: int | None = None, last: int | None = None) -> None:
    nuke = _nuke(); node.begin()
    try:
        read = nuke.toNode("KyvenProcessedMaskRead")
        if read is None:
            read = nuke.nodes.Read(name="KyvenProcessedMaskRead", file=_nuke_file_path(path))
            nuke.toNode("KyvenProcessedMaskSwitch").setInput(1, read)
        else: read["file"].setValue(_nuke_file_path(path))
        set_data_io(read)
        if first is not None and last is not None:
            for name, value in (("first", first), ("last", last), ("origfirst", first), ("origlast", last)):
                if name in read.knobs(): read[name].setValue(value)
        if "reload" in read.knobs(): read["reload"].execute()
        nuke.toNode("KyvenProcessedMaskSwitch")["which"].setValue(1)
    finally: node.end()


def _set_patch(node: Any, path: Path, first: int | None = None, last: int | None = None) -> None:
    nuke = _nuke()
    node.begin()
    try:
        read = nuke.toNode("KyvenPatchRead")
        patch_switch = nuke.toNode("KyvenPatchSwitch")
        if patch_switch is None:
            return
        if read is None:
            read = nuke.nodes.Read(name="KyvenPatchRead", file=_nuke_file_path(path))
            patch_switch.setInput(1, read)
        else:
            read["file"].setValue(_nuke_file_path(path))
        _configure_color_read(read)
        if first is not None and last is not None:
            for name, value in (("first", first), ("last", last), ("origfirst", first), ("origlast", last)):
                if name in read.knobs():
                    read[name].setValue(value)
        if "reload" in read.knobs():
            read["reload"].execute()
        patch_switch["which"].setValue(1)
    finally:
        node.end()
    _ensure_inpaint_preview_graph(node)


def _ensure_inpaint_preview_graph(node: Any) -> None:
    """Build the live Nuke model mask and wire the public output modes."""

    nuke = _nuke()
    _ensure_input_order(node)
    generative_fill = "qwen_system_prompt" in node.knobs()
    if "output_mode" in node.knobs():
        previous = str(node["output_mode"].value())
        node["output_mode"].setValues(list(INPAINT_OUTPUT_MODES))
        previous = ({} if generative_fill else {
            "Result": "Result + Mask Alpha",
            "Result + Source Alpha": "Result + Mask Alpha",
            "Patch": "Generated Patch",
            "Model Mask Preview": "Result + Mask Alpha",
            "Processed Mask": "Result + Mask Alpha",
            "Blend Mask": "Result + Mask Alpha",
        }).get(previous, previous)
        if previous in INPAINT_OUTPUT_MODES:
            node["output_mode"].setValue(INPAINT_OUTPUT_MODES.index(previous))
    node.begin()
    try:
        channel_switch = nuke.toNode("KyvenInpaintMaskChannel")
        from kyven_nuke.mask_input import force_alpha_mask
        force_alpha_mask(node, channel_switch)
        output_switch = nuke.toNode("KyvenOutputSwitch")
        difference = nuke.toNode("KyvenDifference")
        source = nuke.toNode("Source")
        mask = nuke.toNode("Mask")
        if source is not None:
            source.setXpos(-120)
        if mask is not None:
            mask.setXpos(120)
        input_to_srgb = nuke.toNode("KyvenInputToSRGB")
        if input_to_srgb is None:
            input_to_srgb = nuke.nodes.Colorspace(name="KyvenInputToSRGB")
        input_to_srgb.setInput(0, source)
        # Cattery leaves colorspace_in untouched. Nuke then supplies its
        # configuration-aware native Linear/working default. Explicitly
        # assigning the display label "Linear" is invalid in some OCIO configs.
        _set_colorspace(input_to_srgb, "colorspace_out", CATTERY_MODEL_COLORSPACE)
        if "knobChanged" in input_to_srgb.knobs():
            input_to_srgb["knobChanged"].setValue(_COLOR_CALLBACK)
        selected_colorspace = native_input_space(nuke, input_to_srgb)
        result_switch = nuke.toNode("KyvenResultSwitch")
        result_opaque = nuke.toNode("KyvenResultOpaque")
        if result_opaque is None:
            result_opaque = nuke.nodes.Shuffle(name="KyvenResultOpaque")
        result_opaque.setInput(0, result_switch)
        if "alpha" in result_opaque.knobs():
            result_opaque["alpha"].setValue("white")
        patch_switch = nuke.toNode("KyvenPatchSwitch")
        if patch_switch is None:
            patch_switch = nuke.nodes.Switch(name="KyvenPatchSwitch")
            patch_switch.setInput(0, source)
        result_from_srgb = nuke.toNode("KyvenResultFromSRGB")
        if result_from_srgb is None:
            result_from_srgb = nuke.nodes.Colorspace(name="KyvenResultFromSRGB")
        _set_colorspace(result_from_srgb, "colorspace_in", CATTERY_MODEL_COLORSPACE)
        _set_colorspace(result_from_srgb, "colorspace_out", selected_colorspace)
        result_read = node.node("KyvenResultRead")
        if result_read is not None:
            set_data_io(result_read)
            result_from_srgb.setInput(0, result_read)
            result_switch.setInput(1, result_from_srgb)
        patch_from_srgb = nuke.toNode("KyvenPatchFromSRGB")
        if patch_from_srgb is None:
            patch_from_srgb = nuke.nodes.Colorspace(name="KyvenPatchFromSRGB")
        _set_colorspace(patch_from_srgb, "colorspace_in", CATTERY_MODEL_COLORSPACE)
        _set_colorspace(patch_from_srgb, "colorspace_out", selected_colorspace)
        patch_read = node.node("KyvenPatchRead")
        if patch_read is not None:
            set_data_io(patch_read)
            patch_from_srgb.setInput(0, patch_read)
            patch_switch.setInput(1, patch_from_srgb)
        threshold = nuke.toNode("KyvenModelMaskThreshold")
        if threshold is None:
            threshold = nuke.nodes.Expression(name="KyvenModelMaskThreshold")
        threshold.setInput(0, channel_switch)
        for index, channel in enumerate(("r", "g", "b", "a")):
            expression = (
                "parent.preprocess_mask ? "
                f"(parent.mask_threshold <= 0 ? "
                f"((parent.invert_mask ? 1-{channel} : {channel}) > 0) : "
                f"((parent.invert_mask ? 1-{channel} : {channel}) >= parent.mask_threshold)) "
                f": ({channel} >= 0.5)"
            )
            knob_name = f"expr{index}"
            if knob_name in threshold.knobs():
                threshold[knob_name].setValue(expression)
        model_mask = nuke.toNode("KyvenModelMaskGrow")
        if model_mask is None:
            model_mask = nuke.nodes.FilterErode(name="KyvenModelMaskGrow")
        model_mask.setInput(0, threshold)
        if "channels" in model_mask.knobs():
            model_mask["channels"].setValue("rgba")
        model_mask["size"].setExpression(
            "parent.preprocess_mask ? -parent.mask_grow : 0"
        )
        effective_mask = nuke.toNode("KyvenEffectiveMask")
        if effective_mask is None:
            effective_mask = nuke.nodes.Switch(name="KyvenEffectiveMask")
        effective_mask.setInput(0, channel_switch)
        effective_mask.setInput(1, model_mask)
        effective_mask["which"].setExpression("parent.preprocess_mask")
        processed_mask = nuke.toNode("KyvenProcessedMaskSwitch")
        if processed_mask is None:
            processed_mask = nuke.nodes.Switch(name="KyvenProcessedMaskSwitch")
        processed_mask.setInput(0, effective_mask)
        patch_mask_alpha = nuke.toNode("KyvenPatchMaskAlpha")
        if patch_mask_alpha is None:
            patch_mask_alpha = nuke.nodes.Copy(name="KyvenPatchMaskAlpha")
        patch_mask_alpha.setInput(0, patch_switch)
        patch_mask_alpha.setInput(1, processed_mask)
        patch_mask_alpha["from0"].setValue("rgba.red")
        patch_mask_alpha["to0"].setValue("rgba.alpha")
        patch_premult = nuke.toNode("KyvenPatchPremult")
        if patch_premult is None:
            patch_premult = nuke.nodes.Premult(name="KyvenPatchPremult")
        patch_premult.setInput(0, patch_mask_alpha)
        result_composite = nuke.toNode("KyvenResultComposite")
        if result_composite is None:
            result_composite = nuke.nodes.Merge2(name="KyvenResultComposite", operation="over")
        _wire_patch_over_source(result_composite, patch_premult, source)
        generated_patch = nuke.toNode("KyvenGeneratedPatch")
        if generated_patch is None:
            generated_patch = nuke.nodes.Copy(name="KyvenGeneratedPatch")
        # Match a native CopyCat/LaMa node: keep the live Nuke Source RGB and
        # introduce returned RGB only through the effective mask.  Reading a
        # full rectangular PNG/TIFF round-trip as the public patch can reveal
        # its transfer-function/quantization difference as an ROI-shaped box.
        _wire_generated_patch(generated_patch, result_composite, effective_mask)
        generated_patch["from0"].setValue("rgba.red")
        generated_patch["to0"].setValue("rgba.alpha")
        result_opaque.setInput(0, result_composite)
        result_mask_alpha = nuke.toNode("KyvenResultSourceAlpha")
        if result_mask_alpha is None:
            result_mask_alpha = nuke.nodes.Copy(name="KyvenResultSourceAlpha")
        result_mask_alpha.setInput(0, result_opaque)
        # Public alpha comes directly from Nuke's data graph. It never travels
        # through an RGB file, so ACES cannot turn 1.0 into 0.61311.
        result_mask_alpha.setInput(1, effective_mask)
        result_mask_alpha["from0"].setValue("rgba.red")
        result_mask_alpha["to0"].setValue("rgba.alpha")
        result_premult = nuke.toNode("KyvenResultPremult")
        if result_premult is None:
            result_premult = nuke.nodes.Premult(name="KyvenResultPremult")
        result_premult.setInput(0, result_mask_alpha)
        writer = nuke.toNode("KyvenInpaintModelMaskWrite")
        if writer is None:
            writer = nuke.nodes.Write(name="KyvenInpaintModelMaskWrite")
            writer["file_type"].setValue("tiff")
            writer["channels"].setValue("rgb")
        set_data_io(writer)
        writer.setInput(0, model_mask)
        processed_mask_read = nuke.toNode("KyvenProcessedMaskRead")
        if processed_mask_read is not None:
            set_data_io(processed_mask_read)
        source_writer = nuke.toNode("KyvenInpaintSourceWrite")
        if source_writer is not None:
            set_data_io(source_writer)
            combined = nuke.toNode("KyvenInpaintCombined")
            if combined is not None:
                combined.setInput(0, input_to_srgb)
        for read_name in ("KyvenResultRead", "KyvenPatchRead"):
            read = nuke.toNode(read_name)
            if read is not None:
                set_data_io(read)
        if difference is not None:
            difference.setInput(0, result_composite)
            difference.setInput(1, source)
        if output_switch is not None:
            output_switch.setInput(0, result_opaque)
            output_switch.setInput(1, result_mask_alpha)
            output_switch.setInput(2, result_premult)
            output_switch.setInput(3, generated_patch)
            output_switch.setInput(4, difference)
            output_switch.setInput(5, source)
            output_switch.setInput(6, model_mask)
            if "preview_model_mask" in node.knobs():
                selector = "parent.preview_model_mask ? 6 : parent.output_mode"
            else:
                selector = "parent.output_mode"
            output_switch["which"].setExpression(selector)
    finally:
        node.end()
    if generative_fill:
        from kyven_nuke.generative_fill_node import _ensure_fill_graph
        _ensure_fill_graph(node)
    else:
        _configure_color_io(node)


def _apply(
    node_name: str,
    job: dict[str, Any],
    output: Path,
    processed_mask: Path,
    patch: Path,
    display_name: str = "Inpaint",
    expected_job_id: str | None = None,
) -> None:
    node = _operation_node(node_name)
    if node is None: return
    if expected_job_id is not None and str(node["kyven_job_id"].value()) != expected_job_id:
        return
    _set_busy(node_name, False)
    if job["status"] != "succeeded":
        _set_status(node_name, f"{display_name} failed: {_job_error_text(job)}")
        return
    if not (_uses_artist_cache(node) and _load_inpaint_cache(node, report_status=False)):
        _set_result(node, output)
        _set_processed_mask(node, processed_mask)
        _set_patch(node, patch)
    metadata = (job.get("result") or {}).get("metadata", {})
    if (metadata.get("auto_translated") and "prompt" in node.knobs()
            and str(node["prompt"].value()) == metadata.get("original_prompt")):
        node["improved_prompt"].setValue(metadata["effective_prompt"])
    roi = metadata.get("processing_roi")
    suffix = f" | crop {roi['width']}x{roi['height']}" if roi else ""
    working = metadata.get("working_size")
    if working:
        suffix += f" | working {working[0]}x{working[1]}"
    if metadata.get("focused_addition"):
        suffix += " | small addition crop"
    if metadata.get("oom_retried"):
        suffix += " | reduced after RAM/VRAM limit"
    if metadata.get("detail_fallback"):
        suffix += " | draft used"
    if metadata.get("blend_margin"):
        suffix += f" | blend margin +{metadata['blend_margin']}px"
    if metadata.get("auto_translated"):
        suffix += " | translated to English"
    if metadata.get("translation_failed"):
        suffix += " | original prompt used"
    if metadata.get("cache_hit"):
        suffix += " | cache hit"
    matching = metadata.get("color_matching", {})
    if matching.get("mode") != "off" and matching.get("strength", 0) > 0 and not matching.get("applied"):
        suffix += " | Color Match skipped: insufficient reliable context"
    suffix += _job_timing_text(job)
    _set_status(node_name, f"{display_name} complete{suffix}")
    _refresh_node_output(node)


def full_frame_selected(node: Any) -> bool:
    return "fill_edit_area" in node.knobs() and node["fill_edit_area"].value() == "Full Frame"


def inputs_connected(node: Any) -> bool:
    return node.input(SOURCE_INPUT) is not None and (full_frame_selected(node) or node.input(MASK_INPUT) is not None)


def _prepare_input_export_graph(node: Any) -> None:
    if _inside(node, "KyvenInpaintModelMaskWrite") is None:
        _ensure_inpaint_preview_graph(node)
    elif "qwen_system_prompt" in node.knobs() and (
        node.node("KyvenFillOutputBounds") is None or node.node("KyvenFillModelMaskFormat") is None
        or "fill_mage_detail_strength" not in node.knobs()
        or node.knob("fill_expand_sampling") is None
        or node.knob("flux_background_guide") is None
        or node.knob("mage_focus_small_additions") is None
        or node.node("KyvenFillInputArea") is None
        or node["mask_section"].visible()
    ):
        from kyven_nuke.generative_fill_node import _ensure_fill_graph
        _ensure_fill_graph(node)
    _configure_color_io(node)


@contextmanager
def _writable_fill_outputs(nuke, payload):
    """Keep the previous patch visible during inference and unlock it for publication."""
    if os.name != "nt" or not payload.get("fill"):
        yield lambda job: None
        return

    def main_thread(function, *args):
        if nuke.GUI and threading.current_thread() is not threading.main_thread():
            return nuke.executeInMainThreadWithResult(function, args=args)
        return function(*args)

    saved = []
    targets = [Path(payload[key]) for key in ("output", "mask_output", "patch_output") if payload.get(key)]
    if payload.get("patch_output"):
        targets.append(Path(payload["patch_output"]).with_suffix(".lab.png"))

    def release():
        for path in targets:
            cache_reads.release(nuke, path, saved)

    def restore():
        if saved:
            main_thread(cache_reads.restore, saved)
            saved.clear()

    writable = False

    def update(job):
        nonlocal writable
        if job["status"] != "running":
            return
        # A cache lookup can restore an archived revision. After a miss the
        # server won't replace any files until the final processing stage.
        progress = float(job.get("progress") or 0)
        publishing = 0 < progress < 0.12 or progress >= 0.9
        if publishing != writable:
            writable = publishing
            if publishing:
                main_thread(release)
            else:
                restore()

    try:
        yield update
    finally:
        restore()


def process_current_frame_for_node(
    node: Any,
    live: bool = False,
    payload_builder: Any = _payload,
    submit_method: str = "submit_inpaint",
    display_name: str = "Inpaint",
) -> None:
    nuke = _nuke()
    node_name = str(node.fullName())
    _ensure_input_order(node)
    source = node.input(SOURCE_INPUT)
    if not inputs_connected(node):
        needed = "Source" if full_frame_selected(node) else "Source and Mask"
        _set_status(node_name, f"Connect {needed} before processing.")
        if not live:
            nuke.message(f"Kyven {display_name} needs {needed}.")
        return
    _prepare_input_export_graph(node)
    frame = int(nuke.frame())
    source_path, mask_path, model_mask_path, output_path, processed_mask_path, patch_path = _paths(node, frame)
    cache_io.mkdir(source_path.parent)
    source_writer = _inside(node, "KyvenInpaintSourceWrite")
    model_mask_writer = _inside(node, "KyvenInpaintModelMaskWrite")
    combined = _inside(node, "KyvenInpaintCombined") is not None
    mask_writer = None if combined else _inside(node, "KyvenInpaintMaskWrite")
    source_writer["file"].setValue(_nuke_file_path(source_path))
    model_mask_writer["file"].setValue(_nuke_file_path(model_mask_path))
    if combined:
        mask_path = source_path
    else:
        mask_writer["file"].setValue(_nuke_file_path(mask_path))
    if not _begin_node_operation(node):
        if not live:
            _set_status(node_name, f"{display_name} is already processing this node.")
        return
    if not live:
        _disable_live_for_manual_process(node)
    with _export_cancel_lock:
        _export_cancellations.discard(node_name)
    _set_status(node.fullName(), f"Exporting {display_name.lower()} inputs...")
    show_progress = not live
    if show_progress:
        _start_progress(node_name, f"Kyven {display_name}", f"Exporting frame {frame}")
    try:
        current_input(nuke, node, source_writer, frame)
        if _export_cancelled(node_name):
            _set_status(node_name, f"{display_name} export cancelled after Source.")
            if show_progress:
                _finish_progress(node_name)
            _set_busy(node_name, False)
            return
        if not full_frame_selected(node):
            current_input(nuke, node, model_mask_writer, frame)
        if _export_cancelled(node_name):
            _set_status(node_name, f"{display_name} export cancelled after Model Mask.")
            if show_progress:
                _finish_progress(node_name)
            _set_busy(node_name, False)
            return
        if mask_writer is not None and not full_frame_selected(node):
            current_input(nuke, node, mask_writer, frame)
    except Exception as exc:  # noqa: BLE001
        if show_progress:
            _finish_progress(node_name)
            nuke.message(f"{display_name} export failed: {exc}")
        else:
            _set_status(node_name, f"Live inpaint export failed: {exc}")
        _set_busy(node_name, False)
        return
    try:
        payload = payload_builder(node, source, source_path, mask_path, model_mask_path, output_path, processed_mask_path, patch_path, "alpha" if combined else "luminance")
    except Exception as exc:  # noqa: BLE001 - restore UI when host settings cannot be exported
        if show_progress:
            _finish_progress(node_name)
        _set_busy(node_name, False)
        _set_status(node_name, f"Could not prepare {display_name.lower()} settings: {exc}")
        return
    def work() -> None:
        try:
            client = ensure_server(progress_callback=_server_progress(node_name)); job_id = getattr(client, submit_method)(payload)
            _nuke().executeInMainThread(_set_node_job_id, args=(node_name, job_id))
            started = time.monotonic()
            last_contact = time.monotonic()
            with _writable_fill_outputs(nuke, payload) as update_reads:
                while True:
                    try:
                        job = client.job(job_id)
                        last_contact = time.monotonic()
                    except NukeKyvenClientError:
                        if time.monotonic() - last_contact > 120.0:
                            raise
                        if show_progress:
                            _nuke().executeInMainThread(
                                _update_progress,
                                args=(node_name, 0, "Server busy; reconnecting..."),
                            )
                        time.sleep(0.5)
                        continue
                    if job["status"] in ("succeeded", "failed", "cancelled"): break
                    update_reads(job)
                    if submit_method != "submit_generative_fill" and time.monotonic() - started > 1800.0:
                        raise RuntimeError(f"Timed out waiting for {display_name.lower()}.")
                    progress = float(job.get("progress") or 0.0)
                    message = str(job.get("progress_message") or "Inpainting")
                    if show_progress:
                        _nuke().executeInMainThread(_update_progress, args=(node_name, int(progress * 100), message))
                        cancelled = _nuke().executeInMainThreadWithResult(
                            _progress_cancelled,
                            args=(node_name,),
                        )
                        if cancelled:
                            client.cancel(job_id)
                    time.sleep(0.15)
            _nuke().executeInMainThread(
                _apply,
                args=(node_name, job, output_path, processed_mask_path, patch_path, display_name, job_id),
            )
        except Exception as exc:  # noqa: BLE001
            _nuke().executeInMainThread(_set_busy, args=(node_name, False))
            _nuke().executeInMainThread(_set_status, args=(node_name, f"{display_name} failed: {exc}"))
        finally:
            if show_progress:
                _nuke().executeInMainThread(_finish_progress, args=(node_name,))
    threading.Thread(target=work, name=f"kyven-{display_name.lower().replace(' ', '-')}", daemon=True).start()


def process_current_frame(node: Any | None = None, live: bool = False) -> None:
    process_current_frame_for_node(node or _nuke().thisNode(), live=live)


def process_frame_range_for_node(
    node: Any,
    payload_builder: Any = _payload,
    submit_method: str = "submit_inpaint",
    display_name: str = "Inpaint",
) -> None:
    nuke = _nuke(); _ensure_input_order(node); source = node.input(SOURCE_INPUT)
    node_name = str(node.fullName())
    if not inputs_connected(node):
        nuke.message("Connect Source first." if full_frame_selected(node) else "Connect Source and Mask first.")
        return
    first, last = frame_range.resolve(nuke, node)
    if last < first: nuke.message("Range Last must be equal to or greater than Range First."); return
    _prepare_input_export_graph(node)
    root = _cache_work_root(node) if _uses_artist_cache(node) else _cache_root(node)
    source_root = root / "source" if _uses_artist_cache(node) else root
    cache_io.mkdir(source_root)
    source_pattern = source_root / "inpaint_source.%04d.tif"
    mask_pattern = root / "inpaint_mask.%04d.tif"
    model_mask_pattern = root / "inpaint_model_mask.%04d.tif"
    output_pattern = (
        _inpaint_public_pattern(node)
        if _uses_artist_cache(node)
        else root / "inpaint_result.%04d.png"
    )
    processed_mask_pattern = root / "inpaint_processed_mask.%04d.png"
    patch_pattern = root / "inpaint_patch.%04d.png"
    source_writer = _inside(node, "KyvenInpaintSourceWrite")
    model_mask_writer = _inside(node, "KyvenInpaintModelMaskWrite")
    combined = _inside(node, "KyvenInpaintCombined") is not None
    mask_writer = None if combined else _inside(node, "KyvenInpaintMaskWrite")
    source_writer["file"].setValue(_nuke_file_path(source_pattern))
    model_mask_writer["file"].setValue(_nuke_file_path(model_mask_pattern))
    if combined:
        mask_pattern = source_pattern
    else:
        mask_writer["file"].setValue(_nuke_file_path(mask_pattern))
    if not _begin_node_operation(node):
        _set_status(node_name, f"{display_name} is already processing this node.")
        return
    _disable_live_for_manual_process(node)
    with _export_cancel_lock:
        _export_cancellations.discard(node_name)
    _start_progress(node_name, f"Kyven {display_name}", f"Exporting frames {first}-{last}")
    try:
        if not prepare_range(nuke, node, first, last, cancelled=lambda: _export_cancelled(node_name)):
            _finish_progress(node_name)
            _set_busy(node_name, False)
            return

        total = last - first + 1
        for index, frame in enumerate(range(first, last + 1), start=1):
            if _export_cancelled(node_name):
                _finish_progress(node_name); _set_busy(node_name, False); _set_status(node_name, f"Inpaint range cancelled before frame {frame}."); return
            _update_progress(node_name, round((index - 1) / total * 20), f"Exporting Source {frame} ({index}/{total})")
            use_input(nuke, node, source_writer, frame)
            if _export_cancelled(node_name):
                _finish_progress(node_name); _set_busy(node_name, False); _set_status(node_name, f"Inpaint range cancelled after Source {frame}."); return
            if not full_frame_selected(node):
                use_input(nuke, node, model_mask_writer, frame)
            if mask_writer is not None and not full_frame_selected(node):
                use_input(nuke, node, mask_writer, frame)
    except Exception as exc:  # noqa: BLE001
        _finish_progress(node_name); _set_busy(node_name, False); nuke.message(f"Inpaint export failed: {exc}"); return
    required_patterns = [("Source", source_pattern)]
    if not full_frame_selected(node):
        required_patterns.append(("Model Mask", model_mask_pattern))
    if mask_writer is not None and not full_frame_selected(node):
        required_patterns.append(("Mask", mask_pattern))
    for kind, pattern in required_patterns:
        missing = _missing_sequence_frames(pattern, first, last)
        if missing:
            _finish_progress(node_name); _set_busy(node_name, False); _set_status(node_name, f"Missing exported inpaint {kind} at frame {missing[0]}."); return

    payloads = []
    try:
        for frame in range(first, last + 1):
            payloads.append(payload_builder(
                node, source, Path(str(source_pattern) % frame), Path(str(mask_pattern) % frame),
                Path(str(model_mask_pattern) % frame), Path(str(output_pattern) % frame),
                Path(str(processed_mask_pattern) % frame), Path(str(patch_pattern) % frame),
                "alpha" if combined else "luminance", frame=frame,
            ))
    except Exception as exc:  # noqa: BLE001
        _finish_progress(node_name)
        _set_busy(node_name, False)
        _set_status(node_name, f"{display_name} settings failed at frame {frame}: {exc}")
        return

    def work() -> None:
        try:
            client = ensure_server(progress_callback=_server_progress(node_name)); total = len(payloads)
            for index, payload in enumerate(payloads, start=1):
                cancelled = _nuke().executeInMainThreadWithResult(
                    _progress_cancelled,
                    args=(node_name,),
                )
                if cancelled:
                    break
                job_id = getattr(client, submit_method)(payload)
                _nuke().executeInMainThread(_set_node_job_id, args=(node_name, job_id))
                with _writable_fill_outputs(nuke, payload) as update_reads:
                    job = client.wait(
                        job_id,
                        progress_callback=update_reads,
                        timeout_seconds=None if submit_method == "submit_generative_fill" else 600.0,
                        cancel_requested=lambda: _nuke().executeInMainThreadWithResult(
                            _progress_cancelled,
                            args=(node_name,),
                        ),
                    )
                if job["status"] == "cancelled":
                    _nuke().executeInMainThread(
                        _set_status,
                        args=(node_name, f"{display_name} range cancelled at frame {first + index - 1}."),
                    )
                    return
                if job["status"] != "succeeded":
                    error = job.get("error") or {}; raise RuntimeError(error.get("message", job["status"]))
                _nuke().executeInMainThread(_update_progress, args=(node_name, int(index * 100 / total), f"{display_name} frame {first + index - 1} ({index}/{total})"))
            cancelled = _nuke().executeInMainThreadWithResult(
                _progress_cancelled,
                args=(node_name,),
            )
            if not cancelled:
                _nuke().executeInMainThread(
                    _apply_range,
                    args=(node_name, output_pattern, processed_mask_pattern, patch_pattern, first, last, job_id, display_name),
                )
        except Exception as exc:  # noqa: BLE001
            _nuke().executeInMainThread(_set_status, args=(node_name, f"{display_name} range failed: {exc}"))
        finally:
            _nuke().executeInMainThread(_finish_progress, args=(node_name,))
            _nuke().executeInMainThread(_set_busy, args=(node_name, False))
    threading.Thread(target=work, name=f"kyven-{display_name.lower().replace(' ', '-')}-range", daemon=True).start()


def _set_node_job_id(node_name: str, job_id: str) -> None:
    node = _operation_node(node_name)
    if node is not None:
        node["kyven_job_id"].setValue(job_id)


def _apply_range(
    node_name: str,
    output: Path,
    processed_mask: Path,
    patch: Path,
    first: int,
    last: int,
    expected_job_id: str,
    display_name: str,
) -> None:
    node = _operation_node(node_name)
    if node is None or str(node["kyven_job_id"].value()) != expected_job_id:
        return
    _set_result(node, output, first, last)
    _set_processed_mask(node, processed_mask, first, last)
    _set_patch(node, patch, first, last)
    _set_status(node_name, f"{display_name} range ready: {first}-{last}")
    _refresh_node_output(node)


def process_frame_range() -> None:
    process_frame_range_for_node(_nuke().thisNode())


def cancel_current_job() -> None:
    nuke = _nuke(); node = nuke.thisNode(); node_name = str(node.fullName())
    with _export_cancel_lock:
        _export_cancellations.add(node_name)
    try:
        nuke.cancel()
    except Exception:  # noqa: BLE001, S110 - there may be no active Nuke render
        pass
    job_id = str(node["kyven_job_id"].value())
    if job_id:
        threading.Thread(target=lambda: ensure_server().cancel(job_id), daemon=True).start()
    else:
        _set_status(node_name, "Cancellation requested.")


def create_read_from_current_result() -> None:
    """Create a root-level Read matching the cached result frame or sequence."""

    nuke = _nuke()
    node = nuke.thisNode()
    node.begin()
    try:
        cached = nuke.toNode("KyvenResultRead")
        switch = nuke.toNode("KyvenResultSwitch")
        if cached is None or switch is None or int(switch["which"].value()) != 1:
            nuke.message("Process a frame or frame range first; this node has no cached result yet.")
            return
        file_path = str(cached["file"].value())
        frame_values = {
            name: int(cached[name].value())
            for name in ("first", "last", "origfirst", "origlast")
            if name in cached.knobs()
        }
    finally:
        node.end()

    read = nuke.nodes.Read(file=file_path)
    for name, value in frame_values.items():
        if name in read.knobs():
            read[name].setValue(value)
    read["label"].setValue("Kyven cached result")
    read.setXpos(node.xpos() + 140)
    read.setYpos(node.ypos() + 120)
    set_data_io(read)
    selected = _input_colorspace(node)
    native = nuke.nodes.Colorspace(name="KyvenDetachedDecodeSRGB", inputs=[read],
                                  colorspace_in="sRGB", colorspace_out=selected)
    bridge = nuke.nodes.OCIOColorSpace(name="KyvenDetachedSRGBToWorking", inputs=[native],
                                      disable=True)
    native.setXYpos(read.xpos(), read.ypos() + 70)
    bridge.setXYpos(read.xpos(), native.ypos() + 55)
    configure_ocio(bridge, project_rgb(nuke) if selected == "RGB" else None, inverse=True)
    bridge.setSelected(True)
    _set_status(node.fullName(), f"Created color-managed Read: {read.name()}")


def delete_this_node_cache() -> None:
    from kyven_nuke.node import delete_node_cache

    delete_node_cache()


def reset_roi_to_input() -> None:
    node = _nuke().thisNode(); _ensure_input_order(node); source = node.input(SOURCE_INPUT)
    if source is not None: node["processing_roi"].setValue([0, 0, float(source.width()), float(source.height())])


def knob_changed() -> None:
    nuke = _nuke(); node = nuke.thisNode(); knob_name = nuke.thisKnob().name()
    from kyven_nuke.input_cache import scope_changed
    if scope_changed(node, knob_name):
        return
    if knob_name in {"cache_root", "inpaint_name", "cache_version"}:
        _defer_ui_action(_apply_inpaint_cache_fields, str(node.fullName()))
        return
    if knob_name in {"inputChange", "processing_roi", "crop_mode"}:
        _clamp_bbox_knob(node, "processing_roi", SOURCE_INPUT)
    if knob_name in {
        "output_mode",
        "mask_channel",
        "preprocess_mask",
        "preview_model_mask",
        "invert_mask",
        "mask_threshold",
        "mask_grow",
    } and _inside(node, "KyvenInpaintModelMaskWrite") is None:
        _ensure_inpaint_preview_graph(node)
    if knob_name == "in_colorspace":
        _configure_color_io(node)
    if knob_name in {
        "inputChange",
        "mask_channel",
        "preprocess_mask",
        "invert_mask",
        "mask_threshold",
        "mask_grow",
        "crop_mode",
        "processing_roi",
    }:
        processed_mask = _inside(node, "KyvenProcessedMaskSwitch")
        if processed_mask is not None:
            processed_mask["which"].setValue(0)
    node["processing_roi"].setVisible(str(node["crop_mode"].value()) == "manual")
    node["context_padding"].setVisible(str(node["crop_mode"].value()) == "auto")
    big_lama = int(node["model"].getValue()) == 1
    if knob_name == "model" and not big_lama and "quality_mode" in node.knobs():
        node["quality_mode"].setValue(0)
    refined = (
        big_lama
        and "quality_mode" in node.knobs()
        and int(node["quality_mode"].getValue()) == 1
    )
    if "quality_mode" in node.knobs():
        node["quality_mode"].setVisible(big_lama)
    for name in ("refinement_steps", "refinement_strength", "refinement_scales", "refinement_help"):
        if name in node.knobs():
            node[name].setVisible(refined)
    if knob_name == "model":
        if int(node["model"].getValue()) == 0:
            node["model_help"].setValue("Fast: fixed 512 x 512 model input, CPU-friendly and best for Live. Use a tight Auto ROI for more detail.")
        else:
            node["model_help"].setValue("Quality: native ROI resolution. Choose Refined for slow multi-scale feature optimization on the same Big-LaMa model.")
    preprocess = bool(node["preprocess_mask"].value()) if "preprocess_mask" in node.knobs() else True
    for name in ("invert_mask", "mask_threshold", "mask_grow"):
        if name in node.knobs():
            node[name].setVisible(preprocess)
    from kyven_nuke.live import affects_live_result, request_live_update
    if affects_live_result(knob_name, "inpaint"):
        node["kyven_live_frame"].setValue(-2147483647)
        request_live_update(node)


def refresh_models() -> None:
    nuke = _nuke()
    node = nuke.thisNode()
    node_name = node.fullName()

    def refresh() -> None:
        try:
            models = [model for model in ensure_server().models() if model.get("task") == "inpaint"]
            labels = []
            for model in models:
                suffix = "installed" if model["installed"] else "not installed"
                if model["compatible"] is False:
                    suffix += ", VRAM warning"
                labels.append(f"{model['display_name']} [{suffix}]")
            nuke.executeInMainThread(_apply_model_labels, args=(node_name, labels))
        except Exception as exc:  # noqa: BLE001
            nuke.executeInMainThread(_set_status, args=(node_name, f"Model refresh failed: {exc}"))

    threading.Thread(target=refresh, name="kyven-inpaint-models", daemon=True).start()


def _apply_model_labels(node_name: str, labels: list[str]) -> None:
    node = _nuke().toNode(node_name)
    if node is not None and labels:
        previous = int(node["model"].getValue())
        node["model"].setValues(labels)
        node["model"].setValue(min(previous, len(labels) - 1))
        node["kyven_status"].setValue("Inpaint model list refreshed.")


def _ensure_input_color_control(node: Any) -> None:
    nuke = _nuke()
    if "in_colorspace" not in node.knobs():
        colorspace = nuke.Link_Knob("in_colorspace", "Input Colorspace")
        colorspace.setTooltip("Linear follows the project's working space, including ACES. "
                              "Choose sRGB, Rec.709 or another encoding to override it.")
        _add_knob(nuke, node, colorspace)
    try:
        # Use the actual Link_Knob, not its resolved target Enumeration_Knob.
        node.knobs()["in_colorspace"].makeLink("KyvenInputToSRGB", "colorspace_in")
    except (RuntimeError, ValueError):
        # New groups add the public knob before their internal graph exists.
        # The second call after graph construction completes the link.
        pass
    if "input_color_space" in node.knobs():
        node.removeKnob(node["input_color_space"])
    _configure_color_io(node)


def _ensure_inpaint_mask_sliders(node: Any) -> None:
    """Use full-width sliders for all continuous input-mask controls."""

    nuke = _nuke()
    if "mask_channel" in node.knobs():
        node["mask_channel"].setVisible(False)
    if "preprocess_mask" not in node.knobs():
        enabled = nuke.Boolean_Knob("preprocess_mask", "Preprocess Input Mask")
        enabled.setValue(True)
        _add_knob(nuke, node, enabled)
    if "preview_model_mask" not in node.knobs():
        preview_model = nuke.Boolean_Knob("preview_model_mask", "Preview Model Mask")
        preview_model.setValue(False)
        _add_knob(nuke, node, preview_model, start_line=False)
    for obsolete in ("preview_blend_mask", "preview_processed_mask", "blend_grow", "mask_feather"):
        if obsolete in node.knobs():
            node[obsolete].setVisible(False)
            if obsolete.startswith("preview_"):
                node[obsolete].setValue(False)
    _place_knob_after(node, "preprocess_mask", "mask_section")
    _place_knob_after(node, "preview_model_mask", "preprocess_mask")
    node["preview_model_mask"].clearFlag(nuke.STARTLINE)
    _ensure_double_slider(node, "mask_threshold", "Threshold", 0, 1, 0)
    _ensure_double_slider(node, "mask_grow", "Model Mask Grow (px)", -128, 128, 0)
    _ensure_double_slider(node, "edge_color_match", "Edge Color Match", 0, 1, 0)
    _ensure_double_slider(node, "edge_softness", "Result Edge Softness (px)", 0, 32, 0)
    _place_knob_after(node, "edge_softness", "edge_color_match")
    preprocess = bool(node["preprocess_mask"].value())
    for name in ("invert_mask", "mask_threshold", "mask_grow"):
        if name in node.knobs():
            node[name].setVisible(preprocess)


def _ensure_refinement_controls(node: Any) -> None:
    """Add the optional Big-LaMa feature-refinement controls to new and upgraded nodes."""

    nuke = _nuke()
    if "quality_mode" not in node.knobs():
        quality = nuke.Enumeration_Knob("quality_mode", "Quality Mode", ["Standard", "Refined"])
        _add_knob(nuke, node, quality)
    if "refinement_steps" not in node.knobs():
        steps = nuke.Int_Knob("refinement_steps", "Refinement Steps")
        steps.setRange(1, 30)
        steps.setValue(15)
        _add_knob(nuke, node, steps)
    if "refinement_strength" not in node.knobs():
        _ensure_double_slider(node, "refinement_strength", "Refinement Strength", 0.1, 2.0, 1.0)
    if "refinement_scales" not in node.knobs():
        scales = nuke.Int_Knob("refinement_scales", "Refinement Scales")
        scales.setRange(2, 4)
        scales.setValue(3)
        _add_knob(nuke, node, scales)
    if "refinement_help" not in node.knobs():
        _add_knob(
            nuke,
            node,
            nuke.Text_Knob(
                "refinement_help",
                "",
                "Refined reuses Big-LaMa and optimizes features from coarse to native ROI detail. It is much slower; use a tight Auto ROI. No extra model is downloaded.",
            ),
        )
    previous = "model_help"
    for name in (
        "quality_mode",
        "refinement_steps",
        "refinement_strength",
        "refinement_scales",
        "refinement_help",
    ):
        _place_knob_after(node, name, previous)
        previous = name
    big_lama = int(node["model"].getValue()) == 1
    refined = big_lama and int(node["quality_mode"].getValue()) == 1
    node["quality_mode"].setVisible(big_lama)
    for name in ("refinement_steps", "refinement_strength", "refinement_scales", "refinement_help"):
        node[name].setVisible(refined)


def _restyle_inpaint_cache(node: Any) -> None:
    """Apply the shared Cache labels and compact three-row layout."""

    from kyven_nuke.input_cache import ensure_controls
    ensure_controls(node)
    nuke = _nuke()
    labels = {
        "cache_folder": "Cache Folder",
        "cache_location": "Cache Folder",
        "create_result_read": "Create Result Read",
        "new_cache_version": "New Cache Version",
        "delete_node_cache": "Delete Node Cache",
        "delete_all_cache": "Delete All Kyven Cache",
    }
    for name, label in labels.items():
        if name in node.knobs():
            node[name].setLabel(label)
    if "create_result_read" in node.knobs():
        node["create_result_read"].setFlag(nuke.STARTLINE)
        node["create_result_read"].setCommand(
            "kyven_nuke.inpaint_node.create_read_from_current_result()"
        )
    if "delete_node_cache" in node.knobs():
        node["delete_node_cache"].clearFlag(nuke.STARTLINE)
        node["delete_node_cache"].setCommand(
            "kyven_nuke.inpaint_node.delete_this_node_cache()"
        )
    _ensure_cache_version_control(node)
    if _uses_artist_cache(node) and "delete_all_cache" in node.knobs():
        node.removeKnob(node["delete_all_cache"])
    elif "delete_all_cache" in node.knobs():
        node["delete_all_cache"].setFlag(nuke.STARTLINE)
        node["delete_all_cache"].setCommand("kyven_nuke.node.delete_all_cache()")
    from kyven_nuke.tooltips import apply_tooltips
    apply_tooltips(node, "inpaint")


def _repair_inpaint_interface(node: Any) -> None:
    """Restore controls removed by an interrupted legacy UI migration."""

    nuke = _nuke()

    def add(knob: Any, *, start_line: bool = True) -> None:
        if knob.name() not in node.knobs():
            _add_knob(nuke, node, knob, start_line=start_line)

    if "kyven" not in node.knobs():
        node.addKnob(nuke.Tab_Knob("kyven", "Kyven Inpaint"))
    add(nuke.Text_Knob("kyven_title", "", title_markup("Inpaint", "LaMa | Source + Mask | API 32")))
    if "model_section" not in node.knobs():
        _add_section(nuke, node, "model_section", "MODEL AND PERFORMANCE")
    if "model" not in node.knobs():
        model = nuke.Enumeration_Knob("model", "Model", list(INPAINT_MODEL_LABELS))
        model.setValue(default_model_index("inpaint", INPAINT_MODEL_IDS))
        add(model)
    _ensure_input_color_control(node)
    profile = nuke.Enumeration_Knob("profile", "Memory Profile", ["low_memory", "balanced", "quality"])
    if "profile" not in node.knobs():
        profile.setValue(1)
        add(profile)
    add(nuke.PyScript_Knob("refresh_models", "Refresh Models", "kyven_nuke.inpaint_node.refresh_models()"))
    add(nuke.PyScript_Knob("open_model_manager", "Model Manager...", "kyven_nuke.model_manager.show_model_manager()"), start_line=False)
    if "processing_size" not in node.knobs():
        size = nuke.Int_Knob("processing_size", "Processing Size")
        size.setValue(512)
        size.setVisible(False)
        node.addKnob(size)
    add(nuke.Text_Knob("model_help", "", "Fast: fixed 512 x 512 model input, CPU-friendly and best for Live. Use a tight Auto ROI for more detail."))
    _ensure_refinement_controls(node)

    if "mask_section" not in node.knobs():
        _add_section(nuke, node, "mask_section", "MASK")
    if "preprocess_mask" not in node.knobs():
        preprocess = nuke.Boolean_Knob("preprocess_mask", "Preprocess Input Mask")
        preprocess.setValue(True)
        add(preprocess)
    add(nuke.Boolean_Knob("invert_mask", "Invert Input Mask"))
    _ensure_inpaint_mask_sliders(node)
    add(nuke.Text_Knob("mask_help", "", "When Preprocess is enabled, LaMa receives Invert + Threshold + Model Grow. Preview Model Mask shows that exact mask. Result Edge Softness removes hard RGB seams without changing the model mask or output alpha."))

    if "roi_section" not in node.knobs():
        _add_section(nuke, node, "roi_section", "PROCESSING ROI / MODEL CROP")
    if "crop_mode" not in node.knobs():
        crop_mode = nuke.Enumeration_Knob("crop_mode", "Crop Mode", ["auto", "manual", "full"])
        crop_mode.setValue(0)
        add(crop_mode)
    if "context_padding" not in node.knobs():
        padding = nuke.Int_Knob("context_padding", "Context Padding (px)")
        padding.setRange(0, 1024)
        padding.setValue(128)
        add(padding)
    add(nuke.BBox_Knob("processing_roi", "Manual ROI"))
    add(nuke.PyScript_Knob("reset_roi", "Reset ROI to Source", "kyven_nuke.inpaint_node.reset_roi_to_input()"))
    add(nuke.Text_Knob("roi_help", "", "Auto crops to model-mask bounds plus context. The generated result is composited through the effective Inpaint mask."))

    if "processing_section" not in node.knobs():
        _add_section(nuke, node, "processing_section", "INDEPENDENT FRAME PROCESSING")
    _ensure_live_controls(node, "inpaint")
    add(nuke.PyScript_Knob("process_frame", "Process Current Frame", "kyven_nuke.inpaint_node.process_current_frame()"))
    add(nuke.PyScript_Knob("cancel", "Cancel", "kyven_nuke.inpaint_node.cancel_current_job()"), start_line=False)
    if "range_first" not in node.knobs():
        first = nuke.Int_Knob("range_first", "Range First")
        first.setValue(int(nuke.root().firstFrame()))
        add(first)
    if "range_last" not in node.knobs():
        last = nuke.Int_Knob("range_last", "Range Last")
        last.setValue(int(nuke.root().lastFrame()))
        add(last, start_line=False)
    add(nuke.PyScript_Knob("process_range", "Process Frame Range", "kyven_nuke.inpaint_node.process_frame_range()"))

    if "output_section" not in node.knobs():
        _add_section(nuke, node, "output_section", "OUTPUT")
    if "output_mode" not in node.knobs():
        output_mode = nuke.Enumeration_Knob("output_mode", "Output", list(INPAINT_OUTPUT_MODES))
        output_mode.setValue(0)
        add(output_mode)
    add(nuke.Text_Knob("output_help", "", "Result is opaque RGB with an inward-softened edge. Result + Mask Alpha and Result Premult use the exact mask sent to LaMa. Generated Patch is rebuilt from the live Nuke Source and only uses returned RGB inside that mask."))

    if "kyven_uuid" not in node.knobs():
        uid = nuke.String_Knob("kyven_uuid", "UUID")
        uid.setValue(uuid.uuid4().hex)
        uid.setVisible(False)
        node.addKnob(uid)
    if "cache_section" not in node.knobs():
        _add_section(nuke, node, "cache_section", "CACHE")
    if "cache_location" not in node.knobs():
        _ensure_artist_cache_fields(node, name_field="inpaint_name")
    add(nuke.PyScript_Knob("create_result_read", "Create Result Read", "kyven_nuke.inpaint_node.create_read_from_current_result()"))
    _ensure_cache_version_control(node)
    add(nuke.PyScript_Knob("delete_node_cache", "Delete Node Cache", "kyven_nuke.inpaint_node.delete_this_node_cache()"), start_line=False)
    if not _uses_artist_cache(node):
        add(nuke.PyScript_Knob("delete_all_cache", "Delete All Kyven Cache", "kyven_nuke.node.delete_all_cache()"))
    if "kyven_job_id" not in node.knobs():
        job = nuke.String_Knob("kyven_job_id", "Job ID")
        job.setVisible(False)
        node.addKnob(job)
    if "status_section" not in node.knobs():
        _add_section(nuke, node, "status_section", "STATUS")
    if "kyven_status" not in node.knobs():
        status = nuke.String_Knob("kyven_status", "Status")
        status.setFlag(nuke.READ_ONLY)
        status.setValue("Ready")
        add(status)
    _ensure_server_controls(node)
    node["knobChanged"].setValue("kyven_nuke.inpaint_node.knob_changed()")


def _apply_inpaint_api26_defaults(node: Any) -> None:
    """Migrate API 25 nodes to the corrected LaMa inference defaults."""

    for name in ("mask_threshold", "mask_grow", "edge_color_match", "edge_softness"):
        if name in node.knobs():
            node[name].setValue(0)
    if "crop_mode" in node.knobs():
        node["crop_mode"].setValue("auto")
    if "output_mode" in node.knobs():
        node["output_mode"].setValue(0)


def create_inpaint_node(*, for_fill: bool = False) -> Any:
    nuke = _nuke(); selected = nuke.selectedNodes(); source = selected[0] if selected else None; mask = selected[1] if len(selected) > 1 else None
    node = _create_group_at_cursor(nuke, "KyvenInpaint"); node.setInput(SOURCE_INPUT, source); node.setInput(MASK_INPUT, mask)
    node["label"].setValue("[value kyven_status]"); node.addKnob(nuke.Tab_Knob("kyven", "Kyven Inpaint")); add_node_branding(node, nuke)
    _add_knob(nuke, node, nuke.Text_Knob("kyven_title", "", title_markup("Inpaint", "LaMa | Source + Mask | API 32")))
    _add_section(nuke, node, "model_section", "MODEL AND PERFORMANCE")
    _add_knob(nuke, node, nuke.Enumeration_Knob("model", "Model", list(INPAINT_MODEL_LABELS)))
    node["model"].setValue(default_model_index("inpaint", INPAINT_MODEL_IDS))
    _ensure_input_color_control(node)
    _add_knob(nuke, node, nuke.Enumeration_Knob("profile", "Memory Profile", ["low_memory", "balanced", "quality"])); node["profile"].setValue(1)
    _add_knob(nuke, node, nuke.PyScript_Knob("refresh_models", "Refresh Models", "kyven_nuke.inpaint_node.refresh_models()"))
    _add_knob(nuke, node, nuke.PyScript_Knob("open_model_manager", "Model Manager...", "kyven_nuke.model_manager.show_model_manager()"), start_line=False)
    size = nuke.Int_Knob("processing_size", "Processing Size"); size.setValue(512); size.setVisible(False); node.addKnob(size)
    _add_knob(nuke, node, nuke.Text_Knob("model_help", "", "Fast: fixed 512 x 512 model input, CPU-friendly and best for Live. Use a tight Auto ROI for more detail."))
    _ensure_refinement_controls(node)
    _add_section(nuke, node, "mask_section", "MASK")
    preprocess = nuke.Boolean_Knob("preprocess_mask", "Preprocess Input Mask"); preprocess.setValue(True); _add_knob(nuke, node, preprocess)
    invert = nuke.Boolean_Knob("invert_mask", "Invert Input Mask"); _add_knob(nuke, node, invert)
    _ensure_inpaint_mask_sliders(node)
    _add_knob(nuke, node, nuke.Text_Knob("mask_help", "", "When Preprocess is enabled, LaMa receives Invert + Threshold + Model Grow. Preview Model Mask shows that exact mask. Result Edge Softness removes hard RGB seams without changing the model mask or output alpha."))
    _add_section(nuke, node, "roi_section", "PROCESSING ROI / MODEL CROP")
    _add_knob(nuke, node, nuke.Enumeration_Knob("crop_mode", "Crop Mode", ["auto", "manual", "full"]))
    node["crop_mode"].setValue(0)
    padding = nuke.Int_Knob("context_padding", "Context Padding (px)"); padding.setRange(0, 1024); padding.setValue(128); _add_knob(nuke, node, padding)
    _add_knob(nuke, node, nuke.BBox_Knob("processing_roi", "Manual ROI"))
    _add_knob(nuke, node, nuke.PyScript_Knob("reset_roi", "Reset ROI to Source", "kyven_nuke.inpaint_node.reset_roi_to_input()"))
    _add_knob(nuke, node, nuke.Text_Knob("roi_help", "", "Auto crops to model-mask bounds plus context. The generated result is composited through the effective Inpaint mask."))
    _add_section(nuke, node, "processing_section", "INDEPENDENT FRAME PROCESSING")
    _ensure_live_controls(node, "inpaint")
    _add_knob(nuke, node, nuke.PyScript_Knob("process_frame", "Process Current Frame", "kyven_nuke.inpaint_node.process_current_frame()"))
    _add_knob(nuke, node, nuke.PyScript_Knob("cancel", "Cancel", "kyven_nuke.inpaint_node.cancel_current_job()"), start_line=False)
    frame_range.add(nuke, node)
    first = nuke.Int_Knob("range_first", "Range First"); first.setValue(int(nuke.root().firstFrame())); _add_knob(nuke, node, first)
    last = nuke.Int_Knob("range_last", "Range Last"); last.setValue(int(nuke.root().lastFrame())); _add_knob(nuke, node, last, start_line=False)
    _add_knob(nuke, node, nuke.PyScript_Knob("process_range", "Process Frame Range", "kyven_nuke.inpaint_node.process_frame_range()"))
    _add_section(nuke, node, "output_section", "OUTPUT")
    _add_knob(nuke, node, nuke.Enumeration_Knob("output_mode", "Output", list(INPAINT_OUTPUT_MODES)))
    node["output_mode"].setValue(0)
    _add_knob(nuke, node, nuke.Text_Knob("output_help", "", "Result is opaque RGB with an inward-softened edge. Result + Mask Alpha and Result Premult use the exact mask sent to LaMa. Generated Patch is rebuilt from the live Nuke Source and only uses returned RGB inside that mask."))
    uid = nuke.String_Knob("kyven_uuid", "UUID"); uid.setValue(uuid.uuid4().hex); uid.setVisible(False); node.addKnob(uid)
    _add_section(nuke, node, "cache_section", "CACHE")
    _ensure_artist_cache_fields(node, name_field="inpaint_name")
    _add_knob(nuke, node, nuke.PyScript_Knob("create_result_read", "Create Result Read", "kyven_nuke.inpaint_node.create_read_from_current_result()"))
    _ensure_cache_version_control(node)
    _add_knob(nuke, node, nuke.PyScript_Knob("delete_node_cache", "Delete Node Cache", "kyven_nuke.inpaint_node.delete_this_node_cache()"), start_line=False)
    job = nuke.String_Knob("kyven_job_id", "Job ID"); job.setVisible(False); node.addKnob(job)
    _add_section(nuke, node, "status_section", "STATUS"); status = nuke.String_Knob("kyven_status", "Status"); status.setFlag(nuke.READ_ONLY); status.setValue("Ready"); _add_knob(nuke, node, status); _ensure_server_controls(node)
    node["knobChanged"].setValue("kyven_nuke.inpaint_node.knob_changed()")
    node.begin()
    try:
        src = nuke.nodes.Input(name="Source"); src["number"].setValue(SOURCE_INPUT)
        msk = nuke.nodes.Input(name="Mask"); msk["number"].setValue(MASK_INPUT)
        result_switch = nuke.nodes.Switch(name="KyvenResultSwitch"); result_switch.setInput(0, src)
        processed_mask = nuke.nodes.Switch(name="KyvenProcessedMaskSwitch"); processed_mask.setInput(0, msk)
        result_opaque = nuke.nodes.Shuffle(name="KyvenResultOpaque"); result_opaque.setInput(0, result_switch); result_opaque["alpha"].setValue("white")
        result_alpha = nuke.nodes.Copy(name="KyvenResultSourceAlpha"); result_alpha.setInput(0, result_opaque); result_alpha.setInput(1, src); result_alpha["from0"].setValue("rgba.alpha"); result_alpha["to0"].setValue("rgba.alpha")
        result_premult = nuke.nodes.Premult(name="KyvenResultPremult"); result_premult.setInput(0, result_alpha)
        patch = nuke.nodes.Switch(name="KyvenPatchSwitch"); patch.setInput(0, src)
        difference = nuke.nodes.Merge2(name="KyvenDifference", operation="difference"); difference.setInput(0, result_switch); difference.setInput(1, src)
        output_switch = nuke.nodes.Switch(name="KyvenOutputSwitch"); output_switch.setInput(0, result_opaque); output_switch.setInput(1, result_alpha); output_switch.setInput(2, result_premult); output_switch.setInput(3, patch); output_switch.setInput(4, difference); output_switch.setInput(5, src); output_switch["which"].setExpression("parent.output_mode")
        out = nuke.nodes.Output(name="Output"); out.setInput(0, output_switch)
        sw = nuke.nodes.Write(name="KyvenInpaintSourceWrite"); sw.setInput(0, src); sw["file_type"].setValue("tiff"); sw["channels"].setValue("rgb")
        alpha = nuke.nodes.Shuffle(name="KyvenInpaintMaskAlpha"); alpha.setInput(0, msk)
        for channel in ("red", "green", "blue", "alpha"):
            if channel in alpha.knobs(): alpha[channel].setValue("alpha")
        channel_switch = nuke.nodes.Switch(name="KyvenInpaintMaskChannel"); channel_switch.setInput(0, alpha); channel_switch["which"].setValue(0)
        combined = nuke.nodes.Copy(name="KyvenInpaintCombined"); combined.setInput(0, src); combined.setInput(1, channel_switch); combined["from0"].setValue("rgba.red"); combined["to0"].setValue("rgba.alpha")
        sw.setInput(0, combined); sw["channels"].setValue("rgba")
        if "compression" in sw.knobs(): sw["compression"].setValue(0)
        if "datatype" in sw.knobs(): sw["datatype"].setValue("8 bit")
    finally: node.end()
    _ensure_inpaint_preview_graph(node)
    _ensure_input_color_control(node)
    reset = source
    if reset is not None: node["processing_roi"].setValue([0, 0, float(reset.width()), float(reset.height())])
    node["processing_roi"].setVisible(False)
    _restyle_inpaint_cache(node)
    add_node_branding(node, nuke)
    _set_operation_controls(node, False)
    from kyven_nuke.tooltips import apply_tooltips
    apply_tooltips(node, "inpaint")
    if not for_fill:
        from .panel_layout import apply
        apply(node)
    return node


def upgrade_selected_inpaint_node() -> None:
    nuke = _nuke()
    selected = nuke.selectedNodes()
    if len(selected) != 1 or selected[0].Class() != "Group":
        nuke.message("Select one Kyven Inpaint Group node first.")
        return
    node = selected[0]
    if "qwen_system_prompt" in node.knobs():
        from kyven_nuke.generative_fill_node import _ensure_fill_graph
        _ensure_fill_graph(node)
        node["kyven_status"].setValue("Generative Fill graph refreshed; settings preserved.")
        return
    has_inpaint_graph = _inside(node, "KyvenInpaintSourceWrite") is not None
    if not has_inpaint_graph:
        nuke.message("The selected Group is not a Kyven Inpaint node.")
        return
    legacy_api = "kyven_title" not in node.knobs() or "API 32" not in str(node["kyven_title"].value())
    _repair_inpaint_interface(node)
    if legacy_api:
        _apply_inpaint_api26_defaults(node)
    if "cache_location" in node.knobs() and not _uses_artist_cache(node):
        isolated_cache = _cache_root(node)
        node["cache_location"].setValue(str(isolated_cache))
    _ensure_inpaint_mask_sliders(node)
    _ensure_refinement_controls(node)
    _ensure_inpaint_preview_graph(node)
    _ensure_input_color_control(node)
    if "refresh_models" not in node.knobs():
        _add_knob(
            nuke,
            node,
            nuke.PyScript_Knob(
                "refresh_models",
                "Refresh Models",
                "kyven_nuke.inpaint_node.refresh_models()",
            ),
        )
    if "open_model_manager" not in node.knobs():
        _add_knob(
            nuke,
            node,
            nuke.PyScript_Knob(
                "open_model_manager",
                "Model Manager...",
                "kyven_nuke.model_manager.show_model_manager()",
            ),
            start_line=False,
        )
    _place_knob_after(node, "open_model_manager", "refresh_models")
    if not _uses_artist_cache(node) and "delete_all_cache" not in node.knobs():
        tail = [
            node[name]
            for name in ("kyven_job_id", "status_section", "kyven_status")
            if name in node.knobs()
        ]
        for knob in tail:
            node.removeKnob(knob)
        _add_knob(
            nuke,
            node,
            nuke.PyScript_Knob(
                "delete_all_cache",
                "Delete All Kyven Cache",
                "kyven_nuke.node.delete_all_cache()",
            ),
        )
        for knob in tail:
            node.addKnob(knob)
    _ensure_server_controls(node)
    _restyle_inpaint_cache(node)
    add_node_branding(node, nuke)
    if "mask_help" in node.knobs():
        node["mask_help"].setValue(
            "When Preprocess is enabled, LaMa receives Invert + Threshold + Model Grow. Preview "
            "Model Mask shows that exact mask. Result Edge Softness removes hard RGB seams "
            "without changing the model mask or output alpha."
        )
    if "output_help" in node.knobs():
        node["output_help"].setValue(
            "Result is opaque RGB with an inward-softened edge. Result + Mask Alpha and Result "
            "Premult use the exact mask sent to LaMa. Generated Patch is rebuilt from the live "
            "Nuke Source and only uses returned RGB inside that mask."
        )
    if "kyven_status" in node.knobs():
        node["kyven_status"].setValue("Inpaint UI upgraded. Cached results were preserved.")
    from .panel_layout import apply
    apply(node)
