"""Native Nuke Generative Fill Group; inference belongs to the Kyven worker."""
from __future__ import annotations

import threading
from typing import Any

from kyven_nuke import generative_fill_context as context
from kyven_nuke import generative_fill_post as post
from kyven_nuke import inpaint_node
from kyven_nuke.knob_tools import suspend_callbacks
from kyven_nuke.node import (
    _add_knob,
    _add_section,
    _begin_node_operation,
    _defer_ui_action,
    _ensure_double_slider,
    _job_error_text,
    _knob_setting_at,
    _nuke,
    _operation_node,
    _place_knob_after,
    _set_busy,
    _set_status,
)
from kyven_nuke.runtime import ensure_server

PROVIDER_ID = "flux2-klein-4b-q4-lanpaint"
MAGE_PROVIDER_ID = "mage-flow-edit-turbo-q6"
BASE_PROVIDER_ID = "flux2-klein-base-4b-q4-lanpaint"
ANYPAINT_PROVIDER_ID = "moss-anypaint-int8"
BASE_LABEL = "FLUX.2 Klein 4B Base Q4 + LanPaint (Legacy)"
MODEL_IDS = (PROVIDER_ID, MAGE_PROVIDER_ID, ANYPAINT_PROVIDER_ID)
MODEL_LABELS = ("FLUX.2 Klein 4B Q4 + LanPaint", "Mage-Flow Edit Turbo Q6", "MOSS AnyPaint INT8")
DEFAULT_STEPS = {BASE_PROVIDER_ID: 20, ANYPAINT_PROVIDER_ID: 8}
REMOVED_EDITORS = ("Qwen-Image-Edit-2511", "Z-Image Turbo Q4 + Fun Inpaint")


class PromptEditor:
    """Edit the saved native prompt using a field with a stable minimum height."""

    def __init__(self) -> None:
        self.prompt = _nuke().thisNode()["prompt"]
        self.widget: Any = None

    def makeUI(self) -> Any:
        try:
            from PySide6 import QtCore, QtWidgets
        except ImportError:
            from PySide2 import QtCore, QtWidgets

        class PromptField(QtWidgets.QPlainTextEdit):
            def sizeHint(self) -> Any:
                return QtCore.QSize(240, 5 * self.fontMetrics().lineSpacing() + 14)

            def minimumSizeHint(self) -> Any:
                return QtCore.QSize(60, self.sizeHint().height())

        self.widget = widget = PromptField()
        widget.setObjectName("kyvenFillPrompt")
        widget.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        widget.setFixedHeight(widget.sizeHint().height())
        widget.setTabChangesFocus(True)
        widget.textChanged.connect(lambda: self.prompt.setValue(widget.toPlainText()))
        self.updateValue()
        return widget

    def updateValue(self) -> None:
        text = self.prompt.getText()
        if self.widget is not None and self.widget.toPlainText() != text:
            blocked = self.widget.blockSignals(True)
            try:
                self.widget.setPlainText(text)
            finally:
                self.widget.blockSignals(blocked)


@suspend_callbacks
def ensure_prompt_layout(node: Any) -> None:
    nuke = _nuke()
    if "fill_prompt_heading" not in node.knobs():
        _add_section(nuke, node, "fill_prompt_heading", "PROMPT")
        _place_knob_after(node, "fill_prompt_heading", "kyven_title")
    prompt = node["prompt"]
    prompt.setLabel("")
    if "fill_prompt_editor" not in node.knobs():
        editor = nuke.PyCustom_Knob("fill_prompt_editor", "", "kyven_nuke.generative_fill_node.PromptEditor()")
        _add_knob(nuke, node, editor)
        editor.setTooltip(prompt.tooltip())
        _place_knob_after(node, "fill_prompt_editor", "prompt")
    node["fill_prompt_editor"].setFlag(nuke.STARTLINE | nuke.ENDLINE)
    prompt.setVisible(False)
    node["improve_prompt"].setFlag(nuke.STARTLINE)
    node["improve_prompt"].clearFlag(nuke.ENDLINE)
    node["restore_prompt"].clearFlag(nuke.STARTLINE)
    node["restore_prompt"].setFlag(nuke.ENDLINE)
    node["seed"].setFlag(nuke.STARTLINE)


def _model_id(node: Any, frame: int | None = None) -> str:
    selected = str(node["model"].value() if frame is None else _knob_setting_at(node["model"], frame))
    if selected.startswith(REMOVED_EDITORS):
        return ANYPAINT_PROVIDER_ID
    if selected.startswith("Mage-Flow Edit Turbo"):
        return MAGE_PROVIDER_ID
    if selected.startswith("FLUX.2 Klein 4B Base"):
        return BASE_PROVIDER_ID
    return MODEL_IDS[MODEL_LABELS.index(selected)] if selected in MODEL_LABELS else PROVIDER_ID


def upgrade_selected_generative_fill_node() -> None:
    nuke = _nuke()
    selected = nuke.selectedNodes()
    if len(selected) != 1 or "qwen_system_prompt" not in selected[0].knobs():
        nuke.message("Select one Kyven Generative Fill node.")
        return
    node = selected[0]
    _ensure_fill_graph(node)
    from .panel_layout import apply
    apply(node)
    node["knobChanged"].setValue("kyven_nuke.generative_fill_node.knob_changed()")
    _set_status(str(node.fullName()),
                "Controls updated; caches preserved. Generate once to prepare live Lab and edge controls."
                if not post.native_ready(node) else "Live Lab and edge controls ready.")


@suspend_callbacks
def _configure_mask_controls(node: Any) -> None:
    for name in ("mask_section", "mask_help", "preprocess_mask", "preview_model_mask"):
        if name in node.knobs():
            node[name].setVisible(False)
    if "preview_model_mask" in node.knobs() and node["preview_model_mask"].value():
        node["preview_model_mask"].setValue(False)
    if "advanced" in node.knobs():
        for name, anchor in (("invert_mask", "advanced"), ("mask_threshold", "invert_mask"),
                             ("mask_grow", "mask_threshold")):
            names = list(node.knobs())
            if name in names and anchor in names and names.index(name) < names.index(anchor):
                knob = node[name]
                node.removeKnob(knob)
                node.addKnob(knob)
            _place_knob_after(node, name, anchor)


def _update_addition_control(node: Any) -> None:
    if "mage_focus_small_additions" not in node.knobs():
        return
    model = _model_id(node)
    can_add = model == MAGE_PROVIDER_ID or (
        model == ANYPAINT_PROVIDER_ID and "fill_operation" in node.knobs()
        and node["fill_operation"].value() in {"Auto", "Add"}
    )
    node["mage_focus_small_additions"].setVisible(
        can_add and not inpaint_node.full_frame_selected(node) and node["crop_mode"].value() == "auto")


def _ensure_model_control(node: Any) -> None:
    if "model" not in node.knobs():
        return
    if "moss_guidance" not in node.knobs():
        knob = _nuke().Double_Knob("moss_guidance", "MOSS Guidance")
        knob.setRange(1, 10)
        knob.setValue(4.0)
        node.addKnob(knob)
        if "steps" in node.knobs():
            _place_knob_after(node, "moss_guidance", "steps")
    if "moss_guidance" in node.knobs():
        node["moss_guidance"].setLabel("Base Guidance")
        node["moss_guidance"].setVisible(_model_id(node) == BASE_PROVIDER_ID)
        node["moss_guidance"].setEnabled(_model_id(node) == BASE_PROVIDER_ID)
    for name in ("zimage_guidance", "zimage_control_scale", "zimage_negative_prompt"):
        if name in node.knobs():
            node[name].setVisible(False)
    selected_id = _model_id(node)
    mage = selected_id == MAGE_PROVIDER_ID
    anypaint = selected_id == ANYPAINT_PROVIDER_ID
    native = mage or anypaint
    if "fill_edit_area" not in node.knobs():
        area = _nuke().Enumeration_Knob("fill_edit_area", "Edit Area", ["Mask Alpha", "Full Frame"])
        area.setFlag(_nuke().NO_ANIMATION)
        area.setTooltip("Mask Alpha uses the connected matte. Full Frame edits the entire Source with the prompt.")
        node.addKnob(area)
        _place_knob_after(node, "fill_edit_area", "model")
    if "fill_operation" not in node.knobs():
        operation = _nuke().Enumeration_Knob("fill_operation", "Operation",
                                             ["Auto", "Remove", "Replace", "Add", "Modify"])
        operation.setFlag(_nuke().NO_ANIMATION | _nuke().STARTLINE)
        operation.setTooltip(
            "Connect a Roto matte to Mask. Remove can use an empty prompt or a description "
            "of the background. For Add and Replace, describe the new object. "
            "For Modify, describe the finished appearance inside the matte.")
        node.addKnob(operation)
        _place_knob_after(node, "fill_operation", "fill_edit_area")
    node["fill_operation"].setVisible(anypaint)
    if anypaint and inpaint_node.full_frame_selected(node):
        node["fill_edit_area"].setValue("Mask Alpha")
    node["fill_edit_area"].setVisible(not anypaint)
    if "fill_uses_alpha" not in node.knobs():
        flag = _nuke().Boolean_Knob("fill_uses_alpha", "Use input alpha")
        flag.setVisible(False)
        node.addKnob(flag)
    node["fill_uses_alpha"].setValue(native)
    masked = not inpaint_node.full_frame_selected(node)
    node["crop_mode"].setEnabled(masked)
    node["invert_mask"].setEnabled(masked)
    _update_addition_control(node)
    if "flux_background_guide" not in node.knobs():
        background = _nuke().Boolean_Knob("flux_background_guide", "Reconstruct Background First")
        node.addKnob(background)
        background.setFlag(_nuke().STARTLINE)
    node["flux_background_guide"].setVisible(not native and masked)
    node["flux_background_guide"].setTooltip(
        "For object removal, Big-LaMa reconstructs the background on CPU. FLUX uses that image "
        "as a reference and fills the interior. Additions and replacements use ordinary generation, "
        "including requests to remove one object and add another. Requires Big-LaMa Native for removals.")
    if "fill_mage_detail_pass" not in node.knobs() and "generation_timeout" in node.knobs():
        detail = _nuke().Boolean_Knob("fill_mage_detail_pass", "Auto High-Res Detail Pass")
        detail.setValue(True)
        node.addKnob(detail)
    if "fill_mage_detail_pass" in node.knobs():
        detail = node["fill_mage_detail_pass"]
        detail.setLabel("Auto High-Res Detail Pass")
        detail.setTooltip("Broad removals use a 768 px draft and a detail pass above 1024 px for Mage "
                          "or above 768 px for FLUX. "
                          "Other edits use the selected size directly. If refinement runs out of "
                          "memory, Retry Smaller keeps the draft.")
        detail.setVisible(not anypaint)
        detail.setFlag(_nuke().STARTLINE)
        _place_knob_after(node, "fill_mage_detail_pass", "show_fill_context")
        strength = _ensure_double_slider(node, "fill_mage_detail_strength", "Detail Strength", .10, .65, .35)
        _place_knob_after(node, "fill_mage_detail_strength", "fill_mage_detail_pass")
        strength.setTooltip("Controls how strongly Mage can change the draft in the second pass. "
                            "Lower values hold the draft more closely.")
        strength.setVisible(not anypaint)
        strength.setEnabled(bool(detail.value()))
    if "fill_is_mage" not in node.knobs():
        flag = _nuke().Boolean_Knob("fill_is_mage", "Mage Backend")
        flag.setVisible(False)
        node.addKnob(flag)
    node["fill_is_mage"].setValue(mage)
    if "fill_expand_sampling" not in node.knobs():
        knob = _nuke().Boolean_Knob("fill_expand_sampling", "Expand Sampling Mask")
        node.addKnob(knob)
        knob.setFlag(_nuke().STARTLINE)
        _place_knob_after(node, "fill_expand_sampling", "mask_threshold")
    node["fill_expand_sampling"].setVisible(not native and masked)
    node["fill_expand_sampling"].setTooltip(
        "Allow Model Mask Grow and Generation Overlap to regenerate pixels around the matte. "
        "Leave off to anchor the generated edge to the original context.")
    help_text = {
        "model": (
            "MOSS AnyPaint regenerates nonzero Mask alpha during sampling. "
            "Nuke blends the patch with the original soft matte. "
            "Mage uses a four-step editor. FLUX uses LanPaint."
        ),
        "invert_mask": "Invert the input alpha before interpreting the edit permission mask.",
        "mask_threshold": (
            "Ignore alpha below this cutoff. Retained fractional alpha controls the "
            "final blend; the model's sampling mask is binary."
        ),
        "preview_model_mask": (
            "Preview the exact exported binary model mask, including Model Mask Grow. "
            "FLUX may add Generation Overlap in the worker."
        ),
        "mask_grow": (
            "Grow the FLUX inference region only. Does not expand the result blend alpha. "
            "Mage uses input alpha directly and hides this control."
        ),
        "edge_softness": (
            "Blur the result mask after generation without changing the model input."
        ),
        "output_mode": (
            "Result keeps Source alpha and auxiliary channels. Result + Mask Alpha "
            "uses the result permission alpha; Result Premult also premultiplies RGB. "
            "Generated Patch exposes replacement RGB with permission alpha. Difference "
            "shows the RGB change; Source bypasses generation."
        ),
        "fill_mask_overlap": (
            "Generate extra source pixels beyond the sampling region to move model "
            "transitions away from the composite edge. This does not expand result permission."
        ),
    }
    for name, tip in help_text.items():
        if name in node.knobs():
            node[name].setTooltip(tip)
    if "fill_smooth_removal" in node.knobs():
        node["fill_smooth_removal"].setVisible(False)
    _configure_mask_controls(node)
    for name in ("mask_grow", "mask_threshold", "fill_mask_overlap"):
        if name in node.knobs():
            node[name].setVisible(not native and masked)
    _update_sampling_controls(node)
    if anypaint:
        node["preview_model_mask"].setTooltip(
            "Show the exported matte. AnyPaint selects all nonzero pixels. "
            "Nuke uses fractional alpha for the result blend.")
    elif mage:
        node["preview_model_mask"].setTooltip(
            "Show the continuous alpha used during denoising. White permits the full edit, "
            "gray anchors the edit toward Source, and black protects Source.")
    if "working_size" in node.knobs():
        node["working_size"].setRange(256, 2048 if mage else 1024)
        if not mage and node["working_size"].value() > 1024:
            node["working_size"].setValue(1024)
    if "fill_color_radius" not in node.knobs() and "fill_color_match" in node.knobs():
        radius = _nuke().Int_Knob("fill_color_radius", "Color Match Radius (px)")
        radius.setRange(0, 256)
        radius.setValue(64)
        radius.setTooltip("Local background color matching around removal edges, in source pixels. 0 disables the local step. Texture and pixel positions are not warped.")
        node.addKnob(radius)
        _place_knob_after(node, "fill_color_radius", "fill_color_match")
    if "fill_seam_repair" not in node.knobs():
        repair = _nuke().Enumeration_Knob("fill_seam_repair", "Boundary Repair", ["Auto", "Neural", "Blend", "Off"])
        repair.setTooltip("Auto/Blend anchors an inward boundary band to Source. Neural adds a Mage seam pass first and can change edge detail. Pixels outside the original alpha remain unchanged.")
        node.addKnob(repair)
        _place_knob_after(node, "fill_seam_repair", "fill_seamless_blend")
        width = _nuke().Int_Knob("fill_seam_width", "Boundary Width")
        width.setRange(4, 64)
        width.setValue(24)
        width.setTooltip("Width of the inward repair band in source crop pixels. Larger values allow more structural repair and may change nearby detail.")
        node.addKnob(width)
        _place_knob_after(node, "fill_seam_width", "fill_seam_repair")
    for name in ("fill_seam_repair", "fill_seam_width"):
        node[name].setVisible(False)
    if "fill_seamless_blend" in node.knobs():
        node["fill_seamless_blend"].setVisible(False)
    for name in ("thinking_steps", "lanpaint_early_stop", "lanpaint_step_size", "lanpaint_friction", "lanpaint_strength", "lanpaint_beta"):
        if name in node.knobs():
            node[name].setEnabled(not native)
            node[name].setVisible(not native)
    if "vae_tile_size" in node.knobs():
        node["vae_tile_size"].setVisible(not native)
    if "install_fill_runtime" in node.knobs():
        node["install_fill_runtime"].setLabel("Install / Repair Model")
        node["install_fill_runtime"].setTooltip("Install or verify the selected model and all its required components. Existing verified weights are reused.")
    if "open_model_manager" in node.knobs():
        node["open_model_manager"].setValue("kyven_nuke.generative_fill_node.open_model_manager()")
    if "fill_ui_version" not in node.knobs():
        version = _nuke().Int_Knob("fill_ui_version", "Fill UI Version")
        version.setValue(2)
        version.setVisible(False)
        node.addKnob(version)
        for name, anchor in (("working_size", "model"), ("edge_softness", "invert_mask"),
                             ("fill_blend_margin", "edge_softness"), ("fill_smooth_removal", "fill_blend_margin"),
                             ("fill_color_mode", "mask_help"), ("fill_color_match", "fill_color_mode"),
                             ("fill_color_radius", "fill_color_match")):
            if name in node.knobs() and anchor in node.knobs():
                _place_knob_after(node, name, anchor)
        if "fill_color_section" in node.knobs():
            node["fill_color_section"].setVisible(False)
    for name, label in (("process_frame", "Process Current Frame"), ("process_range", "Process Frame Range")):
        if name in node.knobs():
            node[name].setLabel(label)
    if "model_help" in node.knobs():
        node["model_help"].setValue(
            "Connect Roto to Mask. Any nonzero alpha selects the edit. Nuke keeps soft edges. "
            "Remove also works without a prompt."
            if anypaint else
            "Mage: 4 steps. Start at 512; up to 2048 is available. Result mask controls run after generation. Install / Repair Model prepares everything."
            if mage else "Base preview: 20 steps and guidance. Validate each shot. Install / Repair Model prepares everything."
            if _model_id(node) == BASE_PROVIDER_ID else "FLUX: 4 steps with LanPaint. Up to 1024. Install / Repair Model prepares everything.")
    if native:
        node["mask_help"].setValue(
            "AnyPaint uses nonzero Mask alpha during sampling. Nuke applies the soft matte to the result."
            if anypaint else
            "Input alpha guides each sampling step. Result Grow / Erode and Mask Blur adjust the cached result.")
        node["output_help"].setValue("Result keeps Source alpha and channels. RGB outside the final result blend mask remains Source. Result mask adjustments update immediately.")
    selected = str(node["model"].value())
    desired_labels = MODEL_LABELS + ((BASE_LABEL,) if _model_id(node) == BASE_PROVIDER_ID else ())
    post.ensure_controls(node, mage)
    if "working_resolution" in node.knobs():
        _place_knob_after(node, "flux_background_guide", "working_resolution")
    try:
        if tuple(node["model"].values()) == desired_labels:
            node["model"].setEnabled(True)
            return
    except (AttributeError, TypeError):
        pass
    callback = node["knobChanged"] if "knobChanged" in node.knobs() else None
    script = callback.value() if callback is not None else ""
    try:
        if callback is not None:
            callback.setValue("")
        node["model"].setValues(list(desired_labels))
        node["model"].setValue(BASE_LABEL if selected_id == BASE_PROVIDER_ID else MODEL_LABELS[MODEL_IDS.index(selected_id)])
        if selected.startswith(REMOVED_EDITORS):
            node["steps"].setValue(DEFAULT_STEPS[ANYPAINT_PROVIDER_ID])
        if selected not in MODEL_LABELS and selected_id == PROVIDER_ID:
            node["steps"].setValue(4)
            node["fill_mask_overlap"].setValue(32)
        node["model"].setEnabled(True)
    finally:
        if callback is not None:
            callback.setValue(script)


def _update_sampling_controls(node: Any) -> None:
    alpha = node.knob("fill_uses_alpha")
    enabled = not (alpha and alpha.value()) and node["fill_expand_sampling"].value()
    for name in ("mask_grow", "fill_mask_overlap"):
        if name in node.knobs():
            node[name].setEnabled(enabled)


def _payload(node: Any, *args: Any, frame: int | None = None) -> dict[str, Any]:
    frame = int(_nuke().frame()) if frame is None else frame
    knobs = node.knobs()

    def value(name: str, default: Any = None) -> Any:
        return _knob_setting_at(knobs[name], frame) if name in knobs else default

    model_id = _model_id(node, frame)
    payload = inpaint_node._payload(node, *args, model_id=model_id, frame=frame)
    payload["model_id"] = model_id
    payload["processing_size"] = 0
    payload["quality_mode"] = "standard"
    payload["fill"] = {
        "prompt": str(value("prompt")), "seed": int(value("seed")),
        "steps": int(value("steps")), "working_size": int(value("working_size")),
        "thinking_steps": int(value("thinking_steps")),
        "step_size": float(value("lanpaint_step_size")),
        "friction": float(value("lanpaint_friction")),
        "strength": float(value("lanpaint_strength")),
        "beta": float(value("lanpaint_beta")),
        "early_stop": int(value("lanpaint_early_stop")),
        "vae_tile_size": int(value("vae_tile_size")),
        "timeout_seconds": int(value("generation_timeout")),
        "oom_retry": bool(value("oom_retry")),
        "native_postprocess": True,
        "color_match": 1.0,
        "color_match_mode": "off",
        "color_match_radius": 64,
        "blend_margin": 0,
        "mask_overlap": int(value("fill_mask_overlap", 32)),
        "seamless_blend": "off",
        "moss_guidance": float(value("moss_guidance", 4.0)),
        "seam_repair": "off",
        "seam_width": 24,
    }
    # Color and result-mask controls operate only on the cached Nuke graph.
    payload["edge_softness"] = 0
    if model_id != ANYPAINT_PROVIDER_ID:
        detail_prefix = "mage" if model_id == MAGE_PROVIDER_ID else "flux"
        if detail_prefix == "flux" and value("flux_background_guide", False):
            payload["fill"]["flux_background_guide"] = True
        payload["fill"][f"{detail_prefix}_detail_pass"] = bool(value("fill_mage_detail_pass", True))
        if "fill_mage_detail_strength" in knobs:
            payload["fill"][f"{detail_prefix}_detail_strength"] = float(value("fill_mage_detail_strength"))
    if not value("fill_expand_sampling", False):
        payload["mask_grow"] = 0
        payload["fill"]["mask_overlap"] = 0
    if model_id in (MAGE_PROVIDER_ID, ANYPAINT_PROVIDER_ID):
        from kyven.generative_fill.prompts import is_standalone_addition

        if (model_id == MAGE_PROVIDER_ID and payload["crop_mode"] == "auto" and value("mage_focus_small_additions", False)
                and is_standalone_addition(payload["fill"]["prompt"])):
            payload["fill"]["mage_focus_small_additions"] = True
        payload["mask_grow"] = 0
        payload["mask_threshold"] = 0
        payload["preprocess_mask"] = True
        payload["fill"]["mask_overlap"] = 0
        payload["fill"]["mask_mode"] = "alpha"
        for key in ("thinking_steps", "early_stop", "step_size", "friction", "strength", "beta",
                    "vae_tile_size", "moss_guidance"):
            payload["fill"].pop(key, None)
    if model_id == ANYPAINT_PROVIDER_ID:
        # Use the one raw Roto export, including its soft values. A separate
        # cached sampling mask may belong to a previous binary provider.
        payload.pop("model_mask", None)
        payload["fill"]["operation"] = str(value("fill_operation", "Auto")).lower()
        payload["fill"]["focus_small_additions"] = bool(value("mage_focus_small_additions", True))
    elif value("fill_edit_area") == "Full Frame":
        payload["fill"]["mask_mode"] = "full_frame"
        payload["fill"].pop("mage_focus_small_additions", None)
        payload.update(crop_mode="full", roi=None, context_padding=0, invert_mask=False)
        payload.pop("mask")
        payload.pop("model_mask")
    return payload


def _needs_prompt(node: Any) -> bool:
    if "fill_operation" not in node.knobs() or str(node["model"].value()).startswith(REMOVED_EDITORS):
        _ensure_model_control(node)
    return not (_model_id(node) == ANYPAINT_PROVIDER_ID and node["fill_operation"].value() == "Remove")


def process_current_frame(node: Any | None = None, live: bool = False) -> None:
    node = node or _nuke().thisNode()
    if _needs_prompt(node) and not str(node["prompt"].value()).strip():
        _set_status(str(node.fullName()), "Enter a prompt before generating.")
        return
    context.hide_preview(node)
    inpaint_node.process_current_frame_for_node(
        node, live=live, payload_builder=_payload,
        submit_method="submit_generative_fill", display_name="Generative Fill",
    )


def process_frame_range() -> None:
    node = _nuke().thisNode()
    if _needs_prompt(node) and not node["prompt"].getText().strip():
        _set_status(str(node.fullName()), "Enter a prompt before generating.")
        return
    context.hide_preview(node)
    inpaint_node.process_frame_range_for_node(
        node, payload_builder=_payload, submit_method="submit_generative_fill",
        display_name="Generative Fill",
    )


def _apply_improved_prompt(node_name: str, original: str, improved: str, job_id: str,
                           mode: str, frame_context: tuple | None) -> None:
    node = _operation_node(node_name)
    if node is None or str(node["kyven_job_id"].value()) != job_id:
        return
    _set_busy(node_name, False)
    if inpaint_node._export_cancelled(node_name):
        _set_status(node_name, "Prompt improvement cancelled; original text kept.")
        return
    # A delayed response must never overwrite a newer artist edit.
    if str(node["prompt"].value()) != original:
        node["improved_prompt"].setValue(improved)
        _set_status(node_name, "Improved text saved in Advanced; your newer prompt was kept.")
        return
    if frame_context is not None and frame_context != (int(_nuke().frame()), context._signature(node)):
        node["improved_prompt"].setValue(improved)
        _set_status(node_name, "The frame or crop changed. Improved text was saved in Advanced.")
        return
    node["original_prompt"].setValue(original)
    node["prompt"].setValue(improved)
    node["improved_prompt"].setValue(improved)
    _set_status(node_name, f"Prompt improved {mode}. Restore Original can undo this change.")


def improve_prompt() -> None:
    nuke = _nuke()
    _defer_ui_action(_improve_prompt, str(nuke.thisNode().fullName()))


def _improve_prompt(name: str) -> None:
    nuke = _nuke()
    node = nuke.toNode(name)
    if node is None:
        return
    original = str(node["prompt"].value())
    if not original.strip():
        _set_status(str(node.fullName()), "Enter a prompt to improve.")
        return
    settings = {
        "provider_id": _model_id(node),
        "prompt": original, "system_prompt": str(node["qwen_system_prompt"].value()),
        "max_new_tokens": int(node["qwen_max_tokens"].value()),
        "temperature": float(node["qwen_temperature"].value()),
        "top_p": float(node["qwen_top_p"].value()), "seed": int(node["seed"].value()),
        "timeout_seconds": int(node["qwen_timeout"].value()),
    }
    if str(node["cache_root"].value()).strip():
        settings["work_dir"] = str(inpaint_node._cache_root_path(node) / "_kyven_work")
    if not _begin_node_operation(node):
        return
    with inpaint_node._export_cancel_lock:
        inpaint_node._export_cancellations.discard(name)
    _set_status(name, "Improving prompt locally…")
    frame_context = None
    if inpaint_node.inputs_connected(node):
        try:
            frame = int(nuke.frame())
            settings["context"] = context.frame_payload(nuke, node, frame)
            frame_context = (frame, context._signature(node))
            _set_status(name, "Improving prompt with the current crop and mask…")
        except Exception:  # noqa: BLE001 - text improvement remains available after export failure
            if inpaint_node._export_cancelled(name):
                _set_busy(name, False)
                _set_status(name, "Prompt improvement cancelled.")
                return

    def work() -> None:
        try:
            client = ensure_server()
            if inpaint_node._export_cancelled(name):
                raise RuntimeError("Prompt improvement cancelled.")
            job_id = client.submit_prompt_enhance(settings)
            nuke.executeInMainThread(inpaint_node._set_node_job_id, args=(name, job_id))
            job = client.wait(job_id, timeout_seconds=None,
                              cancel_requested=lambda: inpaint_node._export_cancelled(name))
            if job["status"] == "cancelled":
                nuke.executeInMainThread(_set_busy, args=(name, False))
                nuke.executeInMainThread(_set_status, args=(name, "Prompt improvement cancelled."))
                return
            if job["status"] != "succeeded":
                raise RuntimeError(_job_error_text(job))
            result = job["result"]
            used_image = result.get("metadata", {}).get("image_context_used")
            mode = "locally using the crop and mask" if used_image else "locally using text"
            nuke.executeInMainThread(_apply_improved_prompt,
                args=(name, original, str(result["prompt"]), job_id, mode,
                      frame_context if used_image else None))
        except Exception as exc:  # noqa: BLE001 - background operation boundary
            nuke.executeInMainThread(_set_busy, args=(name, False))
            nuke.executeInMainThread(_set_status, args=(name, f"Prompt improvement failed: {exc}"))

    threading.Thread(target=work, name="kyven-prompt-enhance", daemon=True).start()


def restore_prompt() -> None:
    node = _nuke().thisNode()
    if node["original_prompt"].value():
        node["prompt"].setValue(node["original_prompt"].value())


def reset_system_prompt() -> None:
    from kyven.generative_fill.prompts import DEFAULT_SYSTEM_PROMPT
    _nuke().thisNode()["qwen_system_prompt"].setValue(DEFAULT_SYSTEM_PROMPT)


def install_runtime() -> None:
    from kyven_nuke.model_manager import install_model
    install_model(_model_id(_nuke().thisNode()))


def open_model_manager() -> None:
    from kyven_nuke.model_manager import show_model_manager
    show_model_manager(_model_id(_nuke().thisNode()))


def smooth_removal_edges() -> None:
    node = _nuke().thisNode()
    if _model_id(node) != MAGE_PROVIDER_ID:
        _set_status(str(node.fullName()), "Select Mage before applying the removal edge preset.")
        return
    # Compatibility for old serialized buttons; never alter generation settings.
    node["fill_blend_margin"].setValue(32)
    node["edge_softness"].setValue(24)
    _set_status(str(node.fullName()), "Result mask adjusted after generation.")


def knob_changed() -> None:
    nuke = _nuke()
    node = nuke.thisNode()
    knob = nuke.thisKnob().name()
    if knob == "prompt" and nuke.GUI and node.shown() and "fill_prompt_editor" in node.knobs():
        editor = node["fill_prompt_editor"].getObject()
        if editor is not None:
            editor.updateValue()
        context.request_refresh(node)
        return
    from kyven_nuke.input_cache import scope_changed
    if scope_changed(node, knob):
        return
    if knob == "show_fill_context":
        context.toggle_preview()
        return
    if knob in {"context_padding", "mage_focus_small_additions", "fill_mage_detail_pass", "fill_edit_area",
                "fill_operation", "prompt"}:
        context.request_refresh(node)
    elif knob in context.SETTINGS:
        context.hide_preview(node)
    if knob == "fill_expand_sampling":
        _update_sampling_controls(node)
    if knob == "fill_mage_detail_pass" and "fill_mage_detail_strength" in node.knobs():
        node["fill_mage_detail_strength"].setEnabled(bool(node["fill_mage_detail_pass"].value()))
    if knob in post.LIVE_CONTROLS:
        enabled = node["fill_color_mode"].value() != "Off"
        for name in ("fill_color_match", "fill_match_luminance", "fill_match_chroma"):
            node[name].setEnabled(enabled)
        _set_status(str(node.fullName()),
                    "Live Result Mask adjustment. Write this Group to save the final look."
                    if post.crop_ready(node) else
                    "Generate once to enable live Lab Color Match and edge adjustment for this frame.")
        return
    if knob == "working_resolution":
        node["working_size"].setValue(int(node["working_resolution"].value()))
        _set_status(str(node.fullName()), "Processing resolution changed. Generate again to apply.")
        return
    if knob == "fill_edit_area":
        _ensure_model_control(node)
        _set_status(str(node.fullName()), "Edit area changed. Process the frame to generate this edit.")
    if knob == "model":
        model = _model_id(node)
        base = model == BASE_PROVIDER_ID
        node["steps"].setValue(DEFAULT_STEPS.get(model, 4))
        node["moss_guidance"].setEnabled(base)
        _ensure_model_control(node)
    if knob in {"inputChange", "crop_mode", "processing_roi"}:
        from kyven_nuke.node import _clamp_bbox_knob
        _clamp_bbox_knob(node, "processing_roi", inpaint_node.SOURCE_INPUT)
    masked = not inpaint_node.full_frame_selected(node)
    node["processing_roi"].setVisible(masked and node["crop_mode"].value() == "manual")
    node["context_padding"].setVisible(masked and node["crop_mode"].value() == "auto")
    if knob in {"crop_mode", "fill_operation"}:
        _update_addition_control(node)
    if knob == "fill_color_mode":
        node["fill_color_match"].setEnabled(node["fill_color_mode"].value() != "Off")
        if "fill_color_radius" in node.knobs():
            node["fill_color_radius"].setEnabled(node["fill_color_mode"].value() in {"Auto", "Background"})
    if knob in {"fill_blend_margin", "fill_mask_overlap", "fill_expand_sampling", "edge_softness", "fill_color_mode",
                "fill_color_match", "fill_color_radius", "context_padding", "working_size",
                "prompt", "fill_operation", "seed", "steps", "mask_threshold", "invert_mask", "mask_grow",
                "mage_focus_small_additions", "fill_mage_detail_pass", "fill_mage_detail_strength", "flux_background_guide",
                "crop_mode", "processing_roi", "in_colorspace", "profile"}:
        _set_status(str(node.fullName()), "Fill settings changed. Process Current Frame to update the cached result.")
    if knob == "in_colorspace":
        inpaint_node._configure_color_io(node)
    if knob in {"cache_root", "inpaint_name", "cache_version"}:
        from kyven_nuke.node import _defer_ui_action
        _defer_ui_action(inpaint_node._apply_inpaint_cache_fields, str(node.fullName()))


def _ensure_fill_graph(node: Any) -> None:
    """Keep original float Source and alpha outside the artist mask in Nuke."""
    nuke = _nuke()
    ensure_prompt_layout(node)
    context.ensure_controls(node)
    _ensure_model_control(node)
    inpaint_node._configure_color_io(node)
    node.begin()
    try:
        source = nuke.toNode("Source")
        mask = nuke.toNode("KyvenInpaintMaskChannel")
        # Match Source coordinates before building either the sampling mask or
        # the blend alpha. A black border prevents Nuke extending edge pixels
        # when the mask has a smaller format or bounding box than Source.
        bounded = nuke.toNode("KyvenFillMaskBlackOutside") or nuke.nodes.BlackOutside(
            name="KyvenFillMaskBlackOutside")
        bounded.setInput(0, mask)
        aligned = nuke.toNode("KyvenFillModelMaskFormat") or nuke.nodes.Copy(
            name="KyvenFillModelMaskFormat")
        aligned.setInput(0, source)
        aligned.setInput(1, bounded)
        for i, channel in enumerate(("red", "green", "blue", "alpha")):
            aligned[f"from{i}"].setValue(f"rgba.{channel}")
            aligned[f"to{i}"].setValue(f"rgba.{channel}")
        full = nuke.toNode("KyvenFillFullMask") or nuke.nodes.Shuffle(name="KyvenFillFullMask")
        full.setInput(0, source)
        for channel in ("red", "green", "blue", "alpha"):
            full[channel].setValue("white")
        export_mask = nuke.toNode("KyvenFillInputArea") or nuke.nodes.Switch(name="KyvenFillInputArea")
        export_mask.setInput(0, aligned)
        export_mask.setInput(1, full)
        export_mask["which"].setExpression("parent.fill_edit_area")
        combined = nuke.toNode("KyvenInpaintCombined")
        if combined is not None:
            combined.setInput(1, export_mask)
        else:
            nuke.toNode("KyvenInpaintMaskWrite").setInput(0, export_mask)
        nuke.toNode("KyvenModelMaskThreshold").setInput(0, aligned)
        permission = nuke.toNode("KyvenFillPermission") or nuke.nodes.Expression(name="KyvenFillPermission")
        permission.setInput(0, aligned)
        for i, channel in enumerate(("r", "g", "b", "a")):
            value = f"(parent.invert_mask ? 1-{channel} : {channel})"
            permission[f"expr{i}"].setValue(
                f"({value} > 0 && (parent.fill_uses_alpha || {value} >= parent.mask_threshold)) ? clamp({value},0,1) : 0")
        effective = nuke.toNode("KyvenEffectiveMask")
        effective.setInput(0, permission)
        effective["which"].clearAnimated()
        effective["which"].setValue(0)
        nuke.toNode("KyvenProcessedMaskSwitch").setInput(0, permission)
        support = nuke.toNode("KyvenFillMaskSupport") or nuke.nodes.Expression(name="KyvenFillMaskSupport")
        support.setInput(0, permission)
        for i, channel in enumerate(("r", "g", "b", "a")):
            support[f"expr{i}"].setValue(f"{channel}>0 ? 1 : 0")
        expanded_support = nuke.toNode("KyvenFillBlendSupport") or nuke.nodes.FilterErode(name="KyvenFillBlendSupport")
        expanded_support.setInput(0, support)
        expanded_support["channels"].setValue("rgba")
        expanded_support["size"].setExpression("-parent.fill_blend_margin")
        clipped_mask = nuke.toNode("KyvenFillClippedMask") or nuke.nodes.Merge2(
            name="KyvenFillClippedMask", operation="multiply")
        clipped_mask.setInput(0, nuke.toNode("KyvenProcessedMaskSwitch"))
        clipped_mask.setInput(1, expanded_support)
        nuke.toNode("KyvenPatchMaskAlpha").setInput(1, clipped_mask)
        public_mask = nuke.toNode("KyvenFillPublicMask") or nuke.nodes.Switch(name="KyvenFillPublicMask")
        public_mask.setInput(0, permission)
        public_mask.setInput(1, clipped_mask)
        public_mask["which"].setExpression("parent.fill_blend_margin>0")
        nuke.toNode("KyvenGeneratedPatch").setInput(1, public_mask)
        nuke.toNode("KyvenResultSourceAlpha").setInput(1, public_mask)
        sampling_union = nuke.toNode("KyvenFillSamplingUnion") or nuke.nodes.Merge2(name="KyvenFillSamplingUnion", operation="max")
        sampling_union.setInput(0, nuke.toNode("KyvenModelMaskGrow"))
        sampling_union.setInput(1, expanded_support)
        sampling_preview = nuke.toNode("KyvenFillSamplingPreview") or nuke.nodes.FilterErode(name="KyvenFillSamplingPreview")
        sampling_preview.setInput(0, sampling_union)
        sampling_preview["channels"].setValue("rgba")
        sampling_preview["size"].setExpression("-parent.fill_mask_overlap")
        model_mask = nuke.toNode("KyvenFillModelMask") or nuke.nodes.Switch(name="KyvenFillModelMask")
        model_mask.setInput(0, nuke.toNode("KyvenModelMaskGrow"))
        model_mask.setInput(1, support)
        model_mask.setInput(2, permission)
        model_mask.setInput(3, full)
        model_mask["which"].setExpression("parent.fill_edit_area ? 3 : (parent.fill_uses_alpha ? 2 : !parent.fill_expand_sampling)")
        nuke.toNode("KyvenInpaintModelMaskWrite").setInput(0, model_mask)
        composite = nuke.toNode("KyvenResultComposite")
        source_alpha = nuke.toNode("KyvenFillSafeSourceAlpha") or nuke.nodes.Expression(
            name="KyvenFillSafeSourceAlpha")
        source_alpha.setInput(0, source)
        source_alpha["channel0"].setValue("rgba.alpha")
        source_alpha["expr0"].setValue("1")
        # Channel availability can change upstream after this group is created.
        # Evaluate once as a knob expression, never as per-pixel Python.
        source_alpha["disable"].setExpression(
            '[python {int("rgba.alpha" in nuke.thisNode().input(0).channels())}]')
        preserve = nuke.toNode("KyvenFillSourceAlpha") or nuke.nodes.Copy(name="KyvenFillSourceAlpha")
        preserve.setInput(0, composite)
        preserve.setInput(1, source_alpha)
        preserve["from0"].setValue("rgba.alpha")
        preserve["to0"].setValue("rgba.alpha")
        output = nuke.toNode("KyvenOutputSwitch")
        output.setInput(0, preserve)
        output.setInput(6, model_mask)
        post.ensure_graph(node)
        # Set the data window to Source while keeping its format and origin.
        # Crop's pixel-edge mode adds a one-pixel black border to the bbox.
        bounds = node.node("KyvenFillOutputBounds") or nuke.nodes.Crop(
            name="KyvenFillOutputBounds", reformat=False, crop=False)
        bounds.setInput(0, output)
        for index, edge in enumerate(("x", "y", "r", "t")):
            bounds["box"].setExpression(f"Source.bbox.{edge}", index)
        node.node("Output").setInput(0, bounds)
        context.ensure_graph(nuke)
        # Retain the established output selector's other modes and cache plumbing.
    finally:
        node.end()


def create_generative_fill_node() -> Any:
    from kyven.generative_fill.prompts import DEFAULT_SYSTEM_PROMPT
    from kyven_nuke.preferences import default_model_index
    nuke = _nuke()
    node = inpaint_node.create_inpaint_node(for_fill=True)
    node["knobChanged"].setValue("")
    node.setName("KyvenGenerativeFill")
    node["kyven"].setLabel("Generative Fill")
    node["model"].setValues(list(MODEL_LABELS))
    node["model"].setValue(default_model_index("generative_fill", MODEL_IDS))
    node["model"].setEnabled(True)
    node["model_help"].setValue("Connect Source and Mask, enter an edit, then Process Current Frame. Install / Repair Model prepares the selected backend.")
    node["mask_help"].setValue("White alpha selects edits. Model Grow affects generation only; the original mask limits the result.")
    node["output_help"].setValue("Result keeps Source alpha and channels. RGB outside the input mask comes from the original Nuke Source.")
    node["roi_help"].setValue("Auto crops to the mask plus Context Padding. Working Size limits GPU memory; the patch returns at Source resolution.")
    node["inpaint_name"].setValue(node.name())
    node["inpaint_name"].setLabel("Cache Name")
    for name in ("refresh_models", "quality_mode", "refinement_steps", "refinement_strength",
                 "refinement_scales", "refinement_help", "preprocess_mask", "live_mode",
                 "live_interval", "live_help"):
        if name in node.knobs():
            node[name].setVisible(False)
    node["live_mode"].setValue(False)
    node["live_mode"].setEnabled(False)
    node["preprocess_mask"].setValue(True)
    node["quality_mode"].setValue(0)
    node["context_padding"].setValue(256)
    node["edge_softness"].setValue(0)

    prompt = nuke.Multiline_Eval_String_Knob("prompt", "Prompt")
    prompt.setTooltip("Describe the edit: remove, add, replace or modify. Russian is translated automatically. The mask limits where pixels may change.")
    node.addKnob(prompt)
    _place_knob_after(node, "prompt", "kyven_title")
    for name, label, action, anchor in (
        ("improve_prompt", "Improve Prompt", "improve_prompt", "prompt"),
        ("restore_prompt", "Restore Original", "restore_prompt", "improve_prompt"),
        ("install_fill_runtime", "Install Runtime", "install_runtime", "open_model_manager"),
    ):
        node.addKnob(nuke.PyScript_Knob(name, label, f"kyven_nuke.generative_fill_node.{action}()"))
        _place_knob_after(node, name, anchor)
    seed = nuke.Double_Knob("seed", "Seed")
    seed.setRange(0, 2**32 - 1)
    seed.setValue(42)
    node.addKnob(seed)
    _place_knob_after(node, "seed", "restore_prompt")
    original = nuke.String_Knob("original_prompt", "Original Prompt")
    original.setVisible(False)
    node.addKnob(original)
    node["process_frame"].setLabel("Process Current Frame")
    node["process_frame"].setValue("kyven_nuke.generative_fill_node.process_current_frame()")
    node["process_range"].setLabel("Process Frame Range")
    node["process_range"].setValue("kyven_nuke.generative_fill_node.process_frame_range()")

    node.addKnob(nuke.Tab_Knob("advanced", "Advanced"))
    _add_section(nuke, node, "fill_generation_section", "GENERATION / 8 GB MEMORY")
    for name, label, default, low, high, tip in (
        ("working_size", "Processing Resolution", 512, 256, 1024, "Maximum side of the cropped region in pixels; the output retains Source resolution. Lower values are faster and use less VRAM."),
        ("fill_mask_overlap", "Generation Overlap", 32, 0, 128, "Source pixels generated beyond the artist mask to keep model transitions away from the compositing boundary. Output remains limited to the original mask."),
        ("steps", "Diffusion Steps", 4, 2, 50, "MOSS AnyPaint uses 8 steps. Mage and distilled Klein use 4 steps."),
        ("thinking_steps", "LanPaint Thinking Steps", 2, 1, 8, "Extra conditional sampling iterations. More improves some edits but increases generation time."),
        ("lanpaint_early_stop", "Early Stop", 1, 0, 29, "Skip thinking iterations during this many final diffusion steps. Must be smaller than Diffusion Steps."),
        ("vae_tile_size", "VAE Tile Size", 256, 128, 512, "Smaller decode tiles reduce temporary GPU memory."),
        ("generation_timeout", "Generation Timeout (s)", 1800, 30, 7200, "Cancel and unload the worker if a generation exceeds this limit."),
    ):
        knob = nuke.Int_Knob(name, label)
        knob.setRange(low, high)
        knob.setValue(default)
        knob.setTooltip(tip)
        _add_knob(nuke, node, knob)
    retry = nuke.Boolean_Knob("oom_retry", "Retry Smaller After Memory Error")
    retry.setValue(True)
    retry.setTooltip("Retry once with a smaller working crop. The original output mask stays unchanged.")
    _add_knob(nuke, node, retry)
    for name, label, default, low, high in (
        ("moss_guidance", "MOSS Guidance", 4.0, 1.0, 10.0),
        ("lanpaint_step_size", "Langevin Step Size", 0.2, 0.001, 1),
        ("lanpaint_friction", "Friction", 15, 0.1, 50),
        ("lanpaint_strength", "Constraint Strength", 8, 0.1, 32),
        ("lanpaint_beta", "Noise Beta", 1, 0.01, 4),
    ):
        knob = nuke.Double_Knob(name, label)
        knob.setRange(low, high)
        knob.setValue(default)
        knob.setTooltip("Advanced LanPaint solver parameter. Restore defaults if the result becomes unstable.")
        _add_knob(nuke, node, knob)
    for name in ("profile", "mask_threshold", "mask_grow", "edge_softness", "edge_color_match"):
        knob = node[name]
        node.removeKnob(knob)
        _add_knob(nuke, node, knob)
    node["profile"].setValue("balanced")
    node["mask_grow"].setLabel("Model Mask Grow")
    node["mask_grow"].setRange(0, 128)
    node["mask_grow"].setTooltip("Grow the inference region only. Pixels outside the original artist mask remain unchanged.")
    node["edge_color_match"].setVisible(False)
    _add_section(nuke, node, "fill_color_section", "COLOR MATCHING")
    mode = nuke.Enumeration_Knob("fill_color_mode", "Color Matching",
                                 ["Auto", "Context", "Background", "Off"])
    mode.setTooltip("Auto calibrates to clean context and matches flat background surfaces for removals. Context preserves new subject colors. Background forces removal matching.")
    _add_knob(nuke, node, mode)
    strength = nuke.Double_Knob("fill_color_match", "Color Match Strength")
    strength.setRange(0, 1)
    strength.setValue(1)
    strength.setTooltip("0 keeps generated colors; 1 applies full calibration from clean Source context. Source pixels inside the removal mask are never used as a color reference.")
    _add_knob(nuke, node, strength)
    stitch = nuke.Enumeration_Knob("fill_seamless_blend", "Seamless Blend", ["Auto", "On", "Off"])
    stitch.setTooltip("Auto matches boundaries for removals and all Base edits. On also applies it to other additions/replacements and may change their colors. Off keeps standard masked compositing.")
    _add_knob(nuke, node, stitch)
    _add_section(nuke, node, "qwen_section", "PROMPT IMPROVEMENT")
    system = nuke.Multiline_Eval_String_Knob("qwen_system_prompt", "System Prompt")
    system.setValue(DEFAULT_SYSTEM_PROMPT)
    system.setTooltip("Instruction used only by Improve Prompt. Qwen is text-only and cannot inspect the source image.")
    _add_knob(nuke, node, system)
    for name, label, default, low, high in (
        ("qwen_max_tokens", "Maximum New Tokens", 192, 16, 512),
        ("qwen_timeout", "Prompt Timeout (s)", 600, 30, 1800),
    ):
        knob = nuke.Int_Knob(name, label)
        knob.setRange(low, high)
        knob.setValue(default)
        _add_knob(nuke, node, knob)
    for name, label, default, low, high in (
        ("qwen_temperature", "Temperature", 0.6, 0, 2),
        ("qwen_top_p", "Top P", 0.9, 0.01, 1),
    ):
        knob = nuke.Double_Knob(name, label)
        knob.setRange(low, high)
        knob.setValue(default)
        _add_knob(nuke, node, knob)
    _add_knob(nuke, node, nuke.PyScript_Knob("reset_qwen_system", "Reset System Prompt",
                 "kyven_nuke.generative_fill_node.reset_system_prompt()"))
    _add_knob(nuke, node, nuke.Multiline_Eval_String_Knob("improved_prompt", "Last Improved Prompt"))
    for name, tip in {
        "improve_prompt": "Improve a short instruction locally. The Qwen vision helper uses "
                          "the current crop and mask when installed, with text as the fallback.",
        "restore_prompt": "Restore the text that was present before the last successful Improve Prompt action.",
        "seed": "A fixed integer seed makes repeated generation reproducible with the same settings and runtime.",
        "install_fill_runtime": "Install or verify the selected model and all required components. Existing verified weights are reused.",
        "qwen_max_tokens": "Limit how much text Qwen can generate. Lower values are faster on CPU.",
        "qwen_timeout": "Stop prompt improvement and unload its worker when this time limit is reached.",
        "qwen_temperature": "Text sampling randomness. Zero selects deterministic greedy decoding.",
        "qwen_top_p": "Restrict text sampling to the smallest token set reaching this cumulative probability.",
        "reset_qwen_system": "Restore the default prompt-refinement instruction without changing the image prompt.",
        "improved_prompt": "Last Qwen result, including results saved when a newer artist edit prevented automatic replacement.",
        "edge_softness": "Feather the generated patch inward. Pixels outside the original input mask are preserved.",
    }.items():
        node[name].setTooltip(tip)
    _ensure_fill_graph(node)
    node["steps"].setValue(DEFAULT_STEPS.get(_model_id(node), 4))
    post.ensure_controls(node, _model_id(node) == MAGE_PROVIDER_ID)
    node["output_mode"].setValue(0)
    node["knobChanged"].setValue("kyven_nuke.generative_fill_node.knob_changed()")
    from .panel_layout import apply
    apply(node)
    return node
