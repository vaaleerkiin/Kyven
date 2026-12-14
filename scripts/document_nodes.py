"""Build the control reference from real Nuke nodes without running inference.

Run from the repository root with Nuke 16::

    Nuke16.0.exe --nukex -i -t scripts/document_nodes.py

This uses factory model defaults, ignoring the workstation's saved preferences.
It creates a new in-memory script; do not execute it in an artist's open script.
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]

import kyven_nuke  # noqa: F401 - serialized knob callbacks use this name
import nuke
from kyven_nuke import preferences

# No changes to preferences.json, installed models or an existing cache.
preferences.load_defaults = lambda: dict(preferences._FALLBACKS)

from kyven_nuke import (
    dlss_node,
    generative_fill_node,
    inpaint_node,
    ltx_alpha_node,
    ltx_clean_plate_node,
    node,
    refine_node,
    tracking_node,
)

# Headless documentation capture must not dispatch GUI-only Live timers.
dlss_node._schedule_live = lambda *args, **kwargs: None


# Editorial descriptions for native controls that have no tooltip.
CONTROL_HELP = {
    "ltx_model_manager": "Open the installer for the selected LTX tool or Clean Plate method.",
    "context_padding": "Extra source pixels around the mask bounds in Auto crop. Increase it when the model needs more surrounding detail.",
    "tracking_manager": "Open Model Manager to install the tracking weights.",
    "set_reference": "Use the playhead frame as the reference for this solve.",
    "go_reference": "Move the playhead to the reference frame.",
    "create_area": "Create a Roto for the TrackArea input. Draw around the features to track.",
    "create_occlusion": "Create a Roto for the Occlusion input. Draw over foreground objects that hide the feature.",
    "seed_area": "Place feature points inside the selected tracking area.",
    "show_point_preview": "Show the point preview in the Viewer.",
    "analyze_back": "Track from the reference towards the first frame of the range.",
    "analyze": "Track from the reference to both ends of the range.",
    "analyze_forward": "Track from the reference towards the last frame of the range.",
    "new_cache_version": "Select a new version before changing the solve to keep the previous result.",
    "status": "Shows the current operation, completion message or failure.",
    "point_box0": "Set the bounds of the first point's pattern in source pixels.",
    "max_auto_points": "Maximum number of points to place with Find Points in ROI / Matte.",
    "coast": "Number of frames a track may continue through missing observations.",
    "checkpoint": "Path to the local BootsTAPIR model used by AI Hybrid.",
    "key_correction": "Save a correction for the selected point on this frame.",
    "clear_correction": "Remove the selected point's correction on this frame.",
    "apply_surface_adjust": "Include the keyed surface adjustments in the planar result.",
    "commit_surface": "Save the edited surface corners on this frame.",
    "unkey_surface": "Remove the surface correction on this frame.",
    "prev_correction": "Move to the preceding keyed correction.",
    "next_correction": "Move to the next keyed correction.",
    "feature_count": "Number of feature points requested inside the planar tracking region.",
    "map_cache": "Choose a destination for the rendered STMap sequence.",
    "export_type": "Choose the native Nuke output to build with Create Node.",
}


def plain(value: object) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", str(value)))
    return " ".join(text.split()).replace("|", "\\|")


def menu_label(value: object, choices: list[str]) -> object:
    for choice in choices:
        stored, separator, label = choice.partition("\t")
        if separator and value == stored:
            return f"{label} (stored: {stored})"
    return value


def capture(current, standard: set[str]) -> dict:
    controls = []
    for knob in current.allKnobs():
        if (knob.name() in standard or not knob.visible() or knob.name() in
                {"", "gizmo_file", "surface_draw_tools", "point_caption_link"}):
            continue
        if knob.Class() in {"Text_Knob", "Tab_Knob"}:
            continue
        resolved = current[knob.name()]
        choices = list(resolved.values()) if resolved.Class() == "Enumeration_Knob" else []
        action = (knob.Class() in {"PyScript_Knob", "Script_Knob"}
                  or knob.name().startswith("remove_"))
        value = "Action" if action else menu_label(resolved.value(), choices)
        choices = [choice.partition("\t")[2] if "\t" in choice else choice
                   for choice in choices]
        label = plain(knob.label()) or knob.name()
        if knob.name() == "point_editor":
            label, value = "Points", "Point editor"
        if knob.name() == "checkpoint":
            value = "Model folder / tapir / " + Path(str(value)).name
        if knob.name() == "cache_root" and value:
            cache_path = Path(str(value))
            if cache_path.is_relative_to(ROOT):
                value = cache_path.relative_to(ROOT).as_posix()
        if knob.name() == "area_shapes":
            value = "Roto shape editor"
        controls.append({"name": knob.name(), "label": label,
                         "value": value, "choices": choices, "help": plain(knob.tooltip()) or CONTROL_HELP.get(knob.name(), "")})
    conditional = []
    if "range_mode" in current.knobs():
        range_mode = current["range_mode"].value()
        scope = current.knob("input_cache_scope")
        scope_value = scope.value() if scope else None
        visible = {item["name"] for item in controls}
        try:
            if scope:
                scope.setValue("Frame Range")
            current["range_mode"].setValue("Custom")
            for name in ("range_mode", "range_first", "range_last", "first_frame",
                         "last_frame", "first", "last", "process_range"):
                knob = current.knob(name)
                if knob and name not in standard and name not in visible and knob.visible():
                    when = ("Range = Custom" if name not in {"range_mode", "process_range"}
                            else "Frame Scope = Frame Range")
                    purpose = {"process_range": "Process every frame in the selected range.",
                               "range_mode": "Choose Global, Input or Custom."}.get(name)
                    if purpose is None:
                        purpose = ("First included frame." if "first" in name else "Last included frame.")
                    conditional.append((plain(knob.label()), when, purpose))
        finally:
            current["range_mode"].setValue(range_mode)
            if scope:
                scope.setValue(scope_value)
    inputs = sorted(
        ({"index": int(child["number"].value()), "label": child.name()}
         for child in current.nodes() if child.Class() == "Input"),
        key=lambda item: item["index"],
    )
    return {"name": current.name(), "inputs": inputs, "controls": controls, "conditional": conditional}


def main() -> None:
    standard_node = nuke.nodes.Group()
    standard = set(standard_node.knobs())
    nuke.delete(standard_node)
    records = []
    factories = [
        ("Segment", "SEGMENT.md", node.create_segment_node),
        ("Refine", "REFINE.md", refine_node.create_refine_node),
        ("Inpaint", "INPAINT.md", inpaint_node.create_inpaint_node),
        ("Generative Fill / MOSS AnyPaint", "GENERATIVE_FILL.md",
         generative_fill_node.create_generative_fill_node),
        ("DLSS", "DLSS.md", dlss_node.create_dlss_node),
        ("LTX Alpha Gen", "LTX_ALPHA.md", ltx_alpha_node.create_ltx_alpha_node),
        ("LTX Clean Plate", "LTX_CLEAN_PLATE.md", ltx_clean_plate_node.create_ltx_clean_plate_node),
        ("MiniMax H3 Inpaint", "MINIMAX_INPAINT.md", ltx_clean_plate_node.create_minimax_inpaint_node),
    ]
    for title, guide, create in factories:
        for selected in nuke.selectedNodes():
            selected.setSelected(False)
        current = create()
        records.append((title, guide, capture(current, standard)))
        if title == "Generative Fill / MOSS AnyPaint":
            for model_id in (generative_fill_node.MAGE_PROVIDER_ID, generative_fill_node.PROVIDER_ID):
                current["model"].setValue(generative_fill_node.MODEL_LABELS[generative_fill_node.MODEL_IDS.index(model_id)])
                generative_fill_node._ensure_model_control(current)
                records.append((f"Generative Fill / {current['model'].value()}", guide,
                                capture(current, standard)))

    for title, factory in (("Point Tracker", tracking_node.create_point_tracker),
                           ("Planar Tracker", tracking_node.create_planar_tracker)):
        for selected in nuke.selectedNodes():
            selected.setSelected(False)
        records.append((title, "TRACKING.md", capture(factory(), standard)))

    nuke.pluginAddPath(str(ROOT / "plugins/Cattery/WAFT"))
    current = nuke.createNode("WAFT", inpanel=False)
    records.append(("WAFT SmartVector", "WAFT.md", capture(current, standard)))

    lines = ["# Nuke control reference", "",
             ("[Documentation home](README.md) · [Visual node guide](NODES.md) · "
              "[Shared workflow](NUKE.md)"), "",
             (f"Captured from new nodes in Nuke {nuke.NUKE_VERSION_STRING} with "
              "factory model preferences and no inputs. No inference was run."), "",
             ("Generated by [document_nodes.py](../scripts/document_nodes.py). "
              "Rerun with `Nuke16.0.exe --nukex -i -t scripts/document_nodes.py` "
              "after changing controls."), "",
             ("Tables list visible editable controls and buttons. A control may be disabled "
             "until its input or mode is available. Context-dependent controls can appear "
             "after changing a mode; use the linked task guide for their behavior. "
             "Saved scripts and Model Manager defaults can differ from these factory values."), ""]
    for title, guide, record in records:
        lines.extend([f"## {title}", "", f"[Task guide]({guide})", "",
                      "Inputs: " + ", ".join(f"`{i['index']}` {i['label']}" for i in record["inputs"])
                      + ".", "", "| Control | Initial value / action | What it does |",
                      "| --- | --- | --- |"])
        for item in record["controls"]:
            value = plain(item["value"])
            if len(value) > 100:
                value = "See editable text in node"
            help_text = item["help"]
            if item["choices"]:
                help_text += " Choices: " + "; ".join(plain(v) for v in item["choices"]) + "."
            lines.append(f"| **{item['label']}** (`{item['name']}`) | {value or 'Empty'} | {help_text} |")
        lines.append("")
        if record["conditional"]:
            lines.extend(["| Additional range control | Shown when | What it does |",
                          "| --- | --- | --- |"])
            for label, when, purpose in record["conditional"]:
                lines.append(f"| **{label}** | {when} | {purpose} |")
            lines.append("")
    (ROOT / "docs/NODE_CONTROLS.md").write_text("\n".join(lines), encoding="utf-8")
    report = ROOT / ".runtime/documentation-capture/nodes.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"nuke": nuke.NUKE_VERSION_STRING, "nodes": records},
                                 indent=2, default=str), encoding="utf-8")
    print(f"Documented {len(records)} node/model layouts: {report}", flush=True)


if __name__ == "__main__":
    main()
