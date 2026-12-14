"""Exercise real cached native Mage controls with synthetic pixels, no inference."""
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]
import kyven_nuke  # noqa: F401 - Nuke knob callbacks
import nuke
from kyven_nuke import generative_fill_context as context
from kyven_nuke import generative_fill_node as fill
from kyven_nuke import generative_fill_post as post
from kyven_nuke import inpaint_node
from kyven_nuke.color_management import set_data_io
from kyven_nuke.node import _begin_node_operation

destination = Path(os.environ["KYVEN_FILL_POST_REPORT"])
report = {"checks": []}


def check(label, condition):
    assert condition, label
    report["checks"].append(label)


try:
    fmt = nuke.addFormat("96 64 0 0 96 64 1 MagePostTest")
    base = nuke.nodes.Constant(format=fmt.name())
    source = nuke.nodes.Expression(inputs=[base], expr0="x/64-0.2", expr1="y/64+1",
                                   expr2="0.123456789", expr3="0.37")
    mask = nuke.nodes.Expression(inputs=[base], expr0="0", expr1="0", expr2="0",
                                 expr3="x>=24 && x<72 && y>=16 && y<48")
    node = fill.create_generative_fill_node()
    node["model"].setValue(fill.MODEL_LABELS[1])
    node.setInput(1, source)
    node.setInput(0, mask)
    node["edge_softness"].setValue(0)
    node["prompt"].setValue("Remove the mark.\nKeep the background.")
    names = list(node.knobs())
    prompt_index = names.index("fill_prompt_heading")
    check("prompt occupies its own row and the two actions share the next",
          names[prompt_index:prompt_index + 6]
          == ["fill_prompt_heading", "prompt", "fill_prompt_editor", "improve_prompt", "restore_prompt", "seed"]
          and not node["prompt"].visible() and node["fill_prompt_editor"].getFlag(nuke.ENDLINE)
          and node["improve_prompt"].getFlag(nuke.STARTLINE) and not node["restore_prompt"].getFlag(nuke.STARTLINE))
    check("context padding is a slider and detail controls follow the preview",
          isinstance(node["context_padding"], nuke.Double_Knob)
          and list(node.knobs()).index("show_fill_context") < list(node.knobs()).index("fill_mage_detail_pass")
          < list(node.knobs()).index("fill_mage_detail_strength"))
    node["fill_mage_detail_pass"].setValue(False)
    check("turning off the detail pass disables its strength", not node["fill_mage_detail_strength"].enabled())
    node["fill_mage_detail_pass"].setValue(True)
    check("Fill has no Mask block and keeps mask inversion in Advanced",
          all(not node[key].visible() for key in ("mask_section", "mask_help", "preview_model_mask"))
          and list(node.knobs()).index("advanced") < list(node.knobs()).index("invert_mask"))
    nuke.frame(1)
    class QuietTimer:
        def __init__(self, _delay, _callback):
            pass

        def start(self):
            pass

    timer, request = context.threading.Timer, context._request_preview
    requested = []
    name = node.fullName()
    try:
        context.threading.Timer = QuietTimer
        context._request_preview = requested.append
        node["show_fill_context"].setValue(True)
        check("clicking Show Model Context defers export until after the knob callback", not requested)
        context._apply_refresh(name, context._preview_updates[name])
        check("a fresh node can dispatch its first preview", requested == [node])
    finally:
        context.threading.Timer, context._request_preview = timer, request
        context.hide_preview(node)

    sample_channel = "rgba.red"
    viewer_input = nuke.nodes.NoOp(inputs=[node])
    real_active_viewer = nuke.activeViewer

    class PreviewViewer:
        def node(self):
            return viewer_input

        def activeInput(self):
            return 0

        def activateInput(self, slot):
            assert slot == 0

    nuke.activeViewer = PreviewViewer
    context._set_show(node, True)
    assert _begin_node_operation(node)
    context._finish(node.fullName(), 1, context._signature(node), {
        "processing_roi": {"x0": 20, "y0": 8, "x1": 80, "y1": 52, "source_height": 64,
                           "width": 60, "height": 44},
        "working_size": [64, 48], "reference_max_side": 64, "detail_roi": [12, 9, 38, 33],
    })
    nuke.activeViewer = real_active_viewer
    overlay = viewer_input.input(0)
    check("context preview is active in the Viewer", node["show_fill_context"].value()
          and overlay != node and overlay.input(0) == source)
    context_file = destination.with_name("context-preview.exr")
    context_write = nuke.nodes.Write(inputs=[overlay], file=context_file.as_posix(), file_type="exr")
    context_write["datatype"].setValue("32 bit float")
    set_data_io(context_write)
    nuke.execute(context_write, 1, 1)
    context_read = nuke.nodes.Read(file=context_file.as_posix())
    set_data_io(context_read)
    check("context viewer preserves the Source RGB inside the crop",
          context_read.sample(sample_channel, 50.5, 28.5) == source.sample(sample_channel, 50.5, 28.5))
    check("context viewer marks the detail crop in orange",
          abs(context_read.sample(sample_channel, 32.5, 30.5) - 1.0) < 1e-6
          and abs(context_read.sample("rgba.green", 32.5, 30.5) - .65) < 1e-6)
    check("context viewer dims outside the crop",
          abs(context_read.sample(sample_channel, 88.5, 28.5)
              - source.sample(sample_channel, 88.5, 28.5) * .25) < 1e-6)
    check("the overlay never changes the Group output",
          node.node("Output").input(0) == node.node("KyvenFillOutputBounds")
          and node.node("KyvenFillOutputBounds").input(0) == node.node("KyvenOutputSwitch")
          and abs(node.sample(sample_channel, 88.5, 28.5)
                  - source.sample(sample_channel, 88.5, 28.5)) < 1e-6)
    context_write.setInput(0, None)
    timer, request = context.threading.Timer, context._request_preview
    requested = []
    try:
        context.threading.Timer = QuietTimer
        context._request_preview = requested.append
        name = node.fullName()
        node["context_padding"].setValue(275)
        first = context._preview_updates[name]
        node["context_padding"].setValue(283)
        latest = context._preview_updates[name]
        context._apply_refresh(name, first)
        context._apply_refresh(name, latest)
        check("moving Context Padding keeps the preview on and refreshes only the last value",
              node["show_fill_context"].value() and requested == [node])
        node["fill_mage_detail_pass"].setValue(False)
        context._apply_refresh(name, context._preview_updates[name])
        check("disabling the detail pass keeps the Viewer preview active",
              node["show_fill_context"].value() and not node["fill_mage_detail_strength"].enabled()
              and requested == [node, node])
        node["fill_mage_detail_pass"].setValue(True)
        context._apply_refresh(name, context._preview_updates[name])
        node["mage_focus_small_additions"].setValue(False)
        context._apply_refresh(name, context._preview_updates[name])
        original_prompt = node["prompt"].getText()
        node["prompt"].setValue("Add a key.")
        context._apply_refresh(name, context._preview_updates[name])
        check("the small addition option and edit instruction both refresh the active preview",
              node["show_fill_context"].value() and len(requested) == 5)
        node["prompt"].setValue(original_prompt)
    finally:
        context.threading.Timer, context._request_preview = timer, request
    crop_mode = str(node["crop_mode"].value())
    node["crop_mode"].setValue("full")
    check("changing crop settings restores the original Viewer branch",
          not node["show_fill_context"].value() and viewer_input.input(0) == node)
    check("closing the Viewer preview preserves the detail pass", node["fill_mage_detail_pass"].value())
    node["crop_mode"].setValue(crop_mode)
    node["fill_blend_margin"].setValue(128)
    node["edge_softness"].setValue(104.5)
    node["output_mode"].setValue(1)
    for mode in ("Result + Mask Alpha", "Blend Mask Preview"):
        node["fill_preview_blend_mask"].setValue(mode == "Blend Mask Preview")
        bbox = node.bbox()
        check(f"{mode} keeps the Source bounding box with large Grow and Blur",
              (bbox.x(), bbox.y(), bbox.w(), bbox.h()) == (0, 0, 96, 64))
    node["fill_preview_blend_mask"].setValue(False)
    node["output_mode"].setValue(0)
    node["edge_softness"].setValue(0)
    node["fill_blend_margin"].setValue(0)
    def forbidden_server():
        raise AssertionError("A live look adjustment requested the inference server")
    fill.ensure_server = forbidden_server
    check("ordinary blur is disabled by default", node["edge_softness"].value() == 0)
    check("Mage hides generation growth and cutoff", all(not node[k].visible()
          for k in ("mask_grow", "mask_threshold", "fill_mask_overlap")))
    check("no compound removal preset", "fill_smooth_removal" not in node.knobs()
          or not node["fill_smooth_removal"].visible())
    names = list(node.knobs())
    check("result mask block follows output", names.index("output_help")
          < names.index("fill_result_mask_section") < names.index("fill_blend_margin")
          < names.index("edge_softness") < names.index("fill_preview_blend_mask"))
    node["fill_preview_blend_mask"].setValue(True)
    check("result mask can be previewed before generation", node.sample("rgba.red", 48.5, 32.5) == 1
          and node.sample("rgba.red", 1.5, 1.5) == 0 and not node.error())
    node["fill_preview_blend_mask"].setValue(False)
    model_input = node.node("KyvenInpaintModelMaskWrite").input(0)
    samples = [(x+.5, 32.5) for x in range(96)]
    model_before = [model_input.sample("rgba.red", x, y) for x, y in samples]
    check("model export has no implicit growth", model_before ==
          [int(24 <= x < 72) for x in range(96)])
    check("preview uses the exact exported mask", node.node("KyvenOutputSwitch").input(6) == model_input)
    check("active model choices", list(node["model"].values()) == list(fill.MODEL_LABELS))
    check("resolution is a visible dropdown", node["working_resolution"].visible()
          and not node["working_size"].visible())
    check("Mage menu reaches native 2048 maximum", "2048" in node["working_resolution"].values())
    node["working_resolution"].setValue("2048")
    check("menu sends pixels rather than enum index", node["working_size"].value() == 2048)
    patch = destination.with_name("raw.0001.png")
    matched = destination.with_name("raw.0001.lab.png")
    constant = nuke.nodes.Constant(format=fmt.name())
    writer = nuke.nodes.Write(inputs=[constant], file_type="png")
    writer["channels"].setValue("rgba")
    set_data_io(writer)
    for path, color in ((patch, [.8, .2, .2, 1]), (matched, [.2, .8, .3, 1])):
        constant["color"].setValue(color)
        writer["file"].setValue(path.as_posix())
        nuke.execute(writer, 1, 1)
    nuke.frame(1)
    inpaint_node._set_patch(node, patch)
    check("actual paired files activate native controls", bool(node["fill_native_ready"].value()))
    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in (patch, matched)}
    before = node.sample("rgba.red", 48.5, 32.5)
    node["fill_color_match"].setValue(0)
    raw = node.sample("rgba.red", 48.5, 32.5)
    check("strength changes cached RGB", abs(before-raw) > .1)
    node["fill_color_match"].setValue(1)
    node["fill_match_luminance"].setValue(0)
    a = node.node("KyvenFillLabMix").sample("rgba.red", 48.5, 32.5)
    b = node.node("KyvenFillRawLab").sample("rgba.red", 48.5, 32.5)
    check("luminance can remain raw", abs(a-b) < 1e-6)
    node["fill_match_chroma"].setValue(0)
    for channel in ("rgba.green", "rgba.blue"):
        check("chroma can remain raw " + channel,
              abs(node.node("KyvenFillLabMix").sample(channel, 48.5, 32.5)
                  - node.node("KyvenFillRawLab").sample(channel, 48.5, 32.5)) < 1e-6)
    node["fill_color_mode"].setValue("Off")
    check("Off bypasses Lab roundtrip", abs(node.sample("rgba.red", 48.5, 32.5)-raw) < 1e-6)
    node["fill_preview_blend_mask"].setValue(True)
    edge_before = node.sample("rgba.red", 24.5, 32.5)
    node["edge_softness"].setValue(8)
    edge_after = node.sample("rgba.red", 24.5, 32.5)
    check("edge softness changes native alpha", edge_before > .99 and 0 <= edge_after < .8)
    check("blend mask alpha equals its grayscale preview",
          abs(node.sample("rgba.alpha", 24.5, 32.5)-edge_after) < 1e-6)
    check("ordinary blur extends across the original edge", 0 < node.sample("rgba.red", 23.5, 32.5) < .5)
    reference = nuke.nodes.Blur(inputs=[node.node("KyvenFillPermission")])
    reference["channels"].setValue("rgba")
    reference["filter"].setValue("gaussian")
    reference["size"].setValue(8)
    check("blur matches ordinary native Gaussian Blur without automatic erosion", all(
        abs(node.sample("rgba.red", x, y)-reference.sample("rgba.red", x, y)) < 1e-6
        for x, y in samples))
    node["edge_softness"].setValue(0)
    node["fill_blend_margin"].setValue(4)
    check("positive grow expands result alpha", node.sample("rgba.red", 22.5, 32.5) > .99)
    node["fill_blend_margin"].setValue(-4)
    check("negative grow erodes result alpha", node.sample("rgba.red", 26.5, 32.5) == 0)
    check("post mask controls never alter exported model pixels", model_before ==
          [model_input.sample("rgba.red", x, y) for x, y in samples])
    node["mask_grow"].setValue(18)
    node["mask_threshold"].setValue(.8)
    node["fill_mask_overlap"].setValue(32)
    check("hidden legacy controls cannot modify Mage model export", model_before ==
          [model_input.sample("rgba.red", x, y) for x, y in samples])
    node["fill_blend_margin"].setValue(0)
    node["edge_softness"].setValue(8)
    node["fill_preview_blend_mask"].setValue(False)
    for x, y in ((1.5, 1.5), (90.5, 60.5)):
        for channel in ("rgba.red", "rgba.green", "rgba.blue", "rgba.alpha"):
            check(f"float Source stays exact {channel} {x},{y}",
                  node.sample(channel, x, y) == source.sample(channel, x, y))
    check("Result preserves Source alpha inside edit", node.sample("rgba.alpha", 48.5, 32.5)
          == source.sample("rgba.alpha", 48.5, 32.5))
    check("no patch writes while adjusting look", all(
        hashlib.sha256(path.read_bytes()).hexdigest() == sha for path, sha in hashes.items()))
    node["fill_color_mode"].setValue("Lab")
    node["fill_match_luminance"].setValue(1)
    node["fill_match_chroma"].setValue(1)
    node["edge_softness"].setValue(0)
    old_pixel = node.sample("rgba.red", 48.5, 32.5)
    constant["color"].setValue([.7, .3, .8, 1])
    writer["file"].setValue(matched.as_posix())
    nuke.execute(writer, 1, 1)
    inpaint_node._set_patch(node, patch)
    check("reprocessing reloads the matched sidecar at the same path",
          abs(node.sample("rgba.red", 48.5, 32.5)-old_pixel) > .1)
    second = patch.with_name("raw.0002.png")
    second.write_bytes(patch.read_bytes())
    inpaint_node._set_patch(node, patch.with_name("raw.%04d.png"), 1, 2)
    nuke.frame(2)
    check("a missing partner does not activate another frame's Lab patch",
          not node["fill_native_ready"].valueAt(2))
    check("result mask remains live with only the raw patch", node["fill_crop_ready"].valueAt(2))
    check("missing partner falls back without a graph error", not node.error())
    check("a missing partner renders the raw fallback",
          abs(node.sample("rgba.red", 48.5, 32.5)-raw) < 1e-6)
    nuke.frame(1)
    check("timeline returns to the prepared pair", node["fill_native_ready"].valueAt(1))
    inpaint_node._set_patch(node, patch)
    coverage = nuke.nodes.Expression(inputs=[constant], expr3="x>=40 && x<80")
    writer.setInput(0, coverage)
    for path in (patch, matched):
        writer["file"].setValue(path.as_posix())
        nuke.execute(writer, 1, 1)
    inpaint_node._set_patch(node, patch)
    node["edge_softness"].setValue(8)
    node["fill_preview_blend_mask"].setValue(True)
    check("crop coverage does not introduce extra inward erosion",
          node.sample("rgba.red", 40.5, 32.5) > .99)
    check("manual crop coverage cannot expose ungenerated pixels",
          node.sample("rgba.red", 39.5, 32.5) == 0)
    node["fill_preview_blend_mask"].setValue(False)
    args = (node, source, patch, patch, patch, patch, patch, patch, "alpha")
    payload_before = fill._payload(*args)
    node["fill_color_match"].setValue(.37)
    node["edge_softness"].setValue(3)
    node["fill_blend_margin"].setValue(-7.5)
    check("look changes leave generation request unchanged", fill._payload(*args) == payload_before)
    node["model"].setValue(fill.MODEL_LABELS[0])
    check("FLUX dropdown stops at 1024", "2048" not in node["working_resolution"].values()
          and node["working_size"].value() <= 1024)
    flux_before = fill._payload(*args)
    check("FLUX protects context even with the legacy Overlap value saved",
          not node["fill_expand_sampling"].value() and not node["fill_mask_overlap"].enabled()
          and flux_before["fill"]["mask_overlap"] == 0 and flux_before["mask_grow"] == 0)
    node["fill_expand_sampling"].setValue(True)
    expanded_flux = fill._payload(*args)
    check("FLUX only expands model context with the explicit opt-in",
          node["fill_mask_overlap"].enabled()
          and expanded_flux["fill"]["mask_overlap"] == node["fill_mask_overlap"].value()
          and expanded_flux["mask_grow"] == node["mask_grow"].value())
    node["fill_expand_sampling"].setValue(False)
    node["edge_softness"].setValue(104.5)
    node["fill_blend_margin"].setValue(128)
    check("FLUX look controls do not submit 104.5 pixels of blur to the worker",
          fill._payload(*args) == flux_before and flux_before["edge_softness"] == 0
          and flux_before["fill"]["native_postprocess"])
    check("FLUX protects float Source past the sampled edge even with maximum Grow and large Blur",
          all(node.sample(channel, 39.5, 32.5) == source.sample(channel, 39.5, 32.5)
              for channel in ("rgba.red", "rgba.green", "rgba.blue", "rgba.alpha")))
    node["fill_preview_blend_mask"].setValue(True)
    check("FLUX's public blend alpha ends at the sampled edge",
          node.sample("rgba.red", 39.5, 32.5) == 0
          and node.sample("rgba.red", 40.5, 32.5) > .9)
    node["fill_preview_blend_mask"].setValue(False)
    check("FLUX has the shared preview, Lab, and detail controls",
          all(node[key].visible() for key in ("fill_preview_blend_mask", "fill_match_chroma",
              "fill_blend_margin", "fill_mage_detail_pass")) and post.native_ready(node)
          and flux_before["fill"]["flux_detail_pass"])
    node["edge_softness"].setValue(3)
    node["fill_blend_margin"].setValue(-7.5)
    node["model"].setValue(fill.MODEL_LABELS[1])
    script = destination.with_suffix(".nk")
    name = node.name()
    nuke.activeViewer = PreviewViewer
    try:
        context._show_in_viewer(nuke, node, 1, (20, 12, 80, 56), None)
        context._set_show(node, True)
    finally:
        nuke.activeViewer = real_active_viewer
    nuke.scriptSaveAs(script.as_posix(), overwrite=1)
    check("saving restores the previous Viewer input", viewer_input.input(0) == node)
    check("the temporary Viewer branch is not saved", "KyvenModelContextViewer" not in script.read_text())
    check("hidden raw I/O display settings are not serialized",
          not any(line.strip().startswith(("display ", "view ")) for line in script.read_text().splitlines()))
    nuke.scriptClear()
    nuke.scriptOpen(script.as_posix())
    reopened = nuke.toNode(name)
    check("controls survive reopen", reopened["fill_color_match"].value() == .37
          and reopened["edge_softness"].value() == 3 and not reopened["mage_focus_small_additions"].value())
    check("paired cache survives reopen", post.native_ready(reopened))
    check("the multiline prompt survives reopen", reopened["prompt"].getText() == "Remove the mark.\nKeep the background.")
    check("context checkbox reopens switched off", not reopened["show_fill_context"].value())
    from kyven_nuke.color_management import refresh_project_color
    reopened.removeKnob(reopened["mage_focus_small_additions"])
    refresh_project_color(nuke)
    check("loading an older Fill exposes small additions and keeps its paired cache",
          reopened["mage_focus_small_additions"].value() and post.native_ready(reopened))
    # A full-frame cache must render without a connected matte, even after
    # changing the next edit area or reopening the script.
    from kyven_nuke.input_cache import _specs

    from kyven.cache_layout import manifest_path
    master = fill.create_generative_fill_node()
    master.setInput(inpaint_node.SOURCE_INPUT, reopened)
    master.setInput(inpaint_node.MASK_INPUT, None)
    master["model"].setValue(fill.MODEL_LABELS[1])
    master["fill_edit_area"].setValue("Full Frame")
    master["cache_root"].setValue(destination.parent.as_posix())
    check("full-frame cache prepares only Source", len(_specs(master, 1, 1, 1)) == 1)
    frame = patch.with_name("full-output.0001.png")
    frame.write_bytes(second.read_bytes())
    manifest = manifest_path(frame)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"metadata": {"permission": "full_frame"}}))
    inpaint_node._set_result(master, frame)
    inpaint_node._set_patch(master, frame)
    def full_rgb(group):
        return group.sample("rgba.red", 1.5, 1.5)
    expected = master.node("KyvenPatchSwitch").sample("rgba.red", 1.5, 1.5)
    check("entire cached RGB reaches the edge with no Mask input",
          post.full_frame_result(master) and abs(full_rgb(master) - expected) < 1e-6
          and master.sample("rgba.alpha", 1.5, 1.5) == reopened.sample("rgba.alpha", 1.5, 1.5))
    master["fill_edit_area"].setValue("Mask Alpha")
    check("changing the next generation mode preserves the cached full edit",
          abs(full_rgb(master) - expected) < 1e-6)
    master_name = master.name()
    nuke.scriptSaveAs(str(script), overwrite=1)
    nuke.scriptClear()
    nuke.scriptOpen(script.as_posix())
    check("full-frame cache survives reopening", abs(full_rgb(nuke.toNode(master_name)) - expected) < 1e-6)
    report["ok"] = True
except Exception:  # noqa: BLE001 - persist failures from the separate Nuke process
    report.update(ok=False, traceback=traceback.format_exc())
finally:
    destination.write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
