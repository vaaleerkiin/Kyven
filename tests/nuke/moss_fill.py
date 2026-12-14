"""Nuke AnyPaint checks with optional real generation through the isolated CLI."""
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "hosts/nuke"), str(ROOT / "src")]
import kyven_nuke  # noqa: F401 - callback namespace in Nuke
import nuke
from kyven_nuke import config, generative_fill_context, inpaint_node
from kyven_nuke import generative_fill_node as fill
from kyven_nuke.node import _begin_node_operation

destination = Path(os.environ["KYVEN_MOSS_NUKE_REPORT"]).resolve()
destination.parent.mkdir(parents=True, exist_ok=True)
report = {"checks": []}


def check(name, value):
    assert value, name
    report["checks"].append(name)


def check_read_locks(plate):
    """Reproduce a second render into a Windows sequence already open in Nuke."""
    if os.name != "nt":
        return
    pattern = destination.with_name("patch.%04d.png")
    target = destination.with_name("patch.0001.png")
    sidecar = target.with_suffix(".lab.png")
    original = plate["file"].value()
    shutil.copyfile(original, target)
    shutil.copyfile(original, sidecar)
    raw = nuke.nodes.Read(file=pattern.as_posix(), first=1, last=1)
    lab = nuke.nodes.Read(file=sidecar.as_posix())
    paths = [read["file"].value() for read in (raw, lab)]
    raw.sample("rgba.red", 1, 1)
    lab.sample("rgba.red", 1, 1)
    payload = {"fill": {"operation": "remove"}, "patch_output": str(target)}
    try:
        with inpaint_node._writable_fill_outputs(nuke, payload) as update:
            update({"status": "running", "progress": 0.03})
            update({"status": "running", "progress": 0.35})
            check("previous result during inference", [r["file"].value() for r in (raw, lab)] == paths)
            update({"status": "running", "progress": 0.95})
            check("release only current patch files", not raw["file"].value() and not lab["file"].value()
                  and plate["file"].value() == original)
            for path in (target, sidecar):
                incoming = path.with_suffix(".new")
                shutil.copyfile(original, incoming)
                os.replace(incoming, path)
            raise InterruptedError("cancel job")
    except InterruptedError:
        check("restore sequence after interruption", [r["file"].value() for r in (raw, lab)] == paths)
    finally:
        nuke.delete(raw)
        nuke.delete(lab)


def render(node, source, mask):
    """Export a packed frame, run the real service, then load its patch in Nuke."""
    check("start generation", _begin_node_operation(node))
    payload = generative_fill_context.frame_payload(nuke, node, 1)
    check("packed Roto alpha", payload["mask_channel"] == "alpha" and payload["mask"] == payload["source"]
          and "model_mask" not in payload)
    request = destination.with_name("request.json")
    request.write_text(json.dumps(payload), encoding="utf-8")
    with inpaint_node._writable_fill_outputs(nuke, payload) as progress:
        progress({"status": "running", "progress": 0.95})
        result = subprocess.run(
            [str(config.python_executable()), "-I", "-m", "kyven.cli", "generative-fill",
             "--request", str(request), "--models-dir", str(config.models_dir())],
            cwd=ROOT, capture_output=True, text=True, errors="replace", timeout=1900, check=False,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    data = json.loads(result.stdout)
    metadata = data["metadata"]
    report["metadata"] = metadata
    check("MOSS generated the selected region", metadata.get("edit_operation") == "remove"
          and metadata.get("mask_during_sampling") and metadata.get("steps") == 8)
    inpaint_node._apply(node.fullName(), {"status": "succeeded", "result": data},
                        Path(payload["output"]), Path(payload["mask_output"]),
                        Path(payload["patch_output"]), "Generative Fill")
    check("loaded native patch", node["fill_crop_ready"].valueAt(1))
    changed = False
    for y in range(7, source.height(), 17):
        for x in range(7, source.width(), 19):
            xy = x + 0.5, y + 0.5
            assert node.sample("rgba.alpha", *xy) == source.sample("rgba.alpha", *xy)
            selected = mask.sample("rgba.alpha", *xy) > 0
            for channel in ("rgba.red", "rgba.green", "rgba.blue"):
                delta = abs(node.sample(channel, *xy) - source.sample(channel, *xy))
                if not selected:
                    assert delta == 0, (xy, channel, delta)
                elif delta > 0.01:
                    changed = True
    check("changed the selection and preserved protected samples and Source alpha", changed)
    output = destination.with_name("result.png")
    writer = nuke.nodes.Write(inputs=[node], file=output.as_posix(), file_type="png")
    writer["channels"].setValue("rgb")
    writer["colorspace"].setValue("sRGB")
    nuke.execute(writer, 1, 1)


try:
    nuke.frame(1)
    folder = ROOT / "docs/images/examples"
    plate = nuke.nodes.Read(file=(folder / "source.png").as_posix())
    plate["colorspace"].setValue("sRGB")
    check_read_locks(plate)
    source = nuke.nodes.Expression(inputs=[plate], expr3="0.37")
    matte = nuke.nodes.Read(file=(folder / "removal-mask.png").as_posix())
    matte["raw"].setValue(True)
    mask = nuke.nodes.Expression(inputs=[matte], expr0="0", expr1="0", expr2="0", expr3="r")
    node = fill.create_generative_fill_node()
    node.setInput(inpaint_node.SOURCE_INPUT, source)
    node.setInput(inpaint_node.MASK_INPUT, mask)
    node["cache_root"].setValue(destination.parent.as_posix())
    node["inpaint_name"].setValue("MossRemoval")
    node["model"].setValue(fill.MODEL_LABELS[fill.MODEL_IDS.index(fill.ANYPAINT_PROVIDER_ID)])
    check("AnyPaint preset", fill._model_id(node) == fill.ANYPAINT_PROVIDER_ID and node["steps"].value() == 8)
    node["steps"].setValue(10)
    fill._ensure_fill_graph(node)
    check("refresh preserves artist settings", node["steps"].value() == 10)
    node["steps"].setValue(8)
    node["fill_operation"].setValue("Remove")
    node["prompt"].setValue("")
    check("Remove accepts a blank prompt", not fill._needs_prompt(node))
    if os.environ.get("KYVEN_TEST_ANYPAINT") == "1":
        render(node, source, mask)
    check("Torch stays outside Nuke", "torch" not in sys.modules)
    report["ok"] = True
except Exception:
    report["error"] = traceback.format_exc()
    raise
finally:
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
