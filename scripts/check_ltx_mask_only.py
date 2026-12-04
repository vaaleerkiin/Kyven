"""Verify blank-prompt removal against a known clean frame of the PF0061 parking lot."""
from __future__ import annotations

import json
import os
import secrets
from pathlib import Path

import cv2
import numpy as np
import OpenEXR
from build_ltx_examples import ACCENT, BG, DEST, INK, LABEL, SMALL, SOFT
from ltx_example_plate import ROOT, WORK, digest, display_rgb, frame_path
from PIL import Image, ImageDraw

from kyven.client import KyvenClient
from kyven.inpaint.service import InpaintService
from kyven.ltx_clean_plate import images
from kyven.ltx_clean_plate.service import CleanPlateService
from kyven.ltx_inpaint.service import LtxInpaintService
from kyven.models.catalog import ModelCatalog
from kyven.segment.service import SegmentService
from kyven.server.app import KyvenServer, ServerConfig
from kyven.server.jobs import JobManager


def main():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    frame = 27  # The runner has not yet crossed the cone.
    dest = WORK / "mask-only"
    dest.mkdir(exist_ok=True)
    insertion = json.loads((WORK / "add.json").read_text())
    entry = next(f for f in insertion["frames"] if f["frame"] == frame)
    rendered = Path(insertion["full_frame_pattern"] % frame)
    assert digest(rendered) == entry["exr_sha256"]
    _, added = images.read_exr(rendered)
    _, original = images.read_exr(frame_path("linear", frame, "exr"))
    mask = cv2.imread(str(frame_path("cone", frame)), cv2.IMREAD_GRAYSCALE)
    x, y, w, h = cv2.boundingRect(mask)
    left = int(np.clip(x+w/2-288, 0, mask.shape[1]-576))
    top = int(np.clip(y+h/2-176, 0, mask.shape[0]-352))
    area = np.s_[top:top+352, left:left+576]
    source = {key: np.ascontiguousarray(value[area]) for key, value in added.items()}
    mask = mask[area]
    OpenEXR.File({}, dict(source)).write(str(dest / "source.0027.exr"))
    Image.fromarray(mask).save(dest / "mask.0027.png")
    ground_truth = display_rgb(np.stack([original[c][area] for c in "RGB"], axis=2).astype(np.float32))
    observed = display_rgb(np.stack(images.color(source), axis=2).astype(np.float32))
    panels = {"Input with cone": observed}
    models = ROOT / "models"
    catalog = ModelCatalog.builtin()
    registry = catalog.registry(models, "auto")
    cleanup_registry = catalog.registry(models, "cpu")
    manager = JobManager(SegmentService(registry), inpaint_service=InpaintService(cleanup_registry),
                         clean_plate_service=CleanPlateService(registry, models),
                         ltx_inpaint_service=LtxInpaintService(registry, models))
    token = secrets.token_hex(24)
    server = KyvenServer(ServerConfig(token=token, models_dir=models, port=0), manager, registry, catalog)
    server.start()
    try:
        client = KyvenClient(f"http://127.0.0.1:{server.port}", token)
        for task, title in (("ltx_clean_plate", "LTX Clean Plate"), ("ltx_inpaint", "LTX Inpaint (Beta)")):
            request = {"source_pattern": str(dest / "source.%04d.exr"), "mask_pattern": str(dest / "mask.%04d.png"),
                       "first_frame": frame, "last_frame": frame, "output_dir": str(dest / task),
                       "window": 9, "prompt": ""}
            job = client.wait(getattr(client, "submit_" + task)(request), timeout_seconds=600, poll_seconds=.5)
            if job["status"] != "succeeded":
                raise RuntimeError(job["error"])
            _, result = images.read_exr(job["result"]["output_pattern"] % frame)
            for key in "RGB":
                assert result[key][mask == 0].tobytes() == source[key][mask == 0].tobytes()
            assert source["A"].tobytes() == result["A"].tobytes()
            panels[title] = display_rgb(np.stack(images.color(result), axis=2).astype(np.float32))
            print(f"{title} completed", flush=True)
        painted_source = dest / "source-srgb.png"
        cleanup = dest / "big-lama.png"
        Image.fromarray(observed).save(painted_source)
        job = client.wait(client.submit_inpaint({"source": str(painted_source), "mask": str(dest / "mask.0027.png"),
                               "output": str(cleanup), "model_id": "big-lama-native", "mask_grow": 0,
                               "edge_softness": 0}), timeout_seconds=180)
        if job["status"] != "succeeded":
            raise RuntimeError(job["error"])
        with Image.open(cleanup) as im:
            pixels = np.array(im.convert("RGB"))
        assert np.array_equal(pixels[mask == 0], observed[mask == 0])
        panels["Kyven Inpaint · Big-LaMa"] = pixels
    finally:
        server.shutdown()
        registry.unload_all()
        cleanup_registry.unload_all()
    panels["Original clean plate"] = ground_truth
    save_comparison(frame, mask, panels, ground_truth)


def save_comparison(frame, mask, panels, ground_truth):
    selected = mask > 230
    stats = {}
    page = Image.new("RGB", (1740, 282), BG)
    draw = ImageDraw.Draw(page)
    for i, (name, pixels) in enumerate(panels.items()):
        red, green, blue = pixels.astype(np.int16).transpose(2, 0, 1)
        orange = (red-green > 40) & (red-blue > 40)
        stats[name] = {"orange_pixels": int((orange & selected).sum()),
                       "mean_absolute_rgb_error_8bit": round(float(np.abs(
                           pixels[selected].astype(np.int16) - ground_truth[selected]).mean()), 2)}
        x = i * 348 + 4
        draw.text((x, 6), name, font=LABEL, fill=ACCENT if i == 3 else INK)
        page.paste(Image.fromarray(pixels).resize((340, 208), Image.Resampling.LANCZOS), (x, 37))
    draw.text((6, 255), "Frame 027   /   Same alpha, single-frame input, no typed prompt", font=SMALL, fill=SOFT)
    page.save(DEST / "mask-only.jpg", quality=94, subsampling=0)
    (DEST / "mask-only.json").write_text(json.dumps({"frame": frame, "selected_pixels": int(selected.sum()),
                            "request_prompt": "", "inside_opaque_mask": stats}, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
