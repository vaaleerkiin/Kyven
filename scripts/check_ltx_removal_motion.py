"""Compare removal methods on the same small moving crop with a known clean background."""

from __future__ import annotations

import argparse
import json
import os
import secrets
from pathlib import Path

import cv2
import numpy as np
import OpenEXR
from build_ltx_examples import (
    ACCENT,
    BG,
    DEST,
    INK,
    LABEL,
    SMALL,
    SOFT,
    encode,
    ground_check,
    viewport,
)
from capture_ltx_examples import verify_frame
from ltx_example_plate import ROOT, WORK, digest, display_rgb, frame_path
from PIL import Image, ImageDraw

from kyven.client import KyvenClient
from kyven.ltx_clean_plate import images
from kyven.ltx_clean_plate.service import CleanPlateService
from kyven.ltx_inpaint.service import LtxInpaintService
from kyven.models.catalog import ModelCatalog
from kyven.segment.service import SegmentService
from kyven.server.app import KyvenServer, ServerConfig
from kyven.server.jobs import JobManager

FOLDER = WORK / "slight-motion"
FRAMES = range(21, 38)
REMOVE = "Remove the masked object and reconstruct the empty background. Keep the original camera movement and lighting."
SCENE = "Empty grass verge, curb and gray asphalt parking lot. The white parking lines continue across the road in daylight."
CASES = {
    "blank": ("ltx_inpaint", "", False),
    "instruction": ("ltx_inpaint", REMOVE, False),
    "description": ("ltx_clean_plate", SCENE, False),
    "auto": ("ltx_clean_plate", "", False),
    "reveal": ("ltx_clean_plate", "", True),
}


def prepare():
    FOLDER.mkdir(exist_ok=True)
    insertion = json.loads((WORK / "add.json").read_text())
    for f in FRAMES:
        image = Path(insertion["full_frame_pattern"] % f)
        assert digest(image) == insertion["frames"][f - 21]["exr_sha256"]
        _, added = images.read_exr(image)
        _, original = images.read_exr(frame_path("linear", f, "exr"))
        start_x, start_y = insertion["tracked_origins"][str(f)]
        left, top = start_x + 88 - (f - 21), start_y + 64 + round(3 * np.sin((f - 21) / 5))
        area = np.s_[top : top + 384, left : left + 512]
        matte = cv2.imread(str(frame_path("cone", f)), cv2.IMREAD_GRAYSCALE)[area]
        assert matte.shape == (384, 512) and matte.any()
        clear = f >= 29
        for name, channels in (
            ("object", added),
            ("reveal", original if clear else added),
            ("truth", original),
        ):
            crop = {k: np.ascontiguousarray(v[area]) for k, v in channels.items()}
            OpenEXR.File({}, crop).write(str(FOLDER / f"{name}.{f:04d}.exr"))
        Image.fromarray(matte).save(FOLDER / f"mask.{f:04d}.png")
        Image.fromarray(np.zeros_like(matte) if clear else matte).save(
            FOLDER / f"reveal-mask.{f:04d}.png"
        )


def run(cases, runner=False):
    models = ROOT / "models"
    catalog = ModelCatalog.builtin()
    registry = catalog.registry(
        models, "cpu" if all(case in ("auto", "reveal") for case in cases) else "auto"
    )
    manager = JobManager(
        SegmentService(registry),
        clean_plate_service=CleanPlateService(registry, models),
        ltx_inpaint_service=LtxInpaintService(registry, models),
    )
    token = secrets.token_hex(24)
    server = KyvenServer(
        ServerConfig(token=token, models_dir=models, port=0), manager, registry, catalog
    )
    server.start()
    try:
        client = KyvenClient(f"http://127.0.0.1:{server.port}", token)
        for case in cases:
            task, prompt, reveal = CASES[case]
            src, mask = ("reveal", "reveal-mask") if reveal else ("object", "mask")
            req = {
                "source_pattern": str(FOLDER / (src + ".%04d.exr")),
                "mask_pattern": str(FOLDER / (mask + ".%04d.png")),
                "output_dir": str(FOLDER / "jobs" / case),
                "first_frame": FRAMES.start,
                "last_frame": FRAMES.stop - 1,
                "fps": 24000 / 1001,
                "prompt": prompt,
                "window": 17,
                "crop_mode": "full",
                "seed": 42,
            }
            if case == "description":
                req.update(fill_method="described", plate_match=0)
            elif task == "ltx_clean_plate":
                req["fill_method"] = "auto"
            print(f"Starting {case}", flush=True)
            job = client.wait(
                getattr(client, "submit_" + task)(req), timeout_seconds=900, poll_seconds=0.4
            )
            if job["status"] != "succeeded":
                raise RuntimeError(job["error"])
            (FOLDER / f"{case}.json").write_text(json.dumps(job["result"], indent=2))
            print(f"Completed {case}", flush=True)
        if runner:
            verify_runner(client)
    finally:
        server.shutdown()
        registry.unload_all()


def display(pattern, f):
    _, channels = images.read_exr(str(pattern) % f)
    return display_rgb(np.stack(images.color(channels), axis=2).astype(np.float32))


def verify_runner(client):
    baseline = json.loads((WORK / "clean-plate.json").read_text())
    req = {
        **baseline["request"],
        "fill_method": "auto",
        "prompt": "",
        "output_dir": str(FOLDER / "runner-auto"),
    }
    job = client.wait(client.submit_ltx_clean_plate(req), timeout_seconds=1200, poll_seconds=0.5)
    if job["status"] != "succeeded":
        raise RuntimeError(job["error"])
    result = job["result"]
    (WORK / "runner-auto").mkdir(exist_ok=True)
    frames = []
    for f in range(req["first_frame"], req["last_frame"] + 1):
        verify_frame("runner-auto", "removal-shadow", f, result)
        page = Image.new("RGB", (1192, 392), BG)
        draw = ImageDraw.Draw(page)
        roi = viewport("clean-plate", f)
        for i, (name, layer) in enumerate(
            (
                ("Source", "plate"),
                ("LTX Clean Plate + source matching", "clean-plate"),
                ("Auto Remove", "runner-auto"),
            )
        ):
            left = 14 + i * 394
            draw.text((left, 6), name, font=LABEL, fill=ACCENT if i == 2 else INK)
            with Image.open(frame_path(layer, f)) as im:
                page.paste(im.crop(roi).resize((378, 314), Image.Resampling.LANCZOS), (left, 37))
        draw.text(
            (14, 363),
            f"PF0061-01   /   Frame {f:03}   /   Same body and shadow matte",
            font=SMALL,
            fill=SOFT,
        )
        frames.append(page)
    encode(frames, DEST / "runner-auto.mp4")
    measure = {
        "frames": len(frames),
        "changed_outside": 0,
        "anchor_frames": result["anchor_frames"],
        "tracked_frames": result["tracked_frames"],
        "ground": ground_check(clean_preview="runner-auto"),
    }
    (DEST / "runner-auto.json").write_text(json.dumps(measure, indent=2) + "\n")
    print("Runner", measure, flush=True)


def report():
    labels = {
        "blank": "LTX Inpaint (Beta) · empty prompt",
        "instruction": "LTX Inpaint (Beta) · removal prompt",
        "description": "LTX Inpaint (Beta) · background prompt",
        "auto": "Auto Remove",
        "reveal": "Auto Remove · revealed",
    }
    records = {case: json.loads((FOLDER / f"{case}.json").read_text()) for case in CASES}
    boards, reveal_boards = [], []
    stats = {
        k: {
            "total": 0,
            "samples": 0,
            "first_total": 0,
            "first_samples": 0,
            "temporal": 0.0,
            "pairs": 0,
        }
        for k in CASES
    }
    previous_gray = None
    previous = {}
    for f in FRAMES:
        truth = display(FOLDER / "truth.%04d.exr", f)
        source = display(FOLDER / "object.%04d.exr", f)
        true_gray = cv2.cvtColor(truth, cv2.COLOR_RGB2GRAY)
        if previous_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                true_gray, previous_gray, None, 0.5, 4, 21, 4, 7, 1.5, 0
            )
            y, x = np.indices(true_gray.shape, dtype=np.float32)
        panels = [("Source", source)]
        for case, record in records.items():
            reveal = CASES[case][2]
            name, mask_name = ("reveal", "reveal-mask") if reveal else ("object", "mask")
            mask = cv2.imread(str(FOLDER / f"{mask_name}.{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
            _, src = images.read_exr(FOLDER / f"{name}.{f:04d}.exr")
            _, new = images.read_exr(record["output_pattern"] % f)
            for key in src:
                region = mask == 0 if key in "RGB" else np.ones(mask.shape, bool)
                assert src[key][region].tobytes() == new[key][region].tobytes()
            pixels = display_rgb(np.stack(images.color(new), axis=2).astype(np.float32))
            error = pixels.astype(np.float32) - truth
            selected = mask >= 230
            metrics = stats[case]
            metrics["total"] += int(np.abs(error[selected]).sum())
            metrics["samples"] += int(selected.sum())
            if f < 29:
                metrics["first_total"] += int(np.abs(error[selected]).sum())
                metrics["first_samples"] += int(selected.sum())
            if case in previous:
                old_error, old_mask = previous[case]
                warped = cv2.remap(old_error, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR)
                valid = (
                    cv2.remap(
                        old_mask.astype(np.uint8) * 255,
                        x + flow[..., 0],
                        y + flow[..., 1],
                        cv2.INTER_LINEAR,
                    )
                    == 255
                )
                valid &= selected
                metrics["temporal"] += float(np.abs((error - warped)[valid]).sum())
                metrics["pairs"] += int(valid.sum())
            previous[case] = error, selected
            if not reveal:
                panels.append((labels[case], pixels))
            else:
                revealed = display(FOLDER / "reveal.%04d.exr", f)
                page = Image.new("RGB", (1104, 334), BG)
                caption = ImageDraw.Draw(page)
                for i, (name, view) in enumerate(
                    (
                        ("Source · clear from F029", revealed),
                        ("Auto Remove", pixels),
                        ("Original clean frame", truth),
                    )
                ):
                    left = 10 + i * 366
                    caption.text((left, 6), name, font=LABEL, fill=ACCENT if i == 1 else INK)
                    page.paste(
                        Image.fromarray(view).resize((354, 265), Image.Resampling.LANCZOS),
                        (left, 34),
                    )
                caption.text(
                    (10, 306),
                    f"PF0061-01   /   Frame {f:03}   /   Controlled reveal",
                    font=SMALL,
                    fill=SOFT,
                )
                reveal_boards.append(page)
        previous_gray = true_gray
        panels.append(("Original clean frame", truth))
        board = Image.new("RGB", (1104, 638), BG)
        draw = ImageDraw.Draw(board)
        for i, (name, pixels) in enumerate(panels):
            l, t = 10 + (i % 3) * 366, 6 + (i // 3) * 303
            draw.text((l, t), name, font=LABEL, fill=ACCENT if name == "Auto Remove" else INK)
            board.paste(
                Image.fromarray(pixels).resize((354, 265), Image.Resampling.LANCZOS), (l, t + 28)
            )
        draw.text(
            (10, 610),
            f"PF0061-01   /   Frame {f:03}   /   Same plate and alpha",
            font=SMALL,
            fill=SOFT,
        )
        boards.append(board)
    encode(boards, DEST / "slight-motion.mp4")
    encode(reveal_boards, DEST / "slight-reveal.mp4")
    boards[6].save(DEST / "slight-motion.jpg", quality=94, subsampling=0)
    metrics = {
        k: {
            "pixel_frames": s["samples"],
            "rgb_mae": round(s["total"] / (3 * s["samples"]), 2),
            "first_eight_rgb_mae": round(s["first_total"] / (3 * s["first_samples"]), 2),
            "temporal_residual_mae": round(s["temporal"] / (3 * s["pairs"]), 2),
            "changed_outside": 0,
            "prompt": CASES[k][1],
            "anchor_frames": records[k].get("anchor_frames"),
        }
        for k, s in stats.items()
    }
    (DEST / "slight-motion.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics)


if __name__ == "__main__":
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument(
        "--runner", action="store_true", help="Also verify the full 49-frame HD runner"
    )
    args = parser.parse_args()
    if args.prepare:
        prepare()
    run(args.cases, runner=args.runner)
    if args.report:
        report()
