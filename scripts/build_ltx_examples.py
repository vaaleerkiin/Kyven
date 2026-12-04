"""Build synchronized motion comparisons from the verified PF0061 server outputs."""
from __future__ import annotations

import argparse
import json
import subprocess
import zipfile
from collections.abc import Iterable
from itertools import chain
from pathlib import Path

import cv2
import numpy as np
import OpenEXR
from capture_ltx_examples import CASES
from ltx_example_masks import LANDMARKS, ground_transforms
from ltx_example_plate import (
    BOXES,
    FIRST,
    FPS,
    FRAMES,
    LAST,
    ROOT,
    SIZE,
    SOURCE_SHA,
    WORK,
    digest,
    display_rgb,
    ffmpeg,
    frame_path,
)
from PIL import Image, ImageDraw, ImageFont

from kyven.ltx_alpha import assets, runtime
from kyven.ltx_clean_plate import images

DEST = ROOT / "docs/images/demos/ltx-pf0061"
LAYOUT = {
    "alpha": ("Alpha Gen", "Extract the runner"),
    "clean-plate": ("Clean Plate", "Reconstruct the parking lot"),
    "remove": ("Inpaint (Beta)", "Remove the runner"),
    "change": ("Inpaint (Beta)", "Change the sweatshirt"),
    "add": ("Inpaint (Beta)", "Add a traffic cone"),
    "fracture-test": ("Inpaint (Beta)", "Pavement fracture trial"),
}
BG, INK, SOFT, ACCENT = "#121921", "#f2f4f4", "#b3c2ca", "#89ddca"
PANEL = (376, 312)


def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = ("C:/Windows/Fonts/seguisb.ttf", "DejaVuSans-Bold.ttf") if bold else (
        "C:/Windows/Fonts/segoeui.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


TITLE, SUBTITLE, LABEL, SMALL = font(27, True), font(23), font(18, True), font(15)


def viewport(case: str, frame: int, mask: Image.Image | None = None) -> tuple[int, int, int, int]:
    keys = sorted(BOXES)
    box = [np.interp(frame, keys, [BOXES[i][j] for i in keys]) for j in range(4)]
    cx, cy = 2 * (box[0] + box[2]), 2 * (box[1] + box[3])
    width = 894
    if case == "change":
        fx, fy, lx, ly, rx, ry = [np.interp(frame, keys, [LANDMARKS[i][j] for i in keys]) for j in range(6)]
        cx, cy, width = (2 * fx + lx + rx) / 4, (2 * fy + ly + ry) / 4 + 22, 594
    if case in ("add", "fracture-test") and mask is not None:
        x0, y0, x1, y1 = mask.getbbox()
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2 - 30
        width = max(570 if case == "add" else 940, x1 - x0 + 100)
    height = round(width * PANEL[1] / PANEL[0])
    left = int(np.clip(round(cx - width / 2), 0, SIZE[0] - width))
    top = int(np.clip(round(cy - height / 2), 0, SIZE[1] - height))
    return left, top, left + width, top + height


def labeled_mask(plate: Image.Image, mask: Image.Image) -> Image.Image:
    teal = Image.new("RGB", plate.size, "#46d8be")
    return Image.composite(Image.blend(plate, teal, .57), plate, mask)


def checker_cutout(frame: int, exr: Path, roi: tuple) -> Image.Image:
    x, y, r, b = roi
    _, source = images.read_exr(frame_path("linear", frame, "exr"))
    _, predicted = images.read_exr(exr)
    color = np.stack([plane[y:b, x:r] for plane in images.color(source)], axis=-1).astype(np.float32)
    alpha = predicted["A"][y:b, x:r].astype(np.float32)[:, :, None]
    ys, xs = np.ogrid[y:b, x:r]
    checker = ((xs // 30 + ys // 30) % 2).astype(np.float32)[:, :, None]
    bg = np.array([.066, .079, .092], np.float32) + checker * .065
    return Image.fromarray(display_rgb(alpha * color + (1 - alpha) * bg))


def board(case: str, frame: int, record: dict) -> Image.Image:
    node, action = LAYOUT[case]
    _, mask_name, _ = CASES[case]
    with Image.open(frame_path("plate", frame)) as plate, Image.open(frame_path(mask_name, frame)) as mask:
        roi = viewport(case, frame, mask)
        src = plate.crop(roi).convert("RGB")
        matte = mask.crop(roi)
    with Image.open(frame_path(case, frame)) as image:
        result = image.crop(roi).convert("RGB")
    if case == "alpha":
        third = checker_cutout(frame, Path(record["result"]["output_pattern"] % frame), roi)
        panels = [("Source", src), ("Predicted alpha", result), ("Cutout on checkerboard", third)]
    else:
        panels = [("Source", src), ("Input edit mask", labeled_mask(src, matte)), ("Result", result)]
    page = Image.new("RGB", (1192, 448), BG)
    d = ImageDraw.Draw(page)
    d.text((20, 12), f"LTX {node}", font=TITLE, fill=ACCENT)
    title_width = round(d.textlength(f"LTX {node}", font=TITLE))
    d.text((37 + title_width, 16), action, font=SUBTITLE, fill=INK)
    d.text((1172, 20), f"Frame {frame:03} / {LAST:03}", anchor="ra", font=SMALL, fill=SOFT)
    for i, (name, image) in enumerate(panels):
        x = 20 + i * 388
        d.text((x, 59), name, font=LABEL, fill=INK)
        page.paste(image.resize(PANEL, Image.Resampling.LANCZOS), (x, 91))
    d.text((20, 414), "ActionVFX  /  PF0061-01  /  Clip 1", font=SMALL, fill=SOFT)
    d.text((1172, 414), "Kyven Server   ·   1920 × 1080 source", font=SMALL, fill=SOFT, anchor="ra")
    return page


def encode(frames: Iterable[Image.Image], path: Path) -> None:
    frames = iter(frames)
    first = next(frames)
    w, h = first.size
    command = [ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{w}x{h}",
               "-framerate", "24000/1001", "-i", "pipe:0", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
               "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-colorspace", "bt709", "-color_primaries", "bt709",
               "-color_trc", "iec61966-2-1", "-color_range", "tv", "-movflags", "+faststart", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in chain((first,), frames):
            encoder.stdin.write(frame.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"Could not encode {path.name}")


def overview(frame: int) -> Image.Image:
    page = Image.new("RGB", (948, 530), BG)
    d = ImageDraw.Draw(page)
    d.text((16, 5), "LTX  /  Parking lot chase", font=SUBTITLE, fill=INK)
    d.text((932, 12), f"ActionVFX PF0061    ·    F{frame:03}", anchor="ra", font=SMALL, fill=SOFT)
    labels = [("plate", "Source"), ("alpha", "Alpha Gen"), ("clean-plate", "Clean Plate"),
              ("remove", "Inpaint (Beta)  /  Remove"), ("change", "Inpaint (Beta)  /  Wardrobe"),
              ("add", "Inpaint (Beta)  /  Traffic cone")]
    for i, (case, name) in enumerate(labels):
        with Image.open(frame_path("cone", frame)) as mask:
            roi = viewport(case, frame, mask)
        with Image.open(frame_path(case, frame)) as pic:
            # Keep the full aspect of the crop when filling the wider gallery cells.
            l, t, r, b = roi
            width = round((b - t) * 302 / 199)
            l = int(np.clip((l + r - width) // 2, 0, SIZE[0] - width))
            tile = pic.crop((l, t, l + width, b)).convert("RGB").resize((302, 199), Image.Resampling.LANCZOS)
        x, y = 16 + (i % 3) * 307, 47 + (i // 3) * 239
        d.text((x, y), name, font=LABEL, fill=ACCENT if case == "alpha" else INK)
        page.paste(tile, (x, y + 29))
    return page


def verified_record(case: str) -> dict:
    record = json.loads((WORK / f"{case}.json").read_text(encoding="utf-8"))
    assert record["repeat_cached"] and [e["frame"] for e in record["frames"]] == list(FRAMES)
    for entry in record["frames"]:
        f = entry["frame"]
        pattern = record.get("full_frame_pattern", record["result"]["output_pattern"])
        assert digest(Path(pattern % f)) == entry["exr_sha256"]
        assert digest(frame_path(CASES[case][1], f)) == entry["mask_sha256"]
        assert digest(frame_path(case, f)) == entry["preview_sha256"]
    return record


def animated_preview(frames: list[Image.Image], path: Path) -> None:
    indices = list(range(0, len(frames), 2))
    boundaries = [round(1000 * n / FPS) for n in [*indices, len(frames)]]
    durations = np.diff(boundaries).tolist()
    frames[0].save(path, save_all=True, append_images=[frames[i] for i in indices[1:]],
                   duration=durations, loop=0, quality=82, method=4)


def full_size_comparison():
    for frame in FRAMES:
        with Image.open(frame_path("clean-plate", frame)) as output, Image.open(frame_path("plate", frame)) as source:
            page = output.convert("RGB")
            source.thumbnail((320, 180), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(page)
            draw.rectangle((16, 16, 351, 233), fill=BG)
            page.paste(source, (24, 24))
            draw.text((24, 207), f"Source   /   ActionVFX PF0061-01   /   {frame:03}", font=SMALL, fill=INK)
            draw.rectangle((0, page.height - 42, page.width, page.height), fill=BG)
            draw.text((20, page.height - 35), "Kyven Clean Plate   /   Runner and cast shadow removal",
                      font=LABEL, fill=ACCENT)
            yield page


def match_comparison(record: dict) -> dict:
    raw = record["result"]["generation_output_pattern"]
    hist = {name: np.zeros(256, dtype=np.int64) for name in ("before", "after")}
    count = 0
    frames = []
    for f in FRAMES:
        _, native = images.read_exr(raw % f)
        before = display_rgb(np.stack(images.color(native), axis=2).astype(np.float32))
        _, native = images.read_exr(frame_path("linear", f, "exr"))
        source = display_rgb(np.stack(images.color(native), axis=2).astype(np.float32))
        mask = cv2.imread(str(frame_path("removal-shadow", f)), cv2.IMREAD_GRAYSCALE)
        cast = cv2.imread(str(frame_path("cast-shadow", f)), cv2.IMREAD_GRAYSCALE)
        actor = cv2.imread(str(WORK / "reference-sam" / f"sam.{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
        interior = cv2.distanceTransform((mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
        clear = cv2.dilate(actor, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) == 0
        edge = (interior > 3) & (interior <= 20) & clear & (cast == 0)
        assert edge.any()
        count += int(edge.sum())
        with Image.open(frame_path("clean-plate", f)) as output:
            after = np.array(output.convert("RGB"))
        expected = source[edge].astype(np.int16)
        for name, result in (("before", before), ("after", after)):
            errors = np.abs(result[edge].astype(np.int16) - expected)
            hist[name] += np.bincount(errors.ravel(), minlength=256)
        roi = viewport("clean-plate", f)
        page = Image.new("RGB", (1488, 460), BG)
        d = ImageDraw.Draw(page)
        for i, (name, data) in enumerate((("Original plate", source), ("Previous Clean Plate", before),
                                          ("Matched Clean Plate", after))):
            x = 12 + i * 492
            d.text((x, 6), name, font=LABEL, fill=ACCENT if i == 2 else INK)
            page.paste(Image.fromarray(data).crop(roi).resize((480, 399), Image.Resampling.LANCZOS), (x, 34))
        d.text((12, 437), f"PF0061-01   /   Frame {f:03}   /   Same mask and LTX generation", font=SMALL, fill=SOFT)
        if f == 45:
            page.save(DEST / "plate-match.jpg", quality=94, subsampling=0)
        frames.append(page)
    encode(frames, DEST / "plate-match.mp4")
    animated_preview([im.resize((1116, 345), Image.Resampling.LANCZOS) for im in frames], DEST / "plate-match.webp")

    encode(full_size_comparison(), DEST / "clean-plate-hd.mp4")
    scores = {name: {"mean_absolute_rgb_error_8bit": round(float(values @ np.arange(256) / values.sum()), 3),
                     "p95_absolute_channel_error_8bit": int(np.searchsorted(values.cumsum(), .95 * values.sum()))}
              for name, values in hist.items()}
    return {"frames": len(FRAMES), "compared_pixel_frames": count, "interior_distance_px": [3, 20],
            "silhouette_exclusion_radius_px": 7, **scores}


def shadow_comparison():
    frames = []
    folder = WORK / "nuke-removal-mask"
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(DEST / "runner-and-shadow-matte.zip", "w") as archive:
        for f in FRAMES:
            src = np.asarray(Image.open(frame_path("plate", f)).convert("RGB"))
            after = np.asarray(Image.open(frame_path("clean-plate", f)).convert("RGB"))
            body = cv2.imread(str(frame_path("removal", f)), cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(str(frame_path("removal-shadow", f)), cv2.IMREAD_GRAYSCALE)
            cast = cv2.imread(str(frame_path("cast-shadow", f)), cv2.IMREAD_GRAYSCALE)
            matte = folder / f"runner-and-shadow.{f:04d}.exr"
            OpenEXR.File({}, {"A": mask.astype(np.float32)/255}).write(str(matte))
            archive.write(matte, matte.name)
            # Hold the same cleaned runner on both sides. Toggle only the photographed pavement
            # outside the previous body matte so no change in actor reconstruction can disguise the shadow.
            before = np.where((body > 0)[:, :, None], after, src)
            x, y, w, h = cv2.boundingRect(cast)
            width = max(w + 80, 820)
            height = round(width * .53)
            left = int(np.clip(x + w/2 - width/2, 0, SIZE[0]-width))
            top = int(np.clip(y + h/2 - height/2, 0, SIZE[1]-height))
            roi = left, top, left+width, top+height
            panels = [("Body only · original shadow", Image.fromarray(before)),
                      ("Body and cast shadow", Image.fromarray(after)),
                      ("Input removal matte", labeled_mask(Image.fromarray(src), Image.fromarray(mask)))]
            page = Image.new("RGB", (1488, 320), BG)
            draw = ImageDraw.Draw(page)
            for i, (label, im) in enumerate(panels):
                x = 12 + i*492
                draw.text((x, 6), label, font=LABEL, fill=ACCENT if i == 1 else INK)
                page.paste(im.crop(roi).resize((480, 254), Image.Resampling.LANCZOS), (x, 34))
            draw.text((12, 294), f"PF0061-01   /   Frame {f:03}   /   Original viewing contrast", font=SMALL, fill=SOFT)
            if f == 45:
                page.save(DEST / "cast-shadow.jpg", quality=94, subsampling=0)
            frames.append(page)
    encode(frames, DEST / "cast-shadow.mp4")


def ground_check(clean_preview="clean-plate") -> dict:
    """Compare pavement behind the lower legs to the same surface visible in other source frames."""
    transforms = ground_transforms()
    plates, silhouettes = {}, {}
    for f in FRAMES:
        plates[f] = cv2.resize(cv2.imread(str(frame_path("plate", f))), (960, 540), interpolation=cv2.INTER_AREA)
        mask = cv2.imread(str(frame_path("removal-shadow", f)), cv2.IMREAD_GRAYSCALE)
        silhouettes[f] = cv2.resize(mask, (960, 540), interpolation=cv2.INTER_AREA)
    errors = {name: 0. for name in ("source", clean_preview, "remove", "surrounding_source")}
    count = control_count = contributing = 0
    shadow = {label: {"pixel_frames": 0, "source": 0., clean_preview: 0.} for label in ("footprint", "darkened")}
    for f in FRAMES:
        sam = cv2.imread(str(WORK / "reference-sam" / f"sam.{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
        core = cv2.erode(cv2.resize(sam, (960, 540)), np.ones((5, 5), np.uint8)) > 250
        core[:370] = False
        cast = cv2.resize(cv2.imread(str(frame_path("cast-shadow", f)), cv2.IMREAD_GRAYSCALE), (960, 540))
        body = cv2.resize(cv2.imread(str(frame_path("removal", f)), cv2.IMREAD_GRAYSCALE), (960, 540))
        footprint = (cast > 230) & (body == 0)
        x, y, w, h = cv2.boundingRect((core | footprint).astype(np.uint8))
        l, t, r, b = max(0, x-18), max(0, y-18), min(960, x+w+18), min(540, y+h+18)
        crop = np.float64([[1, 0, -l], [0, 1, -t], [0, 0, 1]])
        donors, validity = [], []
        for offset in (-46, -39, -30, -23, -16, -9, 9, 16, 23, 30, 39, 46):
            n = f + offset
            if n not in FRAMES:
                continue
            H = crop @ transforms[f] @ np.linalg.inv(transforms[n])
            donors.append(cv2.warpPerspective(plates[n], H, (r-l, b-t)))
            clear = np.uint8(silhouettes[n] == 0) * 255
            validity.append(cv2.warpPerspective(clear, H, (r-l, b-t)) == 255)
        valid = np.stack(validity)
        samples = np.stack(donors).astype(np.int16)
        # Median of the unobstructed donors. Sentinel samples sort after every RGB code.
        ordered = np.sort(np.where(valid[:, :, :, None], samples, 512), axis=0)
        support = valid.sum(axis=0)
        mid = np.maximum(0, (support - 1) // 2)[None, :, :, None]
        reference = np.take_along_axis(ordered, mid, axis=0)[0]
        agreement = valid & (np.max(np.abs(samples - reference), axis=3) <= 12)
        reliable = (support >= 3) & (agreement.sum(axis=0) >= 3)
        selected = core[t:b, l:r] & reliable
        outside = (silhouettes[f][t:b, l:r] == 0) & reliable
        src = plates[f][t:b, l:r].astype(np.int16)
        errors["surrounding_source"] += float(np.abs(src[outside] - reference[outside]).sum())
        errors["source"] += float(np.abs(src[selected] - reference[selected]).sum())
        for name in (clean_preview, "remove"):
            result = cv2.resize(cv2.imread(str(frame_path(name, f))), (960, 540), interpolation=cv2.INTER_AREA)
            errors[name] += float(np.abs(result[t:b, l:r][selected] - reference[selected]).sum())
            if name == clean_preview:
                area = footprint[t:b, l:r] & reliable
                darkening = np.mean(reference - src, axis=2)
                for label, selection in (("footprint", area), ("darkened", area & (darkening >= 4))):
                    section = shadow[label]
                    section["pixel_frames"] += int(selection.sum())
                    section["source"] += float(np.abs(src[selection] - reference[selection]).sum())
                    section[name] += float(np.abs(result[t:b, l:r][selection] - reference[selection]).sum())
        count += int(selected.sum())
        control_count += int(outside.sum())
        contributing += int(selected.any())
    assert count and control_count
    for section in shadow.values():
        assert section["pixel_frames"]
        for name in ("source", clean_preview):
            section[name] = round(section[name] / (3*section["pixel_frames"]), 2)
    return {"contributing_frames": contributing, "compared_pixel_frames": count, "surrounding_pixel_frames": control_count,
            "cast_shadow_mean_absolute_rgb_error_8bit": shadow,
            "mean_absolute_rgb_error_8bit": {key: round(value / (3 * (control_count if key == "surrounding_source" else count)), 2)
                                             for key, value in errors.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    report = {"source": "ActionVFX PF0061-01 Clip 1, Rec.709 HD", "source_sha256": SOURCE_SHA,
              "source_url": "https://www.actionvfx.com/practice-footage/man-running-from-ground-cracks",
              "first_frame": FIRST, "last_frame": LAST, "fps": "24000/1001", "source_size": SIZE,
              "input_decode": "limited-range BT.709 matrix, RGB display gamma 2.4 to linear Rec.709",
              "display": "sRGB", "models": {}, "cases": {}}
    sequence = []
    for case in args.cases:
        record = verified_record(case)
        frames = [board(case, f, record) for f in FRAMES]
        frames[(27 if case == "add" else 45) - FIRST].save(DEST / f"{case}.jpg", quality=93, subsampling=0)
        encode(frames, DEST / f"{case}.mp4")
        print(f"Rendered {case}", flush=True)
        if set(args.cases) == set(CASES) and case != "fracture-test":
            # Each shot plays twice at source speed in the breakdown.
            sequence.extend([DEST / f"{case}.mp4"] * 2)
        model_id = {"ltx_alpha": runtime.PROVIDER_ID, "ltx_clean_plate": runtime.CLEAN_ID,
                    "ltx_inpaint": runtime.INPAINT_ID}[CASES[case][0]]
        report["models"][model_id] = {k: v.sha256 for k, v in assets.weights(model_id).items()}
        public_keys = ("source_size", "processing_roi", "content_size", "canvas", "temporal_windows")
        report["cases"][case] = {"model": model_id, "mask": CASES[case][1], "repeat_cached": True,
                                  "request": {k: v for k, v in record["request"].items()
                                              if k not in ("source_pattern", "mask_pattern", "output_dir")},
                                  "result": {k: record["result"][k] for k in public_keys},
                                  "tracked_origins": record.get("tracked_origins"), "frames": record["frames"]}
        if case == "clean-plate":
            report["source_plate_match"] = match_comparison(record)
            (WORK / "edge-comparison.json").write_text(json.dumps(report["source_plate_match"], indent=2))
            shadow_comparison()
        del frames
    if sequence:
        frames = [overview(f) for f in FRAMES]
        frames[45 - FIRST].save(DEST / "overview.jpg", quality=93)
        encode(frames, DEST / "overview.mp4")
        animated_preview(frames, DEST / "overview.webp")
        listing = WORK / "breakdown-input.txt"
        listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in sequence), encoding="utf-8")
        subprocess.run([ffmpeg(), "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                        "-c", "copy", "-movflags", "+faststart", str(DEST / "breakdown.mp4")], check=True)
        report["pavement_reference"] = ground_check()
        report["alpha_reference"] = json.loads((WORK / "removal-matte-check.json").read_text())["scores"]
        (DEST / "capture.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
