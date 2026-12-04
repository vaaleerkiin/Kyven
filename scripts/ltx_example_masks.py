"""Make the three animated edit mattes from the unmodified plate and the verified LTX alpha."""
from __future__ import annotations

import json
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from ltx_example_plate import BOXES, FIRST, FRAMES, ROOT, SIZE, WORK, digest, frame_path
from PIL import Image

# Native-pixel landmarks for the face centre and the two ends of the sweatshirt hem.
# They disambiguate skin and dark denim when estimating the garment mask.
LANDMARKS = {
    21: (446, 262, 388, 517, 494, 505), 27: (661, 281, 606, 543, 714, 522),
    33: (795, 318, 700, 571, 813, 575), 39: (825, 328, 720, 569, 840, 566),
    45: (883, 379, 741, 602, 844, 574), 51: (959, 350, 791, 559, 895, 565),
    57: (1043, 369, 848, 521, 967, 550), 63: (1139, 375, 937, 541, 1038, 553),
    69: (1228, 400, 1046, 536, 1152, 560),
}
ANCHOR = 45
# Centre lines of the main fracture and two branches on the ground, at half resolution.
FRACTURES = (
    ([(304, 382), (335, 393), (365, 392), (387, 408), (407, 408), (432, 427),
      (459, 423), (491, 446), (515, 447), (546, 469), (568, 467), (610, 495)], 17, 47),
    ([(432, 427), (435, 412), (459, 408), (467, 395), (490, 388)], 16, 5),
    ([(515, 447), (524, 462), (513, 475), (529, 491)], 21, 6),
)


def ground_transforms() -> dict:
    """Track only pavement features with forward/backward flow and RANSAC at half resolution."""
    cv2.setRNGSeed(42)
    transforms = {FIRST: np.eye(3)}
    previous = previous_mask = None
    for frame in FRAMES:
        gray = cv2.imread(str(frame_path("plate", frame)), cv2.IMREAD_GRAYSCALE)
        gray = cv2.resize(gray, (960, 540), interpolation=cv2.INTER_AREA)
        locator = cv2.imread(str(frame_path("locator", frame)), cv2.IMREAD_GRAYSCALE)
        allowed = cv2.resize(locator, (960, 540)) == 0
        allowed[:345] = False
        if previous is not None:
            pts = cv2.goodFeaturesToTrack(previous, 800, .005, 6, mask=previous_mask)
            opts = {"winSize": (25, 25), "maxLevel": 3}
            dest, valid, _ = cv2.calcOpticalFlowPyrLK(previous, gray, pts, None, **opts)
            back, valid_back, _ = cv2.calcOpticalFlowPyrLK(gray, previous, dest, None, **opts)
            xy = np.rint(dest[:, 0]).astype(int)
            inside = (xy[:, 0] >= 0) & (xy[:, 0] < 960) & (xy[:, 1] >= 0) & (xy[:, 1] < 540)
            good = valid.ravel().astype(bool) & valid_back.ravel().astype(bool) & inside
            good[inside] &= allowed[xy[inside, 1], xy[inside, 0]]
            good &= np.linalg.norm(back[:, 0] - pts[:, 0], axis=1) < .7
            H, inliers = cv2.findHomography(pts[good], dest[good], cv2.RANSAC, 1.25)
            if H is None or int(inliers.sum()) < 50:
                raise ValueError(f"Too few pavement inliers at frame {frame}")
            transforms[frame] = H @ transforms[frame - 1]
        previous = gray
        previous_mask = allowed.astype(np.uint8) * 255
    inverse = np.linalg.inv(transforms[ANCHOR])
    return {f: H @ inverse for f, H in transforms.items()}


def crack_guide() -> np.ndarray:
    mask = np.zeros((540, 960), np.uint8)
    for points, start_width, end_width in FRACTURES:
        widths = np.linspace(start_width, end_width, len(points))
        for i, (start, end) in enumerate(pairwise(points)):
            width = round((widths[i] + widths[i + 1]) / 2)
            cv2.line(mask, start, end, 255, width, cv2.LINE_AA)
    return cv2.GaussianBlur(mask, (0, 0), 2)


def removal_mask(actor: np.ndarray) -> np.ndarray:
    solid = np.uint8(actor > 15) * 255
    expanded = cv2.dilate(solid, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
    # Give the model the contact shadow immediately below the lowest sole.
    ys, xs = np.where(solid)
    floor = ys.max()
    sole = xs[ys >= floor - 6]
    for x in (sole.min(), sole.max()):
        cv2.ellipse(expanded, (int(x), int(floor + 3)), (31, 9), 0, 0, 360, 255, -1)
    return cv2.GaussianBlur(expanded, (0, 0), 3)


def prepare_removal_mattes() -> None:
    """Use a plate-driven second silhouette for fast hands, with LTX providing soft-edge coverage."""
    import torch

    from kyven.models.catalog import ModelCatalog
    from kyven.segment.models import BoxPrompt, PointPrompt, SegmentRequest
    from kyven.segment.service import SegmentService

    stamp = [digest(WORK / "alpha.json"), digest(Path(__file__))]
    scores_path = WORK / "removal-matte-check.json"
    if scores_path.exists() and json.loads(scores_path.read_text())["inputs"] == stamp and all(
        frame_path(name, f).is_file() for name in ("removal", "wardrobe") for f in FRAMES
    ):
        return
    reference = WORK / "reference-sam"
    reference.mkdir(exist_ok=True)
    (WORK / "removal").mkdir(exist_ok=True)
    (WORK / "wardrobe").mkdir(exist_ok=True)
    registry = ModelCatalog.builtin().registry(ROOT / "models", "cpu")
    service = SegmentService(registry)
    keys, scores = sorted(BOXES), []
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 3))
    try:
        for f in FRAMES:
            l, t, r, b = [4 * np.interp(f, keys, [BOXES[i][j] for i in keys]) for j in range(4)]
            fx, fy, lx, ly, rx, ry = [np.interp(f, keys, [LANDMARKS[i][j] for i in keys]) for j in range(6)]
            target = reference / f"sam.{f:04d}.png"
            request = SegmentRequest(frame_path("plate", f), target, provider_id="sam2.1-small",
                                     box=BoxPrompt(l, t, r, b), roi=BoxPrompt(l-90, t-60, r+90, b+60),
                                     points=(PointPrompt((2*fx + lx + rx)/4, (2*fy + ly + ry)/4),))
            service.run(request)
            sam = cv2.imread(str(target), cv2.IMREAD_GRAYSCALE)
            alpha = cv2.imread(str(frame_path("alpha", f)), cv2.IMREAD_GRAYSCALE)
            halo = cv2.dilate(sam, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37)))
            coverage = removal_mask(np.maximum(sam, np.minimum(alpha, halo)))
            Image.fromarray(coverage).save(frame_path("removal", f), compress_level=1)
            rgb = cv2.cvtColor(cv2.imread(str(frame_path("plate", f))), cv2.COLOR_BGR2RGB)
            silhouette = np.maximum(sam, np.minimum(alpha, cv2.dilate(sam, np.ones((7, 7), np.uint8))))
            garment = garment_mask(f, rgb, silhouette)
            Image.fromarray(garment).save(frame_path("wardrobe", f), compress_level=1)
            fg, ref = alpha >= 128, sam >= 128
            assert 0 < ref.sum() < .15 * ref.size and not np.any(ref & (coverage < 254))
            scores.append({"frame": f, "iou_at_half_vs_sam": round(float((fg & ref).sum() / (fg | ref).sum()), 4),
                           "reference_pixels_outside_removal": int((ref & (coverage == 0)).sum())})
    finally:
        torch.set_num_threads(threads)
        registry.unload_all()
    scores_path.write_text(json.dumps({"inputs": stamp, "scores": scores}, indent=2))


def garment_mask(frame: int, rgb: np.ndarray, actor: np.ndarray) -> np.ndarray:
    cv2.setRNGSeed(42 + frame)
    keys = sorted(LANDMARKS)
    fx, fy, lx, ly, rx, ry = [np.interp(frame, keys, [LANDMARKS[k][i] for k in keys]) for i in range(6)]
    x, y, w, h = cv2.boundingRect(np.uint8(actor > 20))
    x, y = max(0, x - 5), max(0, y - 5)
    w, h = min(w + 12, SIZE[0] - x), min(h + 12, SIZE[1] - y)
    ys, xs = np.mgrid[y:y+h, x:x+w]
    hem = np.interp(xs, [lx, rx], [ly, ry])
    face = ((xs - fx) / 39) ** 2 + ((ys - fy) / 56) ** 2
    patch = rgb[y:y+h, x:x+w].copy()
    silhouette = actor[y:y+h, x:x+w] > 28
    r, g, b = patch.astype(np.int16).transpose(2, 0, 1)
    skin = (r > 60) & (r - g > 5) & (r - b > -12)
    denim = (g - r > 11) & (b - r > 25) & (ys > hem - 24)
    region = silhouette & (ys < hem + 14) & (face > .64)
    labels = np.zeros(region.shape, np.uint8)
    labels[region] = cv2.GC_PR_FGD
    labels[region & (skin | denim | (face < 1.2))] = cv2.GC_PR_BGD
    fabric = (g - r < 15) & (b - r < 37) & (g < 65)
    labels[region & fabric & (ys < hem - 9) & (face > 1.35)] = cv2.GC_FGD
    labels[region & skin & (r > 90)] = cv2.GC_BGD
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(patch, labels, None, bg, fg, 3, cv2.GC_INIT_WITH_MASK)
    cloth = np.uint8((labels & 1) != 0) * 255
    cloth = cv2.morphologyEx(cloth, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, components, stats, _ = cv2.connectedComponentsWithStats(cloth)
    if count < 2:
        raise ValueError(f"No sweatshirt at frame {frame}")
    cloth = np.uint8(components == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])) * 255
    # Include enclosed print on the chest while keeping a hand crossing the shirt as a holdout.
    contours, _ = cv2.findContours(cloth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    enclosed = cv2.drawContours(np.zeros_like(cloth), contours, -1, 255, -1) != 0
    cloth[enclosed & ~skin & (ys < hem - 16) & (face > 1.4)] = 255
    out = np.zeros_like(actor)
    out[y:y+h, x:x+w] = np.minimum(cv2.GaussianBlur(cloth, (0, 0), 1.7), actor[y:y+h, x:x+w])
    return out


def cone_mask(transform: np.ndarray) -> np.ndarray:
    base = np.float32([[[455, 407], [495, 407]]])
    projected = cv2.perspectiveTransform(base, transform)[0] * 2
    scale = np.linalg.norm(projected[1] - projected[0]) / 80
    outline = np.float32([(-14, -202), (-9, -214), (10, -214), (16, -200),
                          (45, -44), (53, -20), (66, -17), (84, -5), (86, 7), (67, 19),
                          (7, 24), (-58, 20), (-77, 9), (-77, -4), (-58, -18), (-49, -21), (-40, -48)])
    polygon = np.rint(projected[0] + scale * outline).astype(np.int32)
    matte = np.zeros(SIZE[::-1], np.uint8)
    cv2.fillPoly(matte, [polygon], 255, cv2.LINE_AA)
    return cv2.GaussianBlur(matte, (0, 0), 2.7)


def prepare_ground_masks() -> None:
    prepare_removal_mattes()
    record = json.loads((WORK / "alpha.json").read_text(encoding="utf-8"))
    signature = [digest(WORK / "alpha.json"), digest(Path(__file__))]
    marker = WORK / "ground-mask-ready.json"
    if marker.is_file() and json.loads(marker.read_text()) == signature and all(
        frame_path(name, f).is_file() for name in ("crack", "cone") for f in FRAMES
    ):
        return
    (WORK / "crack").mkdir(exist_ok=True)
    (WORK / "cone").mkdir(exist_ok=True)
    guide = crack_guide()
    transforms = ground_transforms()
    for entry in record["frames"]:
        f = entry["frame"]
        if digest(frame_path("alpha", f)) != entry["preview_sha256"]:
            raise ValueError(f"The verified alpha has changed at frame {f}")
        actor = cv2.imread(str(frame_path("alpha", f)), cv2.IMREAD_GRAYSCALE)
        sam = cv2.imread(str(WORK / "reference-sam" / f"sam.{f:04d}.png"), cv2.IMREAD_GRAYSCALE)
        actor = np.maximum(sam, np.minimum(actor, cv2.dilate(sam, np.ones((13, 13), np.uint8))))
        crack = cv2.warpPerspective(guide, transforms[f], (960, 540))
        crack = cv2.resize(crack, SIZE)
        holdout = cv2.dilate(actor, np.ones((5, 5), np.uint8))
        for name, matte in (("crack", crack), ("cone", cone_mask(transforms[f]))):
            protected = np.rint(matte * (1 - holdout.astype(np.float32) / 255)).astype(np.uint8)
            assert not np.any((sam == 255) & (protected != 0))
            Image.fromarray(protected).save(frame_path(name, f), compress_level=1)
    marker.write_text(json.dumps(signature))
