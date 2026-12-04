"""Reconstruct persistent occlusions from a mask, then carry the clean patch with the background."""

from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from kyven.atomic_io import replace_with_retry
from kyven.errors import ErrorCode, KyvenError
from kyven.hashing import cached_file_sha256
from kyven.inpaint.models import InpaintRequest
from kyven.ltx_alpha.service import _digest, _input_hashes
from kyven.ltx_clean_plate import images, plate_match
from kyven.ltx_clean_plate.service import (
    RESULT,
    SUPPORT,
    _cached_version,
    _frame,
    _geometry,
    _output_hashes,
)

MODEL = "big-lama-native"


@dataclass
class Reference:
    frame: int
    rgb: np.ndarray
    clear: np.ndarray


class TrackedFill:
    def __init__(self, request, geometry, registry, matcher, scratch):
        self.request, self.registry, self.matcher, self.scratch = (
            request,
            registry,
            matcher,
            scratch,
        )
        self.roi = geometry["processing_roi"]
        self.content = tuple(geometry["content_size"])
        self.anchor = self.photograph = None
        self.anchor_frames = []
        self.photographed_frames = []

    def _reference(self, frame, channels, mask):
        l, t, r, b = self.roi
        rgb = np.stack([channels[c][t:b, l:r] for c in "RGB"], axis=2).astype(np.float32)
        coverage = mask[t:b, l:r]
        clear = (coverage == 0) & np.isfinite(rgb).all(axis=2)
        if coverage.any():
            if not self.registry.is_available(MODEL):
                raise KyvenError(
                    ErrorCode.MODEL_NOT_FOUND,
                    "Auto Remove needs Big-LaMa Native for the hidden background.",
                    recoverable=True,
                    suggested_action="Open Model Manager and install Big-LaMa Native.",
                )
            image = images.guide_rgb(channels, self.roi, self.content, self.content)
            source = self.scratch / "source.png"
            mask_file = self.scratch / "mask.png"
            Image.fromarray(np.rint(image * 255).astype(np.uint8)).save(source)
            # Preserve even a one-pixel wire when reducing the inference crop.
            binary = Image.fromarray((coverage > 0).astype(np.float32))
            reduced = np.asarray(binary.resize(self.content, Image.Resampling.BOX)) > 0
            Image.fromarray(reduced.astype(np.uint8) * 255).save(mask_file)
            req = InpaintRequest(source, mask_file, self.scratch / "inpaint.png", provider_id=MODEL)
            try:
                response = self.registry.activate(MODEL).predict(req, self.matcher.token)
            except KyvenError as exc:
                if exc.code in (ErrorCode.MODEL_NOT_FOUND, ErrorCode.DEPENDENCY_MISSING):
                    raise KyvenError(
                        exc.code,
                        exc.message,
                        exc.technical_detail,
                        True,
                        "Open Model Manager and install or repair Big-LaMa Native.",
                    ) from exc
                raise
            prediction = response.rgb.astype(np.float32) / 255
            if prediction.shape != (*reduced.shape, 3) or not np.isfinite(prediction).all():
                raise ValueError("Big-LaMa returned an invalid clean plate patch")
            opaque = (coverage > 0).astype(np.float32)
            local = {c: rgb[..., i] for i, c in enumerate("RGB")}
            images.composite(local, opaque, prediction, (0, 0, r - l, b - t), self.content)
        return Reference(frame, rgb, clear)

    def _project(self, ref, frame, source, mask, bounds):
        matcher, cv = self.matcher, self.matcher.cv
        if (
            ref is None
            or frame not in matcher.poses
            or matcher.groups[frame] != matcher.groups.get(ref.frame)
        ):
            return None
        l, t, r, b = bounds
        anchor_l, anchor_t = self.roi[:2]
        to_frame = np.float64([[1, 0, anchor_l], [0, 1, anchor_t], [0, 0, 1]])
        to_patch = np.float64([[1, 0, -l], [0, 1, -t], [0, 0, 1]])
        H = to_patch @ matcher.poses[frame] @ np.linalg.inv(matcher.poses[ref.frame]) @ to_frame
        size = (r - l, b - t)
        warped = cv.warpPerspective(ref.rgb, H, size)
        valid = cv.warpPerspective(np.ones(ref.clear.shape, np.uint8) * 255, H, size) == 255
        clear = cv.warpPerspective(ref.clear.astype(np.uint8) * 255, H, size) == 255
        outside = (mask == 0) & np.isfinite(source).all(axis=2)
        warped, valid = plate_match._refine_warp(
            cv, plate_match._gray(source), warped, valid, outside, clear
        )
        if not valid[mask > 0].all():
            return None
        # Test the registration in a collar of real, visible pixels beside the edit.
        collar = (ndimage.distance_transform_edt(mask == 0) <= 48) & outside & valid
        collar &= cv.erode(clear.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if collar.sum() < 32:
            return None
        paired = source[collar][::3], warped[collar][::3]
        bias = np.median(paired[0] - paired[1], axis=0)
        error = np.max(
            np.abs(plate_match._tone(paired[0]) - plate_match._tone(paired[1] + bias)), axis=1
        )
        if (
            not np.isfinite(error).all()
            or np.median(error) > 0.035
            or np.percentile(error, 85) > 0.105
        ):
            return None
        return warped + bias

    def apply(self, frame, channels, mask):
        ys, xs = np.nonzero(mask > 0)
        al, at, ar, ab = self.roi
        l, t = max(al, int(xs.min()) - 72), max(at, int(ys.min()) - 72)
        r, b = min(ar, int(xs.max()) + 73), min(ab, int(ys.max()) + 73)
        bounds = l, t, r, b
        source = np.stack([channels[c][t:b, l:r] for c in "RGB"], axis=2).astype(np.float32)
        coverage = mask[t:b, l:r]
        photograph = None
        if self.request.plate_match > 0:
            for other in self.matcher.nearest_clear(frame):
                if self.photograph is None or self.photograph.frame != other:
                    _, photographed, empty = self.matcher.read(other)
                    self.photograph = self._reference(other, photographed, empty)
                photograph = self._project(self.photograph, frame, source, coverage, bounds)
                if photograph is not None:
                    self.photographed_frames.append(frame)
                    break
        clean = photograph if self.request.plate_match == 1 else None
        if clean is None:
            clean = self._project(self.anchor, frame, source, coverage, bounds)
        if clean is None:
            self.anchor = self._reference(frame, channels, mask)
            self.anchor_frames.append(frame)
            clean = self.anchor.rgb[t - at : b - at, l - al : r - al]
        if photograph is not None and self.request.plate_match < 1:
            clean = clean + self.request.plate_match * (photograph - clean)
        # Composite soft coverage once. Keep the unmodified source for multi-frame matching.
        result = {k: v.copy() if k in ("R", "G", "B") else v for k, v in channels.items()}
        selected = coverage > 0
        mixed = clean[selected].copy()
        weight = coverage[selected]
        soft = weight < 1
        mixed[soft] = (
            source[selected][soft] * (1 - weight[soft, None]) + mixed[soft] * weight[soft, None]
        )
        for i, c in enumerate("RGB"):
            result[c][t:b, l:r][selected] = mixed[:, i]
        self.matcher.apply(
            frame, channels, result, mask, self.request.plate_match, match_edges=False
        )
        return result


def run(request, token, registry):
    token.report_progress(0.01, "Checking the plate and removal matte")
    hashes = _input_hashes(request, token)
    geometry = _geometry(request, token)
    cv = plate_match.opencv()
    model = (
        registry.capabilities(MODEL)
        if MODEL in registry.registered_ids and not geometry["empty_mask"]
        else None
    )
    identity = [model.model_checksum, model.provider_version] if model else None
    key = _digest(
        [
            "tracked-inpaint",
            hashes,
            request.first_frame,
            request.last_frame,
            geometry,
            request.plate_match,
            identity,
            [
                cached_file_sha256(Path(p))
                for p in (__file__, images.__file__, plate_match.__file__)
            ],
            None if cv is None else cv.__version__,
        ]
    )
    root = request.output_dir / key
    folder = _cached_version(root, request, token, RESULT, extra="method.json")
    cached = folder is not None
    if not cached:
        root.mkdir(parents=True, exist_ok=True)
        version = uuid.uuid4().hex
        with tempfile.TemporaryDirectory(dir=root, prefix=".auto-") as work:
            scratch = Path(work)
            stage = scratch / "final"
            stage.mkdir()
            token.report_progress(0.06, "Registering the unmasked background")
            matcher = None
            if not geometry["empty_mask"]:
                matcher = plate_match.PlateMatcher(
                    lambda f: _frame(request, f),
                    request.first_frame,
                    request.last_frame,
                    geometry["source_size"],
                    token,
                )
            fill = TrackedFill(request, geometry, registry, matcher, scratch)
            edited = 0
            for f in range(request.first_frame, request.last_frame + 1):
                token.raise_if_cancelled()
                header, channels, mask = _frame(request, f)
                if mask.any():
                    images.write_result(stage / (RESULT % f), header, fill.apply(f, channels, mask))
                    edited += 1
                else:
                    shutil.copyfile(str(request.source_pattern) % f, stage / (RESULT % f))
                images.write_result(
                    stage / (SUPPORT % f), header, {"A": (mask > 0).astype(np.float16)}
                )
                done = (f - request.first_frame + 1) / (
                    request.last_frame - request.first_frame + 1
                )
                token.report_progress(0.1 + 0.88 * done, f"Removing masked content at frame {f}")
            summary = {
                "anchor_frames": fill.anchor_frames,
                "photographed_frames": fill.photographed_frames,
                "tracked_frames": edited - len(fill.anchor_frames),
            }
            (stage / "method.json").write_text(json.dumps(summary), encoding="utf-8")
            output_hashes = _output_hashes(stage, request, token, RESULT)
            output_hashes.append(cached_file_sha256(stage / "method.json"))
            if hashes != _input_hashes(request, token):
                raise KyvenError(
                    ErrorCode.INVALID_REQUEST, "The source or mask changed during Auto Remove."
                )
            temporary = scratch / "current.json"
            temporary.write_text(
                json.dumps({"version": version, "hashes": output_hashes}), encoding="utf-8"
            )
            token.raise_if_cancelled()
            folder = root / version
            stage.rename(folder)
            replace_with_retry(temporary, root / "current.json")
    summary = json.loads((folder / "method.json").read_text(encoding="utf-8"))
    token.report_progress(1, "Auto Remove ready")
    return {
        **geometry,
        **summary,
        "fill_method": "auto",
        "cached": cached,
        "cache_key": key,
        "temporal_windows": 0,
        "first_frame": request.first_frame,
        "last_frame": request.last_frame,
        "output_count": request.last_frame - request.first_frame + 1,
        "plate_match": request.plate_match,
        "output_pattern": str(folder / RESULT),
        "support_pattern": str(folder / SUPPORT),
    }
