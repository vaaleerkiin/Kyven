"""A shared clean background in camera coordinates for a registered shot."""
from __future__ import annotations

import mmap
import tempfile
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from kyven.ltx_clean_plate import images, moving_plate
from kyven.ltx_clean_plate.plate_match import _tone


def _shift(x, y):
    return np.float64([[1, 0, x], [0, 1, y], [0, 0, 1]])


def _rgb(channels, area):
    return np.stack([channels[key][area] for key in "RGB"], axis=2).astype(np.float32, copy=False)


def _median(samples, valid):
    count = valid.sum(axis=0)
    ordered = np.sort(np.where(valid[..., None], samples, np.inf), axis=0)
    middle = np.maximum(0, (count - 1) // 2)
    value = np.take_along_axis(ordered, middle[None, :, :, None], axis=0)[0]
    value[count == 0] = 0
    return value, count


@contextmanager
def _scratch_array(folder, shape, dtype):
    size = int(np.prod(shape)) * np.dtype(dtype).itemsize
    with tempfile.TemporaryFile(dir=folder) as file:
        file.truncate(size)
        with mmap.mmap(file.fileno(), size) as mapping:
            yield np.ndarray(shape, dtype=dtype, buffer=mapping)


class TemporalPlate:
    def __init__(self, matcher, base, scratch):
        self.matcher = matcher
        self.cv = matcher.cv
        self.base = base
        self.scratch = scratch
        self.groups = defaultdict(list)
        for frame, group in matcher.groups.items():
            self.groups[group].append(frame)
        self.group = None
        self.motion = OrderedDict()
        width, height = base["source_size"]
        l, t, r, b = base["processing_roi"]
        # Extra source context is for tracking passing objects, independently of the model crop.
        l, t, r, b = max(0, l - 160), max(0, t - 160), min(width, r + 160), min(height, b + 160)
        self.area = np.s_[t:b, l:r]
        self.size = (r - l, b - t)
        self.crop = _shift(-l, -t)
        scale = min(1., 560 / max(self.size))
        self.small = tuple(max(1, round(n * scale)) for n in self.size)
        sx, sy = self.small[0] / self.size[0], self.small[1] / self.size[1]
        self.reduce = np.float64([[sx, 0, (sx-1)/2], [0, sy, (sy-1)/2], [0, 0, 1]])

    def _to_anchor(self, frame):
        return self.crop @ self.anchor_pose @ np.linalg.inv(self.matcher.poses[frame])

    def _build(self, group):
        cv, frames = self.cv, self.groups[group]
        self.anchor_pose = self.matcher.poses[frames[len(frames) // 2]]
        w, h = self.size
        count = min(len(frames), 13, max(3, (384 << 20) // (13 * w * h)))
        selected = [frames[i] for i in np.rint(np.linspace(0, len(frames) - 1, count)).astype(int)]
        clear_frames = self.matcher.clear_frames.get(group, ())
        if clear_frames and len(frames) > count:
            indices = np.rint(np.linspace(0, len(clear_frames) - 1, min(3, count, len(clear_frames)))).astype(int)
            preferred = {clear_frames[i] for i in indices}
            for frame in sorted(preferred.difference(selected)):
                nearest = min((i for i, f in enumerate(selected) if f not in preferred),
                              key=lambda i: abs(selected[i] - frame))
                selected[nearest] = frame
        reference = np.empty((h, w, 3), np.float32)
        photo = np.empty_like(reference)
        valid = np.empty((h, w), bool)
        trusted = np.empty((h, w), np.float32)
        with (_scratch_array(self.scratch, (count, h, w, 3), np.float32) as samples,
              _scratch_array(self.scratch, (count, h, w), np.uint8) as kind):
            for index, frame in enumerate(selected):
                self.matcher.token.raise_if_cancelled()
                transform = self._to_anchor(frame)
                rgb = _rgb(images.read_exr(self.base["output_pattern"] % frame)[1], np.s_[:, :])
                covered = images.read_exr(self.base["support_pattern"] % frame)[1]["A"] > 0
                finite = np.isfinite(rgb).all(axis=2)
                clear = cv.erode((finite & ~covered).astype(np.uint8), np.ones((3, 3), np.uint8))
                rgb[~finite] = 0
                samples[index] = cv.warpPerspective(rgb, transform, self.size)
                inside = cv.warpPerspective(finite.astype(np.float32), transform, self.size) > .999
                exposed = cv.warpPerspective(clear.astype(np.float32), transform, self.size) > .999
                kind[index] = inside.astype(np.uint8) + exposed * np.uint8(2 if frame in clear_frames else 1)
            # Keep full-resolution scene-linear samples. Only a strip of the temporal
            # stack is sorted in RAM, even for an uncropped 4K plate.
            rows = max(1, min(h, (12 << 20) // (count * w * 12)))
            for y in range(0, h, rows):
                self.matcher.token.raise_if_cancelled()
                strip = slice(y, y + rows)
                data = samples[:, strip]
                observed = kind[:, strip] >= 2
                ref, seen = _median(data, kind[:, strip] > 0)
                rgb, photographs = _median(data, observed)
                agreement = np.max(np.abs(_tone(data) - _tone(rgb)), axis=3) < .06
                similar = np.max(np.abs(_tone(rgb) - _tone(ref)), axis=2) < .045
                reference[strip], photo[strip], valid[strip] = ref, rgb, seen >= 2
                clean = (kind[:, strip] == 3).any(axis=0)
                trusted[strip] = ((observed & agreement).sum(axis=0) >= 2) | ((photographs == 1) & (similar | clean))
        trusted *= cv.GaussianBlur(trusted, (0, 0), 3)
        self.reference = reference + trusted[..., None] * (photo - reference)
        self.valid = valid.astype(np.uint8)
        self.small_ref = cv.resize(self.reference, self.small, interpolation=cv.INTER_AREA)
        self.small_valid = cv.resize(valid.astype(np.float32), self.small, interpolation=cv.INTER_AREA) > .999
        self.motion.clear()
        self.members = frozenset(frames)
        self.group = group

    def _motion_frame(self, frame):
        if frame not in self.motion:
            self.matcher.token.raise_if_cancelled()
            cv = self.cv
            rgb, safe = self.matcher._donor(frame)
            transform = self.reduce @ self._to_anchor(frame)
            image = cv.warpPerspective(rgb, transform, self.small)
            clear = cv.warpPerspective(safe, transform, self.small) == 255
            if len(self.motion) >= 9:
                self.motion.popitem(last=False)
            self.motion[frame] = moving_plate.describe(cv, image, clear, self.small_ref, self.small_valid)
        self.motion.move_to_end(frame)
        return self.motion[frame]

    def _reconstruct_layer(self, observations, small_to_output, current, mask, source, output):
        cv = self.cv
        chosen = np.zeros_like(output)
        seen = np.zeros(mask.shape, bool)
        agreed = np.zeros_like(seen)
        for number, (dx, dy), layer in observations:
            self.matcher.token.raise_if_cancelled()
            move = small_to_output @ _shift(-dx, -dy)
            moving = cv.warpPerspective(layer.astype(np.float32), move, self.size) > .999
            if not np.any(moving & (mask > 0)):
                continue
            rgb, safe = self.matcher._donor(number)
            transform = move @ self.reduce @ self._to_anchor(number)
            moving &= cv.warpPerspective(safe, transform, self.size) == 255
            projected = cv.warpPerspective(rgb, transform, self.size)
            projected += current.offset - self._motion_frame(number).offset
            overlap = seen & moving & ~agreed
            agreed[overlap] = np.max(np.abs(_tone(projected[overlap]) - _tone(chosen[overlap])), axis=1) < .055
            first = moving & ~seen
            chosen[first] = projected[first]
            seen |= moving
        if np.any(agreed & (mask > 0)):
            confidence = np.minimum(cv.distanceTransform(agreed.astype(np.uint8), cv.DIST_L2, 5) / 6, 1)
            self._blend(output, source, chosen, mask, confidence)

    @staticmethod
    def _blend(output, source, plate, mask, confidence):
        edit = (mask > 0) & (confidence > 0)
        a = mask[edit, None]
        value = np.where(a >= 1, plate[edit], source[edit] * (1 - a) + plate[edit] * a)
        output[edit] += confidence[edit, None] * (value - output[edit])

    def apply(self, frame, source, generated, mask, strength):
        group = self.matcher.groups.get(frame)
        if group is None or len(self.groups[group]) < 3:
            self.matcher.apply(frame, source, generated, mask, strength)
            return
        if group != self.group:
            self._build(group)
        cv = self.cv
        raw = _rgb(generated, self.area)
        self.matcher.apply(frame, source, generated, mask, 1.)
        output = _rgb(generated, self.area)
        plate = _rgb(source, self.area)
        mask = mask[self.area]
        to_anchor = self._to_anchor(frame)
        to_output = self.crop @ np.linalg.inv(to_anchor)
        small_to_output = to_output @ np.linalg.inv(self.reduce)
        current = self._motion_frame(frame)
        reference = cv.warpPerspective(self.reference, to_output, self.size) + current.offset
        valid = cv.warpPerspective(self.valid.astype(np.float32), to_output, self.size) > .999
        trust = cv.warpPerspective(current.trust, small_to_output, self.size) * valid
        # A large coherent change inside a fully hidden area can be genuine motion.
        diff = np.max(np.abs(_tone(raw) - _tone(reference)), axis=2)
        change = cv.GaussianBlur(np.minimum(diff, .30), (0, 0), 8)
        trust *= np.clip((.13 - change) / .07, 0, 1)
        self._blend(output, plate, reference, mask, trust)
        small_edit = cv.warpPerspective((mask > 0).astype(np.uint8), np.linalg.inv(small_to_output), self.small)
        for observations in moving_plate.moving_layers(cv, frame, self.members, self._motion_frame, small_edit):
            self._reconstruct_layer(observations, small_to_output, current, mask, plate, output)
        edit = mask > 0
        value = output[edit] if strength == 1 else raw[edit] + strength * (output[edit] - raw[edit])
        for i, key in enumerate("RGB"):
            generated[key][self.area][edit] = value[:, i]


RECIPE_FILES = (Path(__file__), Path(moving_plate.__file__))
