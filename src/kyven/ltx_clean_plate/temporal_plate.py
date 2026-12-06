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
    def __init__(self, matcher, base, scratch, *, mask_pattern=None):
        self.matcher = matcher
        self.cv = matcher.cv
        self.base = base
        self.scratch = scratch
        self.mask_pattern = str(mask_pattern) if mask_pattern is not None else None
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
                header, channels = images.read_exr(self.base["output_pattern"] % frame)
                mask_path = self.mask_pattern % frame if self.mask_pattern else None
                coverage = images.mask_frame(mask_path, header, channels)
                rgb = _rgb(channels, np.s_[:, :])
                finite = np.isfinite(rgb).all(axis=2)
                clear = cv.erode((finite & (coverage == 0)).astype(np.uint8), np.ones((3, 3), np.uint8))
                # The cached RGB already includes the matte. A fractional pixel
                # still contains foreground and cannot serve as a clean donor.
                unmixed = finite & ((coverage == 0) | (coverage == 1))
                rgb[~finite] = 0
                samples[index] = cv.warpPerspective(rgb, transform, self.size)
                inside = cv.warpPerspective(unmixed.astype(np.float32), transform, self.size) == 1
                exposed = cv.warpPerspective(clear.astype(np.float32), transform, self.size) == 1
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

    def _reconstruct_layer(self, observations, small_to_output, current, mask, source, output, reference):
        cv = self.cv
        chosen = np.zeros_like(output)
        seen = np.zeros(mask.shape, bool)
        agreed = np.zeros_like(seen)
        attenuation_sum = np.zeros_like(output)
        shadow_weight = np.zeros_like(mask)
        edge_error = np.zeros_like(mask)
        exposed = cv.erode((mask == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for number, (dx, dy), layer in observations:
            self.matcher.token.raise_if_cancelled()
            move = small_to_output @ _shift(-dx, -dy)
            # Keep the low-contrast penumbra around a tracked surface. The two
            # independent observations below still have to confirm its color.
            surround = cv.dilate(layer, cv.getStructuringElement(cv.MORPH_ELLIPSE, (45, 45)))
            moving = cv.warpPerspective(surround.astype(np.float32), move, self.size) > .999
            if not np.any(moving & (mask > 0)):
                continue
            rgb, safe = self.matcher._donor(number)
            transform = move @ self.reduce @ self._to_anchor(number)
            safe = cv.warpPerspective(safe, transform, self.size) == 255
            moving &= safe
            projected = cv.warpPerspective(rgb, transform, self.size)
            projected += current.offset - self._motion_frame(number).offset
            background = cv.warpPerspective(self.reference, move @ self.reduce, self.size) + current.offset
            bg_valid = cv.warpPerspective(self.valid.astype(np.float32), move @ self.reduce, self.size) > .999
            illumination, weight = moving_plate.shadow_observation(cv, projected, background, reference, moving, bg_valid)
            attenuation_sum += illumination * weight[..., None]
            shadow_weight += weight
            core = cv.warpPerspective(layer.astype(np.float32), move, self.size) > .999
            moving &= core
            x, y, w, h = cv.boundingRect((moving & (mask > 0)).astype(np.uint8))
            if not w:
                continue
            # Bound dense motion estimation to the edit and its exposed neighbors.
            area = np.s_[max(0, y-96):y+h+96, max(0, x-96):x+w+96]
            witnessed = (exposed & moving & ~seen)[area] & np.isfinite(source[area]).all(axis=2)
            delta = np.max(np.abs(_tone(projected[area]) - _tone(source[area])), axis=2)
            edge_error[area][witnessed] = delta[witnessed]
            aligned = moving_plate.align_detail(cv, projected[area], source[area], exposed[area] & moving[area], moving[area])
            projected[area] = moving_plate.match_boundary(cv, aligned, source[area], exposed[area], moving[area])
            overlap = seen & moving & ~agreed
            agreed[overlap] = np.max(np.abs(_tone(projected[overlap]) - _tone(chosen[overlap])), axis=1) < .055
            first = moving & ~seen
            chosen[first] = projected[first]
            seen |= moving
        if np.any(agreed & (mask > 0)):
            # Rotating details can disagree on individual pixels inside a well
            # supported surface. Use the nearest photo when its neighborhood agrees.
            support = cv.GaussianBlur(agreed.astype(np.float32), (0, 0), 5)
            confidence = np.clip((support - .18) / .56, 0, 1)
            margin = cv.distanceTransform(seen.astype(np.uint8), cv.DIST_L2, 5)
            confidence *= np.minimum(margin / 8, 1)
            self._blend(output, source, chosen, mask, confidence)
            # Smooth the illumination field, never the underlying plate texture.
            kernel = moving_plate.penumbra_kernel(cv, small_to_output, observations[0][1], current.gray.shape)
            density = cv.filter2D(shadow_weight, -1, kernel)
            illumination = cv.filter2D(attenuation_sum, -1, kernel) / np.maximum(density[..., None], .001)
            shadow_plate = reference * illumination
            certainty = np.clip(density / .65, 0, 1)
            # Require a neighborhood of consistent dimming. This excludes small
            # dark marks on patterned, opaque objects such as a moving grille.
            interior = cv.filter2D((shadow_weight > .5).astype(np.float32), -1, kernel)
            certainty *= np.clip((interior - .42) / .38, 0, 1)
            confirmed = cv.GaussianBlur((shadow_weight > 1.25).astype(np.float32), (0, 0), 4) > .5
            distance = cv.distanceTransform((~confirmed).astype(np.uint8), cv.DIST_L2, 5)
            certainty *= np.clip(1 - distance / 160, 0, 1)
            certainty *= np.clip(1 - cv.filter2D(confidence, -1, kernel), 0, 1)
            self._blend(output, source, shadow_plate, mask, certainty)
            witnessed = (exposed & seen).astype(np.float32)
            density = cv.GaussianBlur(witnessed, (0, 0), 8)
            mismatch = cv.GaussianBlur(edge_error, (0, 0), 8) / np.maximum(density, .02)
            moving_plate.join_detail(cv, output, mask, confidence * np.clip((mismatch - .008) / .025, 0, 1))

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
        # A changing amount of exposed background can perturb the exposure
        # estimate. Smooth small deviations while retaining a real exposure cut.
        nearby = [self._motion_frame(n).offset for n in (frame-1, frame, frame+1) if n in self.members]
        exposure = np.median(nearby, axis=0)
        if np.max(np.abs(current.offset - exposure)) > .008:
            exposure = current.offset
        reference = cv.warpPerspective(self.reference, to_output, self.size) + exposure
        valid = cv.warpPerspective(self.valid.astype(np.float32), to_output, self.size) > .999
        trust = cv.warpPerspective(current.trust, small_to_output, self.size) * valid
        # A large coherent change inside a fully hidden area can be genuine motion.
        diff = np.max(np.abs(_tone(raw) - _tone(reference)), axis=2)
        change = cv.GaussianBlur(np.minimum(diff, .30), (0, 0), 8)
        trust *= np.clip((.13 - change) / .07, 0, 1)
        self._blend(output, plate, reference, mask, trust)
        small_edit = cv.warpPerspective((mask > 0).astype(np.uint8), np.linalg.inv(small_to_output), self.small)
        for observations in moving_plate.moving_layers(cv, frame, self.members, self._motion_frame, small_edit):
            self._reconstruct_layer(observations, small_to_output, current, mask, plate, output, reference)
        edit = mask > 0
        value = output[edit] if strength == 1 else raw[edit] + strength * (output[edit] - raw[edit])
        for i, key in enumerate("RGB"):
            generated[key][self.area][edit] = value[:, i]


RECIPE_FILES = (Path(__file__), Path(moving_plate.__file__))
