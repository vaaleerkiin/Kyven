"""Track a visible rectangular border within a planar reference matte."""
import cv2
import numpy as np


def _samples(image, positions):
    return cv2.remap(image, positions[..., 0].astype(np.float32),
                     positions[..., 1].astype(np.float32), cv2.INTER_LINEAR)


class PlanarBorder:
    """Four independently verified edges constrain a perspective transform."""

    @classmethod
    def from_reference(cls, image, region, holdout):
        x, y, w, h = cv2.boundingRect(region)
        if min(w, h) < 48:
            return None
        patch = image[y:y+h, x:x+w]
        smooth = cv2.GaussianBlur(patch, (5, 5), 1)
        model = cls._from_edges(image, region, holdout, cv2.Canny(smooth, 20, 60), x, y)
        if model is not None:
            return model
        # A soft, interrupted rim can have four good lines but no closed
        # contour. Join small gaps for proposals only; fit on the original plate.
        edges = cv2.morphologyEx(cv2.Canny(smooth, 10, 30), cv2.MORPH_CLOSE,
                                 np.ones((3, 3), np.uint8))
        return cls._from_edges(image, region, holdout, edges, x, y)

    @classmethod
    def _from_edges(cls, image, region, holdout, edges, x, y):
        contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        minimum = max(1200, .30 * cv2.countNonZero(region))
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(contour) < minimum:
                break
            poly = cv2.approxPolyDP(contour, .012 * cv2.arcLength(contour, True), True)
            if len(poly) != 4 or not cv2.isContourConvex(poly):
                continue
            corners = poly.reshape(4, 2).astype(np.float32) + (x, y)
            border = cls(image, corners)
            if any(np.mean(_samples(region, samples[:, None]) > 127) < .9
                   for samples in border.samples):
                continue
            fitted = border.locate(image, holdout, corners, 5)
            if fitted is not None:
                return cls(image, fitted)
        return None

    def __init__(self, image, corners):
        self.corners = np.float32(corners)
        self.samples = []
        self.contrasts = []
        for a, b in zip(self.corners, np.roll(self.corners, -1, axis=0)):
            pts = np.linspace(a, b, 48, dtype=np.float32)[3:-3]
            normal = self.normal(a, b)
            self.samples.append(pts)
            self.contrasts.append(self.contrast(image, pts[:, None], normal)[:, 0])

    @staticmethod
    def normal(a, b):
        dx, dy = b - a
        return np.array([-dy, dx]) / max(np.hypot(dx, dy), 1e-6)

    @staticmethod
    def contrast(image, pts, normal):
        return (_samples(image, pts + 2.5 * normal).astype(np.float32)
                - _samples(image, pts - 2.5 * normal))

    def locate(self, image, holdout, guess, radius):
        lines = []
        shifts = np.arange(-radius, radius+1, dtype=np.float32)
        h, w = image.shape
        for i, (a, b) in enumerate(zip(guess, np.roll(guess, -1, axis=0))):
            normal = self.normal(a, b)
            positions = np.linspace(a, b, 48)[3:-3, None] + shifts[None, :, None] * normal
            contrast = self.contrast(image, positions, normal)
            ref = self.contrasts[i][:, None]
            response = contrast * np.sign(ref)
            valid = ((np.abs(ref) >= 10) & (response >= np.maximum(8, np.abs(ref)*.32))
                     & (positions[..., 0] >= 3) & (positions[..., 0] < w-3)
                     & (positions[..., 1] >= 3) & (positions[..., 1] < h-3))
            if holdout is not None:
                valid &= _samples(holdout, positions) < 128
            # Prefer the nearest consistent edge over another high-contrast rim.
            scores = np.where(valid, response / np.maximum(12, np.abs(ref)) - .014*abs(shifts), -np.inf)
            rows = np.flatnonzero(valid.any(axis=1))
            if len(rows) < 10:
                return None
            cols = scores[rows].argmax(axis=1)
            pts = np.float32(positions[rows, cols])
            interior = (cols > 0) & (cols < len(shifts)-1)
            r, c = rows[interior], cols[interior]
            lo, mid, hi = response[r, c-1], response[r, c], response[r, c+1]
            offset = np.clip(.5*(lo-hi) / np.minimum(lo+hi-2*mid, -1), -.5, .5)
            pts[interior] += offset[:, None] * normal
            vx, vy, px, py = cv2.fitLine(pts, cv2.DIST_WELSCH, 0, .01, .01).ravel()
            good = abs((pts[:, 0]-px)*vy - (pts[:, 1]-py)*vx) < 2
            if good.sum() < max(10, .6*len(rows)) or np.ptp(rows[good]) < 17:
                return None
            vx, vy, px, py = cv2.fitLine(pts[good], cv2.DIST_L2, 0, .01, .01).ravel()
            lines.append([vy, -vx, vx*py - vy*px])
        intersections = np.cross(np.roll(lines, 1, axis=0), lines)
        if np.any(abs(intersections[:, 2]) < .12):
            return None
        quad = np.float32(intersections[:, :2] / intersections[:, 2:])
        if not cv2.isContourConvex(quad) or np.linalg.norm(quad-guess, axis=1).max() > 3*radius:
            return None
        return quad

    def transform(self, image, holdout, previous):
        guess = cv2.perspectiveTransform(self.corners[None], previous)[0]
        radius = int(np.clip(np.linalg.norm(guess - np.roll(guess, 1, axis=0), axis=1).min()*.05, 7, 24))
        quad = self.locate(image, holdout, guess, radius)
        if quad is not None:
            return cv2.getPerspectiveTransform(self.corners, quad)
        return None


class ChromaBorder:
    """Use a uniform, saturated interior to distinguish a rim from nearby edges."""

    def __init__(self, axis):
        self.axis = axis

    def matte(self, image):
        ab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 1:].astype(np.float32) - 128
        projection = ab[:, :, 0] * self.axis[0] + ab[:, :, 1] * self.axis[1]
        mask = (projection > .4 * np.dot(self.axis, self.axis)).astype(np.uint8) * 255
        # A hard step gives several identical normal-profile maxima. Smoothing
        # centers the peak on the silhouette in both reference and target.
        return cv2.GaussianBlur(mask, (9, 9), 1.6)

    @classmethod
    def from_reference(cls, image, region, holdout, border):
        interior = np.zeros_like(region)
        cv2.fillConvexPoly(interior, np.int32(border.corners), 255)
        inner = cv2.erode(interior, np.ones((13, 13), np.uint8))
        pixels = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 1:][(inner & region) > 0][::16]
        if len(pixels) < 32:
            return None
        axis = np.float32(np.median(pixels, axis=0)) - 128
        if np.linalg.norm(axis) < 25:
            return None
        model = cls(axis)
        matte = model.matte(image)
        candidate = PlanarBorder.from_reference(matte, region, holdout)
        if candidate is None:
            return None
        shape = np.zeros_like(interior)
        cv2.fillConvexPoly(shape, np.int32(candidate.corners), 255)
        if (cv2.countNonZero(shape & interior) < .85 * cv2.countNonZero(shape | interior)
                or cv2.mean(matte, mask=inner)[0] < .90 * 255):
            return None
        model.border = candidate
        return model
