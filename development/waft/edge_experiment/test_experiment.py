"""Synthetic tests only. No FBA, model, Nuke or local artist footage required."""

import unittest

import numpy as np

from kyven.cancellation import CancellationToken
from kyven.errors import KyvenError
from kyven.refine.temporal_edge import Settings, prepare, recover, repair, step


class Edges(unittest.TestCase):
    def setUp(self) -> None:
        self.token = CancellationToken()
        self.a = np.zeros((64, 96), np.float32)
        self.a[:, 20:60] = 1.0
        self.a[:, 60:64] = [0.96, 0.74, 0.5, 0.1]
        self.rgb = np.ones((*self.a.shape, 3), np.float32) * 0.05
        self.rgb[:, 60:] = 0.5
        self.cfg = Settings(extend_size=5, inner_band=9)

    def test_rim_and_pad(self) -> None:
        self.rgb[:, 28:38] = [2.5, -0.35, 0.8]
        src = prepare(self.rgb, self.a, self.cfg, self.token)
        straight, w = recover(0, {0: src}, {}, self.cfg, self.token)
        np.testing.assert_array_equal(straight[src.core], self.rgb[src.core])
        np.testing.assert_allclose(straight[31, 59:64], 0.05, atol=0.0002)
        self.assertTrue((straight[31, 64:69] > 0).all())
        self.assertTrue((straight[:, 69:] == 0).all())
        self.assertFalse(w.any())

    def test_occlusion_and_out_of_bounds(self) -> None:
        flow = np.zeros((*self.a.shape, 2), np.float32)
        flow[..., 0] = 9.0
        p = np.float32([[5, 8], [91, 17]])
        q, w = step(p, flow, -flow)
        np.testing.assert_array_equal(q, [[14, 8], [100, 17]])
        np.testing.assert_array_equal(w, [1, 0])
        self.assertFalse(step(p, flow, flow)[1].any())

    def test_two_hop_and_zero_strength(self) -> None:
        a = np.full_like(self.a, 0.5)
        rgb = np.full_like(self.rgb, 0.3)
        f = prepare(rgb, a, self.cfg, self.token)
        src = prepare(rgb * 0.4, np.ones_like(a), self.cfg, self.token)
        frames = {0: f, 1: f, 2: src}
        shifts = np.zeros((*a.shape, 2), np.float32)
        flows = {(i, j): shifts for i, j in [(0, 1), (1, 0), (1, 2), (2, 1)]}
        fg, w = recover(0, frames, flows, self.cfg, self.token)
        self.assertGreater(w[32, 32, 0], 0.1)
        self.assertLess(fg[32, 32, 0], 0.3)
        for cfg in [Settings(temporal_radius=1), Settings(temporal_strength=0)]:
            result, maps = recover(0, frames, flows, cfg, self.token)
            np.testing.assert_array_equal(result, rgb)
            self.assertFalse(maps.any())

    def test_bad_edge_vectors(self) -> None:
        src = prepare(self.rgb, self.a, self.cfg, self.token)
        uv = np.zeros((*self.a.shape, 2), np.float32)
        uv[..., 1] = 3
        back = -uv
        uv[:, 60:] = [40, -12]
        clean = repair(src, src, uv, back)
        np.testing.assert_allclose(clean[30, 61], [0, 3], atol=0.25)

    def test_strict_and_cancel(self) -> None:
        a = self.a.copy()
        a[:, 60] = 0.981
        cfg = Settings()
        src = prepare(self.rgb, a, cfg, self.token)
        out, _ = recover(0, {0: src}, {}, cfg, self.token)
        np.testing.assert_array_equal(out[a >= 0.98], self.rgb[a >= 0.98])
        self.token.cancel()
        with self.assertRaises(KyvenError):
            recover(0, {0: src}, {}, cfg, self.token)

    def test_empty(self) -> None:
        src = prepare(self.rgb, np.zeros_like(self.a), self.cfg, self.token)
        fg, w = recover(0, {0: src}, {}, self.cfg, self.token)
        self.assertFalse(fg.any() or w.any())


if __name__ == "__main__":
    unittest.main()
