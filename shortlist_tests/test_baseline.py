"""Synthetic, scalar checks of the nine NumPy comparison methods."""

import math
import unittest
from unittest.mock import patch

import numpy as np

from shortlist_bench import baseline


def reference(s, zyx, valid, click, k, origin_uv, click_uv):
    """Sort Python scalars and check each candidate against every accepted peer."""
    h, w = s.shape
    ids = [i for i in range(s.size) if valid.flat[i] and math.isfinite(s.flat[i])]
    ids.sort(key=lambda i: (-float(s.flat[i]), i))
    ranks = {i: r for r, i in enumerate(ids, 1)}

    def site(i):
        return origin_uv[0] + i % w, origin_uv[1] + i // w

    def native(i):
        return tuple(map(float, zyx[i // w, i % w]))

    def bins(point):
        return tuple(
            min(hi, max(0, math.floor((v - 3.5) / 8))) for v, hi in zip(point, (2424, 962, 962))
        )

    def maximum(a, b):
        return max(abs(x - y) for x, y in zip(a, b))

    def qualifies(name, i, anchors):
        if name == "raw":
            return True
        if name == "peaks3":
            x, y = i % w, i // w
            return all(
                ranks.get(v * w + u, math.inf) >= ranks[i]
                for v in range(max(0, y - 1), min(h, y + 2))
                for u in range(max(0, x - 1), min(w, x + 2))
            )
        for uv, pos in anchors:
            if name.startswith("uv") and maximum(site(i), uv) <= int(name[2:]):
                return False
            if name.startswith("xyz") and math.dist(native(i), pos) < int(name[3:]):
                return False
            if name == "linf16" and maximum(native(i), pos) < 16:
                return False
            if name == "floor2" and maximum(bins(native(i)), bins(pos)) < 2:
                return False
        return True

    result = {}
    for name in ("raw", "peaks3", "uv16", "uv32", "uv64", "xyz8", "xyz16", "linf16", "floor2"):
        result[name] = []
        anchors = [(click_uv, tuple(map(float, click)))]
        for i in ids:
            if len(result[name]) == k:
                break
            if site(i) == click_uv or not qualifies(name, i, anchors):
                continue
            result[name].append((i, float(s.flat[i]), ranks[i]))
            anchors.append((site(i), native(i)))
    return result


class Baselines(unittest.TestCase):
    def test_independent_scalar_oracle(self):
        rng = np.random.default_rng(845)
        for shape in ((1, 1), (1, 79), (55, 9), (10, 16)):
            # Strided views, plateaus, excluded NaNs and masked finite values.
            v = rng.integers(0, 8, size=shape[::-1]).T.astype("f4") / 8
            m = (rng.random(size=shape[::-1]) > 0.2).T
            p = rng.integers(0, 13, size=(*shape[::-1], 3)).transpose(1, 0, 2) * 4.0 + 3.5
            v.flat[::13] = np.nan
            v.flat[::27] = np.inf
            p[~m] = np.nan
            for arr in (v, m, p):
                arr.flags.writeable = False
            origin = (500, 320)
            for address in (origin, (501, 322), (200, 90)):
                for k in (0, 1, 8, 19):
                    click = np.array([3.5, 11.5, 15.5])
                    expected = reference(v, p, m, click, k, origin, address)
                    with patch.object(baseline, "_BLOCK", 17):
                        got = baseline.controls(v, p, m, click, k, origin_uv=origin, click_uv=address)
                    self.assertEqual(got, expected)
                    self.assertEqual(tuple(got), tuple(expected))
                    for rows in got.values():
                        for i, score, rank in rows:
                            self.assertEqual((type(i), type(score), type(rank)), (int, float, int))

    def test_click_ties_and_local_peaks(self):
        s = np.array([[1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 0.0, 1.0]])
        p = np.ones(s.shape + (3,))
        args = (s, p, np.ones_like(s, dtype=bool), [1.0, 1.0, 1.0], 12)
        here = baseline.controls(*args, origin_uv=(20, 30), click_uv=(20, 30))
        self.assertEqual(here["raw"][0], (1, 1.0, 2))
        self.assertEqual(here["peaks3"], [(3, 1.0, 3)])
        # An outside UV whose flattened index would wrap to row one.
        other = baseline.controls(*args, origin_uv=(20, 30), click_uv=(24, 30))
        self.assertEqual(len(other["raw"]), 8)
        self.assertEqual(other["peaks3"], [(0, 1.0, 1), (3, 1.0, 3)])
        self.assertFalse(other["xyz8"])

    def test_native_thresholds(self):
        # Query is in a different field. All score ranks precede suppression.
        s = np.array([[1.0, 0.9, 0.8, 0.7, 0.6, 0.5]])
        p = np.array([[[3.5 + d, 3.5, 3.5] for d in (0, 7.5, 8, 15.5, 16, 32)]])
        out = baseline.controls(
            s, p, np.ones(s.shape, bool), [3.5] * 3, 10, origin_uv=(100, 100), click_uv=(0, 0)
        )
        self.assertEqual([r for _, _, r in out["xyz8"]], [3, 5, 6])
        for name in ("xyz16", "linf16", "floor2"):
            self.assertEqual([r for _, _, r in out[name]], [5, 6])
        p = np.array([[[15.5, 15.5, 3.5]]])
        out = baseline.controls(
            s[:, :1], p, np.ones((1, 1), bool), [3.5] * 3, 1, origin_uv=(100, 100), click_uv=(0, 0)
        )
        self.assertTrue(out["xyz16"])
        self.assertFalse(out["linf16"])
        self.assertFalse(out["floor2"])

    def test_closed_uv_squares_and_deep_scan(self):
        s = np.ones((1, 2100), np.float32)
        m = np.zeros(s.shape, bool)
        m[0, [0, 16, 17, 32, 33, 34, 64, 65, 130]] = True
        p = np.full((1, s.size, 3), 15.0)
        out = baseline.controls(s, p, m, [15.0] * 3, 10, origin_uv=(11, 17), click_uv=(11, 17))
        self.assertEqual([i for i, _, _ in out["uv16"]], [17, 34, 64, 130])
        self.assertEqual([i for i, _, _ in out["uv32"]], [33, 130])
        self.assertEqual([i for i, _, _ in out["uv64"]], [65, 130])
        p[0, -1, 2] = 57.0
        out = baseline.controls(
            s, p, ~np.zeros_like(m), [15.0] * 3, 1, origin_uv=(11, 17), click_uv=(11, 17)
        )
        self.assertEqual(out["floor2"], [(2099, 1.0, 2100)])

    def test_clipping_and_empty_input(self):
        # First and last bins use physical limits rather than padded storage.
        p = np.array([[0.0, 0.0, 0.0], [11.5, 11.5, 11.5], [19399.0, 7702.0, 7702.0]])
        np.testing.assert_array_equal(baseline._lower(p), [[0, 0, 0], [1, 1, 1], [2424, 962, 962]])
        kw = dict(origin_uv=(0, 0), click_uv=(0, 0))
        s = np.full((3, 1), np.nan)
        m = np.zeros_like(s, dtype=bool)
        self.assertFalse(any(baseline.controls(s, p[:, None], m, p[0], 2, **kw).values()))
        with self.assertRaises(ValueError):
            baseline.controls(s, p[:, None], m, p[0], -1, **kw)
        with self.assertRaises(ValueError):
            baseline.controls(s, p[:, None], m.astype("u1"), p[0], 1, **kw)
        with self.assertRaises(ValueError):
            baseline.controls(s, p[:, None], m, [1, 2, np.nan], 1, **kw)


if __name__ == "__main__":
    unittest.main()
