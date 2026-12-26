"""Synthetic tests for distinct.py. No feature data or network required."""

from itertools import product
from struct import pack, unpack
import unittest
import numpy as np
from distinct import shortlist, support


def scalar(p):
    # Independent scalar reference with explicit IEEE binary32 storage.
    if not all(0 <= v < n for v, n in zip(p, (19400, 7703, 7703))):
        return set()
    pairs = []
    for v, n in zip(p, (2425, 963, 963)):
        x = min(n - 1, max(0.0, (float(v) + 0.5) / 8 - 0.5))
        frac = x - int(x)
        pairs.append(((int(x), 1 - frac), (int(x) + 1, frac)))
    return {
        (z, y, x)
        for (z, a), (y, b), (x, c) in product(*pairs)
        if unpack("<f", pack("<f", a * b * c))[0] > 0
    }


def reference(scores, zyx, valid, click, k):
    occupied = scalar(click)
    choices = []
    for i, score in enumerate(scores.ravel()):
        if valid.flat[i] and np.isfinite(score):
            tokens = scalar(zyx.reshape(-1, 3)[i])
            if tokens:
                choices.append((-float(score), i, tokens))
    out = []
    for rank, (neg, i, tokens) in enumerate(sorted(choices), 1):
        if not occupied.intersection(tokens):
            occupied |= tokens
            out.append((i, -neg, rank))
            if len(out) == k:
                break
    return out


class Support(unittest.TestCase):
    def test_frame_clamp_and_invalid(self):
        points = [[0, -0.0, 0], [19399.999, 7702.999, 7702.999], [3.5] * 3, [7.5] * 3]
        ids = support(points)
        self.assertEqual(ids.dtype, np.int64)
        self.assertEqual(ids.shape, (4, 8))
        self.assertEqual(ids[:, 0].tolist(), [0, 2248869824, 0, 0])
        self.assertTrue((ids[:3, 1:] == -1).all())
        self.assertEqual(ids[-1].tolist(), [0, 1, 963, 964, 927369, 927370, 928332, 928333])
        bad = [
            [19400, 0, 0],
            [0, 7703, 0],
            [0, 0, 7703],
            [-1e-320, 0, 0],
            [1e300, 0, 0],
            [0, np.nan, 0],
            [np.inf, 0, 0],
            [0, 0, -np.inf],
        ]
        self.assertTrue((support(bad) == -1).all())
        self.assertEqual(support(np.empty((0, 3))).shape, (0, 8))

    def test_exact_and_near_seams(self):
        at = [3.5, 3.5, 11.5]
        left, right = np.nextafter(11.5, -np.inf), np.nextafter(11.5, np.inf)
        points = np.array([[[3.5, 3.5, left], at, [3.5, 3.5, right]]])
        self.assertEqual(support(points)[0, :, :2].tolist(), [[0, 1], [1, -1], [1, 2]])
        rows = shortlist(np.ones((1, 3)), points, np.ones((1, 3), bool), [0] * 3, 3)
        self.assertEqual(rows, [(1, 1.0, 2)])
        self.assertEqual(support([np.nextafter(3.5, np.inf)] * 3).tolist(), [0] + [-1] * 7)

    def test_float32_subnormal_positive_vs_zero(self):
        tie = 3.5 + 2.0**-47
        just_above = tie + 2.0**-50
        pts = np.array([[[just_above] * 3, [tie] * 3]])
        with np.errstate(all="raise"):
            self.assertEqual(support(pts)[0, :, -1].tolist(), [928333, -1])
            rows = shortlist(np.ones((1, 2)), pts, np.ones((1, 2), bool), [11.5] * 3, 2)
        self.assertEqual(rows, [(1, 1.0, 2)])

    def test_rejected_rows_do_not_reserve_any_tokens(self):
        # The first interpolation shares the click and token 1. Token 1 itself
        # remains eligible, as does token 2 after rejecting a second overlap.
        p = np.zeros((1, 4, 3))
        p[0, :, 2] = [7.5, 11.5, 15.5, 19.5]
        out = shortlist(np.ones((1, 4)), p, np.ones((1, 4), bool), [0] * 3, 4)
        self.assertEqual(out, [(1, 1.0, 2), (3, 1.0, 4)])

    def test_mask_missing_and_raw_rank(self):
        p = np.full((2, 4, 3), 3.5)
        p[..., 2] = np.array([[11.5, 11.5, 11.5, np.nan], [11.5, 19.5, 3.5, 27.5]])
        s = np.array([[np.inf, np.nan, -np.inf, 0.9], [0.8, -0.5, 0.7, -0.5]])
        v = np.ones_like(s, bool)
        v[1, 0] = False
        self.assertEqual(shortlist(s, p, v, [3.5] * 3, 10), [(5, -0.5, 2), (7, -0.5, 3)])
        self.assertEqual(shortlist(s, p, v & False, [3.5] * 3, 10), [])

    def test_full_plateau_across_prefixes(self):
        shape = (256, 256)
        p = np.zeros(shape + (3,))
        s = np.ones(shape, np.float32)
        v = np.ones(shape, bool)
        ix = [4095, 4096, 16383, 16384, 65535]
        p.reshape(-1, 3)[ix, 2] = 3.5 + 8 * np.arange(1, 6)
        self.assertEqual(shortlist(s, p, v, [0] * 3, 10), [(i, 1.0, i + 1) for i in ix])
        # One score strictly above the plateau, then a signed-zero tie.
        s[:] = -0.0
        s.flat[65535] = np.float32(0.5)
        s.flat[4096] = 0.0
        self.assertEqual(
            shortlist(s, p, v, [0] * 3, 3), [(65535, 0.5, 1), (4095, 0.0, 4097), (4096, 0.0, 4098)]
        )

    def test_randomized_stable_reference(self):
        rng = np.random.default_rng(1827)
        for dtype in [np.float16, np.float32, np.float64]:
            shape = (79, 81)
            p = 3.5 + 8 * rng.integers(0, 6, shape + (3,)) + rng.choice([0.0, 0.3], shape + (3,))
            s = rng.choice([1.0, 0.25, 0.5, np.nan, 0.0, -0.875, np.inf], shape).astype(dtype)
            p[::12, ::9, 2] = -1
            v = rng.random(shape) > 0.1
            s, p, v = s.T, p.transpose(1, 0, 2), v.T
            expected = reference(s, p, v, [4, 5, 6], 100)
            self.assertEqual(shortlist(s, p, v, [4, 5, 6], np.int64(100)), expected)

    def test_mixed_prefixes_and_float64_precision(self):
        rng = np.random.default_rng(39)
        shape = (160, 160)
        p = np.zeros(shape + (3,))
        v = np.ones(shape, bool)
        scores = rng.choice([0.125, 0.25, 0.5, 0.875], shape)
        # All ordinary rows share the query. A few distinct rows follow
        # the high-score plateau, with two values that round to .125 in f32.
        ix = np.arange(8)
        scores.flat[ix] = 0.125
        scores.flat[6] = np.nextafter(0.125, 1.0)
        p.reshape(-1, 3)[ix, 2] = 3.5 + 8 * np.arange(1, 9)
        p.reshape(-1, 3)[200:450, 1] = np.nan
        expected = reference(scores, p, v, [0] * 3, 10)
        self.assertEqual(expected[0][0], 6)
        self.assertEqual(shortlist(scores, p, v, [0] * 3, 10), expected)

    def test_empty_and_bad_inputs(self):
        args = (np.empty((0, 4)), np.empty((0, 4, 3)), np.empty((0, 4), bool))
        self.assertEqual(shortlist(*args, [3.5] * 3, 1), [])
        for bad in [0, -1, 101, True, 1.0]:
            with self.assertRaises(ValueError):
                shortlist(*args, [3.5] * 3, bad)
        for click in [[-1, 0, 0], [0, np.nan, 0], [0, 0, 7703], [[0, 0, 0]]]:
            with self.assertRaises(ValueError):
                shortlist(*args, click, 1)
        for flag in [False, 1, None]:
            with self.assertRaises(ValueError):
                shortlist(*args, [0, 0, 0], 1, click_valid=flag)
        for invalid in [np.zeros((0, 4), int), np.ones((1, 4), bool), np.ma.array(args[2])]:
            with self.assertRaises(ValueError):
                shortlist(*args[:2], invalid, [0, 0, 0], 1)


if __name__ == "__main__":
    unittest.main()
