"""Fixed synthetic shortlist checks, without loading query or feature files."""

from itertools import combinations
import json
import unittest

import numpy as np

from shortlist_bench.audit import metrics


def audit(scores, positions, rows, slots=None, query=(400.0, 3.5, 3.5), origin=(0, 0), click=(800, 800)):
    s = np.asarray(scores, dtype=np.float32)[None]
    zyx = np.asarray(positions, dtype=np.float64)[None]
    r = metrics(
        s,
        zyx,
        np.isfinite(s),
        query,
        rows,
        len(rows) if slots is None else slots,
        origin_uv=origin,
        click_uv=click,
    )
    json.dumps(r, allow_nan=False)
    return r


class TestAudit(unittest.TestCase):
    def test_maximum_subset_beats_greedy(self):
        # The first result conflicts with both ends. The ends are exactly
        # 16 voxels apart, and all three have adequate query separation.
        s = [1.0, 0.5, 0.25]
        points = [(3.5, 3.5, x) for x in (11.5, 3.5, 19.5)]
        r = audit(s, points, [(0, 1, 1), (1, 0.5, 2), (2, 0.25, 3)], origin=(31, 12))
        self.assertEqual([r["max_n8"], r["max_n16"], r["max_n32"]], [3, 2, 1])
        self.assertEqual(r["min_native_pair"], 8.0)
        self.assertEqual(r["median_native_nn"], 8.0)
        self.assertEqual(r["min_uv_pair"], 1.0)
        self.assertEqual(r["median_uv_nn"], 1.0)
        self.assertEqual(r["uv32_cells"], 2)
        self.assertEqual(r["max_token_disjoint"], 3)
        self.assertEqual(r["token_union"], 3)

    def test_token_overlap_bridge_and_zero_weights(self):
        points = [(3.5, 3.5, x) for x in (7.5, 3.5, 11.5)]
        r = audit([0.75, 0.5, 0.25], points, [(0, 0.75, 1), (1, 0.5, 2), (2, 0.25, 3)])
        self.assertEqual(r["max_token_disjoint"], 2)
        self.assertEqual(r["shared_pairs"], 2)
        self.assertEqual(r["token_union"], 2)
        self.assertEqual(r["query_shared"], 0)
        r = audit([0.75, 0.5, 0.25], points, [(0, 0.75, 1), (1, 0.5, 2), (2, 0.25, 3)], query=(0, 0, 0))
        self.assertEqual(r["query_shared"], 2)
        self.assertEqual(r["max_token_disjoint"], 1)
        self.assertEqual(r["max_n8"], 1)
        self.assertEqual(r["max_n16"], 0)

    def test_zyx_extremes_clamp_versus_active_neighbors(self):
        p = [[0, 0, 0], [19399.5, 7702.5, 7702.5], [7.5, 7.5, 7.5]]
        r = audit([1, 1, 1], p, [(0, 1, 1), (1, 1, 2), (2, 1, 3)], query=(19399.9, 7702.9, 7702.9))
        self.assertEqual(r["token_union"], 9)
        self.assertEqual(r["query_shared"], 1)
        self.assertEqual(r["shared_pairs"], 1)
        self.assertEqual(r["max_token_disjoint"], 1)
        self.assertEqual(r["max_n8"], 2)

    def test_same_field_exact_click_and_padding(self):
        p = [[3.5, 3.5, x] for x in (3.5, 10.0, 20.0, 30.0, 40.0)]
        r = audit(
            [1.0, 0.75, np.nan, 0.5, -0.25],
            p,
            [(3, 0.5, 3)],
            slots=4,
            query=p[0],
            origin=(5, 3),
            click=(5, 3),
        )
        self.assertEqual(r["valid_count"], 4)
        self.assertEqual(r["eligible_count"], 3)
        self.assertEqual(r["filled"], 1)
        self.assertEqual(r["unfilled"], 3)
        self.assertEqual(r["fill_rate"], 0.25)
        self.assertEqual(r["last_raw_rank"], 3)
        self.assertEqual(r["paired_loss"], 0.25)
        self.assertEqual(r["worst_loss"], 0.25)
        self.assertEqual(r["worst_slot_loss"], 1.5)
        self.assertEqual(r["cosine_regret"], 0.625)
        self.assertEqual(r["min_uv_query"], 3.0)
        self.assertIsNone(r["min_native_pair"])

    def test_no_data_and_unfilled_are_distinct(self):
        p = [[3.5, 3.5, 3.5]]
        r = audit([np.nan], p, [], slots=10)
        self.assertTrue(r["no_data"])
        self.assertEqual(r["cosine_regret"], 0.0)
        self.assertIsNone(r["last_raw_rank"])
        self.assertIsNone(r["paired_loss"])
        self.assertIsNone(r["min_uv_query"])
        self.assertEqual(r["token_union"], 0)
        self.assertEqual(r["max_n16"], 0)
        r = audit([1.0], p, [], slots=2, query=p[0], click=(0, 0))
        self.assertTrue(r["no_data"])
        r = audit([0.5], p, [], slots=2)
        self.assertFalse(r["no_data"])
        self.assertEqual(r["cosine_regret"], 0.75)

    def test_no_mutation_and_tied_ranks(self):
        s = np.array([[1.0, 0.5, 0.5], [-0.5, -1.0, np.nan]], np.float32)
        p = np.ones((2, 3, 3), float)
        valid = np.isfinite(s)
        for arr in s, p, valid:
            arr.setflags(write=False)
        rows = [(4, -1, 5), (2, 0.5, 3), (1, 0.5, 2)]
        r = metrics(s, p, valid, p[0, 0], rows, 3, origin_uv=(8, 9), click_uv=(8, 9))
        self.assertEqual(r["cosine_regret"], 0.5 / 3)
        self.assertEqual(r["worst_loss"], 0.5)
        self.assertEqual(r["last_raw_rank"], 5)
        self.assertEqual(r["query_shared"], 3)
        self.assertEqual(r["shared_pairs"], 3)
        self.assertEqual(r["max_token_disjoint"], 0)
        self.assertTrue(valid[0, 0])

    def test_reject_malformed_hits(self):
        p = [[3.5, 3.5, x] for x in (3.5, 11.5, 19.5)]
        for rows in (
            [(0, 1.0, 1)],
            [(1, 0.25, 2)],
            [(2, 0.5, 3)],
            [(1, 0.5, 2), (1, 0.5, 3)],
            [(1, 0.5, 0)],
            [(1, 0.5, 9)],
            [(99, 0.5, 2)],
        ):
            with self.assertRaises(ValueError):
                audit([1.0, 0.5, np.nan], p, rows, slots=4, click=(0, 0), query=p[0])
        for k in (0, 11):
            with self.assertRaises(ValueError):
                audit([1.0, 0.5, np.nan], p, [], slots=k)
        with self.assertRaises(ValueError):
            audit([1.0, 0.5, 0.25], p, [(1, 0.5, 2)], query=(0, -1, 0))

    def test_packing_against_bitmask_oracle(self):
        # Fixed procedural synthetic clouds; each exact token is an 8-grid center.
        for scale in (1, 2, 3):
            pts = np.array(
                [
                    [8 * x + 3.5, 8 * y + 3.5, 3.5]
                    for x, y in (
                        (1, 0),
                        (1, 0),
                        (0, 2),
                        (3, 1),
                        (2, 1),
                        (1, 2),
                        (1, 1),
                        (0, 1),
                        (2, 2),
                        (0, 3),
                    )
                ]
            )
            pts = (pts - 3.5) * scale + 3.5
            q = np.array([3.5, 3.5, 3.5])
            r = audit([1.0] * 10, pts, [(i, 1.0, i + 1) for i in range(10)], query=q)
            for threshold in (8, 16, 32):
                best = 0
                for bits in range(1 << 10):
                    if bits.bit_count() <= best:
                        continue
                    ids = [i for i in range(10) if (bits >> i) & 1]
                    points = [q, *pts[ids]]
                    if all(
                        float(np.sum((i - j) ** 2)) >= threshold**2 for i, j in combinations(points, 2)
                    ):
                        best = len(ids)
                self.assertEqual(best, r[f"max_n{threshold}"])
            self.assertEqual(r["max_token_disjoint"], 9)


if __name__ == "__main__":
    unittest.main()
