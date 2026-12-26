"""Tests of the wrapper alone. No numerical libraries or data required."""

import json
import sys
import unittest
from unittest.mock import patch

from shortlist_bench import timing


class TimingTests(unittest.TestCase):
    def test_units_and_liveness(self):
        with (
            patch.object(timing, "memory", side_effect=[(7, 20), (9, 25)]),
            patch.object(timing.time, "perf_counter_ns", side_effect=[30, 41]),
            patch.object(timing.time, "process_time_ns", side_effect=[15, 18]),
        ):
            result, stats = timing.measure(dict, x=2)
        self.assertEqual(result, {"x": 2})
        self.assertEqual(
            stats,
            dict(
                wall_ns=11,
                cpu_ns=3,
                rss_before_bytes=7,
                rss_after_bytes=9,
                peak_before_bytes=20,
                peak_rss_bytes=25,
                peak_growth_bytes=5,
            ),
        )

    def test_probe(self):
        result, stats = timing.measure(bytearray, 1024)
        self.assertEqual(len(result), 1024)
        self.assertEqual(json.loads(json.dumps(stats)), stats)
        for key in ("wall_ns", "cpu_ns"):
            self.assertGreaterEqual(stats[key], 0)
        if sys.platform.startswith(("linux", "win32")):
            self.assertGreater(stats["peak_rss_bytes"], 0)
            self.assertGreaterEqual(stats["peak_growth_bytes"], 0)

    def test_exceptions(self):
        with self.assertRaisesRegex(ValueError, "rejected"):
            timing.measure(lambda: (_ for _ in ()).throw(ValueError("rejected")))


if __name__ == "__main__":
    unittest.main()
