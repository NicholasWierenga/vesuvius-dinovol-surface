"""Use the public engine modules and in-memory stand-ins for cache access.

Only generated arrays are used. The local store and field selector are
replaced by in-memory stand-ins before load_local is called.
"""

import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import geometry
import numpy as np
import viewer_data as data
from grid import stencil


class FieldAdapterTests(unittest.TestCase):
    def setUp(self):
        self.mesh = SimpleNamespace(name=geometry.W00)
        self.reader = Mock(return_value=self.mesh)
        self.calls = []
        fields, store = ModuleType("fields"), ModuleType("store")
        # No fourth field key. A8 and A share the same input footprint.
        fields.FIELDS = {"A": (256, 2304, 1024), "B": (256, 1152, 512), "C": (0, 0, 256)}
        fields.window = self.fake_window
        self.provider = Mock()
        self.provider.gather.side_effect = self.tokens
        store.LocalStore = self.constructor = Mock(return_value=self.provider)
        # Restore only these two names. Rolling back the whole module registry
        # can discard lazily imported numerical extension modules.
        for key, module in (("fields", fields), ("store", store)):
            if key in sys.modules:
                self.addCleanup(sys.modules.__setitem__, key, sys.modules[key])
            else:
                self.addCleanup(sys.modules.pop, key, None)
            sys.modules[key] = module
        loader = patch.object(geometry, "load_mesh", self.reader)
        loader.start()
        self.addCleanup(loader.stop)

    def fake_window(self, mesh, spec, *, stride=1):
        self.assertIs(mesh, self.mesh)
        self.calls.append((spec, stride))
        u0, v0, size = spec
        n = size // stride
        support = np.zeros((n, n), dtype=bool)
        zyx = np.full((n, n, 3), np.nan)
        if spec[2] != 256:
            # This artificial plane uses X=U and Y=V, so a mistaken origin
            # or stride can be caught independently from returned metadata.
            support[1, 1] = True
            zyx[1, 1] = (1000, v0 + stride, u0 + stride)
        vertices, ids, weights = stencil(zyx.reshape(-1, 3), support.ravel())
        return zyx, support, vertices, ids, weights

    @staticmethod
    def tokens(vertices):
        q = np.zeros((len(vertices), 480), dtype=np.int8)
        q[:, 5] = 12
        return q, np.full(len(q), 0.25, dtype=np.float16)

    def test_stride_eight_uses_a(self):
        view = data.load_local(geometry.W00, "unused", "A8")
        self.assertEqual(self.calls, [((256, 2304, 1024), 8)])
        self.constructor.assert_called_once_with(Path("unused"))
        self.assertEqual(view.shape, (128, 128))
        self.assertEqual(view.default_uv, (1, 1))
        self.assertEqual((view.u0, view.v0, view.step), (256, 2304, 8))
        u, v = view.default_uv
        absolute = view.u0 + u * view.step, view.v0 + v * view.step
        self.assertEqual(absolute, (264, 2312))
        self.assertEqual(tuple(view.zyx[v, u, [2, 1]]), absolute)
        result = view.score(u, v)
        self.assertAlmostEqual(float(result[v, u]), 1, places=6)
        self.assertEqual(np.isfinite(result).sum(), 1)
        with self.assertRaises(ValueError):
            view.prototype(*absolute)

    def test_b_geometry_and_blank_c(self):
        b = data.load_local(geometry.W00, "unused", "B")
        self.assertEqual((b.u0, b.v0, b.step, b.shape), (256, 1152, 1, (512, 512)))
        c = data.load_local(geometry.W00, "unused", "C")
        self.assertEqual(self.calls, [((256, 1152, 512), 1), ((0, 0, 256), 1)])
        self.assertEqual(c.shape, (256, 256))
        self.assertIsNone(c.default_uv)
        self.assertFalse(c.valid.any())
        self.assertTrue(np.isnan(c.project(b.prototype(1, 1))).all())
        self.constructor.assert_called_once()
        self.provider.gather.assert_called_once()

    def test_refuse_neighbors_and_unknown_fields_before_io(self):
        with self.assertRaises(ValueError):
            data.load_local("20260220214732-on-20250821151531-9.366um.tifxyz", "unused", "A")
        with self.assertRaises(ValueError):
            data.load_local(geometry.W00, "unused", "A4")
        self.reader.assert_not_called()
        self.constructor.assert_not_called()

    def test_store_failure_propagates(self):
        self.provider.gather.side_effect = OSError("missing synthetic payload")
        with self.assertRaisesRegex(OSError, "missing synthetic payload"):
            data.load_local(geometry.W00, "unused", "A8")


class StarterTests(unittest.TestCase):
    def test_repeat_queries_and_holes(self):
        view = data.starter()
        self.assertTrue(view.synthetic)
        self.assertEqual(view.default_uv, (240, 160))
        ref = view.prototype(*view.default_uv)
        self.assertEqual(ref.shape, (480,))
        self.assertEqual(ref.dtype, np.float32)
        self.assertAlmostEqual(float(np.linalg.norm(ref)), 1.0, places=6)
        scores = view.project(ref)
        self.assertEqual(scores.shape, (320, 480))
        self.assertEqual(scores.dtype, np.float32)
        np.testing.assert_array_equal(np.isnan(scores), ~view.valid)
        self.assertGreater(min(scores[68, 82], scores[245, 386]), 0.95)
        self.assertFalse(view.support[140, 120])
        self.assertTrue(view.support[55, 191])
        for bad in ((120, 140), (191, 55), (-1, 0), (480, 0), (1, 320), (True, 4)):
            with self.assertRaises(ValueError):
                view.prototype(*bad)
        self.assertEqual(view.source_sha256, data.starter().source_sha256)

    def test_entirely_empty(self):
        with patch.object(data.SyntheticStore, "gather", side_effect=AssertionError("unexpected read")):
            empty = data.starter(empty=True)
        self.assertEqual(empty.vertex_count, 0)
        self.assertIsNone(empty.default_uv)
        self.assertFalse(empty.valid.any())
        with self.assertRaises(ValueError):
            empty.prototype(1, 1)


if __name__ == "__main__":
    unittest.main()
