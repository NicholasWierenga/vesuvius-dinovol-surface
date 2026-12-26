"""Offline regression checks for the Villa point adapter, with no data or vc_reader."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from geometry import W00
from surface import SurfaceIndex


class Tokens:
    """Give every distinct requested ZYX token its own orthogonal vector."""
    def __init__(self):
        self.calls = []

    def gather(self, points):
        self.calls.append(points.copy())
        assert 0 < len(points) < 480
        return np.eye(len(points), 480, dtype=np.int8), np.ones(len(points), np.float16)


def index(store, xyz, valid, **kwargs):
    args = dict(uv=(37, 109), step_uv=(3, 7), mesh_name=W00)
    return SurfaceIndex.from_villa_xyz(store, xyz, valid, **(args | kwargs))


def plane():
    row, col = np.indices((2, 3))
    xyz = np.stack([col + 1, row + 5, np.full_like(row, 21)], -1)
    return xyz.astype(np.float32) * 8 + 3.5, np.ones(row.shape, bool)


def test_villa_xyz_stride_rectangular_grid_and_row_major_clicks():
    xyz, valid = plane()
    store = Tokens()
    view = index(store, xyz, valid)
    assert view.mesh_name == W00 and view.uv == (37, 109) and view.step_uv == (3, 7)
    np.testing.assert_array_equal(view.zyx, xyz[..., ::-1])
    assert len(store.calls) == 1
    np.testing.assert_array_equal(store.calls[0], [[21, y, x] for y in (5, 6) for x in (1, 2, 3)])
    for r, c in np.ndindex(valid.shape):
        uv = 37 + 3 * c, 109 + 7 * r
        assert view.pixel(*uv) == (r, c)
        p = view.prototype(*uv)
        assert p.shape == (480,) and np.argmax(p) == 3 * r + c
        expected = np.zeros_like(valid, dtype=np.float32)
        expected[r, c] = 1
        np.testing.assert_allclose(view.score(p), expected, atol=1e-6)
    for bad in [(38, 109), (37, 110), (34, 109), (37, 102), (46, 109), (37, 123),
                (109, 37), (37.0, 109), (True, 109)]:
        with pytest.raises(ValueError):
            view.prototype(*bad)


def test_noncontiguous_strided_input_preserves_absolute_uv_and_separate_mask():
    xyz, valid = plane()
    valid[1, 0] = False  # Finite but masked. Its token must never be read.
    xyz[0, 2] = np.nan  # Conversely, a True flag cannot rescue a missing point.
    store = Tokens()
    view = index(store, xyz[:, ::2], valid[:, ::2], step_uv=(8, 8))
    np.testing.assert_array_equal(view.mask, [[True, False], [False, True]])
    np.testing.assert_array_equal(store.calls[0], [[21, 5, 1], [21, 6, 3]])
    np.testing.assert_allclose(view.score(view.prototype(45, 117)),
                               [[0, np.nan], [np.nan, 1]], equal_nan=True)
    for uv in [(37, 117), (45, 109), (38, 110)]:
        with pytest.raises(ValueError):
            view.pixel(*uv)


def test_native_bounds_last_partial_token_and_no_slab_padding():
    xyz = np.array([[(0, 0, 0), (7702, 7702, 19399), (7703, 0, 0), (0, 7703, 0),
                     (0, 0, 19400), (-1, -1, -1), (0, np.inf, 0)]], np.float32)
    store = Tokens()
    view = index(store, xyz, np.ones(xyz.shape[:-1], bool))
    np.testing.assert_array_equal(view.mask, [[True, True, False, False, False, False, False]])
    np.testing.assert_array_equal(store.calls[0], [[0, 0, 0], [2424, 962, 962]])


def test_empty_view_does_not_touch_store():
    xyz, valid = plane()
    store = Tokens()
    view = index(store, xyz, ~valid)
    assert not store.calls and not view.mask.any()
    assert np.isnan(view.score(np.ones(480))).all()
    with pytest.raises(ValueError):
        view.prototype(37, 109)


@pytest.mark.parametrize("override", [
    {"mesh_name": W00.replace("9.366", "2.403")}, {"mesh_name": "output_tifxyz"},
    {"uv": (37,)}, {"uv": (False, 0)}, {"uv": (37, 109.5)},
    {"step_uv": (3, 0)}, {"step_uv": (-1, 5)}, {"step_uv": (1, 1025)},
    {"step_uv": (1, True)}, {"step_uv": (8,)},
])
def test_bad_identity_or_registration_rejected_before_gather(override):
    store = Tokens()
    with pytest.raises(ValueError):
        index(store, *plane(), **override)
    assert not store.calls


def test_malformed_and_oversized_views_rejected_before_gather():
    store = Tokens()
    xyz, valid = plane()
    for data, mask in [(xyz, valid.T), (xyz, valid.astype(np.uint8)), (xyz[..., :2], valid),
                       (xyz[:0], valid[:0]), (np.zeros((1025, 1, 3)), np.ones((1025, 1), bool)),
                       (np.zeros((1, 1025, 3)), np.ones((1, 1025), bool))]:
        with pytest.raises(ValueError):
            index(store, data, mask)
    assert not store.calls


def test_chunk_budget_precedes_gather():
    # 161 distinct legal chunks in a tiny but spatially disconnected grid.
    i = np.arange(161)
    xyz = np.stack([96 * (i % 80), 96 * (i // 80), np.zeros_like(i)], -1)[None] + 3.5
    store = Tokens()
    with pytest.raises(ValueError, match="chunks"):
        index(store, xyz, np.ones(xyz.shape[:2], bool))
    assert not store.calls


def test_villa_points_calls_native_surface_in_grid_row_column_order(monkeypatch):
    # Load the optional integration with a stub for the native package.
    monkeypatch.setitem(sys.modules, "vc_reader", SimpleNamespace(tifxyz=None))
    spec = importlib.util.spec_from_file_location("_synthetic_villa_points",
                                                 Path(__file__).with_name("villa_points.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def points_at(rows, cols, *, interpolation):
        assert rows.dtype == cols.dtype == np.float32 and interpolation == "linear"
        assert rows.flags.c_contiguous and cols.flags.c_contiguous
        np.testing.assert_allclose(rows, [[5.45, 5.45], [5.85, 5.85]], atol=1e-6)
        np.testing.assert_allclose(cols, [[1.85, 2.25], [1.85, 2.25]], atol=1e-6)
        return np.stack([cols, rows, rows + 100], -1), np.array([[1, 0], [1, 1]], np.uint8)

    xyz, mask = module.raster(SimpleNamespace(points_at=points_at), (37, 109), 16, 8)
    assert mask.dtype == np.bool_
    np.testing.assert_array_equal(mask, [[True, False], [True, True]])
    np.testing.assert_allclose(xyz[1, 0], [1.85, 5.85, 105.85], atol=1e-6)


def test_stride_changes_uv_addresses_only_and_preserves_neighbor_scales():
    # x index 11→12 crosses one chunk boundary. The second point is 1/4
    # of the way to token 12. Scaling each basis vector changes its cosine.
    class Scaled(Tokens):
        def gather(self, points):
            q, scales = super().gather(points)
            scales[:] = [1, 3]
            return q, scales

    xyz = np.array([[[91.5, 43.5, 171.5], [93.5, 43.5, 171.5]]], np.float32)
    valid = np.ones((1, 2), bool)
    store = Scaled()
    view = index(store, xyz, valid, step_uv=(8, 8))
    np.testing.assert_array_equal(store.calls[0], [[21, 5, 11], [21, 5, 12]])
    p = view.prototype(37, 109)
    np.testing.assert_allclose(view.score(p), [[1, 1 / np.sqrt(2)]], atol=1e-6)
    dense = SurfaceIndex.from_points(Scaled(), xyz[..., ::-1], valid, uv=(37, 109),
                                     step_uv=(1, 1), mesh_name=W00, convention="synthetic")
    np.testing.assert_array_equal(view.prototype(45, 109), dense.prototype(38, 109))
