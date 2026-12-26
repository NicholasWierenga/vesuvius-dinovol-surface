"""Coordinate and mask contracts using only generated data."""

from math import inf, nextafter

import numpy as np
import pytest
from viewer import UVGrid
from viewer_data import starter


def test_rectangular_grid_centers_and_half_open_footprint():
    grid = UVGrid(256, 2304, 8, 7, 3)
    for y in range(3):
        for x in range(7):
            uv = (256 + 8 * x, 2304 + 8 * y)
            assert grid.absolute(x, y) == uv
            assert grid.index(*uv) == (x, y)

    assert grid.index(252, 2300) == (0, 0)
    assert grid.index(260, 2308) == (1, 1)
    assert grid.index(nextafter(260, -inf), nextafter(2308, -inf)) == (0, 0)
    assert grid.index(nextafter(308, -inf), nextafter(2324, -inf)) == (6, 2)
    for u, v in ((nextafter(252, -inf), 2304), (256, nextafter(2300, -inf)), (308, 2304), (256, 2324)):
        assert grid.index(u, v) is None


def test_nearest_sample_at_zero_origin():
    grid = UVGrid(0, 0, 1, 3, 1)
    assert grid.index(-0.5, -0.5) == (0, 0)
    assert grid.index(nextafter(0.5, -inf), 0) == (0, 0)
    assert grid.index(0.5, 0) == (1, 0)
    assert grid.index(1.5, 0) == (2, 0)
    assert grid.index(2.5, 0) is None
    assert grid.index(0, 0.5) is None


def test_stride_eight_has_no_half_stride_shift():
    full = UVGrid(256, 2304, 1, 1024, 1024)
    sampled = UVGrid(256, 2304, 8, 128, 128)
    assert sampled.absolute(64, 64) == full.absolute(512, 512) == (768, 2816)
    assert sampled.absolute(127, 127) == (1272, 3320)
    assert full.index(1279, 3327) == (1023, 1023)
    assert sampled.index(1279, 3327) is None


def test_generated_adapter_uses_xy_clicks_and_row_major_masks():
    data = starter()
    h, w = data.shape
    grid = UVGrid(data.u0, data.v0, data.step, w, h)
    assert data.valid.shape == data.support.shape == (h, w)
    assert data.valid.dtype == data.support.dtype == np.bool_
    assert not np.any(data.valid & ~data.support)
    assert data.zyx.shape == (h, w, 3)
    assert np.isfinite(data.zyx[data.support]).all()
    assert np.isnan(data.zyx[~data.support]).all()

    # The starter has both geometry gaps and missing features on valid geometry.
    for gap in (~data.support, data.support & ~data.valid):
        assert gap.any()
        y, x = np.argwhere(gap)[0]
        with pytest.raises(ValueError):
            data.prototype(int(x), int(y))

    # Use another supported pixel away from the diagonal to catch UV swaps.
    yy, xx = np.nonzero(data.valid)
    off = np.flatnonzero(yy != xx)
    assert len(off)
    j = off[len(off) // 3]
    for x, y in (data.default_uv, (int(xx[j]), int(yy[j]))):
        assert data.valid[y, x]
        uv = (data.u0 + x * data.step, data.v0 + y * data.step)
        assert grid.absolute(x, y) == uv
        assert grid.index(*uv) == (x, y)
        score = data.project(data.prototype(x, y))
        assert score.shape == (h, w)
        assert np.array_equal(np.isnan(score), ~data.valid)
        assert score[y, x] == pytest.approx(1.0, abs=2e-5, rel=0)
