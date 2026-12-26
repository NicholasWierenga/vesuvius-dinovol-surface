"""Synthetic bounds and no-feature tests. No files, registered data or requests."""
import io
import json
from zipfile import ZipFile

import numpy as np
import pytest
import tifffile

import grid
import store
from geometry import W00
from sparsebank import SparseBank
from surface import Study, SurfaceIndex


class FakeStore:
    """A synthetic axis vector, or a failure if any feature access is forbidden."""

    def __init__(self, *, readable=False):
        self.readable = readable
        self.calls = []

    def gather(self, vertices):
        assert self.readable, "feature access before preflight or without support"
        self.calls.append(len(vertices))
        q = np.zeros((len(vertices), 480), np.int8)
        q[:, 3] = -127
        return q, np.full(len(q), 1 / 127, np.float16)


def view(source, points, support=None):
    if support is None:
        support = np.ones(points.shape[:2], bool)
    return SurfaceIndex.from_points(source, points, support, uv=(0, 0),
                                    step_uv=(1, 1), mesh_name=W00,
                                    convention="synthetic only")


def test_disjoint_stencils_hit_exact_vertex_budget_then_fail_before_gather():
    # 128 x 128 disjoint sets of eight. Adding one more set is over budget.
    i = np.arange(128**2 + 1)
    cells = np.stack((i // 128**2, (i // 128) % 128, i % 128), axis=1) * 2
    points = 8.0 * cells + 7.5
    vertices, ids, w = grid.stencil(points[:-1], np.ones(len(i)-1, bool))
    assert vertices.shape == (131072, 3)
    assert np.unique(ids).size == 131072
    assert (w == .125).all()
    padded = np.full((129, 128, 3), np.nan)
    padded.reshape(-1, 3)[:len(i)] = points
    with pytest.raises(ValueError, match="unique cells"):
        view(FakeStore(), padded)


def test_grid_deduplicates_across_65536_row_boundary():
    # Include one repeated cell and a new one in the second grid block.
    points = np.full((65538, 3), 3.5)
    points[-1, 0] += 8
    vertices, ids, w = grid.stencil(points, np.ones(len(points), bool))
    np.testing.assert_array_equal(vertices, [[0, 0, 0], [1, 0, 0]])
    assert ids[-2, 0] == ids[0, 0] != ids[-1, 0]
    assert (w[:, 0] == 1).all() and not w[:, 1:].any()


def test_exact_chunk_limit_and_preflight_before_feature_reads():
    i = np.arange(161)
    xyz = np.stack((i * 0, 12 * (i // 80), 12 * (i % 80)), axis=1) * 8 + 3.5
    source = FakeStore(readable=True)
    index = view(source, xyz[None, :160])
    assert source.calls == [160] and index.mask.all()
    assert index.score(index.prototype(0, 0)).shape == (1, 160)
    with pytest.raises(ValueError, match="chunks"):
        view(FakeStore(), xyz[None])


@pytest.mark.parametrize("shape", [(0, 3), (1, 1025), (1025, 1)])
def test_invalid_raster_sides_rejected_before_feature_reads(shape):
    points = np.broadcast_to(3.5, shape + (3,))
    with pytest.raises(ValueError):
        view(FakeStore(), points)


@pytest.mark.parametrize("bad", [None, np.nan, -1., 19400.])
def test_singleton_no_geometry_no_reads_no_scalar_scores(bad):
    points = np.full((1, 1, 3), 3.5)
    if bad is not None:
        points[..., 0] = bad
    index = view(FakeStore(), points, np.array([[bad is not None]]))
    assert index.mask.shape == (1, 1) and not index.mask.any()
    p = np.ones(480, np.float32)
    scores = index.score(p)
    assert scores.shape == (1, 1) and scores.dtype == np.float32
    assert np.isnan(scores).all()
    assert index.bank.score(p).shape == (1,)
    assert index.bank.score(p[None]).shape == (1, 1)
    batch = index.bank.score(np.broadcast_to(p, (64, 480)))
    assert batch.shape == (1, 64) and np.isnan(batch).all()
    with pytest.raises(ValueError):
        index.prototype(0, 0)
    for malformed in (3., p[None], np.zeros_like(p)):
        with pytest.raises(ValueError):
            index.score(malformed)
    for count in (0, 65):
        with pytest.raises(ValueError):
            index.bank.score(np.broadcast_to(p, (count, 480)))
        with pytest.raises(ValueError):
            index.bank.workspace_bytes(count)


def test_invalid_ids_checked_before_integer_narrowing_and_projection():
    ids = np.zeros((1, 8), np.int64)
    w = np.zeros_like(ids, np.float32)
    w[0, 0] = 1
    q, s = np.ones((1, 480), np.int8), np.ones(1, np.float16)
    for invalid in (-1, 1, 2**32):
        ids[0, -1] = invalid  # even an inactive CSR index must be in range
        with pytest.raises(ValueError):
            SparseBank(ids, w, q, s)
    with pytest.raises(ValueError):
        SparseBank(ids * 0, w, q[:0], s[:0])


def test_compensated_fallback_crosses_128_row_and_16_query_boundaries():
    n = 257
    ids = np.zeros((n, 8), np.int32)
    ids[:, :3] = [0, 1, 2]
    w = np.zeros_like(ids, np.float32)
    w[:, :3] = [.5, 1.2e-8, .5]
    w[::2, 1] = 0  # 129 exact cancellations
    q = np.zeros((3, 480), np.int8)
    q[:, 0] = [127, 1, -127]
    q[1, 1] = 1
    s = np.array([65504, 1, 65504], np.float16)
    # Leave 129 supported difficult rows to require a second fallback block.
    w[-1, 1] = 1.2e-8
    bank = SparseBank(ids, w, q, s)
    np.testing.assert_array_equal(bank.valid, w[:, 1] > 0)
    assert bank.valid.sum() == 129
    assert bank.memory_bytes() == 73*n + 484*3 + 4*129 + 4
    p = np.zeros((17, 480), np.float32)
    p[:, 0] = 1
    p[-1, 0] = -1
    scores = bank.score(p)
    assert scores.shape == (n, 17) and scores.nbytes <= bank.workspace_bytes(17)
    assert np.isnan(scores[~bank.valid]).all()
    np.testing.assert_allclose(scores[bank.valid, :-1], 1/np.sqrt(2), atol=2e-6)
    np.testing.assert_allclose(scores[bank.valid, -1], -1/np.sqrt(2), atol=2e-6)


def test_gather_empty_and_oversize_never_reach_chunk_reader(monkeypatch):
    monkeypatch.setattr(store, "_load", lambda root: {})
    monkeypatch.setattr(store, "_local", lambda *args: b"{}")
    source = store.LocalStore("unused")
    monkeypatch.setattr(source, "read_chunk", lambda *args: pytest.fail("chunk read"))
    q, s = source.gather(np.empty((0, 3), np.int32))
    assert q.shape == (0, 480) and s.shape == (0,) and source.stats["rows"] == 0
    huge_view = np.broadcast_to(np.int64(0), (source.max_rows + 1, 3))
    with pytest.raises(MemoryError):
        source.gather(huge_view)
    with pytest.raises(IndexError):
        source.gather(np.full((1, 3), 2**32, np.uint64))


def _study():
    study = Study.__new__(Study)
    study.native = False
    coords = np.full((2, 2, 3), 3.5)
    study.views = {"A": view(FakeStore(readable=True), coords),
                   "B": view(FakeStore(), coords, np.zeros((2, 2), bool))}
    return study


def test_export_blank_target_retains_mask_nan_and_json_null_range():
    study = _study()
    maps, meta = study.query("A", 0, 0)
    with ZipFile(io.BytesIO(study.export(maps, meta))) as package:
        blank = json.loads(package.read("query.json"))["views"]["B"]
        assert blank["valid"] == 0 and blank["min"] is None and blank["max"] is None
        mask = tifffile.imread(io.BytesIO(package.read("B/valid.tif")))
        values = tifffile.imread(io.BytesIO(package.read("B/cosine.tif")))
        assert values.shape == mask.shape == (2, 2)
        assert not mask.any() and np.isnan(values).all()


def test_export_checks_shape_before_scanning_and_rejects_infinite_nodata(monkeypatch):
    study = _study()
    maps, meta = study.query("A", 0, 0)
    wrong = np.broadcast_to(np.float32(.5), (128, 128))
    real = np.isfinite

    def checked(a, *args, **kwargs):
        assert a is not wrong, "oversized map scanned before shape validation"
        return real(a, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(np, "isfinite", checked)
        with pytest.raises(ValueError):
            study.export({**maps, "A": wrong}, meta)
    maps["B"][0, 0] = np.inf
    with pytest.raises(ValueError):
        study.export(maps, meta)
