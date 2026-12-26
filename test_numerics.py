"""Offline, deterministic numerical checks. No PHerc data or network required.

Set DINOVOL_TEST_NATIVE=1 only after building the optional kernel locally.
"""
from functools import partial
from importlib import import_module
from itertools import product
import os

import numpy as np
import pytest

import oracle


ATOL = 2e-5
_BANKS = ["sparsebank.SparseBank", "controls.TiledBank",
          "controls.ReuseBank", "controls.GatherBank"]
if os.environ.get("DINOVOL_TEST_NATIVE") == "1":
    _BANKS.append("native")
if os.environ.get("DINOVOL_TEST_EXTRA") == "1":
    _BANKS.extend(["fastcontrol.FastReuseBank", "hybrid.FloatBank"])


@pytest.fixture(params=_BANKS)
def bank_class(request):
    if request.param == "native":
        from sparsebank import SparseBank
        return partial(SparseBank, native=True)
    module, cls = request.param.split(".")
    return getattr(import_module(module), cls)


def _rows(points):
    """Synthetic nonnegative rows. Leave inactive slots at vertex zero."""
    ids = np.zeros((len(points), 8), dtype=np.int32)
    weights = np.zeros((len(points), 8), dtype=np.float32)
    for row, terms in enumerate(points):
        for slot, (i, w) in enumerate(terms):
            ids[row, slot] = i
            weights[row, slot] = w
    return ids, weights


def _compare(actual, ref):
    assert actual.dtype == np.float32
    assert actual.shape == ref.shape
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(ref))
    ok = np.isfinite(ref)
    if ok.any():
        assert np.max(np.abs(actual[ok] - ref[ok])) < ATOL
        assert np.max(np.abs(actual[ok])) <= 1 + ATOL


def _check_bank(cls, ids, weights, q, scales, good, clicks):
    bank = cls(ids, weights, q, scales)
    assert bank.valid.dtype == bool
    np.testing.assert_array_equal(bank.valid, good)
    args = ids, weights, q, scales
    for i in np.flatnonzero(~np.asarray(good, bool))[:10]:
        with pytest.raises(ValueError):
            bank.prototype(int(i))
        with pytest.raises(ValueError):
            oracle.prototype(*args, int(i))
    refs = np.array([oracle.prototype(*args, i) for i in clicks])
    p = np.array([bank.prototype(i) for i in clicks])
    _compare(p, refs)
    np.testing.assert_allclose(np.linalg.norm(p, axis=1), 1., atol=1e-6, rtol=0.)
    ref = oracle.score(*args, refs)
    _compare(bank.score(p), ref)
    np.testing.assert_allclose(ref[clicks, np.arange(len(clicks))], 1., atol=1e-12, rtol=0.)
    # Non-unit input, repeat click after a different one, and retain signs.
    _compare(bank.score(-2.5 * p[-1]), -ref[:, -1])
    _compare(bank.score(p[0]), ref[:, 0])
    _compare(bank.score(p[:1]), ref[:, :1])
    return bank


def test_oracle_matches_hand_computed_cosines():
    ids, w = _rows([[(0, 1)], [(1, 1)], [(0, .5), (1, .5)], []])
    q = np.zeros((2, 480), np.int8)
    q[0, 0], q[1, -1] = 127, -127
    s = np.array([1/128, 1/512], np.float16)
    p = np.array([q[0], -q[1]], dtype=np.float64)
    expected = [[1, 0], [0, -1], [4/np.sqrt(17), -1/np.sqrt(17)], [np.nan, np.nan]]
    np.testing.assert_allclose(oracle.score(ids, w, q, s, p), expected, atol=1e-14, rtol=0.)
    # A missing vertex poisons only points with positive weight on that cell.
    v = np.zeros((1, 3), np.int32)
    points = np.array([[3.5, 3.5, 3.5], [3.5, 3.5, 4], [3.5, 3.5, 3.5]])
    actual = oracle.sample(points, [True, True, False], v, q[:1], s[:1], p[0])
    np.testing.assert_array_equal(actual, [1., np.nan, np.nan])


def test_asymmetric_scales_and_signed_channels(bank_class):
    q = np.zeros((4, 480), np.int8)
    q[0, 0], q[1, -1], q[2, 327], q[3, 0] = 127, -127, 33, -127
    s = np.array([1/128, 1/512, 1/32, 1/128], np.float16)
    ids, w = _rows([[(i, 1)] for i in range(4)] +
                   [[(0, .5), (1, .5)], [(0, .25), (1, .25), (2, .5)]])
    bank = _check_bank(bank_class, ids, w, q, s, [True]*6, [0, 1, 2, 4, 5])
    scores = bank.score(bank.prototype(0))
    assert abs(scores[4] - 4/np.sqrt(17)) < ATOL
    assert abs(scores[4] - 1/np.sqrt(2)) > .2  # omitting scales is detectably wrong
    assert abs(scores[3] + 1.) < ATOL
    assert scores[1] == 0 and bank.valid[1]  # a valid zero is distinguishable


def test_negative_controls_have_independent_closed_forms():
    vertices = np.array(list(product((0, 1), repeat=3)), np.int32)
    q = np.zeros((8, 480), np.int8)
    q[::2, 0] = 127
    q[1::2, 479] = -127
    s = np.tile(np.array([1/128, 1/512], np.float16), 4)
    points = np.array([[3.5, 3.5, x] for x in (3.5, 7.5, 11.5, 9.)])
    results = oracle.negative_controls(points, [True]*3 + [False], vertices, q, s, points[:1])
    np.testing.assert_allclose(results["omit_scales"][:, 0],
                               [1, 1/np.sqrt(2), 0, np.nan], atol=1e-14, rtol=0.)
    np.testing.assert_allclose(results["no_final_normalization"][:, 0],
                               [(127/128)**2, .5*(127/128)**2, 0, np.nan], atol=1e-14, rtol=0.)
    # After a +0.5 shift, (60,-1) and (28,-9) give the two directions.
    # The third row now requires an uncached neighbor, the fourth is masked.
    shifted = (60*28+9) / np.sqrt((60**2+1)*(28**2+9**2))
    np.testing.assert_allclose(results["shift_half_voxel"][:, 0],
                               [1, shifted, np.nan, np.nan], atol=1e-14, rtol=0.)


def test_missing_and_invalid_neighbors(bank_class):
    # Vertex 0 has a NaN scale and appears in every unused slot.
    s = np.array([np.nan, 1., np.inf, -1., 0., 1., 2**-24], np.float16)
    q = np.ones((len(s), 480), np.int8)
    q[5] = 0  # zero q is unusable even if the stored scale is positive
    ids, w = _rows([[(1, 1)], [(6, 1)], [], [(0, 0), (1, 1)]] +
                   [[(1, 1-2**-20), (i, 2**-20)] for i in (0, 2, 3, 4, 5)])
    _check_bank(bank_class, ids, w, q, s, [True, True, False, True] + [False]*5, [0, 1, 3])


def test_near_zero_and_catastrophic_cancellation(bank_class):
    # All weights and scales are representable exactly in their storage dtypes.
    q = np.zeros((7, 480), np.int8)
    q[:6, 0] = [127, -127]*3
    q[6, 479] = 1
    s = np.array([2**-8]*2 + [2**-12]*2 + [8192.]*2 + [2**-24], np.float16)
    d = 2.**-24
    ids, w = _rows([
        [(0, .5), (1, .5)],                      # exact zero
        [(0, .5+d), (1, .5-d)],                  # +5.9e-8
        [(0, .5-d), (1, .5+d)],                  # -5.9e-8
        [(2, .5+d), (3, .5-d)],                  # +3.7e-9, below cutoff
        [(4, .25), (6, .5), (5, .25)],           # tiny orthogonal residual
        [(6, 1)],                                # smallest positive half scale
    ])
    good = [False, True, True, False, True, True]
    _check_bank(bank_class, ids, w, q, s, good, [1, 2, 4, 5])


def test_residual_between_large_opposite_terms(bank_class):
    # A naive signed sum can lose part of the small term even in float64.
    # Intentionally adversarial legal dtypes, not expected token magnitudes.
    q = np.zeros((3, 480), np.int8)
    q[0, 0], q[1, 0] = 127, -127
    q[2, :2] = 1
    s = np.array([65504., 65504., 1.], np.float16)
    ids, w = _rows([[(0, .5), (2, 1.2e-8), (1, .5)], [(0, 1)]])
    _check_bank(bank_class, ids, w, q, s, [True, True], [0, 1])


def test_bad_prototypes_fail_explicitly(bank_class):
    q = np.ones((1, 480), np.int8)
    ids, w = _rows([[(0, 1)]])
    s = np.ones(1, np.float16)
    bank = bank_class(ids, w, q, s)
    for value in (0., 1e-12, np.nan, np.inf, -np.inf):
        p = np.full(480, value, np.float32)
        for bad in (p, np.stack([q[0], p])):
            with pytest.raises(ValueError):
                bank.score(bad)
            with pytest.raises(ValueError):
                oracle.score(ids, w, q, s, bad)


@pytest.mark.parametrize("n", [0, 5])
def test_empty_vertex_table(bank_class, n):
    ids, w = _rows([[]] * n)
    q = np.empty((0, 480), np.int8)
    s = np.empty(0, np.float16)
    bank = bank_class(ids, w, q, s)
    p = np.ones(480, np.float32)
    np.testing.assert_array_equal(bank.valid, np.zeros(n, bool))
    _compare(bank.score(p), np.full(n, np.nan))
    _compare(bank.score(p[None, :]), np.full((n, 1), np.nan))
    if n:
        with pytest.raises(ValueError):
            bank.prototype(0)


def test_clamp_native_bounds_mask_and_chunk_seams():
    from grid import stencil
    # This first point crosses all three chunk seams. Distinct fractions
    # expose permutations, inclusive bounds and center vs origin mistakes.
    left = np.array([23, 11, 11])
    offset = np.array([1, 5, 7])
    query = left * 8 + 3.5 + offset
    zyx = np.array([query, [0, 1, 2], [19399, 7702, 7702], [3.5]*3,
                    [19395.5, 7699.5, 7699.5], [19400, 1, 1], [1, 7703, 1],
                    [1, 1, 7703], [-1, 8, 8], [19500, 1, 1], [8, 8, np.nan],
                    [np.inf, 9, 4], [7, 2, -np.inf], query], dtype=np.float64)
    mask = np.ones(len(zyx), bool)
    mask[-1] = False
    vertices, ids, w = stencil(zyx, mask)
    assert vertices.dtype == ids.dtype == np.int32 and w.dtype == np.float32
    assert ids.flags.c_contiguous and w.flags.c_contiguous
    corners = np.array(list(product([0, 1], repeat=3)))
    np.testing.assert_array_equal(vertices[ids[0]], left + corners)
    expected = np.prod(np.where(corners, offset, 8-offset)/8, axis=1)
    np.testing.assert_array_equal(w[0], expected)
    for i, vertex in enumerate(([0]*3, [2424, 962, 962], [0]*3, [2424, 962, 962]), 1):
        np.testing.assert_array_equal(vertices[ids[i, w[i] > 0]], [vertex])
        assert w[i].sum() == 1
    np.testing.assert_array_equal(w[5:], 0)
    np.testing.assert_array_equal(ids[5:], 0)
    assert len(vertices) == 10  # zero-weight corners should cause no extra reads


def test_end_to_end_from_native_voxels(bank_class):
    from grid import stencil
    rng = np.random.default_rng(841)
    # Upper z region tests full-grid keys that exceed signed 32-bit range.
    base = np.array([2400, 803, 599])
    zyx = 8 * base + 3.5 + rng.uniform(-14, 14, (257, 3))
    mask = np.ones(len(zyx), bool)
    mask[10::17] = False
    vertices, ids, w = stencil(zyx, mask)
    q = rng.integers(-127, 128, (len(vertices), 480), np.int8)
    s = (1 / np.linalg.norm(q.astype(np.float64), axis=1)).astype(np.float16)
    clicks = [0, 1, 100, 256]
    r = [oracle.sample_prototype(zyx[i], vertices, q, s) for i in clicks]
    ref = oracle.sample(zyx, mask, vertices, q, s, r)
    np.testing.assert_array_equal(np.isfinite(ref[:, 0]), mask)
    bank = bank_class(ids, w, q, s)
    np.testing.assert_array_equal(bank.valid, mask)
    p = np.array([bank.prototype(i) for i in clicks])
    _compare(p, np.asarray(r))
    _compare(bank.score(p), ref)
    _compare(bank.score(p[::-1]), ref[:, ::-1])


def test_all_invalid_grid_touches_no_vertices():
    from grid import stencil
    for n in (0, 3):
        v, ids, w = stencil(np.full((n, 3), np.nan), np.zeros(n, bool))
        assert v.shape == (0, 3) and ids.shape == w.shape == (n, 8)
        assert not w.any() and not ids.any()


def test_grid_rejects_oversized_view_before_expansion():
    from grid import stencil
    n = 1024**2 + 1
    zyx = np.broadcast_to(np.array([42., 88., 43.]), (n, 3))
    mask = np.broadcast_to(True, (n,))
    with pytest.raises(ValueError):
        stencil(zyx, mask)


def test_untrusted_click_and_batch_sizes(bank_class):
    ids, w = _rows([[(0, 1)]])
    q, s = np.ones((1, 480), np.int8), np.ones(1, np.float16)
    bank = bank_class(ids, w, q, s)
    for i in (-1, 1, 0.9):
        with pytest.raises(ValueError):
            bank.prototype(i)
    p = np.ones(480, np.float32)
    for bad in (p[:-1], p[:0], p[None, None], np.broadcast_to(p, (65, 480))):
        with pytest.raises(ValueError):
            bank.score(bad)


def test_bank_rejects_oversized_views_before_expansion(bank_class):
    ids, w = _rows([[(0, 1)]])
    q, s = np.ones((1, 480), np.int8), np.ones(1, np.float16)
    points = (1024**2 + 1, 8)
    with pytest.raises(ValueError):
        bank_class(np.broadcast_to(ids, points), np.broadcast_to(w, points), q, s)
    v = 131072 + 1
    with pytest.raises(ValueError):
        bank_class(ids, w, np.broadcast_to(q, (v, 480)), np.broadcast_to(s, (v,)))


def test_many_queries_across_batch_boundary_and_colliding_stencils(bank_class):
    # Same first index, different remaining indices. A cache key consisting
    # of one corner alone would incorrectly reuse the same local Gram matrix.
    ids, w = _rows([[(0, .5), (1, .5)], [(0, .5), (2, .5)], [(0, 1)]])
    q, s = np.zeros((3, 480), np.int8), np.array([1/128, 1/64, 1/512], np.float16)
    q[0, 0], q[1, 4], q[2, -1] = 127, -127, 127
    p = np.tile(q, (22, 1))[:64]
    bank = bank_class(ids, w, q, s)
    _compare(bank.score(p), oracle.score(ids, w, q, s, p))
