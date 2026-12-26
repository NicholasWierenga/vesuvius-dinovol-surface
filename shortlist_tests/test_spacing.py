"""Spacing, ties and invalid data using only generated support and locations."""

import numpy as np
import pytest
from distinct import shortlist, support


def simple(coords, mask, scores, query, k):
    indices = np.flatnonzero(mask & np.isfinite(scores))
    order = sorted(indices, key=lambda i: (-float(scores.flat[i]), int(i)))
    taken = [np.asarray(query)]
    output = []
    for rank, idx in enumerate(order, 1):
        p = coords.reshape(-1, 3)[idx]
        if all(max(abs(p - q)) >= 16 for q in taken):
            output.append((int(idx), float(scores.flat[idx]), rank))
            taken.append(p)
            if len(output) == k:
                break
    return output


def test_native_axis_bound():
    q = np.array([100.0, 200.0, 300.0])
    points = np.array([[q + [10, 10, 10], q + [0, 0, 16], q + [0, 0, 31.99999], q + [0, 0, 32]]])
    answer = shortlist(
        np.array([[0.8, 0.7, 0.6, 0.5]]), points, np.ones((1, 4), bool), q, 10, spaced=True
    )
    assert answer == [(1, 0.7, 2), (3, 0.5, 4)]


def test_late_conflicts_and_full_ties():
    q = np.array([10.0, 50.0, 24.0])
    scores = np.ones((150, 180), np.float32)
    eligible = np.ones(scores.shape, bool)
    coords = np.broadcast_to(q, (*scores.shape, 3)).copy()
    coords.reshape(-1, 3)[4094:, 1] += 16
    coords.reshape(-1, 3)[4103:, 1] += 16
    coords.reshape(-1, 3)[16390:, 1] += 16
    eligible.flat[4103] = False
    answer = shortlist(scores, coords, eligible, q, 10, spaced=True)
    assert answer == [(4094, 1, 4095), (4104, 1, 4104), (16390, 1, 16390)]


@pytest.mark.parametrize("seed", range(5))
def test_scalar_distance_reference(seed):
    rng = np.random.default_rng(seed)
    q = np.array([16.0, 22.0, 43.0])
    s = rng.integers(-3, 4, size=(42, 31)).astype(np.float32) / 4
    m = rng.random(s.shape) > 0.2
    s[rng.random(s.shape) < 0.1] = np.nan
    xyz = rng.integers(0, 80, size=(*s.shape, 3)).astype(np.float64)
    hits = shortlist(s, xyz, m, q, 25, spaced=True)
    assert hits == simple(xyz, m, s, q, 25)
    keys = set(support(q)) - {-1}
    for idx, _, _ in hits:
        point = xyz.reshape(-1, 3)[idx]
        active = set(support(point)) - {-1}
        assert active and active.isdisjoint(keys)
        keys.update(active)
