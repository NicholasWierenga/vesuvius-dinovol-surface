"""Score-only and spatial shortlist controls for a unit-step Study.query field.

Raw ranks start at 1 before removing the query. Tie order is row then column.
Selections stop at k or exhaustion. No feature values or token IDs are used.
"""

import operator

import numpy as np


METHODS = ("raw", "peaks3", "uv16", "uv32", "uv64", "xyz8", "xyz16", "linf16", "floor2")
_LAST_BIN = (2424, 962, 962)  # PHerc. 841 level-zero stride-8 lattice, in ZYX order.
_BLOCK = 2048


def _pair(x):
    a = np.asarray(x)
    if a.shape != (2,) or a.dtype.kind not in "iu":
        raise ValueError("UV must be an integer (u, v) pair")
    return tuple(map(int, a))


def _lower(p):
    return np.floor(np.clip((p + 0.5) / 8.0 - 0.5, 0, _LAST_BIN)).astype(np.int64)


def _peaks(s, eligible):
    """3x3 maximum with row-major ties within each clipped neighborhood."""
    h, w = s.shape
    a = np.pad(np.where(eligible, s, -np.inf), 1, constant_values=-np.inf)
    center = a[1 : 1 + h, 1 : 1 + w]
    keep = eligible.copy()
    for j, i in np.ndindex(3, 3):
        if (j, i) == (1, 1):
            continue
        other = a[j : j + h, i : i + w]
        if (j, i) < (1, 1):
            keep &= center > other
        else:
            keep &= center >= other
    return keep


def _far(points, center, metric, radius):
    delta = points - center
    if metric == "euclidean":
        return np.sum(delta * delta, axis=1) >= radius * radius
    largest = np.max(np.abs(delta), axis=1)
    if metric == "uv":
        return largest > radius  # Exclude the whole closed ±radius UV square.
    return largest >= radius


def controls(scores, zyx, valid, click_zyx, k, *, origin_uv, click_uv):
    """Return method -> [(flat index, original score, one-based raw rank), ...].

    Use a single H,W map and a boolean feature-valid mask. The query may lie
    outside this target field. The UV frame must be shared, with step one.
    Native distances are in isotropic, level-zero voxels. Positions are ZYX.
    """
    if isinstance(k, (bool, np.bool_)) or operator.index(k) < 0:
        raise ValueError("k must be a nonnegative integer")
    k = operator.index(k)
    s, p, m = map(np.asarray, (scores, zyx, valid))
    q = np.asarray(click_zyx)
    if s.ndim != 2 or s.dtype.kind not in "fiu" or m.shape != s.shape or m.dtype != bool:
        raise ValueError("expected real H,W scores and a matching boolean mask")
    if (
        p.shape != s.shape + (3,)
        or p.dtype.kind not in "fiu"
        or q.shape != (3,)
        or q.dtype.kind not in "fiu"
    ):
        raise ValueError("expected H,W,3 positions and a three-element click in native ZYX")
    u0, v0 = _pair(origin_uv)
    u, v = _pair(click_uv)
    h, w = s.shape
    x, y = u - u0, v - v0
    click = y * w + x if 0 <= x < w and 0 <= y < h else -1
    valid_scores = m & np.isfinite(s)
    if not np.isfinite(q).all() or np.any(valid_scores & ~np.isfinite(p).all(axis=2)):
        raise ValueError("eligible centers and click must have finite native positions")
    out = {name: [] for name in METHODS}
    if not k or not valid_scores.any():
        return out
    if s.dtype.kind != "f":
        s = s.astype(np.float64)
    flat = s.ravel()
    idx = np.flatnonzero(valid_scores)
    ranked = idx[np.argsort(-flat[idx], kind="stable")]
    del idx
    peaks = _peaks(s, valid_scores).ravel()
    p = p.reshape(-1, 3)
    q = q.astype(np.float64)
    chosen = {name: [] for name in METHODS[2:]}
    # Ranking is exhaustive. A block bounds temporary arrays, never candidate depth.
    for start in range(0, len(ranked), _BLOCK):
        ids = ranked[start : start + _BLOCK]
        fresh = ids != click

        def record(name, j):
            i = int(ids[j])
            out[name].append((i, float(flat[i]), start + int(j) + 1))

        for name, mask in (("raw", fresh), ("peaks3", fresh & peaks[ids])):
            for j in np.flatnonzero(mask)[: k - len(out[name])]:
                record(name, j)

        uv = np.column_stack((ids % w, ids // w))
        point = p[ids].astype(np.float64, copy=False)
        bins = _lower(point)
        rules = (
            ("uv16", uv, (x, y), "uv", 16),
            ("uv32", uv, (x, y), "uv", 32),
            ("uv64", uv, (x, y), "uv", 64),
            ("xyz8", point, q, "euclidean", 8),
            ("xyz16", point, q, "euclidean", 16),
            ("linf16", point, q, "max", 16),
            ("floor2", bins, _lower(q), "max", 2),
        )
        for name, coords, anchor, metric, radius in rules:
            if len(out[name]) == k:
                continue
            ok = fresh & _far(coords, anchor, metric, radius)
            for old in chosen[name]:
                ok &= _far(coords, old, metric, radius)
            while len(out[name]) < k and ok.any():
                j = int(ok.argmax())
                record(name, j)
                chosen[name].append(coords[j].copy())
                ok &= _far(coords, coords[j], metric, radius)
        if all(len(rows) == k for rows in out.values()):
            break
    return out
