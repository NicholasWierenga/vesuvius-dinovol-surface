"""Independent fixed-slot accounting for already produced Study.query shortlists.

No reader, classifier or feature data. All coordinates share the native L0
frame. Subsets measure geometric separation or interpolation-address overlap.
Neither criterion establishes physical or semantic independence.
"""

from __future__ import annotations

from itertools import combinations, product
from math import dist, floor, fsum, isfinite
from numbers import Integral, Real
from statistics import median

import numpy as np

_NATIVE = (19400, 7703, 7703)
_LAST = tuple((n - 1) // 8 for n in _NATIVE)


def _int(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("expected an integer")
    return int(value)


def _position(zyx):
    p = np.asarray(zyx)
    if (
        p.shape != (3,)
        or p.dtype.kind not in "fiu"
        or not np.isfinite(p).all()
        or (p < 0).any()
        or (p >= _NATIVE).any()
    ):
        raise ValueError("unsupported level-zero ZYX coordinate")
    return tuple(map(float, p))


def _tokens(p):
    # Reconstruct global vertex addresses directly. Local bank IDs cannot
    # be compared across fields. Only positive final float32 weights count.
    axes = []
    for coordinate, last in zip(p, _LAST):
        t = min(last, max(0.0, (coordinate + 0.5) / 8 - 0.5))
        i = floor(t)
        f = t - i
        axes.append(((i, 1.0 - f), (i + 1, f)))
    with np.errstate(under="ignore"):
        return {
            (z, y, x) for (z, wz), (y, wy), (x, wx) in product(*axes) if np.float32(wz * wy * wx) > 0
        }


def _largest(allowed, pair_ok):
    """Exhaust all subsets of at most ten returned positions, never re-rank."""
    keep = [i for i, ok in enumerate(allowed) if ok]
    for count in range(len(keep), 0, -1):
        for group in combinations(keep, count):
            if all(pair_ok[i, j] for i, j in combinations(group, 2)):
                return count
    return 0


def _separations(points, query):
    distances = {(i, j): dist(points[i], points[j]) for i, j in combinations(range(len(points)), 2)}
    to_query = [dist(p, query) for p in points]
    nearest = (
        [min(d for pair, d in distances.items() if i in pair) for i in range(len(points))]
        if distances
        else []
    )
    return (distances, to_query, median(nearest) if nearest else None)


def metrics(scores, zyx, valid, click_zyx, rows, k, *, origin_uv, click_uv):
    """Audit one method on one unit-step target field.

    rows contains (flat_index, score, one_based_raw_rank). The caller verifies
    rank against its full descending-score, flat-index-ascending ordering,
    before any exclusions. The score comparison removes only the exact query
    UV from the raw reference. Both lists use -1 for every unfilled slot.
    """
    k = _int(k)
    rows = list(rows)
    if not 1 <= k <= 10 or len(rows) > k:
        raise ValueError("expected 1 to 10 slots and at most k hits")
    u0, v0 = map(_int, origin_uv)
    uq, vq = map(_int, click_uv)
    query = _position(click_zyx)
    s, p, mask = map(np.asarray, (scores, zyx, valid))
    if (
        s.ndim != 2
        or s.dtype.kind != "f"
        or mask.dtype != np.bool_
        or mask.shape != s.shape
        or p.shape != (*s.shape, 3)
        or p.dtype.kind not in "fiu"
    ):
        raise ValueError("expected aligned floating scores, boolean mask and native ZYX")
    if np.isinf(s).any() or not np.array_equal(mask, np.isfinite(s)):
        raise ValueError("support and finite scores disagree")
    height, width = s.shape
    valid_count = int(mask.sum())
    if 0 <= vq - v0 < height and 0 <= uq - u0 < width and mask[vq - v0, uq - u0]:
        mask = mask.copy()
        mask[vq - v0, uq - u0] = False

    # Partial partition suffices to recover the exact sorted score prefix.
    # Tied addresses cannot change these values. Never modify input arrays.
    pool = s[mask]
    n = len(pool)
    if n and (pool.min() < -1 or pool.max() > 1):
        raise ValueError("cosine outside [-1,1]")
    if n > k:
        pool.partition(n - k)
    raw = sorted(map(float, pool[-k:]), reverse=True)
    native, uv, hits, ranks = [], [], [], []
    for idx, score, rank in rows:
        idx, rank = _int(idx), _int(rank)
        if not 0 <= idx < s.size or not 1 <= rank <= valid_count or rank in ranks:
            raise ValueError("invalid flat index or repeated/invalid raw rank")
        y, x = divmod(idx, width)
        coord = (x + u0, y + v0)
        if not mask[y, x] or coord in uv:
            raise ValueError("duplicate, unsupported or query-identical hit")
        if (
            not isinstance(score, Real)
            or isinstance(score, bool)
            or not isfinite(score)
            or abs(score) > 1
            or s.dtype.type(score) != s[y, x]
        ):
            raise ValueError("score differs from the original field")
        native.append(_position(p[y, x]))
        uv.append(coord)
        hits.append(float(s[y, x]))
        ranks.append(rank)

    hits.sort(reverse=True)
    m = len(hits)
    padded = [a - b for a, b in zip(raw + [-1.0] * (k - len(raw)), hits + [-1.0] * (k - m))]
    paired = padded[:m]
    nd, nq, nn = _separations(native, query)
    ud, uq_dist, un = _separations(uv, (uq, vq))
    tokens = [_tokens(q) for q in native]
    click_tokens = _tokens(query)
    disjoint = {(i, j): tokens[i].isdisjoint(tokens[j]) for i, j in nd}
    clear = [t.isdisjoint(click_tokens) for t in tokens]
    result = dict(
        k=k,
        valid_count=valid_count,
        eligible_count=n,
        no_data=int(n == 0),
        filled=m,
        unfilled=k - m,
        fill_rate=m / k,
        max_token_disjoint=_largest(clear, disjoint),
        shared_pairs=sum(not flag for flag in disjoint.values()),
        query_shared=m - sum(clear),
        token_union=len(set().union(*tokens)),
        uv32_cells=len({(u // 32, v // 32) for u, v in uv}),
        cosine_regret=fsum(padded) / k,
        paired_loss=fsum(paired) / m if m else None,
        worst_loss=max(paired, default=None),
        worst_slot_loss=max(padded),
        last_raw_rank=max(ranks, default=None),
        min_native_pair=min(nd.values(), default=None),
        min_uv_pair=min(ud.values(), default=None),
        min_native_query=min(nq, default=None),
        min_uv_query=min(uq_dist, default=None),
        median_native_nn=nn,
        median_uv_nn=un,
    )
    for threshold in (8, 16, 32):
        result[f"max_n{threshold}"] = _largest(
            [d >= threshold for d in nq], {pair: d >= threshold for pair, d in nd.items()}
        )
    return result
