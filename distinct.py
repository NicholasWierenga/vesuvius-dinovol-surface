"""Greedy shortlist for aligned B8 cosine maps. Only NumPy is required.

The caller supplies the scorer's actual validity mask and native (z,y,x)
voxel coordinates, including the click, in one registered level-0 frame.
A shared token is an identical physical grid address with positive stored
interpolation weight at both locations. Distinct addresses alone do not
establish spatial separation, statistical independence, or feature quality.
"""

from operator import index
import numpy as np

_NATIVE = (19400, 7703, 7703)
_LAST = (2424, 962, 962)
_STRIDE = (963 * 963, 963, 1)
_CORNERS = tuple(np.ndindex(2, 2, 2))
_OFFSETS = np.asarray(_CORNERS) @ _STRIDE
_BLOCK = 4096
_MAX = 1024**2


def _array(a):
    if np.ma.isMaskedArray(a):
        raise ValueError("provide an explicit boolean validity mask")
    return np.asarray(a)


def _coords(a):
    a = _array(a)
    if a.shape[-1:] != (3,) or a.dtype.kind not in "fiu" or a.itemsize > 8:
        raise ValueError("expected real numeric native ZYX coordinates")
    return a


def support(zyx):
    """Return int64 [...,8] physical token IDs, X fastest. Inactive = -1.

    This tests geometry and weights only. Check feature validity separately.
    IDs flatten (2425,963,963) in C order. Out-of-frame rows are all -1.
    """
    a = _coords(zyx)
    if a.size // 3 > _MAX:
        raise ValueError("at most 1024² points per call")
    points = a.reshape(-1, 3)
    out = np.full((len(points), 8), -1, np.int64)
    for start in range(0, len(points), _BLOCK):
        p = points[start : start + _BLOCK].astype(np.float64, copy=False)
        take = np.flatnonzero(((p >= 0) & (p < _NATIVE)).all(axis=1))
        loc = np.clip((p[take] + 0.5) / 8 - 0.5, 0, _LAST)
        base = loc.astype(np.int64)
        lower = base @ _STRIDE
        f = loc - base
        pair = (1 - f, f)
        # The bank stores float32 products computed from float64 fractions.
        # A tiny nonzero fraction can still give a zero stored corner weight.
        with np.errstate(under="ignore"):
            for j, (z, y, x) in enumerate(_CORNERS):
                w = pair[z][:, 0] * pair[y][:, 1] * pair[x][:, 2]
                out[start + take, j] = np.where(w.astype(np.float32) > 0, lower + _OFFSETS[j], -1)
    return out.reshape(a.shape[:-1] + (8,))


def _prefixes(values):
    """Emit successive slices of stable descending order, including exact ties."""
    n = len(values)
    lo, hi = 0, min(_BLOCK, n)
    while lo < n:
        if hi == n:
            order = np.argsort(-values, kind="stable")
        else:
            cut = np.partition(values, n - hi)[n - hi]
            above = np.flatnonzero(values > cut)
            above = above[np.argsort(-values[above], kind="stable")]
            tied = np.flatnonzero(values == cut)[: hi - len(above)]
            order = np.concatenate((above, tied))
        yield order[lo:hi]
        lo, hi = hi, min(n, hi * 4)


def shortlist(scores, zyx, valid, click_zyx, k, *, click_valid=True, spaced=False):
    """Return up to k (flat_index, score, raw_rank) tuples for one target.

    Input shapes are (H,W), (H,W,3), (H,W) and (3,). k is 1..100. Only
    finite scores on mask-true, in-volume rows enter the 1-based ranking.
    Ties use ascending C-order flat index. Rank includes candidates skipped
    for overlap. The caller must verify feature availability at the click.
    spaced=True also requires a >=16 voxel difference on one or more axes
    from the query and from every earlier selection (the linf16 control).
    """
    s, a, mask, q = _array(scores), _coords(zyx), _array(valid), _coords(click_zyx)
    if (
        s.ndim != 2
        or s.dtype.kind != "f"
        or s.itemsize > 8
        or s.size > _MAX
        or mask.shape != s.shape
        or mask.dtype != bool
        or a.shape != s.shape + (3,)
    ):
        raise ValueError("expected aligned float scores, ZYX and boolean mask up to 1024² points")
    if (
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, (int, np.integer))
        or not 1 <= index(k) <= 100
    ):
        raise ValueError("k must be an integer from 1 to 100")
    if q.shape != (3,) or not isinstance(click_valid, (bool, np.bool_)) or not click_valid:
        raise ValueError("a validated feature at one click is required")
    if type(spaced) is not bool:
        raise ValueError("spaced must be a bool")
    centers = [np.asarray(q, dtype=np.float64)] if spaced else []
    used = set(support(q).tolist()) - {-1}
    if not used:
        raise ValueError("click outside the native volume")
    eligible = np.flatnonzero(mask & np.isfinite(s))
    values = s.ravel()[eligible]
    result, prior = [], 0
    for prefix in _prefixes(values):
        for start in range(0, len(prefix), _BLOCK):
            pos = prefix[start : start + _BLOCK]
            flat = eligible[pos]
            coords = a[np.unravel_index(flat, s.shape)]
            ids = support(coords)
            live = (ids >= 0).any(axis=1)
            ranks = live.cumsum() + prior
            prior = int(ranks[-1])
            # Skip old conflicts in bulk, then check additions within this block.
            keys = np.array(sorted(used) + [np.iinfo(np.int64).max], np.int64)
            shared = (keys[np.searchsorted(keys, ids)] == ids).any(axis=1)
            if spaced:
                coords = np.asarray(coords, dtype=np.float64)
                for center in centers:
                    shared |= np.max(np.abs(coords - center), axis=1) < 16
            for i in np.flatnonzero(live & ~shared):
                if spaced and shared[i]:
                    continue
                if used.isdisjoint(ids[i]):
                    if spaced:
                        centers.append(coords[i].copy())
                        # Mask this location’s neighborhood once for the whole score block.
                        shared |= np.max(np.abs(coords - coords[i]), axis=1) < 16
                    result.append((int(flat[i]), float(values[pos[i]]), int(ranks[i])))
                    if len(result) == k:
                        return result
                    used.update(ids[i, ids[i] >= 0].tolist())
    return result
