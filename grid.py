"""Bounded trilinear stencils for the level-zero 20250821151531 token lattice."""
import numpy as np

NATIVE = (19400, 7703, 7703)
PHYSICAL = tuple((n + 7) // 8 for n in NATIVE)
MAX_POINTS = 1024 * 1024
MAX_VERTICES = 131072
CORNERS = np.asarray(list(np.ndindex(2, 2, 2)), np.int64)
_FLAT = np.array([963 * 963, 963, 1], np.int64)


def stencil(zyx, mask):
    """Return unique int32 ZYX vertex addresses and [N,8] local IDs and weights.

    Every active weight multiplies its own dequantized vertex. Zero rows are
    unsupported. Empty support returns no vertices. X changes fastest. Defer
    channel access until after this pass, including the vertex budget check.
    """
    a, m = np.asarray(zyx), np.asarray(mask)
    if a.ndim != 2 or a.shape[1] != 3 or m.shape != (len(a),) or m.dtype != bool:
        raise ValueError("expected [N,3] native ZYX and boolean [N] support")
    if len(a) > MAX_POINTS or a.dtype.kind not in 'fiu':
        raise ValueError("expected numeric coordinates and at most 1024² points")
    ids = np.zeros((len(a), 8), np.int32)
    weights = np.zeros_like(ids, np.float32)
    # Use the unique lower corners per band to avoid sorting 8*N global IDs.
    # Global addresses can exceed INT32_MAX. Local ranks always fit int32.
    unique = np.empty(0, np.int64)
    bands = []
    for start in range(0, len(a), 65536):
        stop = min(start + 65536, len(a))
        pos = np.asarray(a[start:stop], dtype=np.float64)
        valid = m[start:stop] & np.all((pos >= 0) & (pos < NATIVE), axis=1)
        rows = np.flatnonzero(valid)
        if not len(rows):
            continue
        loc = np.clip((pos[rows] + .5) / 8 - .5, 0, np.subtract(PHYSICAL, 1))
        base = loc.astype(np.int64)
        f = loc - base
        glob, inv = np.unique(base @ _FLAT, return_inverse=True)
        local = glob[:, None] + (CORNERS @ _FLAT)[None, :]
        take = np.zeros(local.shape, bool)
        w = np.empty((len(rows), 8), np.float32)
        for j, (z, y, x) in enumerate(CORNERS):
            w[:, j] = ((f[:, 0] if z else 1 - f[:, 0]) *
                       (f[:, 1] if y else 1 - f[:, 1]) *
                       (f[:, 2] if x else 1 - f[:, 2]))
            take[inv[w[:, j] > 0], j] = True
        unique = np.union1d(unique, local[take])
        if len(unique) > MAX_VERTICES:
            raise ValueError("too many unique cells; select a smaller connected window")
        # An out-of-bound zero-weight corner must never force a read.
        local[~take] = -1
        weights[start + rows] = w
        bands.append((start + rows, inv.astype(np.int32), local))
    for rows, inv, local in bands:
        lut = np.searchsorted(unique, local).astype(np.int32)
        ids[rows] = lut[inv]
    vertices = np.column_stack(np.unravel_index(unique, PHYSICAL)).astype(np.int32)
    return vertices, ids, weights

