"""Memory-bounded click-to-prototype cosine on quantized DINOVOL stencils.

Set OPENBLAS_NUM_THREADS=1 (and other BLAS thread limits) before importing
NumPy to reproduce the single-thread CPU measurements. This module performs
no data access. Native acceleration is optional and requires explicit opt-in.
"""
from __future__ import annotations

import math
import operator

import numpy as np
from scipy.sparse import csr_array


_D = 480
_EPS = 1e-8
# Require a well-conditioned sum before using float32 projection.
_MIN_RATIO = 0.125
_MAX_ROWS = 1024 * 1024
_MAX_VERTICES = 128 * 1024
_MAX_OUTPUT = 256 * 1024 * 1024
_MAX_QUERIES = 64
_ROWS = 32768
_GRAMS = 128
_QUERY_VERTICES = 256
_QUERY_BATCH = 16
_REDO = 128


def _blocks(n, size):
    for a in range(0, n, size):
        yield slice(a, min(a + size, n))


def _check_data(ids, weights, q, scales):
    arrays = [np.asarray(x) for x in (ids, weights, q, scales)]
    ids, weights, q, scales = arrays
    if ids.ndim != 2 or ids.shape[1] != 8 or weights.shape != ids.shape:
        raise ValueError("expected ids and weights of shape [N,8]")
    if q.ndim != 2 or q.shape[1] != _D or scales.shape != (len(q),):
        raise ValueError("expected q[V,480] and scales[V]")
    if len(ids) > _MAX_ROWS or len(q) > _MAX_VERTICES:
        raise ValueError("field or vertex table exceeds bank cap")
    if (ids.dtype.kind not in "iu" or weights.dtype.kind != "f"
            or q.dtype != np.int8 or scales.dtype.kind != "f"):
        raise ValueError("expected integer ids, float weights, int8 q and float scales")
    if len(ids) and (ids.min() < 0 or ids.max() >= max(1, len(q))):
        raise ValueError("corner id outside compact vertex table")
    if not len(q) and np.any(weights):
        raise ValueError("nonempty weights need a vertex table")
    # Input arrays with the documented dtypes and layout are borrowed.
    return tuple(np.require(x, dtype=t, requirements=("C", "A"))
                 for x, t in zip(arrays, (np.int32, np.float32, np.int8, np.float16)))


def _group(ids, vertices):
    """Group by first id only if it determines the entire stencil."""
    reps = np.full(vertices, -1, np.int32)
    reps[ids[:, 0]] = np.arange(len(ids), dtype=np.int32)
    used = np.flatnonzero(reps >= 0)
    distinct = ids[reps[used]]
    reps[used] = np.arange(len(used), dtype=np.int32)
    index = reps[ids[:, 0]]
    if np.array_equal(distinct[index], ids):
        return distinct, index
    # Masked corners, edge padding or arbitrary input can cause collisions.
    _, first, inv = np.unique(ids.view("V32").ravel(),
                              return_index=True, return_inverse=True)
    return ids[first], inv


def _grams(ids, q, scale):
    out = np.empty((len(ids), 8, 8), np.float64)
    for block in _blocks(len(ids), _GRAMS):
        ix = ids[block]
        vectors = q[ix].astype(np.float32)
        # Integer products and every partial sum are exactly representable:
        # 480 * 128**2 < 2**24. Apply the two different scales in double.
        g = (vectors @ vectors.transpose(0, 2, 1)).astype(np.float64)
        s = scale[ix].astype(np.float64)
        g *= s[:, :, None]
        g *= s[:, None, :]
        out[block] = g
    return out


def _prepare(ids, weights, q, scale, lengths, inv, redo):
    """Evaluate the small quadratic forms in bounded row blocks."""
    all_present = bool(np.all(lengths > 0))
    for block in _blocks(len(ids), _ROWS):
        ix, w = ids[block], weights[block]
        if not w.any():
            continue
        if (not np.isfinite(w).all() or w.min() < 0 or not all_present):
            good = np.all(np.isfinite(w) & (w >= 0) &
                          ((w == 0) | (lengths[ix] > 0)), axis=1)
            if not good.any():
                continue
            w = np.where(good[:, None], w, np.float32(0))
        distinct, group = _group(ix, len(q))
        gram = _grams(distinct, q, scale)
        n2 = np.empty(len(ix), np.float64)
        for b in _blocks(len(ix), 512):
            ww = w[b].astype(np.float64)
            gw = (gram[group[b]] @ ww[:, :, None])[:, :, 0]
            n2[b] = np.einsum("ij,ij->i", gw, ww)
        del gram
        upper = np.einsum("ij,ij->i", w, lengths[ix])
        # The triangle inequality bounds the norm by 'upper'. Anything
        # near the threshold or at risk of cancellation is checked directly.
        risky = (upper > 0) & ((n2 <= (upper * _MIN_RATIO)**2)
                               | (n2 <= (2 * _EPS)**2)
                               | (upper > 1e35))
        redo[block] = risky
        regular = ~risky & (n2 > _EPS**2)
        inv[block][regular] = 1.0 / np.sqrt(n2[regular])


def _check_output(n, count):
    if not 1 <= count <= _MAX_QUERIES or 4 * n * count > _MAX_OUTPUT:
        raise ValueError("expected 1..64 prototypes and at most 256 MiB of scores")


class SparseBank:
    """Immutable-input CPU index for repeated cosine queries.

    ids[N,8] int32, weights[N,8] float32, q[V,480] int8, scales[V] float16.
    All corner ids must be in bounds, even if their weight is zero. Empty
    geometry may supply V=0, all ids=0 and all weights=0. Arrays are borrowed:
    do not mutate them during or after construction while this bank is in use.
    """

    def __init__(self, ids, weights, q, scales, *, native=False):
        self._ids, self._w, self._q, scales = _check_data(ids, weights, q, scales)
        n, v = len(self._ids), len(self._q)
        self._native = _load_native() if native else None
        self._inv = np.full(n, np.nan, np.float32)
        self._scale = scales.astype(np.float32)
        redo = np.zeros(n, np.uint8)
        self._rows = None
        if n and v:
            # 32-bit integer accumulation is exact and safe for D=480.
            sq = np.einsum("ij,ij->i", self._q, self._q, dtype=np.int32)
            usable = np.isfinite(self._scale) & (self._scale > 0) & (sq > 0)
            self._scale[~usable] = 0
            lengths = np.sqrt(sq.astype(np.float64)) * self._scale
            args = (self._ids, self._w, self._q, self._scale, lengths, self._inv, redo)
            if native:
                self._native.prepare(*args)
            else:
                _prepare(*args)
            ptr = np.arange(0, n * 8 + 1, 8, dtype=np.int32)
            self._rows = csr_array((self._w.ravel(), self._ids.ravel(), ptr),
                                   shape=(n, v), copy=False)
        self.valid = np.isfinite(self._inv)
        flagged = np.flatnonzero(redo)
        for b in _blocks(len(flagged), _REDO):
            i = flagged[b]
            _, lengths = self._direct(i)
            self.valid[i] = lengths > _EPS
        self._redo = flagged[self.valid[flagged]].astype(np.int32)
        self.valid.flags.writeable = False

    def _direct(self, i):
        """Reconstruct selected rows with a compensated double sum."""
        idx = self._ids[i]
        factors = self._w[i].astype(np.float64) * self._scale[idx]
        total = np.zeros((len(i), _D), np.float64)
        errors = np.zeros_like(total)
        for j in range(8):
            term = self._q[idx[:, j]] * factors[:, j, None]
            # Error-free TwoSum of each component, retaining small terms
            # even when separated by large opposite-signed contributions.
            new = total + term
            tmp = new - total
            errors += (total - (new - tmp)) + (term - tmp)
            total = new
        total += errors
        return total, np.linalg.norm(total, axis=1)

    def prototype(self, i):
        """Return the unit float32 feature at one supported flat pixel."""
        if isinstance(i, (bool, np.bool_)):
            raise ValueError("expected a flat integer pixel index")
        try:
            i = operator.index(i)
        except TypeError as e:
            raise ValueError("expected a flat integer pixel index") from e
        if not 0 <= i < len(self.valid) or not self.valid[i]:
            raise ValueError("click has no valid embedding")
        x, norm = self._direct(np.array([i]))
        return (x[0] / norm[0]).astype(np.float32)

    def _project(self, unit):
        dots = np.empty((len(self._q), len(unit)), np.float32)
        if self._native and len(unit) == 1:
            self._native.project(self._q, unit, dots)
        else:
            p = unit.astype(np.float32).T
            for s in _blocks(len(self._q), _QUERY_VERTICES):
                np.matmul(self._q[s].astype(np.float32), p, out=dots[s])
        dots *= self._scale[:, None]
        result = self._rows @ dots
        with np.errstate(invalid="ignore"):
            result *= self._inv[:, None]
        for s in _blocks(len(self._redo), _REDO):
            rows = self._redo[s]
            x, n = self._direct(rows)
            result[rows] = (x / n[:, None]) @ unit.T
        return np.clip(result, -1.0, 1.0, out=result)

    def score(self, p):
        """Return float32 cosine [N] or [N,P] with NaN for invalid rows."""
        p = np.asarray(p)
        single = p.ndim == 1
        if single:
            p = p[None, :]
        if p.ndim != 2 or p.shape[1] != _D or p.dtype.kind not in "fiu":
            raise ValueError("expected a real [480] or [P,480] prototype array")
        n, count = len(self.valid), len(p)
        _check_output(n, count)
        lengths = np.array([math.hypot(*r) for r in p])
        if not np.all(np.isfinite(lengths) & (lengths > _EPS)):
            raise ValueError("prototype must have finite norm above 1e-8")
        unit = np.ascontiguousarray(p, dtype=np.float64) / lengths[:, None]
        if not self.valid.any():
            out = np.full((n, count), np.nan, np.float32)
        elif count <= _QUERY_BATCH:
            out = self._project(unit)
        else:
            out = np.empty((n, count), np.float32)
            for b in _blocks(count, _QUERY_BATCH):
                out[:, b] = self._project(unit[b])
        return out[:, 0] if single else out

    def memory_bytes(self):
        """Resident array payload, including shared inputs once. Excludes Python overhead."""
        arrays = (self._ids, self._w, self._q, self._scale, self._inv,
                  self.valid, self._redo)
        ptr = self._rows.indptr.nbytes if self._rows is not None else 0
        return sum(a.nbytes for a in arrays) + ptr

    def workspace_bytes(self, prototypes=1):
        """Conservative query array estimate including result, excluding BLAS/runtime."""
        n, v, count = len(self.valid), len(self._q), operator.index(prototypes)
        _check_output(n, count)
        batch = min(_QUERY_BATCH, count)
        return (4*n*count + 4*(v+n)*batch + 24*count*_D
                + _D*4*_QUERY_VERTICES + _D*8*12*min(_REDO, len(self._redo))
                + 256*1024)


def _load_native():
    """Opt in only after compiling the sibling source in a trusted directory."""
    import ctypes as ct
    from pathlib import Path
    import sys

    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    path = Path(__file__).resolve().with_name("sparse_kernel" + suffix)
    if not path.is_file():
        raise RuntimeError(f"compile the optional CPU kernel first: {path.name}")
    lib = ct.CDLL(str(path))
    abi = lib.dinovol_sparse_abi
    abi.argtypes, abi.restype = [], ct.c_int
    if abi() != 1:
        raise RuntimeError("incompatible sparse kernel ABI")

    def array(dtype, ndim, writable=False):
        flags = ("C_CONTIGUOUS", "ALIGNED") + (("WRITEABLE",) if writable else ())
        return np.ctypeslib.ndpointer(dtype=dtype, ndim=ndim, flags=flags)

    prep = lib.dinovol_sparse_prepare_v1
    prep.argtypes = [
        ct.c_int32, ct.c_int32, array(np.int32, 2), array(np.float32, 2),
        array(np.int8, 2), array(np.float32, 1), array(np.float64, 1),
        array(np.float32, 1, True), array(np.uint8, 1, True), ct.c_double, ct.c_double,
    ]
    prep.restype = ct.c_int
    project_one = lib.dinovol_sparse_project_v1
    project_one.argtypes = [ct.c_int32, array(np.int8, 2), array(np.float64, 2),
                            array(np.float32, 2, True)]
    project_one.restype = ct.c_int

    class Native:
        @staticmethod
        def prepare(ids, weights, q, scale, lengths, inv, redo):
            n, v = len(ids), len(q)
            if (ids.shape != weights.shape or ids.shape != (n, 8) or q.shape != (v, _D)
                    or scale.shape != lengths.shape or scale.shape != (v,)
                    or inv.shape != redo.shape or inv.shape != (n,)):
                raise ValueError("bad native preparation dimensions")
            rc = prep(n, v, ids, weights, q, scale, lengths, inv, redo, _EPS, _MIN_RATIO)
            if rc == -2:
                raise MemoryError("cannot allocate native Gram cache")
            if rc:
                raise ValueError("native preparation rejected dimensions or ids")

        @staticmethod
        def project(q, unit, dots):
            v = len(q)
            if (q.shape != (v, _D) or unit.shape != (1, _D) or dots.shape != (v, 1)
                    or project_one(v, q, unit, dots)):
                raise ValueError("native projection rejected dimensions")

    return Native
