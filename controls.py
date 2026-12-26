"""Reference CPU controls for 480-D SharpMeow tokens_unit surface cosines.

Input arrays are shared, read-only by convention. IDs address an already
deduplicated vertex table. Geometry, chunk fetching and decompression are
identical for all methods and live outside this module. GatherBank needs
NumPy only. TiledBank and ReuseBank additionally use public SciPy APIs.
"""

import math
import operator

import numpy as np

_DIM = 480
_EPS = 1e-8
_MAX_POINTS, _MAX_VERTICES, _MAX_QUERIES = 1024**2, 131072, 64
_EXACT_ROWS = 64


def _queries(p):
    """Validate before allocating scores. Normalize safely even at extreme scale."""
    a = np.asarray(p)
    single = a.ndim == 1
    if single:
        a = a[None]
    if (a.ndim != 2 or not len(a) or a.shape[1] != _DIM
            or a.dtype.kind not in 'fiu'):
        raise ValueError('expected one 480-vector or a nonempty P x 480 matrix')
    # Also bounds V x P and the query conversion, even on an empty surface.
    if len(a) > _MAX_QUERIES:
        raise ValueError('at most 64 queries per batch (256 MiB max output)')
    length = np.array([math.hypot(*row) for row in a])
    if np.any(~np.isfinite(length)) or np.any(length <= _EPS):
        raise ValueError('prototype norm must be finite and exceed 1e-8')
    u = a.astype(np.float64, copy=False) / length[:, None]
    return u.astype(np.float32), single


class GatherBank:
    """NumPy reference. Stream reconstructed vectors, fusing known queries."""

    _csr = False

    def __init__(self, ids, weights, q, scales, *, tile_rows=None):
        ids, w, q, scales = map(np.asarray, (ids, weights, q, scales))
        if (ids.ndim != 2 or ids.shape[1] != 8 or w.shape != ids.shape
                or ids.dtype.kind not in 'iu' or w.dtype.kind != 'f'
                or q.ndim != 2 or q.shape[1] != _DIM or q.dtype != np.int8
                or scales.shape != (len(q),) or scales.dtype.kind != 'f'):
            raise ValueError('expected N x 8 ids and weights, V x 480 int8 q and V scales')
        if len(ids) > _MAX_POINTS or len(q) > _MAX_VERTICES:
            raise ValueError('at most 1024 squared points and 131072 vertices')
        if (not len(q) and np.any(w)) or (
            ids.size and (ids.min() < 0 or ids.max() >= max(1, len(q)))
        ):
            raise ValueError('vertex index outside table')
        if tile_rows is None:
            tile_rows = 256 if self._csr else 96
        self.tile_rows = operator.index(tile_rows)
        if not 1 <= self.tile_rows <= 4096:
            raise ValueError('tile_rows must be in [1, 4096]')
        self.ids = np.ascontiguousarray(ids, dtype=np.int32)
        self.weights = np.ascontiguousarray(w, dtype=np.float32)
        self._ok = np.ones(len(ids), dtype=bool)
        # Only make a sanitized copy for malformed rows. A row of zeros is
        # handled naturally by the norm threshold, including an empty vertex set.
        minimum = self.weights.min(initial=1)
        if not (minimum >= 0 and np.isfinite(self.weights.max(initial=0))):
            self._ok &= (self.weights.min(axis=1) >= 0) & np.isfinite(self.weights.max(axis=1))
            self.weights = self.weights.copy()
            self.weights[~self._ok] = 0
        if not (minimum > 0):
            self._ok &= self.weights.any(axis=1)
        if not len(q):
            q = np.zeros((1, _DIM), np.int8)
            scales = np.zeros(1, np.float16)
        # Each vertex is dequantized once. A bad vertex contributes zero to
        # arithmetic but invalidates any row in which it has positive weight.
        scales = np.asarray(scales, dtype=np.float16).astype(np.float32)
        usable = np.isfinite(scales) & (scales > 0) & q.any(axis=1)
        self.vertices = q.astype(np.float32, order='C')
        self.vertices *= np.where(usable, scales, 0)[:, None]
        if not usable.all():
            for start in range(0, len(ids), 32768):
                s = slice(start, start + 32768)
                self._ok[s] &= (usable[self.ids[s]] | (self.weights[s] == 0)).all(axis=1)
        self._skip = not self._ok.all()
        if self._csr:
            from scipy.sparse import csr_matrix

            ptr = np.arange(0, self.ids.size + 1, 8, dtype=np.int32)
            self.matrix = csr_matrix(
                (self.weights.ravel(), self.ids.ravel(), ptr),
                shape=(len(ids), len(q)), copy=False,
            )
        self._valid = None

    def _exact(self, rows):
        # Neumaier-compensated float64 summation, bounded even on fields of
        # near-cancellations. Ordinary float64 can lose the small middle term
        # in [large feature, tiny residual, opposite large feature].
        ids, w = self.ids[rows], self.weights[rows].astype(np.float64)
        x = np.zeros((len(rows), _DIM), np.float64)
        correction = np.zeros_like(x)
        for j in range(8):
            term = self.vertices[ids[:, j]] * w[:, j, None]
            total = x + term
            correction += np.where(np.abs(x) >= np.abs(term),
                                   (x - total) + term, (term - total) + x)
            x = total
        x += correction
        lengths = np.sqrt(np.einsum('ij,ij->i', x, x))
        good = lengths > _EPS
        x /= np.where(good, lengths, np.nan)[:, None]
        return x, good

    def prototype(self, i):
        """Return the unit feature at the flat surface index, or raise ValueError."""
        if (isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
                or not 0 <= i < len(self.ids) or not self._ok[i]):
            raise ValueError('invalid surface point')
        x, good = self._exact([i])
        if not good[0]:
            raise ValueError('invalid surface point')
        return x[0].astype(np.float32)

    @property
    def valid(self):
        """Boolean no-data complement. Computing this first costs one vector pass."""
        if self._valid is None:
            self._stream(None)
        return self._valid

    def _tiles(self):
        if not self._csr:
            work = np.empty((min(len(self.ids), self.tile_rows), 8, _DIM), np.float32)
        for start in range(0, len(self.ids), self.tile_rows):
            s = slice(start, start + self.tile_rows)
            if self._skip and not self._ok[s].any():
                yield s, None
            elif self._csr:
                yield s, self.matrix[s] @ self.vertices
            else:
                # Bounds checked at construction. 'clip' lets np.take use
                # the supplied buffer without allocating a second gather.
                corners = work[:len(self.ids[s])]
                np.take(self.vertices, self.ids[s], axis=0, mode='clip', out=corners)
                yield s, np.einsum('ijk,ij->ik', corners, self.weights[s])

    def _finish_norms(self, lengths):
        # The triangle inequality provides a local upper bound on the norm.
        # Reconstruct ill-conditioned sums in float64, including exact zeros.
        v = self.vertices
        magnitudes = np.sqrt(np.einsum('ij,ij->i', v, v))
        if self._csr:
            upper = self.matrix @ magnitudes
        else:
            upper = np.empty_like(lengths)
            for start in range(0, len(lengths), 32768):
                s = slice(start, start + 32768)
                upper[s] = np.einsum('ij,ij->i', magnitudes[self.ids[s]], self.weights[s])
        uncertain = self._ok & (upper > 0) & (
            (lengths <= 0.125 * upper) | (lengths <= 2 * _EPS) | ~np.isfinite(lengths)
        )
        self._hard = np.flatnonzero(uncertain)
        self._valid = self._ok & (lengths > _EPS) & ~uncertain
        np.reciprocal(lengths, where=self._valid, out=lengths)
        lengths[~self._valid] = np.nan
        self._inverse = lengths

    def _finish_scores(self, scores, queries):
        if scores is not None:
            scores *= self._inverse[:, None]
        for start in range(0, len(self._hard), _EXACT_ROWS):
            rows = self._hard[start:start + _EXACT_ROWS]
            x, good = self._exact(rows)
            self._valid[rows] = good
            if scores is not None:
                scores[rows] = x @ queries.T
        if scores is not None:
            np.clip(scores, -1, 1, out=scores)
        return scores

    def _stream(self, queries):
        n = len(self.ids)
        scores = None if queries is None else np.empty((n, len(queries)), np.float32)
        need_norm = self._valid is None
        if need_norm:
            lengths = np.empty(n, np.float32)
        for s, x in self._tiles():
            if x is None:
                if need_norm:
                    lengths[s] = 0
                if scores is not None:
                    scores[s] = 0
                continue
            if need_norm:
                np.einsum('ij,ij->i', x, x, out=lengths[s])
            if scores is not None:
                np.matmul(x, queries.T, out=scores[s])
        if need_norm:
            np.sqrt(lengths, out=lengths)
            self._finish_norms(lengths)
        return self._finish_scores(scores, queries)

    def score(self, p):
        """Cosines [N] for one vector, [N,P] for a batch. NaN indicates no data."""
        queries, single = _queries(p)
        scores = self._stream(queries)
        return scores[:, 0] if single else scores

    def memory_bytes(self):
        """Array payload retained now, counting borrowed stencils exactly once."""
        total = sum(a.nbytes for a in (self.ids, self.weights, self.vertices, self._ok))
        if self._csr:
            total += self.matrix.indptr.nbytes
        if self._valid is not None:
            total += self._valid.nbytes + self._hard.nbytes + self._inverse.nbytes
        return total


class TiledBank(GatherBank):
    """SciPy CSR interpolation in bounded row tiles, fused multi-query scoring."""

    _csr = True


class ReuseBank(TiledBank):
    """Cache exact-path norms once, then reorder products as W @ (X @ P.T)."""

    def __init__(self, ids, weights, q, scales, *, tile_rows=None):
        super().__init__(ids, weights, q, scales, tile_rows=tile_rows)
        self._stream(None)

    def score(self, p):
        queries, single = _queries(p)
        scores = self.matrix @ (self.vertices @ queries.T)
        self._finish_scores(scores, queries)
        return scores[:, 0] if single else scores
