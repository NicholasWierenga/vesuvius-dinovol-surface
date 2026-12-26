"""Supplemental high-memory control with the same Gram setup as SparseBank."""
import numpy as np

from sparsebank import SparseBank, _blocks, _REDO


class FloatBank(SparseBank):
    """Keep decoded float32 vertices after compiled Gram setup."""
    def __init__(self, ids, weights, q, s):
        super().__init__(ids, weights, q, s, native=True)
        # Product of fp16 scale and int8 fits fp32 exactly. Preserve _direct
        # including exceptional paths, substituting unit scales on this table.
        self._q = self._q.astype(np.float32)
        self._q *= self._scale[:,None]
        self._scale.fill(1.)

    def _project(self, unit):
        dots = self._q @ unit.astype(np.float32).T
        result = self._rows @ dots
        with np.errstate(invalid='ignore'):
            result *= self._inv[:,None]
        for part in _blocks(len(self._redo), _REDO):
            rows = self._redo[part]
            x, n = self._direct(rows)
            result[rows] = (x / n[:,None]) @ unit.T
        return np.clip(result, -1., 1., out=result)

