"""Supplemental compiled control. Compile the sibling C source locally.

gcc -O3 -march=native -shared -std=c11 fastcontrol.c -o fastcontrol_kernel.dll -lm

Use .so on Linux, .dylib on macOS. Only construct in a trusted directory.
This replaces the initial norm pass in ReuseBank. All queries, the float32
vertex table, masks and compensated fallback use the same Python code.
"""
import ctypes as ct
from pathlib import Path
import sys

import numpy as np

from controls import ReuseBank


def _kernel():
    suffix = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
    path = Path(__file__).resolve().with_name("fastcontrol_kernel" + suffix)
    if not path.is_file():
        raise RuntimeError(f"compile the local comparison kernel first: {path.name}")
    fn = ct.CDLL(str(path)).dinovol_fastcontrol_norms_v1

    def array(dtype, shape, writable=False):
        flags = ("C_CONTIGUOUS", "ALIGNED") + (("WRITEABLE",) if writable else ())
        return np.ctypeslib.ndpointer(dtype=dtype, shape=shape, flags=flags)

    def run(ids, weights, vertices, ok):
        n, v = len(ids), len(vertices)
        lengths = np.empty(n, np.float32)
        fn.argtypes = [
            ct.c_int32, ct.c_int32, array(np.int32, (n, 8)), array(np.float32, (n, 8)),
            array(np.float32, (v, 480)), array(np.bool_, (n,)), array(np.float32, (n,), True)
        ]
        fn.restype = ct.c_int
        # ReuseBank checked IDs, shape and dimensions. Require native alignment
        # here even for unusual NumPy views with a misaligned byte offset.
        ids = np.require(ids, requirements=("C", "A"))
        weights = np.require(weights, requirements=("C", "A"))
        if fn(n, v, ids, weights, vertices, ok, lengths):
            raise ValueError("invalid shape or ID for compiled control")
        return lengths

    return run


class FastReuseBank(ReuseBank):
    """Direct, streamed C reconstruction for setup, then ordinary ReuseBank."""

    def _stream(self, queries):
        if queries is not None:
            return super()._stream(queries)
        lengths = _kernel()(self.ids, self.weights, self.vertices, self._ok)
        self._finish_norms(lengths)
        self._finish_scores(None, None)
