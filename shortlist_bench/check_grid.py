"""Optional synthetic comparison. Put the B8-search source on PYTHONPATH."""

import numpy as np
from distinct import support
from grid import stencil


def check():
    rng = np.random.default_rng(341)
    shape = (19400, 7703, 7703)
    samples = []
    for axis, n in enumerate(shape):
        vals = np.r_[0.0, 3.5 + 8 * np.arange((n + 7) // 8), n]
        vals = np.r_[np.nextafter(vals, -np.inf), vals, np.nextafter(vals, np.inf)]
        p = np.full((len(vals), 3), 7.25)
        p[:, axis] = vals
        samples.append(p)
    samples.append(rng.random((4096, 3)) * shape)
    samples.append(np.repeat((3.5 + np.arange(128) * 2.0**-51)[:, None], 3, axis=1))
    samples.append(np.array([[np.inf, 0, 0], [0, np.nan, 0], [0, 0, -1], [19399, 7702, 7702]]))
    points = np.concatenate(samples)
    for dtype in (np.float64, np.float32):
        p = points.astype(dtype)
        verts, local, weights = stencil(p, np.ones(len(p), bool))
        expected = np.full(weights.shape, -1, np.int64)
        live = weights > 0
        expected[live] = np.ravel_multi_index(verts[local[live]].T, (2425, 963, 963))
        np.testing.assert_array_equal(support(p), expected)
        print(dtype.__name__, len(p), "rows", int(live.sum()), "positive corners, exact parity")


if __name__ == "__main__":
    check()
