"""Two disjoint synthetic surface windows in one procedural token space."""

import numpy as np
from geometry import Mesh
from viewer_data import SyntheticStore, from_mesh, synthetic_mesh


def pair():
    """Return A and B as ordinary Views. No files, model or network are used.

    The repeated forms in SyntheticStore depend on lateral position. An
    independent, oblique patch at a different depth can therefore resemble A
    without sharing a voxel, an active token cell or a UV sample with it.
    """
    base = synthetic_mesh()
    points = np.full((39, 53, 3), np.nan)
    good = np.zeros(points.shape[:2], dtype=bool)
    # A starts at control (row 22, column 2), i.e. absolute UV (40, 440).
    points[22:39, 2:27] = base.zyx
    good[22:39, 2:27] = base.valid

    # B starts at (row 3, column 32). Its point at local UV (140, 140)
    # falls above A's central form, deliberately away from B's own center.
    v, u = np.indices((15, 21), dtype=np.float64) * 20 - 140
    dz = 320 + 0.22 * u - 0.05 * v + 9 * np.sin(u / 59) * np.cos(v / 38)
    dy = 1.14 * v + 0.12 * u + 10 * np.sin(u / 87)
    dx = -1.22 * u + 0.22 * v + 6 * np.sin(v / 61)
    patch = base.zyx[8, 12] + np.stack((dz, dy, dx), axis=-1)
    valid = np.ones(v.shape, dtype=bool)
    valid[0, :4] = valid[-1, -3:] = False
    valid[5:7, 16] = valid[11, 11:13] = False
    patch[~valid] = np.nan
    points[3:18, 32:53] = patch
    good[3:18, 32:53] = valid
    points.flags.writeable = good.flags.writeable = False
    mesh = Mesh("synthetic-pair", points, good)
    store = SyntheticStore()
    return {
        "A": from_mesh(
            mesh, store, u0=40, v0=440, width=480, height=320, label="Synthetic · A", synthetic=True
        ),
        "B": from_mesh(
            mesh, store, u0=640, v0=60, width=400, height=280, label="Synthetic · B", synthetic=True
        ),
    }
