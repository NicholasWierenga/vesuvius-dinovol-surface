"""Offline PHerc. 841 level-0 TIFXYZ reader for the three pinned public meshes.

Coordinates returned by Mesh.sample are unshifted voxel indices in Z,Y,X order.
See research/geometry.md for the frame, UV convention and no-data policy.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
import operator
from pathlib import Path

import numpy as np
import tifffile


VOLUME_ID = "20250821151531"
VOXEL_UM = 9.366
SHAPE_ZYX = (19400, 7703, 7703)
W00 = "20260220213127-on-20250821151531-9.366um.tifxyz"
MAX_SIDE = 1024
_FILES = ("meta.json", "x.tif", "y.tif", "z.tif")
# Exact byte lengths and SHA-256 of the public objects, in _FILES order.
_PINS = {
    "20260220213127-on-20250821151531-9.366um.tifxyz": (
        (282, "cd1cb9722578a2fa2af59e3e32b0fdf1a6a9dc154d2169211e5884f9a2a43e5a"),
        (201006, "e9ecdbe1481d9d50303cefe51d83e65dfa129f32e9921a4d28adc5b689326b9e"),
        (201006, "ba2567e70adfa7a12b72448aa3b39f176a4156896085b429938e491507eff97f"),
        (201006, "14a84cadd3a2216b0a32b3d3cc3852877f17a73c3564041779b95d5496c50762"),
    ),
    "20260220214732-on-20250821151531-9.366um.tifxyz": (
        (292, "30d5863f2dac76c52ea32141f69dd4303e92324dd3de3d86c7588d9612e44e68"),
        (219142, "6da341cd503cc3ceaf96f6f559d7e3c7bc2ef23ddafce6fd60551fb9d070b942"),
        (219142, "44006942ed2c9529369a861c34ce2343be62d2743329ccee702a1b6db4e79d8b"),
        (219142, "35bcd9970826808800fefe0a62db0e49f0fa4a6f04a1272ca74ef3eae845dfee"),
    ),
    "20260221022814-on-20250821151531-9.366um.tifxyz": (
        (284, "b597fd8d7b08acc38c8ef1bb78d8596fa4b2797610e0923b499932d23d6c8bc0"),
        (184374, "912895f58e1572f2b3ee43704e71f1b2e055af7b70f2d904168182a7e7b68e97"),
        (184374, "49db4ef0e1fd68b107f12b940840afddbeb367fde1bffdbce99488fd84d86df0"),
        (184374, "5fcf84a80ba590b3ab218da5aeb7780e4da8763cf45f4c9f7dee73bbfc6a1cb2"),
    ),
}


def _integer(n):
    if isinstance(n, (bool, np.bool_)):
        raise TypeError("integer required")
    return operator.index(n)


def _axis(start, count, extent):
    # 0.05 is exactly 1/20 by the pinned metadata. Avoid floating floor drift
    # at control points. The last vertex belongs to the preceding cell.
    pixel = np.arange(count, dtype=np.int64) + start
    inside = (pixel >= 0) & (pixel <= 20 * (extent - 1))
    cell = np.clip(pixel // 20, 0, extent - 2)
    frac = np.where(inside, pixel - 20 * cell, 0) / 20.0
    return cell, frac, inside


@dataclass(frozen=True)
class Mesh:
    name: str
    zyx: np.ndarray
    valid: np.ndarray

    def sample(self, v0: int, u0: int, height: int, width: int):
        """Return float64 (height,width,3) level-0 ZYX and boolean (height,width).

        Start is an absolute full-resolution (row, column) UV pixel. Step is
        one, normal offset zero. Unsampled or invalid positions have NaN triples.
        Use successive windows for fields larger than 1024 pixels per side.
        """
        v0, u0, height, width = map(_integer, (v0, u0, height, width))
        if not (0 < height <= MAX_SIDE and 0 < width <= MAX_SIDE):
            raise ValueError("requested geometry window must be 1..1024 pixels per side")
        if max(abs(v0), abs(u0)) > (1 << 40):
            raise ValueError("UV start outside supported range")
        rows, cols = self.valid.shape
        y, fy, yok = _axis(v0, height, rows)
        x, fx, xok = _axis(u0, width, cols)
        quad = (self.valid[:-1, :-1] & self.valid[1:, :-1]
                & self.valid[:-1, 1:] & self.valid[1:, 1:])
        mask = quad[np.ix_(y, x)] & yok[:, None] & xok[None, :]
        out = np.full((height, width, 3), np.nan, dtype=np.float64)
        if mask.any():
            # Work only over the touched control rows. Keep the temporary
            # interpolation buffers small even at the maximum window size.
            s = self.zyx[y[0]:y[-1] + 2]
            left = s[:, x]
            interp = left + (s[:, x + 1] - left) * fx[None, :, None]
            for i in range(0, height, 32):
                band = slice(i, i + 32)
                j = y[band] - y[0]
                top = interp[j]
                out[band] = top + (interp[j + 1] - top) * fy[band, None, None]
            out[~mask] = np.nan
        return out, mask


def load_mesh(path: str | Path) -> Mesh:
    """Verify a named, unmodified public TIFXYZ directory before decoding."""
    folder = Path(path)
    pins = _PINS.get(folder.name)
    if pins is None:
        raise ValueError("expected a pinned PHerc. 841 / 20250821151531 TIFXYZ directory")
    if {p.name for p in folder.iterdir()} != set(_FILES):
        raise ValueError("expected only meta.json, x.tif, y.tif and z.tif; sidecars unsupported")
    verified = {}
    for name, (size, digest) in zip(_FILES, pins, strict=True):
        with (folder / name).open("rb") as f:
            raw = f.read(size + 1)
        if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"unverified mesh object {name}")
        verified[name] = raw

    meta = json.loads(verified["meta.json"])
    if meta["scale"] != [0.05, 0.05] or meta["format"] != "tifxyz":
        raise ValueError("unexpected TIFXYZ scale or format")
    planes = [tifffile.imread(io.BytesIO(verified[f"{a}.tif"]), maxworkers=1) for a in "zyx"]
    if any(p.dtype != np.float32 or p.ndim != 2 for p in planes):
        raise ValueError("expected three float32 planes")
    zyx = np.stack(planes, axis=-1).astype(np.float64)
    missing = (zyx == -1).all(axis=-1)
    valid = (np.isfinite(zyx) & (zyx > 0) & (zyx < SHAPE_ZYX)).all(axis=-1)
    if not (valid | missing).all() or not valid.any():
        raise ValueError("unexpected TIFXYZ sentinel or out-of-frame coordinate")
    coords = zyx[valid]
    bounds = np.stack((coords.min(axis=0), coords.max(axis=0)))[:, ::-1]
    if not np.array_equal(bounds, meta["bbox"]):
        raise ValueError("stored XYZ bounds disagree with metadata")
    zyx.flags.writeable = valid.flags.writeable = False
    return Mesh(folder.name, zyx, valid)
