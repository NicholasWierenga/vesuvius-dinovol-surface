"""Offline surface-viewer adapter. No cache or model is opened on import.

Coordinates passed to a View are local integer (column, row) indices. A sample
maps to absolute UV (u0 + step*column, v0 + step*row). Returned image arrays
are indexed [row, column]. A score of NaN means unavailable.
"""

from dataclasses import dataclass, field
from hashlib import sha256
from operator import index
from pathlib import Path

import numpy as np

# Frozen footprints as (u0, v0, output height, output width, step).
_PRESETS = {
    "A": (256, 2304, 1024, 1024, 1),
    "A8": (256, 2304, 128, 128, 8),
    "B": (256, 1152, 512, 512, 1),
    "C": (0, 0, 256, 256, 1),
}


def _integer(x):
    if isinstance(x, (bool, np.bool_)):
        raise ValueError("expected integer sample indices")
    try:
        return index(x)
    except TypeError as exc:
        raise ValueError("expected integer sample indices") from exc


@dataclass(frozen=True, slots=True, eq=False)
class View:
    label: str
    synthetic: bool
    u0: int
    v0: int
    step: int
    zyx: np.ndarray = field(repr=False)
    support: np.ndarray = field(repr=False)
    valid: np.ndarray = field(repr=False)
    vertex_count: int
    default_uv: tuple[int, int] | None
    source_sha256: str
    _bank: object = field(repr=False)

    @property
    def shape(self):
        return self.valid.shape

    @property
    def memory_bytes(self):
        """Retained array payload. The bank already accounts for valid."""
        return self._bank.memory_bytes() + self.zyx.nbytes + self.support.nbytes

    def prototype(self, u, v):
        """Normalized 480-vector. Never silently move a user's click."""
        u, v = _integer(u), _integer(v)
        h, w = self.shape
        if not (0 <= u < w and 0 <= v < h):
            raise ValueError("click outside the displayed field")
        if not self.valid[v, u]:
            raise ValueError("click has no supported vector")
        return self._bank.prototype(v * w + u)

    def project(self, prototype):
        """Return a float32 cosine map for one reference vector."""
        p = np.asarray(prototype)
        if p.shape != (480,):
            raise ValueError("expected one 480-vector")
        return self._bank.score(p).reshape(self.shape)

    def score(self, u, v):
        return self.project(self.prototype(u, v))


def _fingerprint(origin, **arrays):
    # Delimit names, shapes and scalar encodings. Hash one array at a time,
    # with no monolithic concatenation or per-pixel 480-vector expansion.
    h = sha256(b"surface-view-source-v1\n")
    h.update((repr(origin) + "\n").encode("ascii"))
    for name, array in arrays.items():
        a = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
        h.update(f"{name} {a.shape} {a.dtype.str} {a.nbytes}\n".encode("ascii"))
        if a.size:
            h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def _default(valid):
    h, w = valid.shape
    if valid[h // 2, w // 2]:
        return w // 2, h // 2
    v, u = np.nonzero(valid)
    if not len(u):
        return None
    k = np.argmin((v - h // 2) ** 2 + (u - w // 2) ** 2)
    return int(u[k]), int(v[k])


def _prepare(data, store, info, label, synthetic, *, preset=None):
    from sparsebank import SparseBank

    u0, v0, h, w, step = info
    xyz, support, vertices, ids, weights = map(np.asarray, data)
    if (
        xyz.shape not in ((h, w, 3), (h * w, 3))
        or support.shape not in ((h, w), (h * w,))
        or support.dtype != np.bool_
        or vertices.ndim != 2
        or vertices.shape[1] != 3
        or ids.shape != (h * w, 8)
        or weights.shape != ids.shape
    ):
        raise ValueError("window does not match the requested footprint")
    xyz = np.ascontiguousarray(xyz, dtype=np.float64).reshape(h, w, 3)
    support = np.ascontiguousarray(support).reshape(h, w)
    if len(vertices):
        q, scales = map(np.asarray, store.gather(vertices))
    else:
        q = np.empty((0, 480), dtype=np.int8)
        scales = np.empty(0, dtype=np.float16)
    if q.shape != (len(vertices), 480) or scales.shape != (len(vertices),):
        raise ValueError("token payload does not cover the requested vertices")
    bank = SparseBank(ids, weights, q, scales, native=False)
    valid = bank.valid.reshape(h, w)
    if np.any(valid & ~support):
        raise ValueError("token support extends beyond the geometry")
    xyz.flags.writeable = support.flags.writeable = False
    origin = (u0, v0, h, w, step, bool(synthetic))
    if preset is not None:
        origin += preset
    digest = _fingerprint(
        origin, zyx=xyz, support=support, vertices=vertices, ids=ids, weights=weights, q=q, scales=scales
    )
    return View(
        label,
        bool(synthetic),
        u0,
        v0,
        step,
        xyz,
        support,
        valid,
        len(vertices),
        _default(valid),
        digest,
        bank,
    )


def from_mesh(mesh, store, *, u0, v0, width, height, label="Local field", synthetic=False):
    """Adapt a Mesh.sample and a gather(vertices) provider, both supplied by the caller.

    The provider must return stable, ordered int8 tokens and scales. Never
    substitute zeroes for a missing cache object or an I/O error.
    """
    from grid import stencil

    u0, v0, w, h = map(_integer, (u0, v0, width, height))
    if not (1 <= h <= 1024 and 1 <= w <= 1024):
        raise ValueError("each side must be 1..1024")
    zyx, support = mesh.sample(v0, u0, h, w)
    graph = stencil(zyx.reshape(-1, 3), support.ravel())
    return _prepare((zyx, support, *graph), store, (u0, v0, h, w, 1), label, synthetic)


def load_local(mesh_path, cache_path, field):
    """Open one approved field with the engine's own reader and local cache."""
    if not isinstance(field, str) or field not in _PRESETS:
        raise ValueError("expected A, A8, B or C")
    from geometry import W00, load_mesh

    path = Path(mesh_path)
    if path.name != W00:
        raise ValueError("expected the pinned PHerc. 841 w00 surface")
    mesh = load_mesh(path)
    if mesh.name != W00:
        raise ValueError("unexpected loaded surface")
    from fields import FIELDS, window

    # A8 samples the same A footprint at eight-pixel intervals.
    data = window(mesh, FIELDS["A"], stride=8) if field == "A8" else window(mesh, FIELDS[field])
    store = None
    if len(data[2]):
        from store import LocalStore

        store = LocalStore(Path(cache_path))
    return _prepare(data, store, _PRESETS[field], f"PHerc. 841 · {field}", False, preset=(W00, field))


# Synthetic controls. A gently curved sheet and a procedural vertex field are
# independent of any scan, model, label, random state or saved arrays.
_SHAPE = (320, 480)
_ORIGIN = np.array([721, 407, 311], np.float64)


def synthetic_mesh(*, empty=False):
    from geometry import Mesh

    v, u = np.indices((17, 25), dtype=np.float64) * 20
    depth = 0.08 * u + 0.04 * v + 12 * np.sin(u / 97) * np.cos(v / 73)
    points = 8 * _ORIGIN + 3.5 + np.stack((depth, v, u), axis=-1)
    valid = np.full(v.shape, not empty)
    valid[0, :3] = valid[-1, -3:] = valid[8:10, -1] = False
    valid[6:8, 6] = valid[12:14, 13] = valid[2, 17:19] = False
    points[~valid] = np.nan
    points.flags.writeable = valid.flags.writeable = False
    return Mesh("synthetic", points, valid)


def _motifs(x, y):
    # Repeated curved lenses share the same latent direction. A contrasting
    # rim and low-amplitude bands make it possible to inspect unrelated areas.
    core = np.zeros_like(x)
    rim = np.zeros_like(x)
    for u, v, theta, a, b in ((240, 160, 0.39, 59, 27), (82, 68, -0.47, 43, 22), (386, 245, -0.68, 53, 26)):
        c, s = np.cos(theta), np.sin(theta)
        xx = ((x - u) * c + (y - v) * s) / a
        yy = ((y - v) * c - (x - u) * s) / b + 0.40 * xx**2
        r = xx**2 + yy**2
        core = np.maximum(core, np.exp(-1.3 * r))
        rim = np.maximum(rim, np.exp(-(((r - 1.85) / 0.57) ** 2)))
    return core, rim


class SyntheticStore:
    """Deterministic token-coordinate function with deliberately absent cells."""

    def __init__(self):
        # Orthogonal signed mixing into 480 channels. Use only a local RNG.
        rng = np.random.default_rng(841)
        frame = np.ones((1, 1))
        for _ in range(4):
            frame = np.block([[frame, frame], [frame, -frame]])
        self._mix = np.hstack(
            [frame[rng.permutation(16)[:10]] * rng.choice([-1.0, 1.0], (1, 16)) for _ in range(30)]
        )

    def gather(self, vertices):
        a = np.asarray(vertices)
        if a.ndim != 2 or a.shape[1] != 3 or a.dtype.kind not in "iu":
            raise ValueError("expected integer [V,3] ZYX token addresses")
        q = np.empty((len(a), 480), np.int8)
        scales = np.empty(len(a), np.float16)
        for start in range(0, len(a), 256):
            block = slice(start, start + 256)
            z, y, x = (8 * (a[block] - _ORIGIN)).T
            core, rim = _motifs(x, y)
            bg = 1 - 0.975 * core
            p = 0.025 * x + 0.015 * y + 1.4 * np.sin(0.034 * y)
            r = 0.052 * y - 1.8 * np.cos(0.025 * x) + 0.01 * z
            t = 0.044 * x - 0.037 * y + 0.8 * np.cos(0.041 * (x + y))
            latent = np.column_stack(
                (
                    2.5 * core - 0.96 * rim + 0.15 * np.sin(p) + 0.08 * np.cos(r),
                    bg * np.cos(p),
                    bg * np.sin(p),
                    bg * np.cos(r),
                    bg * np.sin(r),
                    0.66 * bg * np.cos(t),
                    0.66 * bg * np.sin(t),
                    0.49 * bg * np.sin(2 * r + p),
                    0.43 * bg * np.cos(t - p),
                    0.4 * bg * np.sin(0.043 * z + 0.016 * y),
                )
            )
            raw = np.einsum("ij,jk->ik", latent, self._mix, optimize=False)
            peak = np.max(np.abs(raw), axis=1)
            q[block] = np.rint(raw * (119 / peak[:, None])).astype(np.int8)
            scales[block] = peak / 119 * (1.0 + 0.33 * np.sin(0.04 * x + 0.019 * z))
            # Separate cell failures exercise the engine's two validity tests.
            q[block][((x - 191) / 13) ** 2 + ((y - 55) / 10) ** 2 < 1] = 0
            scales[block][((x - 396) / 17) ** 2 + ((y - 149) / 14) ** 2 < 1] = 0
            q[block][((x - 64) / 15) ** 2 + ((y - 248) / 8) ** 2 < 1] = 0
        return q, scales


def starter(*, empty=False):
    """Return the file-free 480 by 320 starter, or its all-missing control."""
    h, w = _SHAPE
    return from_mesh(
        synthetic_mesh(empty=empty),
        SyntheticStore(),
        u0=0,
        v0=0,
        width=w,
        height=h,
        synthetic=True,
        label="Synthetic · empty" if empty else "Synthetic · repeated forms",
    )


def empty_starter():
    return starter(empty=True)
