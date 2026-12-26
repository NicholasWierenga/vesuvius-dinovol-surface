"""Independent float64 reference for PHerc. 841 SharpMeow tokens_unit.

Use score() to isolate arithmetic at the bank's stored weights. Use sample()
to audit the entire path from native level-0 voxel coordinates instead. Both
construct a dense vector for one point at a time. No production sampler,
projection matrix, cached norm or network client is used.

The grid convention follows ScrollPrize/villa at 4ea26d9c, specifically
dinovol_2/ops/point_embeddings.py::point_to_patch_coordinates. This study
clamps to the *unpadded* grid in the native scan. Quantization follows
dinovol_2/eval/embed_volume.py::quantize and the SharpMeow bucket metadata.
"""
from itertools import product
import math

import numpy as np


_NATIVE = (19400, 7703, 7703)
_STORE = (2448, 963, 963)
_DIM = 480
_EPS = 1e-8


def _reconstruct(corners, q, scales, *, omit_scales=False, normalize=True):
    """Return one vector, or None when a required cell or norm is bad."""
    terms = []
    for index, weight in corners:
        weight = float(weight)
        if weight == 0:
            continue
        if not weight > 0 or not math.isfinite(weight) or not 0 <= index < len(q):
            return None
        scale = float(scales[index])
        if not scale > 0 or not math.isfinite(scale) or not q[index].any():
            return None
        # Maintain three separate operations: dequantize, interpolate, normalize.
        decoded = q[index].astype(np.float64) * (1.0 if omit_scales else scale)
        terms.append(decoded * weight)
    if not terms:
        return None
    # Sum signed contributions accurately even when opposite cells nearly cancel.
    vector = np.fromiter(map(math.fsum, zip(*terms)), np.float64, count=_DIM)
    norm = math.hypot(*vector)
    if not math.isfinite(norm) or norm <= _EPS:
        return None
    return vector / norm if normalize else vector


def _require_vector(v):
    if v is None:
        raise ValueError("click has no valid embedding")
    return v


def _cosines(rows, n, q, scales, p):
    refs = np.asarray(p)
    single = refs.ndim == 1
    if single:
        refs = refs[None, :]
    if refs.ndim != 2 or refs.shape[1] != _DIM or len(refs) == 0:
        raise ValueError("expected a 480-vector or a nonempty matrix of 480-vectors")
    if len(refs) > 64 or n * len(refs) * 8 > 256 << 20:
        raise ValueError("audit in smaller batches")
    refs = refs.astype(np.float64, copy=False)
    lengths = np.array([math.hypot(*r) for r in refs])
    if not np.all(np.isfinite(lengths) & (lengths > _EPS)):
        raise ValueError("prototype must have finite norm above 1e-8")
    refs = refs / lengths[:, None]
    result = np.full((n, len(refs)), np.nan, dtype=np.float64)
    for row, corners in enumerate(rows):
        v = _reconstruct(corners, q, scales)
        if v is not None:
            result[row] = np.einsum("pc,c->p", refs, v)
    return result[:, 0] if single else result


def prototype(ids, weights, q, scales, i):
    """Unit vector of bank row i in float64. Invalid or absent rows raise."""
    if not 0 <= i < len(ids):
        raise ValueError("click outside field")
    return _require_vector(_reconstruct(zip(ids[i], weights[i]), q, scales))


def score(ids, weights, q, scales, p):
    """Reference scores for explicit [N,8] bank stencils. Missing rows are NaN."""
    rows = (zip(i, w) for i, w in zip(ids, weights, strict=True))
    return _cosines(rows, len(ids), q, scales, p)


def _axis(position, extent):
    # Native level-0 voxel-index units. A token covers centers 8*j ... 8*j+7.
    location = min(max((float(position) - 3.5) / 8, 0), (extent - 1) // 8)
    left, right = math.floor(location), math.ceil(location)
    if left == right:
        return [(left, 1.0)]
    return [(left, right - location), (right, location - left)]


def _lookup(vertices):
    # The store contains > 2^31 spatial cells. Use int64 for all flat keys.
    keys = np.ravel_multi_index(np.asarray(vertices, dtype=np.int64).T, _STORE)
    order = np.argsort(keys)
    keys = keys[order]
    if np.any(keys[1:] == keys[:-1]):
        raise ValueError("token vertex indices must be unique")

    def find(z, y, x):
        key = (z * _STORE[1] + y) * _STORE[2] + x
        i = keys.searchsorted(key)
        return int(order[i]) if i < len(keys) and keys[i] == key else -1

    return find


def _native_corners(point, valid, find):
    if not valid or not all(0 <= u < extent for u, extent in zip(point, _NATIVE, strict=True)):
        return
    axes = [_axis(u, extent) for u, extent in zip(point, _NATIVE)]
    for (z, wz), (y, wy), (x, wx) in product(*axes):
        yield find(z, y, x), wz * wy * wx


def sample_prototype(zyx_voxel, vertices, q, scales):
    """Unit reference for a caller-selected mesh-valid native click, before rounding."""
    corners = _native_corners(zyx_voxel, True, _lookup(vertices))
    return _require_vector(_reconstruct(corners, q, scales))


def sample(zyx, mask, vertices, q, scales, p):
    """Trilinear native-coordinate reference, independent of bank ids and weights.

    Pass [N,3] ZYX voxel positions, bool[N] mesh mask and a unique [V,3]
    table of token indices aligned to q and scales. Only positive-weight
    neighbors are required. Every missing required cell invalidates the point.
    """
    find = _lookup(vertices)
    rows = (_native_corners(pt, ok, find) for pt, ok in zip(zyx, mask, strict=True))
    return _cosines(rows, len(zyx), q, scales, p)


def negative_controls(zyx, mask, vertices, q, scales, click_zyx):
    """Three deliberately incorrect alternatives, applied to both sides.

    Return {name: float64[N,P]}. The shift adds +0.5 native voxels on each
    axis. Absent shifted support is NaN, never a reason to fetch more data.
    The unnormalized variant is a raw dot product without clipping.
    """
    clicks = np.atleast_2d(click_zyx)
    if clicks.shape[1:] != (3,) or not 1 <= len(clicks) <= 64:
        raise ValueError("expected one to 64 native ZYX clicks")
    if 3 * len(zyx) * len(clicks) * 8 > 256 << 20:
        raise ValueError("audit in smaller batches")
    find = _lookup(vertices)
    out = {}
    for name in ("omit_scales", "no_final_normalization", "shift_half_voxel"):
        def feature(pt, valid):
            if name == "shift_half_voxel":
                pt = np.asarray(pt, np.float64) + .5
            return _reconstruct(
                _native_corners(pt, valid, find), q, scales,
                omit_scales=name == "omit_scales",
                normalize=name != "no_final_normalization",
            )

        refs = np.full((len(clicks), _DIM), np.nan)
        for j, pt in enumerate(clicks):
            v = feature(pt, True)
            if v is not None:
                refs[j] = v
        result = out[name] = np.full((len(zyx), len(clicks)), np.nan)
        for i, (pt, valid) in enumerate(zip(zyx, mask, strict=True)):
            v = feature(pt, valid)
            if v is not None:
                result[i] = np.einsum("pc,c->p", refs, v)
    return out
