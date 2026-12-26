"""Explicit local SparseBank click export. No cached tokens or prototype values.

The NPZ holds scores, feature mask, geometry support and metadata_json.
The sibling JSON repeats the metadata. A separately recorded fingerprint
identifies one click even if other clicks have identical cosine maps.
"""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np

_WINDOWS = {  # (u0, v0), stride, side
    "PHerc0841-w00-A": ((256, 2304), 1, 1024),
    "PHerc0841-w00-A8": ((256, 2304), 8, 128),
    "PHerc0841-w00-B": ((256, 1152), 1, 512),
    "PHerc0841-w00-C": ((0, 0), 1, 256),
}
_ENGINES = {
    "sparse": "sparse",
    "SparseBank": "sparse",
    "synthetic": "synthetic",
    "Synthetic / SparseBank": "synthetic",
}
_FIELDS = (
    "mesh",
    "origin_uv",
    "query_uv",
    "source_sha256",
    "prototype_sha256",
    "step",
    "engine",
    "query_zyx",
)


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def prototype_digest(vector):
    """Hash the original float32 click prototype, before score() normalizes it."""
    p = np.asarray(vector)
    if p.shape != (480,) or p.dtype.kind != "f" or p.itemsize != 4:
        raise ValueError("expected a single float32 480-vector")
    if not np.isfinite(p).all() or np.linalg.norm(p.astype(np.float64)) <= 1e-8:
        raise ValueError("invalid prototype")
    return _digest(p.astype("<f4", copy=False).tobytes())


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _uv(pair):
    pair = np.asarray(pair, dtype=object)
    if pair.shape != (2,) or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in pair):
        raise ValueError("expected an integer (u,v) pixel")
    return tuple(map(int, pair))


def _record(
    scores,
    mask,
    support,
    *,
    mesh,
    origin_uv,
    query_uv,
    source_sha256,
    prototype_sha256,
    step,
    engine,
    query_zyx,
):
    s, m, g = np.asarray(scores), np.asarray(mask), np.asarray(support)
    if s.ndim != 2 or min(s.shape) < 1 or max(s.shape) > 1024:
        raise ValueError("expected a 2D field of 1 to 1024 samples per side")
    if s.dtype.kind != "f" or s.itemsize != 4 or m.dtype != bool or m.shape != s.shape:
        raise ValueError("expected float32 scores and a matching Boolean mask")
    if g.dtype != bool or g.shape != s.shape:
        raise ValueError("geometry support must be a matching Boolean array")
    s = np.array(s, dtype="<f4", order="C", copy=True)
    m = np.array(m, order="C", copy=True)
    g = np.array(g, order="C", copy=True)
    if (m & ~g).any():
        raise ValueError("feature mask extends beyond geometry support")
    if not np.array_equal(~m, np.isnan(s)) or (np.abs(s) > 1).any():
        raise ValueError("expected finite cosines in [-1,1] and NaN exactly outside the mask")

    if type(engine) is not str or engine not in _ENGINES or type(mesh) is not str:
        raise ValueError("unknown engine or mesh")
    engine = _ENGINES[engine]
    origin, query = _uv(origin_uv), _uv(query_uv)
    if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or not 1 <= step <= 1024:
        raise ValueError("expected an integer UV stride in [1,1024]")
    step = int(step)
    if max(map(abs, origin)) > (1 << 40):
        raise ValueError("UV origin outside supported range")
    h, w = s.shape
    if mesh == "synthetic":
        engine = "synthetic"
    elif engine != "sparse" or h != w or _WINDOWS.get(mesh) != (origin, step, w):
        raise ValueError("unknown or inconsistent surface window")
    col, du = divmod(query[0] - origin[0], step)
    row, dv = divmod(query[1] - origin[1], step)
    if du or dv or not (0 <= row < h and 0 <= col < w) or not m[row, col]:
        raise ValueError("query must land on a supported grid sample")
    if abs(float(s[row, col]) - 1) > 2e-5:
        raise ValueError("query self-score differs from 1")

    if engine == "sparse" and query_zyx is None:
        raise ValueError("a native query requires ZYX coordinates")
    if query_zyx is not None:
        coords = np.asarray(query_zyx)
        if coords.shape != (3,) or coords.dtype.kind not in "fiu" or not np.isfinite(coords).all():
            raise ValueError("expected a finite ZYX triple")
        if engine == "sparse" and ((coords < 0) | (coords >= (19400, 7703, 7703))).any():
            raise ValueError("query outside the native volume")
        query_zyx = coords.astype(np.float64).tolist()
    for pin in (source_sha256, prototype_sha256):
        if type(pin) is not str or not re.fullmatch(r"[a-f0-9]{64}", pin):
            raise ValueError("expected a lowercase SHA-256 digest")

    meta = dict(
        schema="surface-click-v2",
        metric="cosine",
        engine=engine,
        mesh=mesh,
        shape_yx=[h, w],
        origin_uv=list(origin),
        step=step,
        query_uv=list(query),
        query_rc=[row, col],
        query_zyx=query_zyx,
        supported=int(m.sum()),
        geometry_supported=int(g.sum()),
        support_sha256=_digest(g),
        source_sha256=source_sha256,
        prototype_sha256=prototype_sha256,
        scores_sha256=_digest(s),
        mask_sha256=_digest(m),
    )
    if engine == "sparse":
        meta.update(
            volume="20250821151531",
            tifxyz="20260220213127",
            voxel_um=9.366,
            normal_offset=0,
            token_stride=8,
            interpolation="trilinear_q_scale_then_l2",
        )
    meta["fingerprint_sha256"] = _digest(_json(meta).encode("ascii"))
    return s, m, g, meta


def _publish(src, dst):
    # Neither operation replaces an existing name, even on a race.
    if os.name == "nt":
        os.rename(src, dst)
    else:
        os.link(src, dst)


def export_scores(
    path,
    scores,
    mask,
    *,
    support,
    mesh,
    origin_uv,
    query_uv,
    source_sha256,
    prototype_sha256,
    step=1,
    engine="sparse",
    query_zyx=None,
):
    """Publish a new local .npz and .json pair. Return the receipt.

    UV pairs are absolute full-resolution (column, row) coordinates. A field
    sample at [r,c] is at origin_uv + step * (c,r). The geometry support
    includes every feature-valid sample and can be larger than the mask.
    """
    name = os.fspath(path)
    path = Path(name)
    if (
        path.suffix.lower() != ".npz"
        or name.startswith(("//", "\\\\"))
        or ":" in path.name
        or "://" in name
    ):
        raise ValueError("choose a local .npz filename")
    s, m, g, meta = _record(
        scores,
        mask,
        support,
        mesh=mesh,
        origin_uv=origin_uv,
        query_uv=query_uv,
        source_sha256=source_sha256,
        prototype_sha256=prototype_sha256,
        step=step,
        engine=engine,
        query_zyx=query_zyx,
    )
    receipt = path.with_suffix(".json")
    for destination in (path, receipt):
        if os.path.lexists(destination):
            raise FileExistsError(f"refusing to overwrite {destination}")

    # Prepare both before publishing either. Publish the NPZ last. A hard
    # interruption can leave an orphan receipt, never a valid partial pair.
    text = _json(meta)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        data, proof = Path(tmp) / "data.npz", Path(tmp) / "receipt.json"
        with data.open("xb") as f:
            np.savez(f, scores=s, mask=m, support=g, metadata_json=np.asarray(text))
            f.flush()
            os.fsync(f.fileno())
        with proof.open("xb") as f:
            f.write((text + "\n").encode("ascii"))
            f.flush()
            os.fsync(f.fileno())
        identity = proof.stat()
        _publish(proof, receipt)
        try:
            _publish(data, path)
        except BaseException:
            # Do not remove another writer's file if the receipt was replaced.
            try:
                if os.path.samestat(identity, receipt.lstat()):
                    receipt.unlink()
            except FileNotFoundError:
                pass
            raise
    return meta


def load_scores(path, *, expected_fingerprint=None, expected_query=None):
    """Recheck a trusted local pair and return scores, mask, support, metadata.

    Supply the full fingerprint from a separate log to check click identity.
    Two mutually consistent files alone cannot authenticate their origin.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        if sorted(z.files) != ["mask", "metadata_json", "scores", "support"]:
            raise ValueError("unexpected archive fields")
        raw = z["metadata_json"]
        if raw.shape or raw.dtype.kind != "U":
            raise ValueError("invalid metadata scalar")
        text = raw.item()
        fields = json.loads(text)
        if not isinstance(fields, dict) or not fields.keys() >= set(_FIELDS):
            raise ValueError("missing click metadata")
        s, m, g, meta = _record(z["scores"], z["mask"], z["support"], **{k: fields[k] for k in _FIELDS})
    if text != _json(meta):
        raise ValueError("inconsistent export contents or metadata")
    expected = (text + "\n").encode("ascii")
    with path.with_suffix(".json").open("rb") as f:
        if f.read(len(expected) + 1) != expected:
            raise ValueError("JSON receipt does not match the verified NPZ")
    if expected_fingerprint is not None and (
        type(expected_fingerprint) is not str or expected_fingerprint != meta["fingerprint_sha256"]
    ):
        raise ValueError("export does not match expected fingerprint")
    if expected_query is not None and _uv(expected_query) != tuple(meta["query_uv"]):
        raise ValueError("export does not match expected query")
    return s, m, g, meta
