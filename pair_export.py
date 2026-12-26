"""Explicit local export of two cosine fields for a single source click.

Arrays are row-major [v,u]. The feature mask is a subset of surface support.
Only the source has a self-score check. The other field may be entirely blank.
"""

import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
from pair_origin import ORIGIN
from score_export import _WINDOWS, _digest, _json, _publish, _uv

_KEYS = ("A", "B")
_ARRAYS = ("scores", "mask", "support")
_OPTIONS = ("source", "visible", "query_uv", "query_zyx", "prototype_sha256", "synthetic")


def _key(name):
    if type(name) is not str or name not in _KEYS:
        raise ValueError("expected field A or B")
    return name


def _pin(value):
    if type(value) is not str or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("expected a lowercase SHA-256 digest")
    return value


def _prepare(
    maps,
    masks,
    support,
    *,
    source,
    visible,
    query_uv,
    query_zyx,
    field_sha256,
    prototype_sha256,
    synthetic,
    origins,
):
    source, visible = _key(source), _key(visible)
    target = "B" if source == "A" else "A"
    if type(synthetic) is not bool or (synthetic and origins is None):
        raise ValueError("synthetic fields require explicit origins")
    for values in (maps, masks, support, field_sha256, *(() if origins is None else (origins,))):
        if not isinstance(values, dict) or set(values) != set(_KEYS):
            raise ValueError("expected both fields A and B")
    uv = _uv(query_uv)
    if query_zyx is not None:
        zyx = np.asarray(query_zyx)
        if zyx.shape != (3,) or zyx.dtype.kind not in "fiu" or not np.isfinite(zyx).all():
            raise ValueError("expected a finite ZYX triple")
        if not synthetic and ((zyx < 0) | (zyx >= (19400, 7703, 7703))).any():
            raise ValueError("query outside the native volume")
        query_zyx = zyx.astype(np.float64).tolist()
    elif not synthetic:
        raise ValueError("native query requires ZYX coordinates")

    arrays, fields = {}, {}
    for key in _KEYS:
        s, m, g = (np.asarray(d[key]) for d in (maps, masks, support))
        preset = f"synthetic-{key}" if synthetic else f"PHerc0841-w00-{key}"
        if s.ndim != 2 or min(s.shape) < 1 or max(s.shape) > 1024:
            raise ValueError("expected 2D fields with 1 to 1024 samples per side")
        h, w = s.shape
        origin = _uv(origins[key]) if origins is not None else _WINDOWS[preset][0]
        if not synthetic and (h != w or _WINDOWS[preset] != (origin, 1, w)):
            raise ValueError("wrong shape or origin for the pinned window")
        if s.dtype.kind != "f" or s.itemsize != 4:
            raise ValueError("expected float32 scores")
        if any(a.dtype != bool or a.shape != s.shape for a in (m, g)):
            raise ValueError("expected matching Boolean mask and geometry support")
        s = np.array(s, dtype="<f4", order="C", copy=True)
        m, g = (np.array(a, order="C", copy=True) for a in (m, g))
        if (m & ~g).any() or not np.array_equal(~m, np.isnan(s)) or (np.abs(s) > 1).any():
            raise ValueError("inconsistent score, mask or geometry support")
        if key == source:
            row, col = uv[1] - origin[1], uv[0] - origin[0]
            if not (0 <= row < h and 0 <= col < w and m[row, col]):
                raise ValueError("source query is not supported")
            if abs(float(s[row, col]) - 1) > 2e-5:
                raise ValueError("source query self-score differs from 1")
        fields[key] = dict(
            preset=preset,
            origin_uv=list(origin),
            step=1,
            shape_yx=[h, w],
            supported=int(m.sum()),
            geometry_supported=int(g.sum()),
            field_sha256=_pin(field_sha256[key]),
        )
        for name, data in zip(_ARRAYS, (s, m, g)):
            arrays[f"{name}_{key}"] = data
            fields[key][f"{name}_sha256"] = _digest(data)

    meta = dict(
        schema="linked-surface-click-v1",
        metric="cosine",
        engine="synthetic" if synthetic else "sparse",
        synthetic=synthetic,
        mesh="synthetic" if synthetic else ORIGIN["mesh"],
        source=source,
        target=target,
        visible=visible,
        fields=fields,
        query_uv=list(uv),
        query_rc=[row, col],
        query_zyx=query_zyx,
        prototype_sha256=_pin(prototype_sha256),
    )
    if not synthetic:
        meta.update(
            **ORIGIN,
            tifxyz="20260220213127",
            voxel_um=9.366,
            normal_offset=0,
            interpolation="trilinear_q_scale_then_l2",
        )
    meta["fingerprint_sha256"] = _digest(_json(meta).encode("ascii"))
    return arrays, meta


def export_pair(
    path,
    maps,
    masks,
    *,
    support,
    source,
    visible,
    query_uv,
    query_zyx,
    field_sha256,
    prototype_sha256,
    synthetic=False,
    origins=None,
    origin_info=None,
):
    """Write a new .npz and .json pair. The visible field need not be the source."""
    name = os.fspath(path)
    path = Path(name)
    if (
        path.suffix.lower() != ".npz"
        or name.startswith(("//", "\\\\"))
        or ":" in path.name
        or "://" in name
    ):
        raise ValueError("choose a local .npz filename")
    receipt = path.with_suffix(".json")
    for destination in (path, receipt):
        if os.path.lexists(destination):
            raise FileExistsError(f"refusing to overwrite {destination}")
    arrays, meta = _prepare(
        maps,
        masks,
        support,
        source=source,
        visible=visible,
        query_uv=query_uv,
        query_zyx=query_zyx,
        field_sha256=field_sha256,
        prototype_sha256=prototype_sha256,
        synthetic=synthetic,
        origins=origins,
    )
    if synthetic and origin_info is not None:
        raise ValueError("synthetic examples cannot carry a registered cache identity")
    if not synthetic and _json(origin_info) != _json(ORIGIN):
        raise ValueError("expected verified Study metadata")
    text = _json(meta)
    # No-replace publication. A hard interruption can leave an orphan receipt.
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        data, proof = Path(tmp) / "data.npz", Path(tmp) / "receipt.json"
        with data.open("xb") as f:
            np.savez(f, metadata_json=np.asarray(text), **arrays)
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
            if os.path.lexists(receipt) and os.path.samestat(identity, receipt.lstat()):
                receipt.unlink()
            raise
    return meta


def load_pair(
    path, *, expected_source=None, expected_visible=None, expected_query=None, expected_fingerprint=None
):
    """Check a trusted local pair. Return maps, masks, support, receipt.

    Use the full fingerprint recorded separately to identify a particular save.
    Two internally consistent files alone cannot authenticate their origin.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        keys = [f"{n}_{k}" for k in _KEYS for n in _ARRAYS] + ["metadata_json"]
        if sorted(z.files) != sorted(keys):
            raise ValueError("unexpected linked archive fields")
        raw = z["metadata_json"]
        if raw.shape or raw.dtype.kind != "U":
            raise ValueError("invalid metadata scalar")
        text = raw.item()
        saved = json.loads(text)
        try:
            options = {k: saved[k] for k in _OPTIONS}
            pins = {k: saved["fields"][k]["field_sha256"] for k in _KEYS}
            origins = {k: saved["fields"][k]["origin_uv"] for k in _KEYS}
        except (TypeError, KeyError) as error:
            raise ValueError("missing linked metadata") from error
        arrays, meta = _prepare(
            *({k: z[f"{n}_{k}"] for k in _KEYS} for n in _ARRAYS),
            field_sha256=pins,
            origins=origins,
            **options,
        )
    if text != _json(meta):
        raise ValueError("inconsistent archive contents or metadata")
    proof = (text + "\n").encode("ascii")
    with path.with_suffix(".json").open("rb") as f:
        if f.read(len(proof) + 1) != proof:
            raise ValueError("JSON receipt does not match the verified NPZ")
    for key, value in (("source", expected_source), ("visible", expected_visible)):
        if value is not None and _key(value) != meta[key]:
            raise ValueError(f"unexpected {key} field")
    if expected_query is not None and _uv(expected_query) != tuple(meta["query_uv"]):
        raise ValueError("unexpected query")
    if expected_fingerprint is not None and _pin(expected_fingerprint) != meta["fingerprint_sha256"]:
        raise ValueError("unexpected fingerprint")
    return (*({k: arrays[f"{n}_{k}"] for k in _KEYS} for n in _ARRAYS), meta)
