"""Private per-click selection receipts for the pinned two-field CPU Study.

Keep the SHA-256 separately. read() checks bytes and format only. verify()
uses a freshly queried Study and exact reranking, including full-map hashes.
Identical floating-point computation is required. No feature vectors or maps
are exported. A cached result is trusted until independent verification.
"""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np

from distinct import shortlist, support
import geometry
import surface

_SCHEMA = "distinct-surface-selection/1"
_LIMIT = 256 * 1024


def _bytes(doc):
    return (
        json.dumps(doc, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode("ascii")


def _frame():
    return dict(
        schema=_SCHEMA,
        credit=surface.CREDIT,
        input=surface.BASE,
        snapshot_sha256=surface.MANIFEST,
        mesh=geometry.W00,
        mesh_sha256={
            n: pin for n, (_, pin) in zip(geometry._FILES, geometry._PINS[geometry.W00], strict=True)
        },
        mesh_source="https://scrollprize.org/data_browser/PHerc0841",
        volume=geometry.VOLUME_ID,
        voxel_um=geometry.VOXEL_UM,
        level=0,
        normal_offset_voxels=0,
        token_stride=8,
        center_zyx=[3.5] * 3,
        token_shape_zyx=[2425, 963, 963],
        policy="greedy disjoint positive float32 token weights, query first, "
        "cosine descending then C flat index ascending",
        interpretation="Feature similarity only. Distinct support does not establish independence.",
    )


def _address(doc):
    try:
        q = doc["query"]
        field, target, k = q["field"], doc["target"], doc["k"]
        uv = q["uv"]
        if (
            doc["schema"] == _SCHEMA
            and field in ("A", "B")
            and target in ("A", "B")
            and type(k) is int
            and 1 <= k <= 100
            and type(uv) is list
            and len(uv) == 2
            and all(type(t) is int for t in uv)
            and type(doc["hits"]) is list
            and len(doc["hits"]) <= k
        ):
            return field, *uv, target, k
    except (KeyError, TypeError):
        pass
    raise ValueError("invalid selection address or schema")


def _view(view, scores):
    m = view.mask
    if (
        view.mesh_name != geometry.W00
        or not isinstance(scores, np.ndarray)
        or np.ma.isMaskedArray(scores)
        or scores.shape != m.shape
        or scores.dtype != np.float32
        or m.dtype != bool
        or not np.array_equal(np.isnan(scores), ~m)
        or np.any(np.abs(scores) > 1)
    ):
        raise ValueError("unexpected study mesh, scores or support")
    s = np.array(scores, dtype="<f4", order="C", copy=True)
    s[~m] = np.nan  # Canonical NaN payload for the digest.
    return dict(
        origin_uv=list(view.uv),
        step_uv=list(view.step_uv),
        shape_yx=list(m.shape),
        geometry=view.geometry,
        mask_sha256=sha256(np.ascontiguousarray(m)).hexdigest(),
        scores_sha256=sha256(s).hexdigest(),
    )


def _point(study, maps, field, u, v):
    view = study.views[field]
    r, c = view.pixel(u, v)
    zyx = view.zyx[r, c]
    active = [int(i) for i in support(zyx) if i >= 0]
    if not active:
        raise ValueError("invalid native point")
    return dict(
        field=field,
        uv=[u, v],
        rc=[r, c],
        flat_index=r * view.mask.shape[1] + c,
        zyx=zyx.tolist(),
        xyz=zyx[::-1].tolist(),
        token_ids=active,
        score=float(maps[field][r, c]),
    )


def create(study, field, u, v, target, k, *, result=None, spaced=False):
    """Record one absolute UV click. result must be this Study.query's own output."""
    if field not in ("A", "B") or target not in ("A", "B") or type(k) is not int or not 1 <= k <= 100:
        raise ValueError("expected A/B fields and k from 1 to 100")
    src, dst = study.views[field], study.views[target]
    click = src.zyx[src.pixel(u, v)]
    maps, meta = study.query(field, u, v) if result is None else result
    expected = dict(
        field=field,
        uv=[u, v],
        zyx=click.tolist(),
        dimensions=480,
        similarity="cosine",
        backend="compiled CPU" if study.native else "NumPy/SciPy",
    )
    if set(maps) != {"A", "B"} or _bytes({key: meta.get(key) for key in expected}) != _bytes(expected):
        raise ValueError("result does not match click, frame or backend")
    views = {name: _view(study.views[name], maps[name]) for name in ("A", "B")}
    query = _point(study, maps, field, u, v)
    if abs(query["score"] - 1) > 2e-5:
        raise ValueError("invalid query self-score")
    hits = []
    used = set(query["token_ids"])
    ranked = shortlist(maps[target], dst.zyx, dst.mask, click, k, spaced=spaced)
    for rank, (flat, score, raw_rank) in enumerate(ranked, 1):
        r, c = divmod(flat, dst.mask.shape[1])
        hit = _point(study, maps, target, dst.uv[0] + c * dst.step_uv[0], dst.uv[1] + r * dst.step_uv[1])
        if hit["flat_index"] != flat or hit["score"] != score or not used.isdisjoint(hit["token_ids"]):
            raise ValueError("selection and registered target disagree")
        used.update(hit["token_ids"])
        hits.append(dict(hit, rank=rank, raw_rank=raw_rank))
    doc = dict(
        _frame(),
        backend=expected["backend"],
        dimensions=480,
        similarity="cosine",
        query=query,
        views=views,
        target=target,
        k=k,
        hits=hits,
    )
    if spaced:
        doc["min_linf_voxels"] = 16
        doc["policy"] += ", native max-axis distance >=16 from query and earlier selections"
    return doc


def verify(study, document):
    """Raise ValueError unless current source, maps, click and reranked hits agree."""
    fresh = create(study, *_address(document), spaced="min_linf_voxels" in document)
    if _bytes(document) != _bytes(fresh):
        raise ValueError("selection did not replay exactly")


def write(path, document):
    """Publish a complete new file without replacing an existing name."""
    _address(document)
    data = _bytes(document)
    if len(data) > _LIMIT:
        raise ValueError("selection too large")
    dst = Path(path)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        staged = Path(tmp) / "selection"
        with staged.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if os.name == "nt":
            os.rename(staged, dst)
        else:
            os.chmod(staged, 0o600)
            os.link(staged, dst)
    return sha256(data).hexdigest()


def read(path, pin):
    """Check an independently retained file digest. Then call verify(study, doc)."""
    if not isinstance(pin, str) or not re.fullmatch("[0-9a-fA-F]{64}", pin):
        raise ValueError("expected an external SHA-256 digest")
    with Path(path).open("rb") as f:
        data = f.read(_LIMIT + 1)
    if len(data) > _LIMIT or sha256(data).hexdigest() != pin.lower():
        raise ValueError("selection digest or size mismatch")
    doc = json.loads(data.decode("ascii"))
    _address(doc)
    if _bytes(doc) != data:
        raise ValueError("expected one canonical selection")
    return doc
