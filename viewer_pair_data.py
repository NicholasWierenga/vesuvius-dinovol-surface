"""Single-pick bridge for the paired A and B surface display.

Field metadata uses absolute full-resolution UV. Arrays use local [v, u].
The real path delegates each new click to one portable Study query. Access
the current maps through pair.last.maps when changing the visible pane.
"""

import json
from dataclasses import dataclass
from hashlib import sha256
from operator import index
from pathlib import Path
from types import MappingProxyType

import numpy as np

_KEYS = ("A", "B")
# Absolute u, v, display height and width.
_WINDOWS = {"A": (256, 2304, 1024, 1024), "B": (256, 1152, 512, 512)}
_VOLUME = "20250821151531"
_W00 = "20260220213127-on-20250821151531-9.366um.tifxyz"


def _require(ok, why):
    if not ok:
        raise ValueError(why)


def _int(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("expected an integer coordinate")
    try:
        return index(value)
    except TypeError as exc:
        raise ValueError("expected an integer coordinate") from exc


def _json_sha(obj):
    data = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(data.encode("ascii")).hexdigest()


def _array_sha(array):
    """Raw C-order bytes in little endian. No headers or timestamps."""
    a = np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<"))
    return sha256(memoryview(a).cast("B")).hexdigest()


def _freeze(array):
    a = np.ascontiguousarray(array)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True, slots=True, eq=False)
class Field:
    label: str
    synthetic: bool
    u0: int
    v0: int
    step: int
    zyx: np.ndarray
    support: np.ndarray
    valid: np.ndarray
    default_uv: tuple[int, int] | None
    source_sha256: str

    @property
    def shape(self):
        return self.valid.shape

    def local(self, u, v):
        x, rx = divmod(_int(u) - self.u0, self.step)
        y, ry = divmod(_int(v) - self.v0, self.step)
        _require(
            rx == ry == 0 and 0 <= x < self.shape[1] and 0 <= y < self.shape[0],
            "absolute UV outside this field or off its sample grid",
        )
        return x, y

    def absolute(self, u, v):
        x, y = _int(u), _int(v)
        _require(0 <= x < self.shape[1] and 0 <= y < self.shape[0], "local point outside field")
        return self.u0 + x * self.step, self.v0 + y * self.step


@dataclass(frozen=True, slots=True, eq=False)
class Selection:
    field: str
    uv: tuple[int, int]
    zyx: tuple[float, float, float]
    prototype: np.ndarray
    maps: MappingProxyType
    prototype_sha256: str
    map_sha256: MappingProxyType
    sha256: str


def _center(mask):
    h, w = mask.shape
    if mask[h // 2, w // 2]:
        return w // 2, h // 2
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return None
    i = np.argmin((rows - h // 2) ** 2 + (cols - w // 2) ** 2)
    return int(cols[i]), int(rows[i])


def _field(key, frame, synthetic, u, v, step, xyz, support, valid, external=None):
    u, v, step = map(_int, (u, v, step))
    support, valid = np.asarray(support), np.asarray(valid)
    xyz = np.asarray(xyz, dtype=np.float64)
    _require(
        step == 1
        and valid.ndim == 2
        and min(valid.shape) > 0
        and max(valid.shape) <= 1024
        and support.dtype == valid.dtype == np.bool_
        and valid.shape == support.shape
        and xyz.shape == (*valid.shape, 3),
        "inconsistent field dimensions or masks",
    )
    _require(
        not np.any(valid & ~support) and np.isfinite(xyz).all(axis=2)[support].all(),
        "feature outside surface or invalid supported coordinate",
    )
    if synthetic:
        _require(
            isinstance(external, str)
            and len(external) == 64
            and all(c in "0123456789abcdef" for c in external),
            "invalid starter fingerprint",
        )
    xyz, support, valid = map(_freeze, (xyz, support, valid))
    source = _json_sha(
        dict(
            frame=frame,
            field=key,
            origin=[u, v],
            step=step,
            shape=valid.shape,
            zyx=_array_sha(xyz),
            support=_array_sha(support),
            valid=_array_sha(valid),
            synthetic_source=external,
        )
    )
    return Field(key, synthetic, u, v, step, xyz, support, valid, _center(valid), source)


def _score_map(scores, field):
    a = np.asarray(scores)
    _require(
        a.dtype == np.float32
        and a.shape == field.shape
        and np.array_equal(np.isnan(a), ~field.valid)
        and not np.any(np.abs(a) > 1),
        "wrong map layout, support or cosine",
    )
    return _freeze(a)


class Pair:
    """A linked measurement with an immutable current result.

    Pair(views) takes synthetic View objects. Pair.load_local uses only the
    frozen two-field w00 CPU Study. Its field hashes cover the visible frame,
    coordinates and support. The prototype and maps are hashed separately.
    """

    def __init__(self, views):
        _require(set(views) == set(_KEYS), "expected synthetic fields A and B")
        self._views = dict(views)
        _require(self._views["A"] is not self._views["B"], "expected two distinct views")
        self._study = None
        self.synthetic = True
        self.frame = "synthetic"
        fields = {}
        for key in _KEYS:
            view = self._views[key]
            _require(
                getattr(view, "synthetic", True) and tuple(view.shape) == view.valid.shape,
                "expected matching synthetic views",
            )
            fields[key] = _field(
                key,
                self.frame,
                True,
                view.u0,
                view.v0,
                view.step,
                view.zyx,
                view.support,
                view.valid,
                view.source_sha256,
            )
        self._bind(fields)

    def _bind(self, fields):
        self.fields = MappingProxyType(fields)
        self.source_sha256 = _json_sha({k: fields[k].source_sha256 for k in _KEYS})
        self.last = None

    @classmethod
    def load_local(cls, mesh_path, cache_path):
        from geometry import VOLUME_ID, W00, load_mesh

        path = Path(mesh_path)
        _require(path.name == W00 == _W00 and VOLUME_ID == _VOLUME, "expected the registered w00 frame")
        mesh = load_mesh(path)
        _require(mesh.name == W00, "different registered surface")
        from surface import Study

        study = Study(path, Path(cache_path), native=False)
        result = cls.__new__(cls)
        result._cache = Path(cache_path)
        result._study = study
        result._views = dict(study.views)
        result.synthetic = False
        result.frame = f"PHerc0841/{_VOLUME}/{_W00}"
        _require(set(result._views) == set(_KEYS), "expected Study fields A and B")
        fields = {}
        for key in _KEYS:
            view = result._views[key]
            u, v, h, w = _WINDOWS[key]
            _require(
                tuple(map(_int, view.uv)) == (u, v) and tuple(getattr(view, "step_uv", (1, 1))) == (1, 1),
                "unexpected Study origin or sampling interval",
            )
            # The public mask describes feature availability. Confirm the
            # underlying mesh support independently once, before any click.
            geo, support = mesh.sample(v, u, h, w)
            xyz = np.asarray(view.zyx)
            if xyz.shape == (h * w, 3):
                xyz = xyz.reshape(h, w, 3)
            valid = np.asarray(view.mask)
            _require(
                xyz.shape == geo.shape == (h, w, 3)
                and valid.shape == (h, w)
                and support.shape == (h, w)
                and support.dtype == np.bool_
                and np.array_equal(xyz[support], geo[support]),
                "Study coordinates differ from the registered surface",
            )
            fields[key] = _field(key, result.frame, False, u, v, 1, geo, support, valid)
        result._bind(fields)
        return result

    def select(self, source_key, u, v):
        """Select an absolute point. Returns a unit vector and both immutable maps."""
        _require(isinstance(source_key, str) and source_key in _KEYS, "expected A or B")
        field = self.fields[source_key]
        uv = (_int(u), _int(v))
        x, y = field.local(*uv)
        _require(field.valid[y, x], "point has no supported feature")
        if self.last is not None and (self.last.field, self.last.uv) == (source_key, uv):
            return self.last.prototype, self.last.maps
        zyx = tuple(map(float, field.zyx[y, x]))
        view = self._views[source_key]
        # Public Study.query returns maps and provenance, but omits the
        # vector. Extract only that one vector through its public method.
        p = np.asarray(view.prototype(x, y) if self.synthetic else view.prototype(*uv))
        _require(
            p.shape == (480,)
            and p.dtype == np.float32
            and abs(np.linalg.norm(p.astype(np.float64)) - 1) <= 2e-5,
            "expected a normalized float32 prototype",
        )
        p = _freeze(p)
        if self.synthetic:
            scores = {k: self._views[k].project(p) for k in _KEYS}
        else:
            scores, meta = self._study.query(source_key, *uv)
            try:
                matched = (
                    meta["field"] == source_key
                    and tuple(map(_int, meta["uv"])) == uv
                    and np.shape(meta["zyx"]) == (3,)
                    and np.array_equal(meta["zyx"], zyx)
                )
            except (KeyError, TypeError, ValueError, OverflowError):
                matched = False
            _require(matched, "Study returned a different reference point")
        _require(set(scores) == set(_KEYS), "incomplete linked result")
        maps = {k: _score_map(scores[k], self.fields[k]) for k in _KEYS}
        _require(abs(float(maps[source_key][y, x]) - 1) <= 2e-5, "reference score is not one")
        hashes = {k: _array_sha(maps[k]) for k in _KEYS}
        p_hash = _array_sha(p)
        tag = _json_sha(
            dict(pair=self.source_sha256, field=source_key, uv=uv, zyx=zyx, prototype=p_hash, maps=hashes)
        )
        self._metadata = None if self.synthetic else dict(meta)
        self.last = Selection(
            source_key, uv, zyx, p, MappingProxyType(maps), p_hash, MappingProxyType(hashes), tag
        )
        return self.last.prototype, self.last.maps

    def export_origin(self, selection):
        """Check public source metadata only when saving real results."""
        if self.synthetic:
            return None
        _require(selection is self.last and selection is not None, "stale Study selection")
        from pair_origin import confirmed_origin

        return confirmed_origin(self._study, selection, self._metadata, self._cache)


def load_local(mesh_path, cache_path):
    return Pair.load_local(mesh_path, cache_path)
