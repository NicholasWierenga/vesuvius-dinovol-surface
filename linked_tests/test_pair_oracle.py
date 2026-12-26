"""Exact, data-free cross-window cosine controls. No cache, mesh or model files."""

import sys
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import viewer_pair_data as bridge
from viewer_data import from_mesh

# A is 2 rows x 4 columns. B is 3 rows x 2 columns. The click (1,1)
# in A has flat index 5. B[1,1] is orthogonal and B.flat[5] is antipodal.
ORIGIN = {"A": (17, 91), "B": (203, 307)}
VECTORS = {
    "A": [[(4, 3), (1, 1), (0, -1), (0, 0)], [(3, -4), (3, 4), (-4, 3), (-3, 4)]],
    "B": [[(0, 1), (1, 1)], [(1, 0), (4, -3)], [(1, 2), (-3, -4)]],
}
NA = np.nan
# Independent dot products of unit basis vectors and signed 3-4-5 triangles.
# Keys are absolute UVs, references occupy just the first two of 480 channels.
ANSWERS = {
    ("A", 18, 92): (
        (0.6, 0.8),
        {"A": [[0.96, NA, -0.8, NA], [-0.28, 1, 0, 0.28]], "B": [[0.8, NA], [0.6, 0], [NA, -1]]},
    ),
    ("B", 203, 308): (
        (1, 0),
        {"A": [[0.8, NA, 0, NA], [0.6, 0.6, -0.8, -0.6]], "B": [[0, NA], [1, 0.8], [NA, -0.6]]},
    ),
    ("A", 20, 92): (
        (-0.6, 0.8),
        {"A": [[0, NA, -0.8, NA], [-1, 0.28, 0.96, 1]], "B": [[0.8, NA], [-0.6, -0.96], [NA, -0.28]]},
    ),
}


class Example:
    """Each sample sits exactly on a separate token center."""

    def __init__(self, key):
        self.u0, self.v0 = ORIGIN[key]
        self.vectors = np.array(VECTORS[key], dtype=np.int8)
        self.h, self.w = self.vectors.shape[:2]
        self.z = 5 if key == "A" else 31

    def sample(self, v0, u0, height, width):
        assert (v0, u0, height, width) == (self.v0, self.u0, self.h, self.w)
        y, x = np.indices((height, width))
        points = np.stack((np.full_like(y, self.z), y + v0, x + u0), axis=-1) * 8 + 3.5
        support = np.ones((height, width), bool)
        support[0, 1] = False
        points[~support] = np.nan
        return points, support

    def gather(self, vertices):
        z, y, x = vertices.T
        assert np.all(z == self.z)
        q = np.zeros((len(vertices), 480), dtype=np.int8)
        q[:, :2] = self.vectors[y - self.v0, x - self.u0]
        scale = np.arange(1, len(q) + 1, dtype=np.float16)
        # A has a zero q at local (3,0). B instead has a zero scale at (0,2).
        scale[(y == self.v0 + 2) & (x == self.u0)] = 0
        return q, scale


def generated_views():
    result = {}
    for key in ORIGIN:
        example = Example(key)
        result[key] = from_mesh(
            example,
            example,
            u0=example.u0,
            v0=example.v0,
            width=example.w,
            height=example.h,
            synthetic=True,
            label=key,
        )
    return result


def _hash(a):
    return sha256(a.astype("<f4", copy=False).tobytes()).hexdigest()


def assert_click(pair, click):
    key, u, v = click
    unit, truth = ANSWERS[click]
    prototype, maps = pair.select(key, u, v)
    expected = np.zeros(480)
    expected[:2] = unit
    np.testing.assert_allclose(prototype, expected, rtol=0, atol=1e-6)
    field = pair.fields[key]
    record = pair.last
    assert record.field == key and tuple(record.uv) == (u, v)
    np.testing.assert_array_equal(record.zyx, field.zyx[v - field.v0, u - field.u0])
    assert record.prototype_sha256 == _hash(prototype)
    assert set(maps) == {"A", "B"}
    for name, scores in maps.items():
        assert scores.dtype == np.float32 and scores.shape == pair.fields[name].shape
        np.testing.assert_array_equal(np.isnan(scores), ~pair.fields[name].valid)
        np.testing.assert_allclose(scores, truth[name], equal_nan=True, rtol=0, atol=2e-5)
        assert _hash(scores) == record.map_sha256[name] == _hash(record.maps[name])
    return record.sha256


def test_disjoint_cosines_and_switching_source():
    pair = bridge.Pair(generated_views())
    first = next(iter(ANSWERS))
    recorded = [assert_click(pair, click) for click in ANSWERS]
    assert len(set(recorded)) == 3
    assert assert_click(pair, first) == recorded[0]

    # Local indices, coordinates from the wrong panel, a geometry hole, a
    # zero vector, and a missing scale must all leave the last pair intact.
    last = pair.last
    for click in (
        ("A", 1, 1),
        ("B", 18, 92),
        ("A", 203, 308),
        ("A", 18, 91),
        ("A", 20, 91),
        ("B", 203, 309),
    ):
        with pytest.raises(ValueError):
            pair.select(*click)
        assert pair.last is last


def test_foreign_or_duplicate_target():
    views = generated_views()
    for bad in (replace(views["B"], synthetic=False), views["A"]):
        with pytest.raises(ValueError):
            bridge.Pair({"A": views["A"], "B": bad})


@pytest.fixture
def simulated_study(monkeypatch):
    """Stub the local readers only. Real View.prototype supplies the reference."""
    views = generated_views()
    windows = {key: (f.u0, f.v0, *f.shape) for key, f in views.items()}
    monkeypatch.setattr(bridge, "_WINDOWS", windows)
    state = SimpleNamespace(fault=None, queries=[], prototypes=[])
    name = "20260220213127-on-20250821151531-9.366um.tifxyz"

    def sample(v, u, h, w):
        f = next(f for key, f in views.items() if windows[key] == (u, v, h, w))
        return f.zyx.copy(), f.support.copy()

    class Index:
        def __init__(self, key, field):
            self.key = key
            self.uv = (field.u0, field.v0)
            self.mask = field.valid.copy()
            self.zyx = field.zyx.copy()

        def prototype(self, u, v):
            state.prototypes.append((self.key, u, v))
            return views[self.key].prototype(u - self.uv[0], v - self.uv[1])

    class Study:
        def __init__(self, mesh_path, cache_path, native=False):
            assert not native
            self.views = {key: Index(key, f) for key, f in views.items()}
            if state.fault == "origin":
                self.views["B"].uv = ORIGIN["A"]
            elif state.fault == "coordinates":
                self.views["B"].zyx[0, 0, 2] += 1

        def query(self, key, u, v):
            state.queries.append((key, u, v))
            truth = ANSWERS[key, u, v][1]
            maps = {k: np.array(ref, dtype=np.float32) for k, ref in truth.items()}
            f = self.views[key]
            x, y = u - f.uv[0], v - f.uv[1]
            meta = dict(field=key, uv=[u, v], zyx=f.zyx[y, x].tolist())
            if state.fault == "stale_uv":
                meta["uv"] = [18, 92]
            elif state.fault == "foreign_field":
                meta["field"] = "B"
            elif state.fault == "source_zyx":
                meta["zyx"][0] += 1
            elif state.fault == "missing_target":
                del maps["B"]
            elif state.fault == "target_shape":
                maps["B"] = maps["B"].T.copy()
            elif state.fault == "target_mask":
                maps["B"][0, 1] = 0
            elif state.fault == "target_dtype":
                maps["B"] = maps["B"].astype(np.float64)
            elif state.fault == "target_range":
                maps["B"][0, 0] = 1.5
            elif state.fault == "source_not_self":
                maps["A"][y, x] = 0
            return maps, meta

    mesh = SimpleNamespace(name=name, sample=sample)
    monkeypatch.setitem(
        sys.modules,
        "geometry",
        SimpleNamespace(W00=name, VOLUME_ID="20250821151531", load_mesh=lambda path: mesh),
    )
    monkeypatch.setitem(sys.modules, "surface", SimpleNamespace(Study=Study))
    state.load = lambda: bridge.Pair.load_local(Path(name), Path("synthetic-cache-never-read"))
    return state


def test_mocked_local_route_reuses_only_the_same_click(simulated_study):
    pair = simulated_study.load()
    for click in ANSWERS:
        digest = assert_click(pair, click)
        assert assert_click(pair, click) == digest
    assert simulated_study.queries == list(ANSWERS)
    assert simulated_study.prototypes == list(ANSWERS)


@pytest.mark.parametrize("fault", ["origin", "coordinates"])
def test_inconsistent_target_registration(simulated_study, fault):
    simulated_study.fault = fault
    with pytest.raises(ValueError):
        simulated_study.load()


@pytest.mark.parametrize(
    "fault",
    [
        "stale_uv",
        "foreign_field",
        "source_zyx",
        "missing_target",
        "target_shape",
        "target_mask",
        "target_dtype",
        "target_range",
        "source_not_self",
    ],
)
def test_bad_study_result_is_never_published(simulated_study, fault):
    pair = simulated_study.load()
    assert_click(pair, ("A", 18, 92))
    previous = pair.last
    simulated_study.fault = fault
    with pytest.raises(ValueError):
        pair.select("A", 20, 92)
    assert pair.last is previous
