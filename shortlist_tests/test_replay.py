"""Only generated coordinates and scores, with the original Study.query and pixel APIs."""

from hashlib import sha256

import numpy as np
import pytest

import replay
import surface


class SyntheticBank:
    def __init__(self, scores):
        self.scores = np.array(scores, np.float32)
        self.valid = np.isfinite(self.scores).ravel()

    def prototype(self, flat):
        assert self.valid[flat]
        return np.ones(480, np.float32)

    def score(self, p):
        assert p.shape == (480,)
        return self.scores.ravel().copy()


def _view(uv, step, scores, y):
    bank = SyntheticBank(scores)
    r, c = np.indices(bank.scores.shape)
    zyx = np.stack((19350.25 + r * 24, y + r * 32, 23.5 + c * 32), axis=-1)
    return surface.SurfaceIndex(bank, zyx, uv, surface.W00, "synthetic", step)


@pytest.fixture
def study():
    s = surface.Study.__new__(surface.Study)
    s.native = False
    a = _view((307, 47), (3, 5), [[np.nan, 1, 0.3], [0.9, 0.8, 1]], 13.5)
    b = _view((275, 21), (19, 17), [[0.94, 0.85, 0.85, np.nan], [0.77, 0.4, 0.4, -0.2]], 217.5)
    a.zyx[0, 1] = b.zyx[0, 0] = a.zyx[1, 2]
    b.zyx[0, 2] = b.zyx[0, 1] + 0.25
    s.views = {"A": a, "B": b}
    return s


def make(study, **kw):
    return replay.create(study, "A", 313, 52, "B", 3, **kw)


def test_registration_rank_and_replay(study):
    doc = make(study)
    query, hits = doc["query"], doc["hits"]
    assert doc["credit"] == surface.CREDIT and doc["snapshot_sha256"] == surface.MANIFEST
    assert query["rc"] == [1, 2] and query["uv"] == [313, 52]
    assert query["zyx"] == [19374.25, 45.5, 87.5] and query["xyz"] == query["zyx"][::-1]
    assert min(query["token_ids"]) > 2**31
    assert [h["rank"] for h in hits] == [1, 2, 3]
    assert [h["raw_rank"] for h in hits] == [2, 4, 5]
    assert [h["flat_index"] for h in hits] == [1, 4, 5]
    assert [h["uv"] for h in hits] == [[294, 21], [275, 38], [294, 38]]
    assert hits[1]["rc"] == [1, 0] and hits[1]["xyz"] == [23.5, 249.5, 19374.25]
    ids = [i for point in [query] + hits for i in point["token_ids"]]
    assert len(ids) == len(set(ids))
    assert replay.verify(study, doc) is None


def test_same_field_empty_and_reverse(study):
    doc = replay.create(study, "A", 313, 52, "A", 100)
    assert [h["raw_rank"] for h in doc["hits"]] == [3, 4, 5]
    replay.verify(study, doc)
    b = study.views["B"]
    b.bank.scores[0, 1] = 1
    replay.verify(study, replay.create(study, "B", 294, 21, "A", 2))
    b.bank.scores[:] = np.nan
    b.bank.valid[:] = False
    doc = make(study)
    assert doc["hits"] == []
    replay.verify(study, doc)


def test_exactly_one_cached_result_and_one_verification(study, monkeypatch):
    result = study.query("A", 313, 52)
    calls = []
    query = study.query

    def counted(*args):
        calls.append(args)
        return query(*args)

    monkeypatch.setattr(study, "query", counted)
    doc = make(study, result=result)
    assert not calls
    replay.verify(study, doc)
    assert calls == [("A", 313, 52)]
    # Same ZYX and score maps do not identify a click.
    other = study.query("A", 310, 47)
    with pytest.raises(ValueError):
        make(study, result=other)
    assert doc != replay.create(study, "A", 310, 47, "B", 3)


@pytest.mark.parametrize("u,v", [(307, 47), (312, 52), (313, 51), (313, 52.0), (True, 52), (316, 52)])
def test_reject_invalid_click(study, u, v):
    with pytest.raises(ValueError):
        replay.create(study, "A", u, v, "B", 3)


@pytest.mark.parametrize(
    "bad", ["hidden score", "missing score", "dtype", "backend", "coordinate", "self"]
)
def test_stale_cached_result(study, bad):
    maps, meta = study.query("A", 313, 52)
    if bad == "hidden score":
        maps["B"][0, 3] = 0
    elif bad == "missing score":
        maps["B"][1, 0] = np.nan
    elif bad == "dtype":
        maps["A"] = maps["A"].astype(np.float64)
    elif bad == "backend":
        meta["backend"] = "compiled CPU"
    elif bad == "coordinate":
        meta["zyx"].reverse()
    else:
        maps["A"][1, 2] = 0.5
    with pytest.raises(ValueError):
        make(study, result=(maps, meta))


def test_stale_unselected_score_and_registration(study):
    doc = make(study)
    study.views["B"].bank.scores[-1, -1] = -0.9
    assert doc["hits"] == make(study)["hits"]
    with pytest.raises(ValueError):
        replay.verify(study, doc)
    study.views["B"].bank.scores[-1, -1] = -0.2
    study.views["B"].zyx[0, 1, 2] += 0.01
    with pytest.raises(ValueError):
        replay.verify(study, doc)


@pytest.mark.parametrize(
    "keys,bad",
    [
        (("schema",), "old"),
        (("credit",), ""),
        (("snapshot_sha256",), "0" * 64),
        (("mesh_sha256", "x.tif"), "1" * 64),
        (("views", "A", "step_uv"), [1, 1]),
        (("query", "rc", 0), True),
        (("query", "uv", 0), 313.0),
        (("hits", 0, "rank"), 2),
        (("hits", 0, "raw_rank"), 1),
        (("hits", 0, "token_ids", 0), 0),
        (("hits", 0, "score"), 0.85),
        (("hits", 0, "field"), "A"),
        (("hits", 0, "xyz"), [19350.25, 217.5, 55.5]),
    ],
)
def test_changed_receipt(study, keys, bad):
    doc = make(study)
    entry = doc
    for key in keys[:-1]:
        entry = entry[key]
    entry[keys[-1]] = bad
    with pytest.raises(ValueError):
        replay.verify(study, doc)


def test_independent_pin_new_file_and_strict_read(study, tmp_path):
    path = tmp_path / "private.json"
    doc = make(study)
    pin = replay.write(path, doc)
    data = path.read_bytes()
    assert sha256(data).hexdigest() == pin
    assert replay.read(path, pin.upper()) == doc
    replay.verify(study, replay.read(path, pin))
    with pytest.raises(FileExistsError):
        replay.write(path, replay.create(study, "A", 310, 47, "B", 3))
    assert path.read_bytes() == data
    for invalid in [None, "0" * 64, pin[:-1], pin + "\n"]:
        with pytest.raises(ValueError):
            replay.read(path, invalid)
    changed = b'{"k":3,' + data[1:]
    path.write_bytes(changed)
    for bad in [pin, sha256(changed).hexdigest()]:
        with pytest.raises(ValueError):
            replay.read(path, bad)
