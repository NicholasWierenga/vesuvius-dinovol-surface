"""Offline tests using generated numbers only."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import score_export as export


def field():
    s = np.array([[0, 0.1, -1, np.nan], [0.3, -0.5, 1, -0.4]], np.float32)
    m = np.isfinite(s)
    p = np.eye(1, 480, dtype=np.float32)[0]
    return (
        s,
        m,
        dict(
            mesh="synthetic",
            engine="Synthetic / SparseBank",
            support=np.ones_like(m),
            origin_uv=(-3, 10),
            step=8,
            query_uv=(13, 18),
            query_zyx=[7.123456789123, 2.0, 3.0],
            source_sha256="a" * 64,
            prototype_sha256=export.prototype_digest(p),
        ),
    )


def test_non_square_stepped_roundtrip(tmp_path):
    s, m, kw = field()
    (tmp_path / "work").mkdir()
    path = tmp_path / "work" / ".." / "local.npz"
    meta = export.export_scores(path, s, m, **kw)
    assert meta["query_rc"] == [1, 2] and meta["query_zyx"] == kw["query_zyx"]
    assert meta["shape_yx"] == [2, 4] and meta["supported"] == 7
    assert meta["engine"] == "synthetic"
    with np.load(path, allow_pickle=False) as z:
        assert sorted(z.files) == ["mask", "metadata_json", "scores", "support"]
        text = z["metadata_json"].item()
        assert json.loads(text) == meta and str(tmp_path) not in text
        assert z["mask"].dtype == bool and z["scores"].dtype == np.dtype("<f4")
    x, y, g, metadata = export.load_scores(path)
    assert metadata == meta == json.loads(path.with_suffix(".json").read_bytes())
    assert g.dtype == bool and np.array_equal(g, kw["support"])
    assert meta["geometry_supported"] == 8 and g[0, 3] and not y[0, 3]
    assert meta["support_sha256"] == hashlib.sha256(g.tobytes()).hexdigest()
    assert x.tobytes() == s.astype("<f4").tobytes() and y.tobytes() == m.tobytes()
    assert meta["scores_sha256"] == hashlib.sha256(x.tobytes()).hexdigest()
    assert meta["mask_sha256"] == hashlib.sha256(y.tobytes()).hexdigest()
    assert {p.name for p in tmp_path.iterdir() if p.is_file()} == {"local.npz", "local.json"}


def test_full_grid_and_deterministic_fingerprint(tmp_path):
    _, _, kw = field()
    kw.update(origin_uv=(0, 0), query_uv=(1023, 1023), query_zyx=None, step=1)
    s = np.ones((1024, 1024), np.float32)
    s[:512] = np.nan
    m = np.isfinite(s)
    kw["support"] = m.copy()
    meta = export.export_scores(tmp_path / "large.npz", s, m, **kw)
    assert meta["supported"] == 524288 and meta["query_zyx"] is None
    assert meta == export.export_scores(tmp_path / "copy.npz", s.astype(">f4"), m, **kw)


@pytest.mark.parametrize(
    "change",
    [
        dict(query_uv=(21, 10)),  # invalid sample
        dict(query_uv=(-3, 10)),  # different self-score
        dict(query_uv=(12, 18)),
        dict(query_uv=(29, 18)),
        dict(query_uv=(-11, 10)),
        dict(query_uv=(True, 18)),
        dict(query_uv=(13.0, 18)),
        dict(step=True),
        dict(step=0),
        dict(query_zyx=(1, 2, float("inf"))),
        dict(query_zyx=[1, 2]),
        dict(source_sha256="file/path"),
        dict(prototype_sha256="f" * 63),
        dict(mesh="cache/private"),
        dict(engine="unknown"),
    ],
)
def test_inconsistent_click_or_provenance(tmp_path, change):
    s, m, kw = field()
    with pytest.raises(ValueError):
        export.export_scores(tmp_path / "bad.npz", s, m, **(kw | change))
    assert not list(tmp_path.iterdir())


def test_failure_before_creation(tmp_path):
    s, m, kw = field()
    for x, y in [
        (s.astype(np.float64), m),
        (s, m.astype(np.uint8)),
        (s, m.T),
        (s, ~m),
        (s.ravel(), m.ravel()),
        (s[:0], m[:0]),
        (s.repeat(513, axis=0), m.repeat(513, axis=0)),
        (s, np.zeros_like(m)),
        (np.full_like(s, np.nan), np.zeros_like(m)),
    ]:
        with pytest.raises(ValueError):
            export.export_scores(tmp_path / "bad.npz", x, y, **kw)
    for value in [1.1, np.inf, -np.inf, np.nan]:
        s[0, 0] = value
        with pytest.raises(ValueError):
            export.export_scores(tmp_path / "bad.npz", s, m, **kw)
    assert not list(tmp_path.iterdir())


def test_prototype_hash():
    p = np.arange(480, dtype=">f4")
    assert export.prototype_digest(p) == hashlib.sha256(p.astype("<f4").tobytes()).hexdigest()
    for bad in (p[:479], p.astype(float), p.reshape(1, -1), p * 0, p + np.nan):
        with pytest.raises(ValueError):
            export.prototype_digest(bad)


def test_destination_checks(tmp_path):
    s, m, kw = field()
    path = tmp_path / "click.npz"
    path.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        export.export_scores(path, s, m, **kw)
    assert path.read_bytes() == b"keep"
    with pytest.raises(ValueError):
        export.export_scores(tmp_path / "click.zip", s, m, **kw)
    with pytest.raises(ValueError, match="local"):
        export.export_scores("mock://destination/click.npz", s, m, **kw)
    with pytest.raises(FileNotFoundError):
        export.export_scores(tmp_path / "missing" / "click.npz", s, m, **kw)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("suffix", [".npz", ".json"])
def test_concurrent_save_never_overwrites(tmp_path, monkeypatch, suffix):
    s, m, kw = field()
    path = tmp_path / "click.npz"
    publish = "rename" if os.name == "nt" else "link"
    original = getattr(os, publish)

    def competitor(src, dst):
        if Path(dst) == path.with_suffix(suffix):
            Path(dst).write_bytes(b"other writer")
        return original(src, dst)

    monkeypatch.setattr(os, publish, competitor)
    with pytest.raises(FileExistsError):
        export.export_scores(path, s, m, **kw)
    target = path.with_suffix(suffix)
    assert target.read_bytes() == b"other writer" and list(tmp_path.iterdir()) == [target]


def test_partial_write_cleanup(tmp_path, monkeypatch):
    s, m, kw = field()

    def fail(stream, **arrays):
        stream.write(b"incomplete")
        raise OSError("disk error")

    monkeypatch.setattr(np, "savez", fail)
    with pytest.raises(OSError, match="disk error"):
        export.export_scores(tmp_path / "click.npz", s, m, **kw)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("change", ["scores", "support", "metadata", "extra"])
def test_changed_content_rejected(tmp_path, change):
    s, m, kw = field()
    meta = export.export_scores(tmp_path / "original.npz", s, m, **kw)
    if change == "scores":
        s[0, 1] = -0.1
    if change == "support":
        kw["support"][0, 3] = False
    if change == "metadata":
        meta["source_sha256"] = "b" * 64
    extra = {"unlisted": np.ones(1)} if change == "extra" else {}
    path = tmp_path / "altered.npz"
    np.savez(
        path,
        scores=s,
        mask=m,
        support=kw["support"],
        metadata_json=np.asarray(json.dumps(meta, sort_keys=True, separators=(",", ":"))),
        **extra,
    )
    with pytest.raises(ValueError):
        export.load_scores(path)


def test_geometry_required_and_valid(tmp_path):
    s, m, kw = field()
    valid = kw.pop("support")
    path = tmp_path / "bad.npz"
    with pytest.raises(TypeError):
        export.export_scores(path, s, m, **kw)
    for bad in [None, ~valid, valid.astype(np.uint8), valid.T]:
        with pytest.raises(ValueError, match="geometry"):
            export.export_scores(path, s, m, support=bad, **kw)
    assert not list(tmp_path.iterdir())


def test_existing_receipt_never_replaced(tmp_path):
    s, m, kw = field()
    receipt = tmp_path / "x.json"
    receipt.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        export.export_scores(tmp_path / "x.npz", s, m, **kw)
    assert receipt.read_bytes() == b"keep" and list(tmp_path.iterdir()) == [receipt]


def test_second_publication_failure_preserves_replaced_receipt(tmp_path, monkeypatch):
    s, m, kw = field()
    path = tmp_path / "x.npz"
    receipt = path.with_suffix(".json")
    original = export._publish

    def fail(src, dst):
        if dst == path:
            other = tmp_path / "other"
            other.write_bytes(b"other")
            other.replace(receipt)
            raise OSError("disk full")
        original(src, dst)

    monkeypatch.setattr(export, "_publish", fail)
    with pytest.raises(OSError, match="disk full"):
        export.export_scores(path, s, m, **kw)
    assert receipt.read_bytes() == b"other" and list(tmp_path.iterdir()) == [receipt]


def test_identical_a8_maps_distinct_click_receipts(tmp_path):
    # Exercise the native field contract with generated constant arrays only.
    s = np.ones((128, 128), np.float32)
    m = np.ones_like(s, dtype=bool)
    _, _, kw = field()
    kw.update(
        mesh="PHerc0841-w00-A8",
        engine="SparseBank",
        origin_uv=(256, 2304),
        step=8,
        support=m.copy(),
        query_zyx=(1111.125, 222.5, 333.75),
    )
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    uv1, uv2 = (768, 2816), (800, 2816)
    kw["query_uv"] = uv1
    with pytest.raises(ValueError, match="ZYX"):
        export.export_scores(a, s, m, **(kw | dict(query_zyx=None)))
    first = export.export_scores(a, s, m, **kw)
    second = export.export_scores(b, s, m, **(kw | dict(query_uv=uv2)))
    assert first["query_rc"] == [64, 64] and second["query_rc"] == [64, 68]
    for key in ("scores_sha256", "mask_sha256", "support_sha256", "prototype_sha256"):
        assert first[key] == second[key]
    fp1, fp2 = first["fingerprint_sha256"], second["fingerprint_sha256"]
    assert fp1 != fp2
    restored = export.load_scores(a, expected_fingerprint=fp1, expected_query=uv1)
    assert restored[3] == first
    with pytest.raises(ValueError, match="expected fingerprint"):
        export.load_scores(b, expected_fingerprint=fp1)
    with pytest.raises(ValueError, match="expected query"):
        export.load_scores(b, expected_query=uv1)
    third = export.export_scores(
        tmp_path / "c.npz", s, m, **(kw | dict(query_zyx=(1111.125000001, 222.5, 333.75)))
    )
    assert third["fingerprint_sha256"] != fp1
    # Swapping just the sibling JSON fails without any external expectation.
    a.with_suffix(".json").write_bytes(b.with_suffix(".json").read_bytes())
    with pytest.raises(ValueError, match="receipt"):
        export.load_scores(a, expected_fingerprint=fp2)
    b.with_suffix(".json").unlink()
    with pytest.raises(FileNotFoundError):
        export.load_scores(b)
