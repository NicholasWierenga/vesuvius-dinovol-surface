"""Generated controls only. No Study, surface files or feature cache."""

import json

import numpy as np
import pytest
from pair_export import export_pair, load_pair
from pair_origin import ORIGIN
from score_export import prototype_digest


def toy():
    maps = {
        "A": np.array([[1, 1, np.nan], [0.2, -0.3, 0.6]], np.float32),
        "B": np.array([[1, -0.5], [0.4, 0.7], [np.nan, np.nan]], np.float32),
    }
    masks = {k: np.isfinite(a) for k, a in maps.items()}
    support = {k: np.ones_like(a) for k, a in masks.items()}
    support["B"][2, 1] = False
    return dict(
        maps=maps,
        masks=masks,
        support=support,
        synthetic=True,
        origins={"A": (-2, 10), "B": (-2, 10)},
        source="A",
        visible="B",
        query_uv=(-2, 10),
        query_zyx=None,
        field_sha256={"A": "a" * 64, "B": "b" * 64},
        prototype_sha256=prototype_digest(np.eye(1, 480, dtype=np.float32)[0]),
    )


def test_direction_click_and_view_independent(tmp_path):
    # Identical UV, arrays and prototype across both directions. The receipt
    # must distinguish direction, viewed field, click and native address.
    args = toy()
    path = tmp_path / "source.npz"
    meta = export_pair(path, **args)
    assert meta["source"] == "A" and meta["target"] == meta["visible"] == "B"
    assert meta == json.loads(path.with_suffix(".json").read_bytes())
    assert meta["fields"]["A"]["supported"] == 5
    assert meta["fields"]["B"]["geometry_supported"] == 5
    assert meta["fields"]["B"]["supported"] == 4
    with np.load(path, allow_pickle=False) as z:
        assert sorted(z.files) == [
            "mask_A",
            "mask_B",
            "metadata_json",
            "scores_A",
            "scores_B",
            "support_A",
            "support_B",
        ]
    restored = load_pair(
        path,
        expected_source="A",
        expected_query=(-2, 10),
        expected_visible="B",
        expected_fingerprint=meta["fingerprint_sha256"],
    )
    for original, values in zip(("maps", "masks", "support"), restored[:3]):
        for key in ("A", "B"):
            np.testing.assert_array_equal(values[key], args[original][key])
    assert restored[3] == meta
    fingerprints = {meta["fingerprint_sha256"]}
    for change, expected in [
        (dict(source="B"), dict(expected_source="A")),
        (dict(visible="A"), dict(expected_visible="B")),
        (dict(query_uv=(-1, 10)), dict(expected_query=(-2, 10))),
        (dict(query_zyx=(10, 10, 10)), dict(expected_fingerprint=meta["fingerprint_sha256"])),
        (
            dict(field_sha256={"A": "a" * 64, "B": "c" * 64}),
            dict(expected_fingerprint=meta["fingerprint_sha256"]),
        ),
    ]:
        rival = tmp_path / f"{len(fingerprints)}.npz"
        other = export_pair(rival, **(args | change))
        assert other["fingerprint_sha256"] not in fingerprints
        fingerprints.add(other["fingerprint_sha256"])
        with pytest.raises(ValueError, match="unexpected"):
            load_pair(rival, **expected)
    path.with_suffix(".json").write_bytes(rival.with_suffix(".json").read_bytes())
    with pytest.raises(ValueError, match="receipt"):
        load_pair(path)


@pytest.mark.parametrize("source", ["A", "B"])
def test_pinned_geometry_with_generated_scores_and_blank_target(tmp_path, source):
    args = toy()
    uv = {"A": (768, 2816), "B": (512, 1408)}[source]
    arrays = {"A": np.full((1024, 1024), np.nan, np.float32), "B": np.full((512, 512), np.nan, np.float32)}
    center = len(arrays[source]) // 2
    arrays[source][center, center] = 1
    valid = {k: np.isfinite(a) for k, a in arrays.items()}
    args.update(
        maps=arrays,
        masks=valid,
        support=valid,
        source=source,
        query_uv=uv,
        visible="B" if source == "A" else "A",
        synthetic=False,
        origin_info=dict(ORIGIN),
        origins=None,
    )
    path = tmp_path / "pinned.npz"
    with pytest.raises(ValueError, match="ZYX"):
        export_pair(path, **args)
    args["query_zyx"] = (33.25, 42.5, 4.002)
    with pytest.raises(ValueError, match="origin"):
        export_pair(path, **(args | dict(origins={"A": (256, 1152), "B": (256, 2304)})))
    meta = export_pair(path, **args)
    assert all(meta[k] == value for k, value in ORIGIN.items())
    assert meta["fields"][meta["target"]]["supported"] == 0
    with pytest.raises(ValueError, match="Study metadata"):
        export_pair(tmp_path / "missing-origin.npz", **(args | {"origin_info": None}))
    with pytest.raises(ValueError, match="Study metadata"):
        export_pair(
            tmp_path / "wrong-origin.npz",
            **(args | {"origin_info": {**ORIGIN, "snapshot_sha256": "f" * 64}}),
        )
    assert meta["query_rc"] == [center, center]
    assert load_pair(path, expected_query=uv, expected_source=source)[3] == meta


def test_target_and_source_policies(tmp_path):
    args = toy()
    args["maps"]["B"][0, 0] = 0.1
    args["origins"]["B"] = (750, 249)
    export_pair(tmp_path / "valid.npz", **args)  # no target self-score
    args["maps"]["A"][0, 0] = 0.1
    with pytest.raises(ValueError, match="self-score"):
        export_pair(tmp_path / "bad.npz", **args)
    for field in ("A", "B"):
        args = toy()
        args["support"][field][0, 1] = False
        with pytest.raises(ValueError, match="support"):
            export_pair(tmp_path / "bad.npz", **args)
        args = toy()
        args["maps"][field][0, 1] = np.nan
        with pytest.raises(ValueError, match="mask"):
            export_pair(tmp_path / "bad.npz", **args)


def test_altered_target_rejected(tmp_path):
    path = tmp_path / "source.npz"
    export_pair(path, **toy())
    with np.load(path, allow_pickle=False) as z:
        content = dict(z)
    content["scores_B"][0, 1] = 0.75
    np.savez(path, **content)
    with pytest.raises(ValueError, match="inconsistent"):
        load_pair(path)


@pytest.mark.parametrize("suffix", [".json", ".npz"])
def test_occupied_name_checked_before_computation(tmp_path, suffix):
    path = tmp_path / "occupied.npz"
    existing = path.with_suffix(suffix)
    existing.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        export_pair(path, **(toy() | dict(maps={})))
    assert existing.read_bytes() == b"keep" and list(tmp_path.iterdir()) == [existing]


def test_failed_second_publish_rolls_back_own_receipt(tmp_path, monkeypatch):
    import pair_export

    path = tmp_path / "race.npz"
    publish = pair_export._publish

    def race(src, dst):
        if dst == path:
            path.write_bytes(b"other")
        publish(src, dst)

    monkeypatch.setattr(pair_export, "_publish", race)
    with pytest.raises(FileExistsError):
        export_pair(path, **toy())
    assert path.read_bytes() == b"other" and list(tmp_path.iterdir()) == [path]


def test_synthetic_export_has_no_cache_attribution(tmp_path):
    meta = export_pair(tmp_path / "generated.npz", **toy())
    assert meta["engine"] == "synthetic" and meta["synthetic"]
    for key in ("snapshot_sha256", "model", "input", "credit"):
        assert key not in meta
    with pytest.raises(ValueError, match="synthetic"):
        export_pair(tmp_path / "forged.npz", **toy(), origin_info=ORIGIN)
