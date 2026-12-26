"""The linked source receipt must reflect the same registered click and snapshot."""

import hashlib
import io
import json
import zipfile
from types import SimpleNamespace

import pair_origin as origin
import pytest


class Example:
    def __init__(self, replacements):
        self.replacements = replacements

    def export(self, maps, query):
        assert set(maps) == {"A", "B"}
        out = io.BytesIO()
        doc = {**origin.STUDY, **query, **self.replacements}
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("query.json", json.dumps(doc))
        return out.getvalue()


def test_external_metadata_and_field_are_not_interchangeable(tmp_path, monkeypatch):
    sel = SimpleNamespace(maps={"A": None, "B": None}, field="A", uv=(768, 2816), zyx=(10.0, 20.0, 30.0))
    meta = dict(field=sel.field, uv=list(sel.uv), zyx=list(sel.zyx))
    path = tmp_path / ".zattrs"
    path.write_bytes(b"simulation")
    with pytest.raises(ValueError, match="metadata"):
        origin.confirmed_origin(Example({}), sel, meta, tmp_path)
    monkeypatch.setitem(origin.TOKENS, "attributes_sha256", hashlib.sha256(b"simulation").hexdigest())
    record = origin.confirmed_origin(Example({}), sel, meta, tmp_path)
    assert record["snapshot_sha256"] == origin.STUDY["snapshot_sha256"]
    assert record["layer"] == "tokens_unit" and record["dimensions"] == 480
    for key, value in (
        ("field", "B"),
        ("uv", [768, 1408]),
        ("zyx", [30, 20, 10]),
        ("snapshot_sha256", "1" * 64),
        ("input", "unapproved"),
        ("level", 1),
        ("center_zyx", [4, 4, 4]),
        ("credit", None),
    ):
        with pytest.raises(ValueError, match="source"):
            origin.confirmed_origin(Example({key: value}), sel, meta, tmp_path)
