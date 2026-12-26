"""File-free sanity checks for the viewer's public mesh adapter."""

import numpy as np
import pytest
from viewer_data import from_mesh


class OneRead:
    """Fail on a second sample or gather, including during later projections."""

    def __init__(self, empty):
        i, j = np.indices((3, 5))
        self.points = np.stack((i * 0 + 8, i + 10, j + 11), axis=-1) * 8.0 + 3.5
        self.mask = np.full(i.shape, not empty)
        self.mask[0, 0] = False
        self.points[~self.mask] = np.nan
        self.samples = self.reads = 0
        self.payload = ()

    def sample(self, v, u, h, w):
        assert (v, u, h, w) == (211, 37, 3, 5) and not self.samples
        self.samples += 1
        return self.points, self.mask

    def gather(self, vertices):
        assert not self.reads and len(vertices) == 14
        self.reads += 1
        q = np.zeros((len(vertices), 480), dtype=np.int8)
        q[:, 0] = np.where(vertices[:, 2] % 2, -1, 1)
        s = np.full(len(vertices), 0.125, dtype=np.float16)
        s[(vertices[:, 1] == 11) & (vertices[:, 2] == 11)] = 0
        q.flags.writeable = s.flags.writeable = False
        self.payload = q, s
        return self.payload


def snapshot(arrays):
    return [(a.dtype, a.shape, a.flags.writeable, a.tobytes()) for a in arrays]


@pytest.mark.parametrize("empty", [False, True])
def test_single_read_reuse_and_no_borrowed_input_changes(empty):
    fixture = OneRead(empty)
    original = snapshot((fixture.points, fixture.mask))
    view = from_mesh(fixture, fixture, u0=37, v0=211, width=5, height=3, synthetic=True)
    assert fixture.samples == 1 and fixture.reads == int(not empty)
    assert view.shape == (3, 5)
    assert all(not a.flags.writeable for a in (view.support, view.valid, view.zyx))
    seal = view.source_sha256, view.memory_bytes, snapshot(fixture.payload)
    for u, v in ((0, 0), (0, 1), (-1, 1), (5, 1), (4, 3)):
        with pytest.raises(ValueError):
            view.score(u, v)
    if empty:
        assert view.default_uv is None and not view.valid.any()
    else:
        assert view.default_uv == (2, 1)
        assert view.support.sum() == 14 and view.valid.sum() == 13
        for u, v in ((2, 1), (3, 0), (4, 2), (2, 1)):
            scores = view.score(u, v)
            assert scores.dtype == np.float32 and scores.shape == (3, 5)
            assert np.array_equal(np.isfinite(scores), view.valid)
            assert scores[v, u] == pytest.approx(1.0, abs=2e-5)
            assert scores[v, u - 1] == pytest.approx(-1.0, abs=2e-5)
    assert fixture.samples == 1 and fixture.reads == int(not empty)
    assert snapshot((fixture.points, fixture.mask)) == original
    assert (view.source_sha256, view.memory_bytes, snapshot(fixture.payload)) == seal
