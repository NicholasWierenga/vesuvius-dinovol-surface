"""Headless event-count checks. No timing, feature files or native code."""

from collections import Counter

import numpy as np
import pytest

pytest.importorskip("matplotlib", reason="optional viewer dependency")

from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from viewer import Viewer


class TinyField:
    """Two orthogonal axes and their negatives, embedded in 480 dimensions."""

    shape = (3, 5)
    u0, v0, step = 37, 211, 8
    default_uv = (2, 1)
    label = "Counting fixture"
    synthetic = True
    source_sha256 = "1" * 64

    def __init__(self):
        i, j = np.indices(self.shape)
        self.zyx = np.stack((i + 4, j + 8, 2 * i + j + 1), axis=-1).astype(np.float64)
        self.support = np.ones(self.shape, dtype=bool)
        self.support[0, 0] = False
        self.zyx[~self.support] = np.nan
        self.valid = self.support.copy()
        self.valid[1, 0] = False
        self.calls = []
        self.axes = np.zeros((4, 480), dtype=np.float32)
        self.axes[0, 0], self.axes[1, 0] = 1, -1
        self.axes[2, 1], self.axes[3, 1] = 1, -1
        self.index = (i * self.shape[1] + j) % 4
        for a in self.borrowed():
            a.setflags(write=False)

    def uv(self, j, i):
        return self.u0 + self.step * j, self.v0 + self.step * i

    def borrowed(self):
        return self.zyx, self.support, self.valid, self.axes, self.index

    def snapshot(self):
        return [(id(a), a.dtype, a.shape, a.flags.writeable, a.tobytes()) for a in self.borrowed()]

    def prototype(self, j, i):
        assert 0 <= i < self.shape[0] and 0 <= j < self.shape[1] and self.valid[i, j]
        self.calls.append(("prototype", j, i))
        return self.axes[self.index[i, j]]

    def project(self, p):
        self.calls.append(("project",))
        values = (self.axes @ p)[self.index]
        values[~self.valid] = np.nan
        values.setflags(write=False)
        return values


def emit(view, kind, uv):
    x, y = view.ax.transData.transform(uv)
    event = MouseEvent(kind, view.fig.canvas, x, y, button=1 if kind.startswith("button_") else None)
    assert event.inaxes is view.ax
    view.fig.canvas.callbacks.process(kind, event)


def click(view, uv):
    emit(view, "button_press_event", uv)
    emit(view, "button_release_event", uv)


def count_call(monkeypatch, obj, name, counts):
    method = getattr(obj, name)

    def spy(*args, **kwargs):
        counts[name] += 1
        return method(*args, **kwargs)

    monkeypatch.setattr(obj, name, spy)


@pytest.fixture
def scene(tmp_path):
    data = TinyField()
    snapshot = data.snapshot()
    fig = Figure(figsize=(11, 7), dpi=90)
    FigureCanvasAgg(fig)
    view = Viewer(data, output_dir=tmp_path, figure=fig)
    fig.canvas.draw()
    assert view.fig is fig
    assert view.cursor is None
    assert view.query == data.uv(*data.default_uv)
    assert data.calls == [("prototype", 2, 1), ("project",)]
    yield data, view
    assert data.snapshot() == snapshot
    assert not list(tmp_path.iterdir())


def test_hover_reuses_maps_and_blits_without_full_redraw(scene, monkeypatch):
    data, view = scene
    original = view.scores
    proto = view.prototype
    assert original.dtype == np.float32 and original.shape == data.shape
    assert np.array_equal(np.isfinite(original), data.valid)
    assert original[1, 2] == 1 and original[2, 4] == -1 and original[0, 1] == 0
    values = (original.tobytes(), proto.tobytes())
    counts = Counter()
    for op in ("draw", "draw_idle", "blit"):
        count_call(monkeypatch, view.fig.canvas, op, counts)
    for image in view.ax.images:
        count_call(monkeypatch, image, "set_data", counts)
        count_call(monkeypatch, image, "set_array", counts)
    before = tuple(id(a) for a in view.ax.images)
    assert len(before) == 1
    count_call(monkeypatch, view, "_pixels", counts)
    for j, i in ((4, 2), (2, 1), (0, 0), (0, 1), (3, 0), (1, 2)):
        uv = data.uv(j, i)
        emit(view, "motion_notify_event", uv)
        first = counts.copy()
        for _ in range(5):
            emit(view, "motion_notify_event", uv)
        assert counts == first
    assert view.cursor == data.uv(1, 2)
    assert view.query == data.uv(*data.default_uv)
    assert data.calls == [("prototype", 2, 1), ("project",)]
    assert view.scores is original and view.prototype is proto
    assert values == (view.scores.tobytes(), view.prototype.tobytes())
    assert tuple(id(a) for a in view.ax.images) == before
    assert counts["draw"] == counts["draw_idle"] == 0
    assert counts["set_data"] == counts["set_array"] == 0
    assert counts["_pixels"] == 0 and counts["blit"] == 6


def test_missing_or_repeated_click_then_one_new_projection(scene, monkeypatch):
    data, view = scene
    counts = Counter()
    count_call(monkeypatch, view.fig.canvas, "draw", counts)
    count_call(monkeypatch, view, "_pixels", counts)
    for j, i in ((0, 1), (0, 0), data.default_uv):
        click(view, data.uv(j, i))
        assert data.calls == [("prototype", 2, 1), ("project",)]
        assert view.query == data.uv(*data.default_uv)
        assert counts["draw"] == counts["_pixels"] == 0
    click(view, data.uv(4, 2))
    assert counts["draw"] == counts["_pixels"] == 1
    assert data.calls == [("prototype", 2, 1), ("project",), ("prototype", 4, 2), ("project",)]
    assert view.query == data.uv(4, 2)
    assert view.scores[2, 4] == 1 and view.scores[1, 2] == -1
    assert np.array_equal(np.isfinite(view.scores), data.valid)
