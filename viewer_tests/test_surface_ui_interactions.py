"""Exercise Matplotlib's actual callback registry on synthetic data, without a desktop."""

import numpy as np
import pytest

pytest.importorskip("matplotlib", reason="optional viewer dependency")

from matplotlib.backend_bases import KeyEvent, MouseButton, MouseEvent, ResizeEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from score_export import load_scores, prototype_digest
from viewer import Viewer
from viewer_data import starter


class OffsetSurface:
    """Irregular origins and rectangular axes expose rounding and UV swaps."""

    label = "synthetic"
    synthetic = True
    source_sha256 = "a" * 64
    u0, v0, step = 253, 811, 8
    shape = (23, 41)
    vertex_count = 943
    default_uv = (27, 7)

    def __init__(self):
        j, i = np.indices(self.shape)
        self.support = np.ones(self.shape, dtype=bool)
        self.support[5:8, 4:9] = False
        self.valid = self.support.copy()
        self.valid[14:18, 24:29] = False
        self.zyx = np.stack([100 + 3 * j, 200 + 2 * i, 400 + i + j], axis=-1).astype(float)
        self.zyx[~self.support] = np.nan
        self.calls = []
        self.projections = 0
        self.nodes = np.stack([np.cos(i / 7), np.sin(i / 7), np.cos(j / 4), np.sin(j / 4)], axis=-1)
        self.nodes = (self.nodes / np.sqrt(2)).astype(np.float32)

    def prototype(self, i, j):
        if not (0 <= i < self.shape[1] and 0 <= j < self.shape[0] and self.valid[j, i]):
            raise ValueError("unsupported synthetic query")
        self.calls.append((i, j))
        result = np.zeros(480, dtype=np.float32)
        result[:4] = self.nodes[j, i]
        return result

    def project(self, prototype):
        self.projections += 1
        result = np.clip(self.nodes @ prototype[:4], -1, 1)
        result[~self.valid] = np.nan
        return result


def absolute(data, i, j):
    return data.u0 + i * data.step, data.v0 + j * data.step


def build(data, output, width=11, height=7, dpi=100):
    fig = Figure(figsize=(width, height), dpi=dpi)
    FigureCanvasAgg(fig)
    view = Viewer(data, output_dir=output, figure=fig)
    assert view.fig is fig and isinstance(view.fig.canvas, FigureCanvasAgg)
    view.fig.canvas.draw()
    return view


def dispatch(view, name, xy, **kwargs):
    canvas = view.fig.canvas
    x, y = (round(p) for p in xy)
    event = MouseEvent(name, canvas, x, y, **kwargs)
    canvas.callbacks.process(name, event)
    return event


def position(view, uv):
    return view.ax.transData.transform(uv)


def click_at(view, xy):
    dispatch(view, "button_press_event", xy, button=MouseButton.LEFT)
    dispatch(view, "button_release_event", xy, button=MouseButton.LEFT)


def click(view, uv):
    click_at(view, position(view, uv))


def hover(view, uv):
    event = dispatch(view, "motion_notify_event", position(view, uv))
    assert event.inaxes is view.ax


def key(view, value):
    x, y = view.ax.transAxes.transform((0.5, 0.5))
    for name in ("key_press_event", "key_release_event"):
        event = KeyEvent(name, view.fig.canvas, key=value, x=x, y=y)
        view.fig.canvas.callbacks.process(event.name, event)


def button(view, name):
    axes = view.buttons[name]
    xy = axes.transAxes.transform((0.5, 0.5))
    event = dispatch(view, "motion_notify_event", xy)
    assert event.inaxes is axes, f"{name} button covered by another axes"
    click_at(view, xy)


def limits(view):
    return np.array([view.ax.get_xlim(), view.ax.get_ylim()])


def spans(view):
    box = limits(view)
    return abs(box[:, 1] - box[:, 0])


def image_crop(view):
    view.fig.canvas.draw()
    rgba = np.asarray(view.fig.canvas.buffer_rgba())
    x0, y0, x1, y1 = np.rint(view.ax.bbox.extents).astype(int)
    h, w = rgba.shape[:2]
    assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
    return rgba[h - y1 : h - y0, x0:x1, :3].copy()


def assert_pick(view, data, i, j):
    assert tuple(view.query) == absolute(data, i, j)
    assert view.scores.shape == data.shape and view.scores.dtype == np.float32
    assert view.prototype.shape == (480,) and view.prototype.dtype == np.float32
    assert view.scores[j, i] == pytest.approx(1, abs=2e-5)
    np.testing.assert_array_equal(np.isfinite(view.scores), data.valid)
    assert np.isnan(view.scores[~data.valid]).all()


def test_pick_updates_render_once_and_motion_does_not(tmp_path):
    data = OffsetSurface()
    view = build(data, tmp_path)
    assert_pick(view, data, *data.default_uv)
    assert view.cursor is None
    assert data.calls == [data.default_uv] and data.projections == 1
    first = image_crop(view)
    point = absolute(data, 14, 19)
    hover(view, point)
    assert tuple(view.cursor) == point
    assert_pick(view, data, *data.default_uv)
    assert data.projections == 1
    click(view, point)
    assert_pick(view, data, 14, 19)
    np.testing.assert_array_equal(view.prototype[:4], data.nodes[19, 14])
    assert data.calls == [data.default_uv, (14, 19)] and data.projections == 2
    second = image_crop(view)
    assert first.shape == second.shape
    delta = np.max(np.abs(first.astype(np.int16) - second), axis=2)
    assert np.mean(delta > 20) > 0.05, "the displayed map did not change with the query"
    assert not list(tmp_path.iterdir())


def test_invalid_geometry_invalid_feature_and_outside_preserve_query(tmp_path):
    data = OffsetSurface()
    view = build(data, tmp_path)
    scores, proto = view.scores.copy(), view.prototype.copy()
    for i, j in ((6, 6), (26, 16)):
        point = absolute(data, i, j)
        hover(view, point)
        key(view, "enter")
        click(view, point)
        assert_pick(view, data, *data.default_uv)
        np.testing.assert_array_equal(view.scores, scores)
        np.testing.assert_array_equal(view.prototype, proto)
        assert data.projections == 1
    click_at(view, (-20, -20))
    assert_pick(view, data, *data.default_uv)
    assert data.projections == 1


def test_canvas_distinguishes_invalidity_and_picks_after_resize(tmp_path):
    data = OffsetSurface()
    view = build(data, tmp_path)
    canvas = view.fig.canvas

    def colors():
        pixels = np.asarray(canvas.buffer_rgba())
        samples = []
        for i, j in ((6, 6), (26, 16), (14, 10)):
            x, y = np.rint(position(view, absolute(data, i, j))).astype(int)
            samples.append(tuple(pixels[-1 - y, x, :3]))
        return samples

    initial = colors()
    assert len(set(initial)) == 3
    view.fig.set_size_inches(8, 5.4)
    canvas.callbacks.process("resize_event", ResizeEvent("resize_event", canvas))
    canvas.draw()
    assert colors() == initial
    u, v = absolute(data, 13, 10)
    click(view, (u + 0.62 * data.step, v + 0.38 * data.step))
    assert_pick(view, data, 14, 10)
    assert colors()[:2] == initial[:2]
    button(view, "in")
    assert np.all(spans(view) < np.array(data.shape[::-1]) * data.step)


def test_projection_failure_preserves_previous_result(tmp_path, monkeypatch):
    data = OffsetSurface()
    view = build(data, tmp_path)
    saved = view.scores.copy(), view.prototype.copy()

    def fail(_):
        raise RuntimeError("synthetic projection failure")

    with monkeypatch.context() as patch:
        patch.setattr(data, "project", fail)
        click(view, absolute(data, 10, 17))
    assert_pick(view, data, *data.default_uv)
    np.testing.assert_array_equal(view.scores, saved[0])
    np.testing.assert_array_equal(view.prototype, saved[1])
    click(view, absolute(data, 10, 17))
    assert_pick(view, data, 10, 17)


def test_stride_edges_and_keyboard(tmp_path):
    data = OffsetSurface()
    view = build(data, tmp_path)
    expected = np.array(
        [
            [data.u0, data.u0 + data.step * (data.shape[1] - 1)],
            [data.v0 + data.step * (data.shape[0] - 1), data.v0],
        ]
    )
    expected += np.array([[-1, 1], [1, -1]]) * (data.step // 2)
    np.testing.assert_allclose(limits(view), expected)
    for i, j in ((0, 0), (40, 0), (0, 22), (40, 22)):
        click(view, absolute(data, i, j))
        assert_pick(view, data, i, j)
    marker = absolute(data, 13, 10)
    hover(view, marker)
    for arrow, i, j in (("right", 14, 10), ("down", 14, 11), ("left", 13, 11), ("up", 13, 10)):
        key(view, arrow)
        assert tuple(view.cursor) == absolute(data, i, j)
    assert data.projections == 5
    key(view, "enter")
    assert_pick(view, data, 13, 10)
    assert data.projections == 6
    key(view, "escape")
    assert view.cursor is None
    assert_pick(view, data, 13, 10)


def test_drag_wheel_key_and_toolbar_navigation(tmp_path):
    data = OffsetSurface()
    view = build(data, tmp_path)
    fitted = limits(view)
    full = spans(view)
    assert fitted[0, 0] < fitted[0, 1] and fitted[1, 0] > fitted[1, 1]
    mid = view.ax.transAxes.transform((0.5, 0.5))
    dispatch(view, "scroll_event", mid, step=1, button="up")
    zoom = spans(view)
    assert np.all(zoom < full)
    dispatch(view, "scroll_event", mid, step=-1, button="down")
    assert np.all(spans(view) > zoom)
    key(view, "+")
    key(view, "+")
    old = limits(view)
    start = view.ax.transAxes.transform((0.48, 0.46))
    stop = view.ax.transAxes.transform((0.56, 0.54))
    dispatch(view, "button_press_event", start, button=MouseButton.LEFT)
    dispatch(view, "motion_notify_event", stop, buttons={MouseButton.LEFT})
    dispatch(view, "button_release_event", stop, button=MouseButton.LEFT)
    assert not np.allclose(limits(view), old)
    np.testing.assert_allclose(spans(view), abs(old[:, 1] - old[:, 0]), rtol=0.01)
    assert data.projections == 1
    prior = spans(view)
    key(view, "c")
    assert np.all(np.abs(limits(view).mean(axis=1) - view.query) <= spans(view) / 2)
    key(view, "-")
    assert np.all(spans(view) > prior)
    key(view, "f")
    np.testing.assert_allclose(limits(view), fitted)
    button(view, "in")
    zoom = spans(view)
    assert np.all(zoom < full)
    button(view, "out")
    assert np.all(spans(view) > zoom)
    button(view, "in")
    button(view, "in")
    button(view, "center")
    center = limits(view).mean(axis=1)
    assert np.all(np.abs(center - view.query) <= spans(view) / 2)
    button(view, "fit")
    np.testing.assert_allclose(limits(view), fitted)
    assert data.calls == [data.default_uv] and data.projections == 1


def check_archive(path, view, data):
    assert path.with_suffix(".json").is_file()
    scores, mask, support, meta = load_scores(
        path, expected_fingerprint=view.last_fingerprint, expected_query=view.query
    )
    assert view.last_fingerprint[:12] in view._message.get_text()
    np.testing.assert_array_equal(scores, view.scores)
    np.testing.assert_array_equal(mask, data.valid)
    np.testing.assert_array_equal(support, data.support)
    assert meta["mesh"] == "synthetic" and meta["engine"] == "synthetic"
    assert meta["source_sha256"] == data.source_sha256
    assert meta["prototype_sha256"] == prototype_digest(view.prototype)
    assert meta["query_uv"] == list(view.query)
    assert meta["origin_uv"] == [data.u0, data.v0] and meta["step"] == data.step
    j, i = meta["query_rc"]
    assert absolute(data, i, j) == tuple(view.query)
    np.testing.assert_allclose(meta["query_zyx"], data.zyx[j, i])


def test_nonunit_stride_invalid_pick_cannot_contaminate_saved_map(tmp_path):
    data = OffsetSurface()
    view = build(data, tmp_path)
    click(view, absolute(data, 9, 17))
    click(view, absolute(data, 26, 16))
    key(view, "s")
    assert_pick(view, data, 9, 17)
    (file,) = tmp_path.glob("*.npz")
    check_archive(file, view, data)


def test_starter_click_and_save_an_independent_archive(tmp_path):
    data = starter()
    view = build(data, tmp_path)
    assert_pick(view, data, *data.default_uv)
    valid = np.argwhere(data.valid)
    j, i = valid[len(valid) // 3]
    click(view, absolute(data, int(i), int(j)))
    assert_pick(view, data, i, j)
    button(view, "save")
    (first,) = tmp_path.glob("*.npz")
    check_archive(first, view, data)
    untouched = first.read_bytes()
    first_receipt = first.with_suffix(".json").read_bytes()
    click(view, absolute(data, *data.default_uv))
    assert_pick(view, data, *data.default_uv)
    key(view, "s")
    (second,) = set(tmp_path.glob("*.npz")) - {first}
    check_archive(second, view, data)
    repeated = second.read_bytes()
    repeated_receipt = second.with_suffix(".json").read_bytes()
    key(view, "s")
    (third,) = set(tmp_path.glob("*.npz")) - {first, second}
    check_archive(third, view, data)
    assert len(list(tmp_path.iterdir())) == 6
    assert second.read_bytes() == repeated
    assert second.with_suffix(".json").read_bytes() == repeated_receipt
    assert first.read_bytes() == untouched
    assert first.with_suffix(".json").read_bytes() == first_receipt


def test_starter_empty_ignores_picks_and_saving(tmp_path):
    data = starter(empty=True)
    view = build(data, tmp_path)
    middle = absolute(data, data.shape[1] // 2, data.shape[0] // 2)
    hover(view, middle)
    click(view, middle)
    for command in ("right", "enter", "c", "s", "escape"):
        key(view, command)
    button(view, "save")
    assert not data.valid.any()
    assert view.query is None and view.prototype is None
    assert view.scores is None or np.isnan(view.scores).all()
    assert not list(tmp_path.iterdir())


def test_toolbar_mouse_departure_and_hidden_cursor_do_not_change_query(tmp_path):
    class StridedA(OffsetSurface):
        u0, v0, step = 256, 2304, 8
        shape = (128, 128)
        default_uv = (67, 58)

    data = StridedA()
    view = build(data, tmp_path)
    reference = view.query
    assert reference == (792, 2768)
    hover(view, (1200, 2344))
    assert view.cursor and view.cursor != reference
    button(view, "center")
    assert view.cursor is None
    key(view, "enter")
    assert view.query == reference and data.projections == 1
    key(view, "f")
    hover(view, (1200, 2344))
    key(view, "c")
    assert view.cursor is None
    key(view, "enter")
    assert view.query == reference and data.projections == 1
    key(view, "f")
    hover(view, absolute(data, 2, 1))
    dispatch(view, "motion_notify_event", (5, 5))
    key(view, "enter")
    assert view.cursor is None and view.query == reference
    assert data.projections == 1


def test_valid_reselection_clears_missing_status(tmp_path):
    data = OffsetSurface()
    view = build(data, tmp_path)
    click(view, absolute(data, 5, 6))
    assert view._alert
    click(view, view.query)
    assert not view._alert and data.projections == 1
