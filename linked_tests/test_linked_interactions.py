"""Synthetic input through Matplotlib's real callback registry, with no desktop."""

from collections import Counter
from hashlib import sha256

import numpy as np
import pytest
from geometry import Mesh
from linked_viewer import LinkedViewer
from pair_export import load_pair
from viewer_data import SyntheticStore, View, from_mesh
from viewer_pair_data import Pair
from viewer_pair_demo import pair

pytest.importorskip("matplotlib")
from matplotlib.backend_bases import KeyEvent, MouseButton, MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg


@pytest.fixture(scope="module")
def fields():
    return pair()


@pytest.fixture
def calls(monkeypatch):
    counts = Counter()
    project = View.project

    def count(self, prototype):
        counts[self.u0] += 1
        return project(self, prototype)

    monkeypatch.setattr(View, "project", count)
    return counts


@pytest.fixture
def ui(fields, calls, tmp_path):
    view = LinkedViewer(Pair(dict(fields)), output_dir=tmp_path)
    assert isinstance(view.fig.canvas, FigureCanvasAgg)
    assert (view.source, view.visible, view.query) == ("A", "A", (280, 600))
    assert calls == {40: 1, 640: 1}
    return view


def _key(ui, key):
    for kind in ("key_press_event", "key_release_event"):
        ev = KeyEvent(kind, ui.fig.canvas, key=key)
        ev.canvas.callbacks.process(kind, ev)


def _mouse(ui, kind, xy, **kw):
    ev = MouseEvent(kind, ui.fig.canvas, *map(round, xy), **kw)
    ev.canvas.callbacks.process(kind, ev)
    return ev


def _hover(ui, uv):
    xy = ui.ax.transData.transform(uv)
    assert _mouse(ui, "motion_notify_event", xy).inaxes is ui.ax
    assert ui.cursor == uv
    return xy


def _click(ui, target):
    if isinstance(target, str):
        ax = ui.buttons[target]
        xy = ax.transAxes.transform((0.5, 0.5))
        assert _mouse(ui, "motion_notify_event", xy).inaxes is ax
    else:
        xy = _hover(ui, target)
    for kind in ("button_press_event", "button_release_event"):
        _mouse(ui, kind, xy, button=MouseButton.LEFT)


def _selection(ui):
    return (
        ui.source,
        ui.query,
        ui.prototype.tobytes(),
        {k: v.tobytes() for k, v in ui.pair.last.maps.items()},
    )


def _fit(ui, field):
    h, w = field.shape
    expected = (field.u0 - 0.5, field.u0 + w - 0.5, field.v0 + h - 0.5, field.v0 - 0.5)
    assert ui.grid.extent == expected
    np.testing.assert_allclose((*ui.ax.get_xlim(), *ui.ax.get_ylim()), expected)
    np.testing.assert_array_equal(ui.scores, ui.pair.last.maps[ui.visible])


def test_inspect_other_map_and_ignore_stale_enter(ui, fields, calls):
    original = _selection(ui)
    _hover(ui, (281, 601))
    _key(ui, "b")
    assert (ui.visible, ui.cursor) == ("B", None)
    _key(ui, "enter")
    _fit(ui, fields["B"])
    _hover(ui, (780, 200))
    assert ui.scores[140, 140] > 0.999
    _hover(ui, (840, 200))
    assert abs(ui.scores[140, 200]) < 0.05
    _click(ui, "A")
    _key(ui, "enter")
    assert (ui.visible, ui.cursor) == ("A", None)
    _fit(ui, fields["A"])
    assert _selection(ui) == original
    assert calls == {40: 1, 640: 1}


def _readouts(ui, fields, source, query, visible, cursor):
    _hover(ui, cursor)
    text = {" ".join(t.get_text().split()) for t in ui.chrome.texts if t.get_visible()}
    assert {f"QUERY / {source}", f"CURSOR / {visible}"} <= text
    assert ui.buttons["center"].texts[0].get_text() == f"Return to {source}"
    for name, (u, v) in ((source, query), (visible, cursor)):
        field = fields[name]
        col, row = u - field.u0, v - field.v0
        xyz = " ".join(f"{x:.2f}" for x in field.zyx[row, col])
        assert {str(u), str(v), f"Local {col}, {row}", xyz} <= text
    (score,) = (t for t in text if t.startswith("+") and t not in ("+0.5", "+1"))
    field = fields[visible]
    assert np.float32(score) == ui.scores[cursor[1] - field.v0, cursor[0] - field.u0]


def test_cross_field_readout_and_rendered_contrast(ui, fields):
    _key(ui, "b")
    frame = np.asarray(ui.fig.canvas.buffer_rgba()).copy()

    def rgb(uv):
        x, y = np.rint(ui.ax.transData.transform(uv)).astype(int)
        return frame[-1 - y, x, :3].astype(int)

    # A repeated form, a weak reference match and the two mask states.
    high, low = rgb((780, 200)), rgb((840, 200))
    assert high[0] > high[1] + 60 and low.min() > 180
    assert rgb((801, 114)).min() > rgb((844, 264)).max()
    _readouts(ui, fields, "A", (280, 600), "B", (780, 200))
    assert not np.array_equal(frame, ui.fig.canvas.buffer_rgba())
    _click(ui, (840, 200))
    _key(ui, "a")
    _readouts(ui, fields, "B", (840, 200), "A", (280, 600))


def test_pick_b_then_keyboard_pick_a(ui, fields, calls):
    _click(ui, "B")
    _click(ui, (840, 200))
    assert (ui.source, ui.visible, ui.query) == ("B", "B", (840, 200))
    np.testing.assert_array_equal(ui.prototype, fields["B"].prototype(200, 140))
    assert ui.scores[140, 200] == pytest.approx(1, abs=2e-5)
    assert calls == {40: 2, 640: 2}
    _key(ui, "a")
    assert (ui.source, ui.query) == ("B", (840, 200))
    assert abs(ui.scores[160, 240]) < 0.05
    _key(ui, "right")
    _key(ui, "down")
    assert ui.cursor == (281, 601)
    _key(ui, "enter")
    assert (ui.source, ui.query) == ("A", (281, 601))
    np.testing.assert_array_equal(ui.prototype, fields["A"].prototype(241, 161))
    _key(ui, "enter")
    assert calls == {40: 3, 640: 3}


def test_missing_geometry_and_missing_feature_are_not_queries(ui, fields, calls):
    original = _selection(ui)
    _key(ui, "tab")
    for col, row, supported in ((161, 54, True), (204, 204, False)):
        assert fields["B"].support[row, col] == supported
        assert not fields["B"].valid[row, col]
        _click(ui, (640 + col, 60 + row))
        assert np.isnan(ui.scores[row, col])
        assert _selection(ui) == original
        _key(ui, "enter")
        assert _selection(ui) == original
    _key(ui, "escape")
    _key(ui, "enter")
    assert ui.cursor is None
    assert calls == {40: 1, 640: 1}


def test_blank_destination_does_not_erase_source(fields, calls, tmp_path):
    mesh = Mesh("synthetic-pair", np.full((39, 53, 3), np.nan), np.zeros((39, 53), bool))
    blank = from_mesh(
        mesh,
        SyntheticStore(),
        u0=640,
        v0=60,
        width=400,
        height=280,
        synthetic=True,
        label=fields["B"].label,
    )
    ui = LinkedViewer(Pair({"A": fields["A"], "B": blank}), output_dir=tmp_path)
    original, initial = _selection(ui), calls.copy()
    _key(ui, "b")
    assert ui.visible == "B" and np.isnan(ui.scores).all()
    _click(ui, (840, 200))
    _key(ui, "enter")
    assert _selection(ui) == original
    _key(ui, "c")
    assert (ui.visible, ui.cursor) == ("A", None)
    assert _selection(ui) == original and calls == initial


def test_switch_cancels_mouse_down_and_resets_viewport(ui, fields, calls):
    original = _selection(ui)
    xy = _hover(ui, (280, 600))
    _mouse(ui, "button_press_event", xy, button=MouseButton.LEFT)
    _key(ui, "tab")
    _mouse(ui, "button_release_event", xy, button=MouseButton.LEFT)
    assert ui.visible == "B" and _selection(ui) == original
    _fit(ui, fields["B"])
    xy = _hover(ui, (820, 200))
    _mouse(ui, "scroll_event", xy, button="up", step=1)
    before = ui.ax.get_xlim()
    assert np.ptp(before) < fields["B"].shape[1]
    end = xy + [48, 12]
    _mouse(ui, "button_press_event", xy, button=MouseButton.LEFT)
    _mouse(ui, "motion_notify_event", end, buttons={MouseButton.LEFT})
    _mouse(ui, "button_release_event", end, button=MouseButton.LEFT)
    assert ui.ax.get_xlim()[0] < before[0]
    _key(ui, "tab")
    _fit(ui, fields["A"])
    _click(ui, "B")
    _fit(ui, fields["B"])
    _click(ui, "center")
    assert ui.visible == "A" and ui.cursor is None
    np.testing.assert_allclose((np.mean(ui.ax.get_xlim()), np.mean(ui.ax.get_ylim())), ui.query)
    assert _selection(ui) == original
    assert calls == {40: 1, 640: 1}


def test_second_projection_failure_cannot_commit_half_a_pair(ui, monkeypatch):
    original = _selection(ui)
    _key(ui, "b")
    attempts = []
    project = View.project

    def fail_second(self, prototype):
        attempts.append(self.u0)
        if len(attempts) == 2:
            raise RuntimeError("injected projection failure")
        return project(self, prototype)

    monkeypatch.setattr(View, "project", fail_second)
    _click(ui, (840, 200))
    assert sorted(attempts) == [40, 640]
    assert _selection(ui) == original
    np.testing.assert_array_equal(ui.scores, ui.pair.last.maps["B"])
    _key(ui, "a")
    np.testing.assert_array_equal(ui.scores, ui.pair.last.maps["A"])


def _check_saved(ui, path, source, visible, uv, rc):
    maps, masks, support, meta = load_pair(
        path,
        expected_source=source,
        expected_visible=visible,
        expected_query=uv,
        expected_fingerprint=ui.last_fingerprint,
    )
    assert meta["synthetic"] and meta["target"] == ("A" if source == "B" else "B")
    assert meta["query_rc"] == rc
    np.testing.assert_array_equal(meta["query_zyx"], ui.pair.fields[source].zyx[tuple(rc)])
    assert meta["prototype_sha256"] == ui.pair.last.prototype_sha256
    for key, field in ui.pair.fields.items():
        proof = meta["fields"][key]
        assert proof["origin_uv"] == [field.u0, field.v0]
        assert proof["field_sha256"] == field.source_sha256
        np.testing.assert_array_equal(maps[key], ui.pair.last.maps[key])
        np.testing.assert_array_equal(masks[key], field.valid)
        np.testing.assert_array_equal(support[key], field.support)


def test_export_from_opposite_pane_is_paired_and_never_overwrites(ui, tmp_path, calls):
    _key(ui, "b")
    _hover(ui, (780, 200))
    _key(ui, "s")
    (first,) = tmp_path.glob("*.npz")
    _check_saved(ui, first, "A", "B", (280, 600), [160, 240])
    old = {p: sha256(p.read_bytes()).digest() for p in tmp_path.iterdir()}
    _click(ui, "save")
    (second,) = set(tmp_path.glob("*.npz")) - {first}
    _check_saved(ui, second, "A", "B", (280, 600), [160, 240])
    assert calls == {40: 1, 640: 1}
    _click(ui, (840, 200))
    _key(ui, "a")
    _click(ui, "save")
    (third,) = set(tmp_path.glob("*.npz")) - {first, second}
    _check_saved(ui, third, "B", "A", (840, 200), [140, 200])
    assert set(tmp_path.iterdir()) == {
        p.with_suffix(s) for p in (first, second, third) for s in (".npz", ".json")
    }
    assert all(sha256(p.read_bytes()).digest() == digest for p, digest in old.items())
    assert calls == {40: 2, 640: 2}
