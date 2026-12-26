"""Purely generated data through actual Matplotlib callbacks, without an interactive window."""

import pytest
import numpy as np

pytest.importorskip("matplotlib")
from matplotlib.backend_bases import KeyEvent
from viewer_pair_demo import pair
from viewer_pair_data import Pair
from browse_hits import CandidateViewer
from distinct import support, shortlist


def press(view, key):
    event = KeyEvent("key_press_event", view.canvas, key=key)
    view.canvas.callbacks.process("key_press_event", event)


@pytest.fixture(scope="module")
def fields():
    return pair()


@pytest.mark.parametrize("spaced", [False, True])
def test_visit_without_query(fields, tmp_path, monkeypatch, spaced):
    viewer = CandidateViewer(Pair(dict(fields)), k=5, spaced=spaced, output_dir=tmp_path)
    anchor = viewer.selection
    with monkeypatch.context() as m:

        def fail(*_args, **_kw):
            raise AssertionError("navigation changed the query")

        m.setattr(viewer.pair, "select", fail)
        press(viewer, "b")
        hits = viewer.candidates()
        assert len(hits) == 5 and hits[0][0] == (780, 200)
        used = set(support(anchor.zyx)) - {-1}
        centers = [np.array(anchor.zyx)]
        for i, (uv, score, rank) in enumerate(hits):
            press(viewer, "n")
            assert viewer.cursor == uv and viewer._visible(uv)
            assert f"{i + 1}/5" in viewer._message.get_text()
            x, y = viewer.data.local(*uv)
            assert float(viewer.scores[y, x]) == score
            point = viewer.data.zyx[y, x]
            keys = set(support(point)) - {-1}
            assert keys and keys.isdisjoint(used)
            if spaced:
                assert all(max(abs(q - point)) >= 16 for q in centers)
            centers.append(point)
            used |= keys
            assert anchor is viewer.selection is viewer.pair.last
            assert viewer.query == anchor.uv and viewer.scores is anchor.maps["B"]
        press(viewer, "n")
        assert viewer.cursor == hits[0][0]
        press(viewer, "p")
        assert viewer.cursor == hits[-1][0]
        press(viewer, "a")
        press(viewer, "n")
        assert viewer.cursor == viewer.candidates()[0][0]
        press(viewer, "b")
        press(viewer, "n")
        assert viewer.cursor == hits[0][0]
        press(viewer, "r")
        assert not list(tmp_path.iterdir())
    press(viewer, "enter")
    assert viewer.selection is not anchor and viewer.source == "B" and viewer.query == hits[0][0]
    press(viewer, "n")
    assert viewer.cursor == viewer.candidates()[0][0] and viewer.cursor != hits[0][0]
    assert viewer._at == {"B": 0}


def test_stale_selection(fields, tmp_path):
    viewer = CandidateViewer(Pair(dict(fields)), output_dir=tmp_path)
    viewer.pair.select("B", 780, 200)
    before = viewer.cursor
    with pytest.raises(ValueError, match="current query"):
        viewer.move_candidate(1)
    assert before == viewer.cursor


def test_exact_vs_conservative_at_boundary():
    mask = np.ones((1, 3), bool)
    scores = np.array([[1.0, 0.9, 0.8]], dtype=np.float32)
    zyx = np.array([[[3.5, 3.5, 3.5], [3.5, 3.5, 11.5], [3.5, 3.5, 19.5]]])
    q = zyx[0, 0]
    assert [p for p, _, _ in shortlist(scores, zyx, mask, q, 3)] == [1, 2]
    assert [p for p, _, _ in shortlist(scores, zyx, mask, q, 3, spaced=True)] == [2]


def mouse(view, name, uv, **kwargs):
    from matplotlib.backend_bases import MouseEvent

    screen = view.ax.transData.transform(uv)
    event = MouseEvent(name, view.canvas, *map(round, screen), **kwargs)
    assert event.inaxes is view.ax
    view.canvas.callbacks.process(name, event)


@pytest.mark.parametrize("target", ["A", "B"])
@pytest.mark.parametrize("action", ["wheel", "drag"])
def test_pointer_clears_obsolete_rank(fields, tmp_path, action, target):
    view = CandidateViewer(Pair(dict(fields)), k=5, output_dir=tmp_path)
    anchor = view.selection
    press(view, target.lower())
    press(view, "n")
    uv = view.cursor
    assert "raw rank" in view._message.get_text()
    assert "1/5" in view._message.get_text()
    other = (uv[0] + 4, uv[1])
    if action == "wheel":
        mouse(view, "scroll_event", other, button="up", step=1)
        assert view.cursor != uv and view.cursor is not None
    else:
        mouse(view, "button_press_event", uv, button=1)
        mouse(view, "motion_notify_event", other, button=1)
        assert view.cursor is None
        mouse(view, "button_release_event", other, button=1)
    assert view.selection is anchor
    assert "raw rank" not in view._message.get_text()
    assert "1/5" not in view._message.get_text()
    assert "raw rank" not in view._status
    current = view.cursor
    press(view, "enter")
    if action == "wheel":
        assert view.query == current
        assert view.source == target
    else:
        assert view.selection is anchor
        press(view, "n")
        assert view.cursor == view.candidates()[1][0]
        assert "2/5" in view._message.get_text()


def test_fit_drag_dismisses_rank(fields, tmp_path):
    view = CandidateViewer(Pair(dict(fields)), output_dir=tmp_path)
    press(view, "b")
    press(view, "n")
    press(view, "f")
    uv = view.cursor
    assert view.zoom == 1 and "raw rank" in view._message.get_text()
    mouse(view, "button_press_event", uv, button=1)
    mouse(view, "motion_notify_event", (uv[0] + 15, uv[1]), button=1)
    assert view.cursor is None and "raw rank" not in view._message.get_text()
    mouse(view, "button_release_event", (uv[0] + 15, uv[1]), button=1)
