"""Keep one click pinned while inspecting two disjoint surface fields.

The no-argument mode is entirely synthetic. Both modes reuse the frozen
single-field view for plotting, navigation, hit testing and masked colors.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"

from viewer import ACCENT, BAR, DIM, UVGrid, Viewer


class LinkedViewer(Viewer):
    """One visible destination, one reference and an atomic pair of full maps."""

    def __init__(self, pair, *, output_dir=None, figure=None):
        self.pair = pair
        self.visible = "A" if pair.fields["A"].default_uv is not None else "B"
        self.selection = None
        self._view_buttons = {}
        super().__init__(
            pair.fields[self.visible], output_dir=output_dir, figure=figure, field=self.visible
        )

    @property
    def source(self):
        return None if self.selection is None else self.selection.field

    def _layout(self):
        from matplotlib.patches import FancyBboxPatch

        super()._layout()
        # These are the three captions of the accompanying single-field layout.
        # Keep the other artists, transforms and keyboard navigation unchanged.
        labels = {t.get_text(): t for t in self.chrome.texts}
        if not {"ABSOLUTE UV", "QUERY", "CURSOR"} <= labels.keys():
            raise RuntimeError("Use the matching single-field viewer for this linked mode")
        labels["ABSOLUTE UV"].set_visible(False)
        self._source_label = labels["QUERY"]
        self._cursor_label = labels["CURSOR"]
        self._cursor_label.set_text("CURSOR   /   " + self.visible)
        if not self._active and self.query is not None:
            labels["No valid query   ·   Saving unavailable"].set_text(
                "A / B   switch    ·    C   return    ·    S   save"
            )
        self.buttons["save"].texts[0].set_text("Save pair")
        width = self.chrome.get_xlim()[1]
        height = self.chrome.get_ylim()[0]
        for i, key in enumerate(("A", "B")):
            if key not in self._view_buttons:
                self._view_buttons[key] = self.fig.add_axes((0, 0, 0.01, 0.01), zorder=3)
            a = self.buttons[key] = self._view_buttons[key]
            a.clear()
            a.set_axis_off()
            a.set_position(((16 + 72 * i) / width, 1 - 114 / height, 67 / width, 32 / height))
            current = key == self.visible
            a.add_patch(
                FancyBboxPatch(
                    (0.015, 0.04),
                    0.97,
                    0.92,
                    boxstyle="round,pad=0,rounding_size=.12",
                    fc=BAR if current else "white",
                    ec=BAR if current else "#a8bbc3",
                    lw=self._unit,
                    transform=a.transAxes,
                )
            )
            a.text(
                0.5,
                0.5,
                "View " + key,
                ha="center",
                va="center",
                color=ACCENT if current else DIM,
                weight="bold",
                fontsize=9.1 * self._unit,
                transform=a.transAxes,
            )
        self._labels()

    def _labels(self):
        self._source_label.set_text("QUERY   /   " + (self.source or "—"))
        remote = self.source and self.source != self.visible
        self.buttons["center"].texts[0].set_text("Return to " + self.source if remote else "Center query")

    def _update_static(self):
        # A reference on the other surface has no index, cursor or marker here.
        if self.query is None or self.source == self.visible:
            super()._update_static()
            for m in self._pin:
                m.set_visible(self.query is not None)
        else:
            u, v = self.pair.fields[self.source].local(*self.query)
            self._index_q.set_text(f"Local {u}, {v}")
            self._qxyz.set_text("  ".join(f"{z:.2f}" for z in self.selection.zyx))
            self._qinfo.set_text("Prototype  " + self.query_hash[:15])
            for artist, number in zip(self._quv, self.query):
                artist.set_text(str(number))
            for m in self._pin:
                m.set_visible(False)
            if not self._visible(self.cursor):
                self.cursor = None
            self._zoom_text.set_text(f"{self.zoom:.2f}× fit" if self.zoom != 1 else "Fit")
        if self.source == self.visible and self.query and not self._visible(self.query):
            label = f"{self.visible} · Pin outside · {self.zoom:.1f}× fit"
        else:
            label = f"Viewing {self.visible}  ·  " + self._zoom_text.get_text()
        self._zoom_text.set_text(label)

    def _update_hover(self):
        super()._update_hover()
        if self.source and self.visible != self.source:
            self._delta.set_text(f"Reference stays in field {self.source}")
            for mark in self._cross:
                mark.set_visible(self.cursor is not None)
        if not self._status and self.query is not None:
            self._message.set_text(
                "A / B   switch field    ·    Hover to compare    ·    Click to set query"
            )

    def _choose(self, u, v, *, redraw=True):
        absolute = self.grid.absolute(u, v)
        if redraw:
            self.cursor = absolute
        if not self.data.valid[v, u]:
            reason = "Missing feature" if self.data.support[v, u] else "No surface"
            self._status, self._alert = reason + " here. Query unchanged.", True
            self._refresh()
            return
        if (self.visible, absolute) == (self.source, self.query):
            self._status, self._alert = "", False
            self._refresh()
            return
        try:
            self.pair.select(self.visible, *absolute)
            selection = self.pair.last
            if (selection.field, selection.uv) != (self.visible, absolute):
                raise ValueError("query and paired result disagree")
        except (ValueError, RuntimeError, ArithmeticError, OSError, KeyError) as exc:
            if not redraw:
                raise
            self._status, self._alert = "Query failed. Previous pair kept.", True
            print("Cannot compute both maps.", exc, file=sys.stderr)
            self._refresh()
            return
        self.selection = selection
        self.query, self.prototype, self.query_hash = (
            selection.uv,
            selection.prototype,
            selection.prototype_sha256,
        )
        self.scores = selection.maps[self.visible]
        self.image.set_data(self._pixels())
        self.empty_text.set_text("")
        self._status, self._alert = "", False
        if redraw:
            self._labels()
            self._redraw()

    def switch(self, field):
        """Switch cached destination. No query, I/O or source indexing occurs."""
        if field not in ("A", "B"):
            raise ValueError("expected A or B")
        self._pressed = self.cursor = None
        self._status, self._alert = "", False
        self.visible = field
        self.data = self.pair.fields[field]
        self.mesh = "synthetic" if self.data.synthetic else "PHerc0841-w00-" + field
        h, w = self.data.shape
        self.grid = UVGrid(self.data.u0, self.data.v0, self.data.step, w, h)
        self._active = int(self.data.valid.sum())
        self._mesh_count = int(self.data.support.sum())
        self.scores = self.selection.maps[field] if self.selection else None
        self.image.set_data(self._pixels())
        self.image.set_extent(self.grid.extent)
        if self._active:
            self.empty_text.set_text("")
        else:
            self.empty_text.set_text(
                "No feature data here" if self._mesh_count else "No surface in this field"
            )
        self._fit_limits()
        self._layout()
        self.canvas.draw_idle()

    def _command(self, name):
        if name in ("A", "B"):
            self.switch(name)
            return
        if name == "center" and self.source and self.visible != self.source:
            self.switch(self.source)
        super()._command(name)

    def _key(self, event):
        key = event.key
        if key in ("a", "b", "A", "B", "tab"):
            self.switch(("B" if self.visible == "A" else "A") if key == "tab" else key.upper())
            return
        if key in ("left", "right", "up", "down") and self.cursor is None and self.source != self.visible:
            self.cursor = self.grid.absolute(self.grid.width // 2, self.grid.height // 2)
        super()._key(event)

    def save(self):
        from pair_export import export_pair

        selection = self.selection
        if selection is None:
            return None
        fields = self.pair.fields
        u, v = selection.uv
        base = f"pair-{self.source}-u{u}-v{v}-view{self.visible}"
        try:
            origin_info = self.pair.export_origin(selection)
            for i in range(10000):
                path = self.output_dir / (base + ("" if not i else "-" + str(i)) + ".npz")
                if os.path.lexists(path) or os.path.lexists(path.with_suffix(".json")):
                    continue
                try:
                    meta = export_pair(
                        path,
                        dict(selection.maps),
                        {k: d.valid for k, d in fields.items()},
                        support={k: d.support for k, d in fields.items()},
                        source=selection.field,
                        visible=self.visible,
                        query_uv=selection.uv,
                        query_zyx=selection.zyx,
                        field_sha256={k: d.source_sha256 for k, d in fields.items()},
                        prototype_sha256=selection.prototype_sha256,
                        synthetic=self.pair.synthetic,
                        origin_info=origin_info,
                        origins={k: (d.u0, d.v0) for k, d in fields.items()},
                    )
                    break
                except FileExistsError:
                    continue
            else:
                raise FileExistsError("no free output name")
        except (ValueError, OSError, RuntimeError, KeyError) as exc:
            self._status, self._alert = "Pair not saved. Check inputs and output path.", True
            print("Save failed.", exc, file=sys.stderr)
            self._refresh()
            return None
        self.last_save, self.last_fingerprint = path, meta["fingerprint_sha256"]
        self._status, self._alert = f"Saved {path.name}   ·   {self.last_fingerprint[:12]}", False
        print("Saved", path, "and", path.with_suffix(".json"))
        print("Receipt fingerprint", self.last_fingerprint, flush=True)
        self._refresh()
        return path


def main(argv=None):
    from argparse import ArgumentParser

    from viewer_pair_data import Pair

    p = ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--mesh", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--output-dir", type=Path, default=Path.cwd())
    a = p.parse_args(argv)
    if (a.mesh is None) != (a.cache is None):
        p.error("supply both --mesh and --cache or neither")
    if not a.output_dir.is_dir() or any(
        a.output_dir.resolve().is_relative_to(f.resolve()) for f in (a.mesh, a.cache) if f
    ):
        p.error("use an existing separate private output directory")
    try:
        import matplotlib as mpl
        import matplotlib.pyplot as plt

        if mpl.get_backend().lower() in ("agg", "svg", "pdf", "cairo", "ps", "template"):
            p.error("use an interactive Matplotlib backend such as TkAgg or QtAgg")
        if a.mesh is None:
            from viewer_pair_demo import pair

            data = Pair(pair())
        else:
            data = Pair.load_local(a.mesh, a.cache)
    except (ImportError, ValueError, KeyError, RuntimeError, OSError) as exc:
        p.error(f"Unable to open both offline fields. {exc}")
    with mpl.rc_context({"toolbar": "None", **{k: [] for k in mpl.rcParams if k.startswith("keymap.")}}):
        fig = plt.figure(figsize=(11.8, 7.3), dpi=100)
        fig.canvas.manager.set_window_title("Feature similarity · Linked fields")
        viewer = LinkedViewer(data, output_dir=a.output_dir, figure=fig)
        plt.show()
        return viewer


if __name__ == "__main__":
    main()
