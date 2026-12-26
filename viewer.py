"""Offline click-to-prototype feature similarity. Launch with python viewer.py."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

if __name__ == "__main__":
    # Only the desktop process opts in to the single-thread reference setting.
    for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[_var] = "1"

import numpy as np

INK, DIM, RULE = "#132b3d", "#516b7a", "#d7e2e6"
BAR, PAPER, ACCENT = "#132b3d", "#f3f7f8", "#40e7c2"
ABSENT, UNAVAILABLE = "#303e51", "#959f9d"
MESH = "PHerc0841-w00-"


@dataclass(frozen=True)
class UVGrid:
    u0: int
    v0: int
    step: int
    width: int
    height: int

    def __post_init__(self):
        if any(
            isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer))
            for x in (self.u0, self.v0, self.step, self.width, self.height)
        ):
            raise TypeError("expected integer grid coordinates")
        if min(self.step, self.width, self.height) < 1:
            raise ValueError("step and both dimensions must be positive")

    @property
    def extent(self):
        x, y = self.u0 - self.step / 2, self.v0 - self.step / 2
        return x, x + self.step * self.width, y + self.step * self.height, y

    def index(self, u, v):
        """Hit-test half-open pixel footprints in full-resolution UV coordinates."""
        left, r, b, t = self.extent
        if u is None or v is None or not (left <= u < r and t <= v < b):
            return None

        def nearest(x, start):
            base = math.floor((x - start) / self.step)
            return base + int(x >= start + (base + 0.5) * self.step)

        return nearest(u, self.u0), nearest(v, self.v0)

    def absolute(self, u, v):
        if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) for x in (u, v)):
            raise TypeError("integer sample positions required")
        if not (0 <= u < self.width and 0 <= v < self.height):
            raise IndexError("sample outside grid")
        return int(self.u0 + self.step * u), int(self.v0 + self.step * v)


def palette():
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list(
        "signed",
        [
            (0, "#19306b"),
            (0.10, "#24599a"),
            (0.25, "#52a5c5"),
            (0.39, "#b7dee0"),
            (0.5, "#faf6e6"),
            (0.62, "#f5ce89"),
            (0.78, "#e67940"),
            (0.925, "#bd3240"),
            (1, "#711337"),
        ],
        N=1025,
    )


def cosine_text(x):
    """Display enough significant digits to round-trip a float32 sample."""
    return np.format_float_positional(
        np.float32(x), unique=True, trim="-", fractional=True, min_digits=4, sign=True
    )


class Viewer:
    """One immutable sampled field. Nothing is opened or scored on hover."""

    def __init__(self, data, *, output_dir=None, figure=None, field=None):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.colors import to_rgba
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator

        self.data = data
        h, w = data.shape
        self.grid = UVGrid(data.u0, data.v0, data.step, w, h)
        self.output_dir = Path.cwd() if output_dir is None else Path(output_dir)
        self.mesh = "synthetic" if data.synthetic else MESH + str(field)
        self.fig = figure
        if figure is None:
            self.fig = Figure(figsize=(12.6, 8.2), dpi=100)
            FigureCanvasAgg(self.fig)
        self.canvas = self.fig.canvas
        self.fig.set_facecolor(PAPER)
        self.query = self.cursor = self.prototype = self.scores = None
        self.query_hash = None
        self.zoom = 1.0
        self._pressed = self._background = None
        self._blit = self.canvas.supports_blit
        self.last_save = self.last_fingerprint = None
        self._status = ""
        self._alert = False
        self._active = int(np.count_nonzero(data.valid))
        self._mesh_count = int(np.count_nonzero(data.support))
        self.cmap = palette()
        self.colors = [np.uint8(255 * np.array(to_rgba(c))) for c in (ABSENT, UNAVAILABLE)]
        self.chrome = self.fig.add_axes((0, 0, 1, 1), zorder=0)
        self.ax = self.fig.add_axes((0.07, 0.2, 0.6, 0.6), zorder=1)
        self.ax.set_facecolor("#e4eaee")
        self.ax.set_navigate(False)
        for axis in (self.ax.xaxis, self.ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=6, integer=True, min_n_ticks=2))
        for spine in self.ax.spines.values():
            spine.set_color("#aebfc7")
            spine.set_linewidth(0.7)
        self.image = self.ax.imshow(
            self._pixels(), origin="upper", extent=self.grid.extent, interpolation="nearest", aspect="equal"
        )
        self._pin = []
        for size, line, color in [(14, 3.8, INK), (14, 1.9, ACCENT), (2.5, 2, INK)]:
            self._pin.append(
                self.ax.plot([], [], "o", ms=size, mew=line, mec=color, mfc="none", zorder=5)[0]
            )
        self._cross = [
            self.ax.plot(
                [], [], marker="+", ls="", ms=14, mew=width, color=c, animated=self._blit, zorder=7
            )[0]
            for c, width in ((INK, 3.2), ("white", 1.6))
        ]
        self.empty_text = self.ax.text(
            0.5,
            0.5,
            "",
            ha="center",
            va="center",
            fontsize=13,
            weight="bold",
            color="white",
            transform=self.ax.transAxes,
            bbox=dict(boxstyle="round,pad=0.85", fc=BAR, ec="none", alpha=0.95),
        )
        self.legend = self.fig.add_axes((0.08, 0.08, 0.5, 0.02), zorder=1)
        self.legend.imshow(
            np.linspace(-1, 1, 1025)[None, :],
            cmap=self.cmap,
            vmin=-1,
            vmax=1,
            aspect="auto",
            extent=(-1, 1, 0, 1),
            interpolation="nearest",
        )
        self.legend.set_axis_off()
        self.buttons = {
            k: self.fig.add_axes((0, 0, 0.02, 0.02), zorder=3)
            for k in ("fit", "center", "out", "in", "save")
        }
        if self._active:
            if data.default_uv is not None:
                self._choose(*data.default_uv, redraw=False)
            else:
                self.empty_text.set_text("Click a valid sample to begin")
        else:
            self.empty_text.set_text(
                "No feature data here" if self._mesh_count else "No surface in this field"
            )
            self._status = "No valid query in this field"
        self._fit_limits()
        self._layout()
        self.connections = [
            self.canvas.mpl_connect(name + "_event", cb)
            for name, cb in (
                ("draw", self._drawn),
                ("resize", self._resize),
                ("button_press", self._press),
                ("button_release", self._release),
                ("motion_notify", self._motion),
                ("scroll", self._wheel),
                ("key_press", self._key),
                ("figure_leave", self._leave),
            )
        ]
        self.canvas.draw()

    def _pixels(self):
        if self.scores is None:
            pixels = np.empty((*self.data.shape, 4), dtype=np.uint8)
            pixels[:] = self.colors[1]
        else:
            pixels = self.cmap((self.scores + 1) * 0.5, bytes=True)
            pixels[~self.data.valid] = self.colors[1]
        pixels[~self.data.support] = self.colors[0]
        return pixels

    def _fit_limits(self):
        self.zoom = 1.0
        left, r, b, t = self.grid.extent
        self.ax.set(xlim=(left, r), ylim=(b, t))

    def _layout(self):
        from matplotlib import ticker
        from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

        W, H = self.fig.get_size_inches() * 100
        unit = min(1.0, max(0.1, W / 980), max(0.1, H / 690))
        W, H = W / unit, H / unit
        self._unit = unit
        font = 0.72 * unit

        def box(x, y, w, h):
            return [x / W, 1 - (y + h) / H, w / W, h / H]

        bg = self.chrome
        bg.clear()
        bg.set_axis_off()
        bg.set(xlim=(0, W), ylim=(H, 0))
        self._dynamic = []

        def text(x, y, s="", size=14, weight="normal", color=INK, mono=False, anchor="left", dynamic=False):
            artist = bg.text(
                x,
                y,
                s,
                va="center",
                ha=anchor,
                fontsize=size * font,
                fontfamily="DejaVu Sans Mono" if mono else "DejaVu Sans",
                color=color,
                weight=weight,
                animated=dynamic and self._blit,
            )
            if dynamic:
                self._dynamic.append(artist)
            return artist

        def rect(x, y, w, h, c):
            bg.add_patch(Rectangle((x, y), w, h, facecolor=c, linewidth=0))

        def line(x, y, x2, y2, c=RULE):
            bg.plot([x, x2], [y, y2], lw=0.8 * unit, color=c)

        def dot(x, y, rad, c, inside="none", lw=1.6):
            bg.add_patch(Circle((x, y), rad, ec=c, fc=inside, lw=lw * unit))

        S = W - 305
        foot = H - 44
        rect(0, 0, W, 70, BAR)
        dot(38, 35, 12, ACCENT, lw=2)
        dot(38, 35, 3, ACCENT, ACCENT)
        for a, b in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            line(38 + 9 * a, 35 + 9 * b, 38 + 17 * a, 35 + 17 * b, ACCENT)
        text(68, 35, "Feature similarity", 22, "bold", "#f8fcff")
        label = (
            "SYNTHETIC"
            if self.data.synthetic
            else "PHERC. 841  /  w00  /  " + str(self.mesh.split("-")[-1])
        )
        line(310, 23, 310, 47, "#4e6c79")
        text(327, 36, label, 12.5, "bold", "#9bd6d0")
        end = W - 24
        for key, name, wd in [
            ("save", "Save scores", 124),
            ("in", "+", 44),
            ("out", "−", 44),
            ("center", "Center query", 128),
            ("fit", "Fit", 62),
        ]:
            end -= wd
            a = self.buttons[key]
            a.clear()
            a.set_axis_off()
            a.set_position(box(end, 16, wd, 38))
            disabled = self.query is None and key in ("save", "center")
            primary = key == "save" and not disabled
            a.add_patch(
                FancyBboxPatch(
                    (0.012, 0.02),
                    0.976,
                    0.96,
                    boxstyle="round,pad=0,rounding_size=.09",
                    fc=ACCENT if primary else "#254256",
                    ec="none",
                    transform=a.transAxes,
                )
            )
            a.text(
                0.5,
                0.5,
                name,
                color=BAR if primary else ("#86a1b2" if disabled else "white"),
                fontsize=font * (20 if key in ("out", "in") else 13.5),
                weight="bold",
                ha="center",
                va="center",
                transform=a.transAxes,
            )
            end -= 14 if key == "save" else 6
        rect(S, 70, W - S, foot - 70, "white")
        line(S, 70, S, foot)
        text(30, 98, "ABSOLUTE UV", 12, "bold", DIM)
        text(
            172,
            98,
            f"{self.grid.width:,} × {self.grid.height:,} samples    ·    Step {self.grid.step}",
            13,
            color=DIM,
        )
        self._zoom_text = text(S - 28, 98, "", 13, "bold", INK, True, "right")
        self.ax.set_position(box(80, 131, S - 119, H - 131 - 172))
        self.ax.tick_params(axis="both", colors=DIM, labelsize=12.5 * font, pad=5 * unit, length=4 * unit)
        self.ax.set_xlabel("U   ·   column", color=DIM, labelpad=7 * unit, fontsize=13 * font)
        self.ax.set_ylabel("V   ·   row", color=DIM, labelpad=6 * unit, fontsize=13 * font)
        self.ax.xaxis.set_major_formatter(ticker.StrMethodFormatter("{x:g}"))
        self.ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:g}"))
        self.empty_text.set_fontsize(16 * font)
        # The scale stays fixed across all selections and all zoom levels.
        xl, xr = 156, S - 56
        self.legend.set_position(box(xl, foot - 54, xr - xl, 13))
        text(30, foot - 48, "Cosine score", 14, "bold")
        for offset, tick in enumerate(("−1", "−0.5", "0", "+0.5", "+1")):
            x = xl + offset * (xr - xl) / 4
            text(x, foot - 24, tick, 12.5, color=DIM, mono=True, anchor="center")
        left = S + 24

        def pair(y, dynamic):
            text(left, y, "U", 12, "bold", DIM)
            text(left + 130, y, "V", 12, "bold", DIM)
            return [
                text(left + 23, y, size=19, mono=True, weight="bold", dynamic=dynamic),
                text(left + 153, y, size=19, mono=True, weight="bold", dynamic=dynamic),
            ]

        def native(y, dynamic):
            text(left, y, "Voxel coordinates   ·   Z, Y, X", 12.5, color=DIM)
            return text(left, y + 23, size=12.5, mono=True, dynamic=dynamic)

        dot(left + 7, 102, 7, INK, lw=2)
        dot(left + 7, 102, 4, "#118875", lw=1.8)
        text(left + 25, 102, "QUERY", 12, "bold", DIM)
        self._quv = pair(142, False)
        self._qxyz = native(176, False)
        self._qinfo = text(left, 230, "", 12.5, color=DIM, mono=True)
        self._index_q = text(W - 23, 102, "", 12.5, color=DIM, mono=True, anchor="right")
        self._index_c = text(W - 23, 286, "", 12.5, color=DIM, mono=True, anchor="right", dynamic=True)
        line(left, 257, W - 24, 257)
        line(left, 286, left + 14, 286, INK)
        line(left + 7, 279, left + 7, 293, INK)
        text(left + 25, 286, "CURSOR", 12, "bold", DIM)
        self._cuv = pair(323, True)
        self._cxyz = native(357, True)
        self._delta = text(left, 412, "", 12.5, color=DIM, mono=True, dynamic=True)
        text(left, 452, "Cosine to query", 13.5, "bold")
        self._value = text(left, 487, "", 25, weight="bold", mono=True, dynamic=True)
        self._value.set_clip_on(True)
        sep = max(517, foot - 143)
        line(left, sep, W - 24, sep)
        text(left, sep + 26, "COVERAGE", 12, "bold", DIM)
        for i, (color, what, nval) in enumerate(
            (
                ("#18927d", "Valid features", self._active),
                (UNAVAILABLE, "Missing feature", self._mesh_count - self._active),
                (ABSENT, "No surface", self.grid.width * self.grid.height - self._mesh_count),
            )
        ):
            y = sep + 54 + 26 * i
            if i == 0:
                for stripe in range(6):
                    rect(left + stripe * 2, y - 6, 2, 12, self.cmap(0.1 + stripe * 0.16))
            else:
                rect(left, y - 6, 12, 12, color)
            text(left + 23, y, what, 13, color=INK)
            text(W - 23, y, f"{nval:,}", 13, mono=True, anchor="right")
        rect(0, foot, W, H - foot, "#e5edf0")
        line(0, foot, W, foot)
        self._message = text(24, foot + 22, "", 13, color=DIM, dynamic=True)
        text(
            W - 22,
            foot + 22,
            (
                "Arrows   move     ·     Enter   select     ·     F   fit     ·     S   save"
                if self._active
                else "No valid query   ·   Saving unavailable"
            ),
            12.5,
            color=DIM,
            anchor="right",
        )
        self._update_static()
        self._update_hover()
        self._background = None

    def _voxel(self, uv):
        if uv is None:
            return "—"
        u, v = self.grid.index(*uv)
        if not self.data.support[v, u]:
            return "No surface"
        return "  ".join(f"{x:.2f}" for x in self.data.zyx[v, u])

    def _visible(self, point):
        if point is None:
            return False
        left, r = self.ax.get_xlim()
        b, t = self.ax.get_ylim()
        return left <= point[0] <= r and t <= point[1] <= b

    def _leave(self, event):
        self._pressed = None
        self._hover(None)

    def _update_static(self):
        for i, t in enumerate(self._quv):
            t.set_text(str(self.query[i]) if self.query is not None else "—")
        self._qxyz.set_text(self._voxel(self.query))
        self._index_q.set_text(self._local_label(self.query))
        self._qinfo.set_text(
            "Prototype  " + self.query_hash[:15] if self.query else "No reference selected"
        )
        for marker in self._pin:
            if self.query:
                marker.set_data([self.query[0]], [self.query[1]])
                marker.set_markersize(14 * self._unit if marker is not self._pin[-1] else 2.5 * self._unit)
        if not self._visible(self.cursor):
            self.cursor = None
            if self._alert:
                self._alert = False
                self._status = ""
        where = "Query off screen   ·   " if self.query and not self._visible(self.query) else ""
        self._zoom_text.set_text(where + (f"{self.zoom:.2f}× fit" if self.zoom != 1 else "Fit"))

    def _local_label(self, point):
        if point is None:
            return ""
        col, row = self.grid.index(*point)
        return f"Local {col}, {row}"

    def _update_hover(self):
        for i, t in enumerate(self._cuv):
            t.set_text(str(self.cursor[i]) if self.cursor else "—")
        self._cxyz.set_text(self._voxel(self.cursor))
        self._index_c.set_text(self._local_label(self.cursor))
        self._delta.set_text(
            f"ΔU  {self.cursor[0] - self.query[0]:+d}   ΔV  {self.cursor[1] - self.query[1]:+d}"
            if self.query and self.cursor
            else ""
        )
        for cross in self._cross:
            cross.set_visible(bool(self.cursor and self.cursor != self.query))
            if self.cursor:
                cross.set_data([self.cursor[0]], [self.cursor[1]])
        self._value.set_color(INK)
        self._value.set_fontsize(25 * 0.72 * self._unit)
        value = "—"
        if self.cursor:
            u, v = self.grid.index(*self.cursor)
            if not self.data.valid[v, u]:
                value = "No surface" if not self.data.support[v, u] else "Missing feature"
                self._value.set_fontsize(17 * 0.72 * self._unit)
                self._value.set_color(DIM)
            elif self.scores is not None:
                value = cosine_text(self.scores[v, u])
                if len(value) > 15:
                    value = np.format_float_scientific(self.scores[v, u], unique=True, sign=True)
                self._value.set_fontsize(min(25, 390 / max(1, len(value))) * 0.72 * self._unit)
        self._value.set_text(value)
        hint = (
            "Click to select    ·    Drag to pan    ·    Scroll to zoom"
            if self._active
            else "No data in this window"
        )
        self._message.set_text(self._status or hint)
        self._message.set_color("#a23831" if self._alert else DIM)

    def _overlay(self):
        for artist in (*self._dynamic, *self._cross):
            if artist.get_visible():
                self.fig.draw_artist(artist)

    def _drawn(self, event):
        if self._blit:
            self._background = self.canvas.copy_from_bbox(self.fig.bbox)
            self._overlay()

    def _refresh(self):
        self._update_hover()
        if self._blit and self._background is not None:
            self.canvas.restore_region(self._background)
            self._overlay()
            self.canvas.blit(self.fig.bbox)
        else:
            self.canvas.draw_idle()

    def _resize(self, event):
        self._layout()
        self.canvas.draw_idle()

    def _redraw(self):
        self._background = None
        self._update_static()
        self._update_hover()
        self.canvas.draw_idle()

    def _hover(self, uv):
        if uv != self.cursor:
            self.cursor = uv
            self._status, self._alert = "", False
            self._refresh()

    def _choose(self, u, v, *, redraw=True):
        from score_export import prototype_digest

        uv = self.grid.absolute(u, v)
        if redraw:
            self.cursor = uv
        if not self.data.valid[v, u]:
            why = "No surface" if not self.data.support[v, u] else "Missing feature"
            self._status = why + (" here. Query unchanged." if self.query else " here.")
            self._alert = True
            self._refresh()
            return
        if uv == self.query:
            self._status, self._alert = "", False
            self._refresh()
            return
        # Commit the two outputs together, only after all checks have passed.
        try:
            p = self.data.prototype(u, v)
            digest = prototype_digest(p)
            score = self.data.project(p)
            if (
                score.dtype != np.float32
                or score.shape != self.data.shape
                or not np.array_equal(np.isfinite(score), self.data.valid)
                or np.isinf(score).any()
                or (np.abs(score) > 1).any()
                or abs(float(score[v, u]) - 1) > 2e-5
            ):
                raise ValueError("inconsistent score, mask or self similarity")
        except (ValueError, ArithmeticError, RuntimeError, OSError) as exc:
            if not redraw:
                raise
            self._status, self._alert = "Query failed. Previous selection kept.", True
            print("Query failed.", exc, file=sys.stderr)
            self._refresh()
            return
        self.query, self.prototype, self.scores, self.query_hash = uv, p, score, digest
        self.image.set_data(self._pixels())
        self.empty_text.set_text("")
        self._status, self._alert = "", False
        if redraw:
            self._redraw()

    def _view(self, center, zoom):
        w, h = self.grid.width * self.grid.step, self.grid.height * self.grid.step
        self.zoom = min(max(zoom, 1.0), max(4.0, min(w, h) / self.grid.step / 6))
        if self.zoom <= 1.0:
            self._fit_limits()
        else:
            left, r, b, t = self.grid.extent
            x = max(left, min(r, center[0]))
            y = max(t, min(b, center[1]))
            dx, dy = w / (2 * self.zoom), h / (2 * self.zoom)
            self.ax.set(xlim=(x - dx, x + dx), ylim=(y + dy, y - dy))
        self._redraw()

    def _magnify(self, ratio, focus=None):
        center = np.array([np.mean(self.ax.get_xlim()), np.mean(self.ax.get_ylim())])
        if focus is not None:
            center += (np.asarray(focus) - center) * (1 - 1 / ratio)
        self._view(center, self.zoom * ratio)

    def _hit(self, event):
        if event.inaxes is self.ax:
            return self.grid.index(event.xdata, event.ydata)

    def _press(self, event):
        if event.button != 1:
            return
        self._pressed = None
        if event.inaxes is not self.ax:
            self._hover(None)
        for key, axes in self.buttons.items():
            if event.inaxes is axes:
                self._command(key)
                return
        if event.inaxes is self.ax:
            self._pressed = (event.x, event.y, self.ax.get_xlim(), self.ax.get_ylim(), False)

    def _release(self, event):
        start, self._pressed = self._pressed, None
        if start is None or start[-1] or event.button != 1:
            return
        hit = self._hit(event)
        if hit is not None and math.hypot(event.x - start[0], event.y - start[1]) < 4:
            self._choose(*hit)

    def _motion(self, event):
        if self._pressed:
            x, y, xlim, ylim, dragging = self._pressed
            if not dragging and math.hypot(event.x - x, event.y - y) < 4:
                return
            self._pressed = (x, y, xlim, ylim, True)
            if self.zoom <= 1:
                return
            # Pan with a fixed starting transform. Dragging never picks a new query.
            delta = np.array([event.x - x, event.y - y]) / self.ax.bbox.size
            center = np.array([np.mean(xlim), np.mean(ylim)]) - delta * np.array(
                [xlim[1] - xlim[0], ylim[1] - ylim[0]]
            )
            self.cursor = None
            self._view(center, self.zoom)
            return
        loc = self._hit(event)
        if loc is not None:
            self._hover(self.grid.absolute(*loc))
        else:
            self._hover(None)

    def _wheel(self, event):
        hit = self._hit(event)
        if hit is not None and event.step:
            self.cursor = self.grid.absolute(*hit)
            self._magnify(1.35 ** max(-4, min(4, event.step)), (event.xdata, event.ydata))

    def _command(self, name):
        if name == "fit":
            self._fit_limits()
            self._redraw()
        elif name == "center" and self.query is not None:
            self._view(self.query, max(self.zoom, 2.0))
        elif name in ("in", "out"):
            self._magnify(1.5 if name == "in" else 1 / 1.5)
        elif name == "save" and self.query is not None:
            self.save()

    def _key(self, event):
        key = event.key
        if key in ("left", "right", "up", "down"):
            active = (
                self.cursor or self.query or self.grid.absolute(self.grid.width // 2, self.grid.height // 2)
            )
            u, v = self.grid.index(*active)
            u = max(0, min(self.grid.width - 1, u + (key == "right") - (key == "left")))
            v = max(0, min(self.grid.height - 1, v + (key == "down") - (key == "up")))
            loc = self.grid.absolute(u, v)
            left, r = self.ax.get_xlim()
            b, t = self.ax.get_ylim()
            if not (left <= loc[0] <= r and t <= loc[1] <= b):
                self._view(loc, self.zoom)
            self._hover(loc)
        elif key in ("enter", "return") and self.cursor is not None:
            if self._visible(self.cursor):
                self._choose(*self.grid.index(*self.cursor))
            else:
                self._hover(None)
        elif key == "escape":
            self._hover(None)
        else:
            self._command(
                {"f": "fit", "c": "center", "s": "save", "-": "out", "+": "in", "=": "in"}.get(key)
            )

    def save(self):
        """Explicitly publish the last successful full-field result, never the viewport."""
        from score_export import export_scores

        if self.query is None:
            return None
        u, v = self.grid.index(*self.query)
        basename = f"{self.mesh}-u{self.query[0]}-v{self.query[1]}"
        try:
            for i in range(10000):
                path = self.output_dir / (basename + ("" if i == 0 else "-" + str(i)) + ".npz")
                try:
                    if os.path.lexists(path) or os.path.lexists(path.with_suffix(".json")):
                        continue
                    meta = export_scores(
                        path,
                        self.scores,
                        self.data.valid,
                        support=self.data.support,
                        mesh=self.mesh,
                        origin_uv=(self.grid.u0, self.grid.v0),
                        step=self.grid.step,
                        query_uv=self.query,
                        query_zyx=self.data.zyx[v, u],
                        source_sha256=self.data.source_sha256,
                        prototype_sha256=self.query_hash,
                        engine="synthetic" if self.data.synthetic else "sparse",
                    )
                    break
                except FileExistsError:
                    continue
            else:
                raise FileExistsError("no free output name")
            self.last_save = path
            self.last_fingerprint = meta["fingerprint_sha256"]
            self._status, self._alert = f"Saved {path.name}   ·   {self.last_fingerprint[:12]}", False
            print("Saved", path, "and", path.with_suffix(".json"))
            print("Receipt fingerprint", self.last_fingerprint, flush=True)
        except (OSError, ValueError) as e:
            self._status, self._alert = "Save failed. Check the output directory.", True
            print("Save failed.", e, file=sys.stderr)
        self._refresh()
        return None if self._alert else self.last_save


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--field", choices=("demo", "empty", "A", "A8", "B", "C"), default="demo")
    p.add_argument("--mesh", type=Path)
    p.add_argument("--cache", type=Path)
    p.add_argument("--output-dir", type=Path, default=Path.cwd())
    a = p.parse_args(argv)
    demo = a.field in ("demo", "empty")
    if demo and (a.mesh or a.cache) or not demo and not (a.mesh and a.cache):
        p.error("choose an offline demo or supply --field, --mesh and --cache together")
    if not a.output_dir.is_dir():
        p.error("--output-dir must be an existing private directory")
    if a.cache and a.output_dir.resolve().is_relative_to(a.cache.resolve()):
        p.error("keep exports outside the cache")
    if a.mesh and a.output_dir.resolve().is_relative_to(a.mesh.resolve()):
        p.error("keep exports outside the mesh")
    try:
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from viewer_data import load_local, starter
    except ImportError as e:
        p.error(f"{e}. Install the optional viewer dependencies.")
    if mpl.get_backend().lower() in ("agg", "svg", "pdf", "cairo", "ps", "template"):
        p.error("a desktop Matplotlib backend such as TkAgg or QtAgg is required")
    try:
        data = starter(empty=a.field == "empty") if demo else load_local(a.mesh, a.cache, a.field)
    except (ValueError, KeyError, OSError, RuntimeError, ImportError) as e:
        p.error(f"Cannot open the offline field. {e}")
    with mpl.rc_context({"toolbar": "None", **{k: [] for k in mpl.rcParams if k.startswith("keymap.")}}):
        fig = plt.figure(figsize=(11.8, 7.3), dpi=100)
        fig.canvas.manager.set_window_title("Feature similarity · " + data.label)
        view = Viewer(data, output_dir=a.output_dir, figure=fig, field=a.field)
        plt.show()
        return view


if __name__ == "__main__":
    main()
