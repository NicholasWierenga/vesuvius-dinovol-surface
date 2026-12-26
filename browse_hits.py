"""Optional keyboard navigation for the matching two-field B8 LinkedViewer.

A/B sets the visible field. N/P goes to the next/previous candidate.
Enter commits a fresh query. R writes only a real private shortlist receipt.
S retains the upstream paired map export behavior. No automatic export.
"""

import os
import sys

if __name__ == "__main__":
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"

import argparse
from pathlib import Path
from linked_viewer import LinkedViewer
from distinct import shortlist


class CandidateViewer(LinkedViewer):
    def __init__(self, pair, *, k=10, spaced=False, output_dir=None, figure=None):
        if type(k) is not int or not 1 <= k <= 100 or type(spaced) is not bool:
            raise ValueError("expected k from 1 through 100 and a boolean spacing option")
        self._count = k
        self._spaced = spaced
        self._bound = None
        self._lists = {}
        self._at = {}
        self.last_receipt = None
        self.last_pin = None
        super().__init__(pair, output_dir=output_dir, figure=figure)

    def candidates(self):
        """Return immutable (absolute UV, cosine, raw rank) rows in the visible field."""
        active = self.selection
        if active is None or active is not self.pair.last:
            raise ValueError("no current query")
        if self._bound is not active:
            self._lists.clear()
            self._at.clear()
            self._bound = active
        key = self.visible
        if key not in self._lists:
            field = self.pair.fields[key]
            hits = shortlist(
                active.maps[key], field.zyx, field.valid, active.zyx, self._count, spaced=self._spaced
            )
            w = field.shape[1]
            self._lists[key] = tuple(
                (field.absolute(i % w, i // w), score, rank) for i, score, rank in hits
            )
        return self._lists[key]

    def _update_hover(self):
        super()._update_hover()
        if not self._status and self.selection is not None:
            # Rank belongs to the location currently under the cursor. Wheel
            # and pan can bypass _hover, so never store a rank in _status.
            key = self.visible
            pos = self._at.get(key)
            panning = self._pressed is not None and self._pressed[-1]
            if (
                pos is not None
                and self._bound is self.selection is self.pair.last
                and not panning
                and self._visible(self.cursor)
            ):
                hits = self._lists[key]
                uv, _, rank = hits[pos]
                if self.cursor == uv:
                    self._message.set_text(
                        f"{key}   {pos + 1}/{len(hits)}    ·    raw rank {rank:,}    ·    N / P"
                    )
                    return
            hint = "A / B  field    ·    N / P  locations"
            if not self.pair.synthetic:
                hint += "    ·    R  receipt"
            self._message.set_text(hint)

    def _motion(self, event):
        super()._motion(event)
        # At fit zoom the base viewer ignores panning without a redraw.
        if self._pressed is not None and self._pressed[-1] and self.cursor is not None:
            self._hover(None)

    def move_candidate(self, direction):
        if direction not in (-1, 1):
            raise ValueError("direction must be -1 or 1")
        hits = self.candidates()
        if not hits:
            self._status, self._alert = "No disjoint candidate here", False
            self._refresh()
            return None
        key = self.visible
        pos = (self._at.get(key, -1 if direction == 1 else 0) + direction) % len(hits)
        uv, score, _ = hits[pos]
        x, y = self.data.local(*uv)
        if (
            self.data is not self.pair.fields[key]
            or self.scores is not self.selection.maps[key]
            or not self.data.valid[y, x]
            or float(self.scores[y, x]) != score
        ):
            raise ValueError("candidate no longer matches the visible field")
        self._at[key] = pos
        self._pressed = None
        self.cursor = uv
        self._alert = False
        self._status = ""
        self._view(uv, max(2.0, self.zoom))
        return uv

    def save_shortlist(self):
        """Emit a real receipt only on request. Reuse the pinned maps and click."""
        if self.pair.synthetic:
            self._status, self._alert = "Use S for a synthetic pair", False
            self._refresh()
            return
        import replay

        rows = self.candidates()
        active = self.selection
        doc = replay.create(
            self.pair._study,
            active.field,
            *active.uv,
            self.visible,
            self._count,
            spaced=self._spaced,
            result=(active.maps, self.pair._metadata),
        )
        if rows != tuple((tuple(h["uv"]), h["score"], h["raw_rank"]) for h in doc["hits"]):
            raise ValueError("receipt and visible candidates disagree")
        for i in range(10000):
            path = self.output_dir / f"locations-{active.field}-{self.visible}-{i:04d}.json"
            try:
                pin = replay.write(path, doc)
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError("no free receipt name")
        self.last_receipt, self.last_pin = path, pin
        self._status, self._alert = f"Saved {path.name}   ·   {pin[:10]}", False
        print("Private shortlist", path, "SHA-256", pin, flush=True)
        self._refresh()

    def _key(self, event):
        key = (event.key or "").lower()
        if key not in ("n", "p", "r"):
            return super()._key(event)
        try:
            if key == "r":
                self.save_shortlist()
            else:
                self.move_candidate(1 if key == "n" else -1)
        except (ValueError, OSError, RuntimeError, KeyError) as exc:
            self._status, self._alert = "Cannot use this selection. Check the query.", True
            print("Shortlist unavailable.", exc, file=sys.stderr)
            self._refresh()


def main(argv=None):
    from viewer_pair_data import Pair

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mesh", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument(
        "--spaced", action="store_true", help="also require max-axis spacing >=16 voxels"
    )
    args = parser.parse_args(argv)
    if (args.mesh is None) != (args.cache is None):
        parser.error("supply both --mesh and --cache or neither")
    if args.mesh is not None and args.output_dir is None:
        parser.error("choose --output-dir for private real exports")
    out = args.output_dir or Path.cwd()
    if not out.is_dir() or any(
        out.resolve().is_relative_to(p.resolve()) for p in (args.mesh, args.cache) if p
    ):
        parser.error("choose an existing output directory outside both inputs")
    import matplotlib as mpl
    from matplotlib import pyplot as plt

    if mpl.get_backend().lower() in {"agg", "pdf", "svg", "template", "ps", "cairo"}:
        parser.error("use an interactive Matplotlib backend")
    if args.mesh is None:
        from viewer_pair_demo import pair

        data = Pair(pair())
    else:
        data = Pair.load_local(args.mesh, args.cache)
    keys = {k: [] for k in mpl.rcParams if k.startswith("keymap.")}
    with mpl.rc_context({"toolbar": "None", **keys}):
        fig = plt.figure(figsize=(11.8, 7.3), dpi=100)
        fig.canvas.manager.set_window_title(
            "Review locations · " + ("16-voxel spacing" if args.spaced else "Disjoint tokens")
        )
        viewer = CandidateViewer(data, k=args.k, spaced=args.spaced, output_dir=out, figure=fig)
        plt.show()
        return viewer


if __name__ == "__main__":
    main()
