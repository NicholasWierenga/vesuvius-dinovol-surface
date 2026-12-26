# Explore feature similarity on a surface

For one reference across both windows use [the linked viewer](LINKED_VIEWER.md).

Click a valid point to set a query. Move the pointer over another point to read its cosine score against that query. A bright ring identifies the query and a crosshair follows the cursor. **A high score indicates similar feature vectors. It does not establish a physical connection, shared winding, ink or text.**

![Synthetic example. The query is at UV 240,160 and the cursor is at 82,68. The two generated features have a cosine near 0.998.](docs/viewer-synthetic.png)

## Run offline

Use the numerical engine environment with a desktop Matplotlib backend such as TkAgg or QtAgg. The optional dependency is listed in [requirements-viewer.txt](requirements-viewer.txt). It does not change the numerical backend. No server, remote API or model is used.

~~~sh
python -B viewer.py
~~~

The starter needs no cache. It generates a 480 × 320 surface, three related shapes, holes in its geometry and gaps in its feature coverage. It runs the same CPU projection as the local data path. Move to `(82, 68)` to compare with the initial query at `(240, 160)`. Try `(120, 140)` for a missing surface and `(191, 55)` for missing features. Use `python -B viewer.py --field empty` for an entirely blank control.

To inspect one verified PHerc. 841 field, provide the local w00 directory and the numerical engine's prepared cache. Select an existing private output directory outside both. Substitute the paths on your machine.

~~~sh
python -B viewer.py --field B --mesh /path/to/20260220213127-on-20250821151531-9.366um.tifxyz --cache /path/to/cache --output-dir /path/to/private
~~~

The viewer loads one fixed field per launch. A missing or corrupt required cache object stops loading. It never requests missing chunks over the network. The wholly empty field does not request features. Keep real data, exports and screenshots private. The illustration here contains only synthetic features.

| Field | Absolute origin (u, v) | Samples across × down | UV step |
|---|---|---|---|
| A | 256, 2304 | 1024 × 1024 | 1 |
| A8 | 256, 2304 | 128 × 128 | 8 |
| B | 256, 1152 | 512 × 512 | 1 |
| C | 0, 0 | 256 × 256 | 1 |

A8 takes every eighth row and column of A. Its local sample (1, 1) is exactly UV (264, 2312). The last sample is (1272, 3320). A8 does not interpolate additional points for display. The mask and exported coordinates refer to the sampled lattice.

## Read and navigate

| Action | Result |
|---|---|
| Click a valid location | Select its normalized 480-component prototype and recompute the full field |
| Hover | Read the nearest displayed sample without another projection |
| Arrow keys, then Enter | Move by one sampled cell and commit the cursor as the next query |
| Escape | Clear the comparison cursor |
| Scroll, `+` or `−` | Zoom relative to the fitted view |
| Drag while zoomed | Pan without changing the query |
| Center query or `C` | Bring the query into view |
| Fit or `F` | Return to the full field |
| Save scores or `S` | Write the full score map and both masks for the selected query |

The initial query is the center sample if supported, otherwise the nearest supported sample by squared distance and then row-major order. A manual invalid pick leaves the earlier query and score map intact. An empty field cannot be queried or saved. The foreground score uses the float32 value at the cursor, independent of display color. Its digits distinguish stored values and do not imply physical accuracy.

**Coordinates.** U is the column, increasing right. V is the row, increasing down. The large U and V values are absolute full-resolution indices. “Local” shows zero-based (column, row) in the sampled field. The voxel readout is ordered Z, Y, X in level-zero voxel indices. The synthetic example uses generated coordinates. Displayed ZYX values are rounded, while the export retains full query coordinates. Zooming does not refine the numerical sampling. At Fit, several samples can share one display pixel. Zoom or use the arrows for exact selection.

**Scale and coverage.** Blue denotes negative cosine, the pale midpoint denotes zero and red denotes positive cosine. The fixed range is −1 to +1. Dark blocks indicate a geometry gap. Gray means geometry exists but no supported feature is available. Neither state is assigned a zero score. A point is accepted only if geometry and feature validity both hold.

## Save and verify a click

Each explicit save creates a new local `.npz` and matching `.json`. The display shows a receipt prefix and the terminal prints the full SHA-256 fingerprint. Keep that full value separately if you need to verify the intended click. An existing filename is skipped. The default output directory is the working directory.

* `scores` is a float32 array indexed by local row and column, with NaN at every invalid point.
* `mask` is the Boolean feature-validity array. `support` is the separate Boolean geometry-support array. `support & ~mask` isolates gaps in the features.
* `metadata_json` matches the external JSON receipt. It includes field identity, absolute query UV, local row and column, query ZYX, step, array digests, input fingerprint and the normalized prototype digest. Neither raw tokens nor the prototype vector is saved.

For an A8 export at (792, 2768), use the actual path and independently retained fingerprint.

~~~python
from score_export import load_scores

scores, mask, support, receipt = load_scores(
    "PHerc0841-w00-A8-u792-v2768.npz",
    expected_fingerprint=recorded_fingerprint,
    expected_query=(792, 2768),
)
~~~

The loader checks the pair and recomputes the digests. Consistency by itself cannot authenticate a source. Two distinct clicks can even have identical prototypes and scores. The complete receipt includes the query location. A forced shutdown between publishing the two files can leave a lone JSON receipt. The loader requires the pair.

## Implementation and checks

The [adapter](viewer_data.py) uses the pinned w00 geometry, float64 bilinear positions on complete quads, zero normal offset and the existing CPU SparseBank. It gathers the required local tokens once per field. Mouse movement reads the cached map. Selecting a new point, redrawing and saving run synchronously. No frame-rate or cross-hardware speed claim is made. This viewer does not use the GPU, resample a mesh or compare different fields simultaneously.

Run `python -B -m pytest -q viewer_tests` for synthetic coordinate, rendering, callback and export checks. The UI tests use an offscreen canvas. The numerical engine's data license, attribution and usage restrictions continue to apply to the real input path and local derivatives. The synthetic starter, desktop interface and tests were developed with OpenAI Codex and AI subagents. No human technical review is implied.
