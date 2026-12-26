# Search a papyrus surface by example

Select one point on a registered PHerc. 841 surface. Switch between two disjoint windows and inspect the similarity to that **same point**. Each score uses all 480 DINOVOL features. The desktop app runs on a CPU using local files.

![Synthetic example. The query stays in A while the cursor inspects B.](docs/linked-synthetic.png)

## Start here

| Goal | Guide |
|---|---|
| Explore two generated fields without downloading scroll data | [Install and try the demo](#try-it-offline) |
| Fix a query and inspect a second view | [Linked viewer, masks and paired exports](LINKED_VIEWER.md) |
| Step through up to ten hits without reusing the same input tokens in one list | [Shortlist navigation and replay](SHORTLIST.md) |
| Explore one window or a subsampled grid | [Single-field viewer](VIEWER.md) |
| Get a first result from a public mesh | [Small crop, local preview and quantitative TIFFs](QUICKSTART.md) |
| Connect the calculation to your own software | [Two-field Python API](#connect-a-click-handler-or-notebook) |
| Reproduce the study or inspect competing approaches | [Inputs and commands](REPRODUCE.md) · [CPU results](RESULTS.md) · [GPU comparison](gpu/README.md) |

The small real example uses one feature chunk and its matching scale chunk. Most locations need more. Preview the plan before downloading. The full study has 134 such pairs. No model, source CT or GPU is needed.

**Read the maps as similarities.** Nearby points may share the same interpolated features. The highest scores can describe one local neighborhood, even when many pixels match. A score cannot confirm that two locations are on the same sheet or contain the same writing.

For a less repetitive tour, run `python -B browse_hits.py` on the generated demo. Press **B**, then **N** or **P** to move through a shortlist. Press **Enter** to choose the cursor position as a new reference. The same tokens can recur across different lists. A simpler rule tied the default choices in [all 48 comparisons](docs/shortlist/RESULTS.md).

Original software is [MIT licensed](LICENSE). Follow the [source credits and noncommercial data terms](NOTICE.md) for the mesh, features and their derivatives. OpenAI Codex and AI subagents developed and tested this work. There has been no human technical review.

## What the pilot established

On a 1,024 × 1,024 window, the optional compiled operator prepared the surface and returned 16 sequential maps in **1.78 s with a 185 MiB process peak**. A separate compiled control that reconstructed every vector once, saved its length and reused decoded vertices took **2.14 s and 256 MiB**. A higher-memory variant of our operator took 1.80 s and 246 MiB. These are medians of three runs on one CPU using local inputs. Their warm click times overlapped. The smaller boundary window showed little difference in process peak. The portable implementation trades some repeat-click speed for memory.

All methods agreed on support and on the winning prototype among 16 at every supported pixel in the two fields. The sparse maps differed from correctly dequantized tiled scores by at most 7.16 × 10⁻⁷. This tolerance requires the same surface coordinates. Small rounding differences in Villa's native linear sampler changed some scores by more than 10⁻⁴. Use the [native coordinate adapter](#use-existing-villa-points) to match the positions in an existing workflow.

Feature agreement can help compare candidate regions. It cannot establish ink, text, fibers or continuity of a sheet. The two fields come from one mesh. The benchmarks exclude screen drawing and do not measure reading accuracy or operator effectiveness. [Measurements, comparisons and limits](RESULTS.md) include the costs of cold acquisition and warm use.

## Try it offline

Use Python 3.12 in a fresh environment. The PowerShell example uses the Windows Python launcher. On Unix use `python3.12 -m venv .venv` and substitute `.venv/bin/python` for the interpreter below. Package installation needs a wheel source. The toy, tests and query API perform no network I/O.

```powershell
# If the short selector fails, run py -0p and invoke the listed 3.12 executable directly.
py -3.12 -m venv .venv
$py = ".venv/Scripts/python.exe"
& $py -m pip install -r requirements.txt
& $py -B synthetic.py --out toy
& $py -B -m pytest -q -p no:cacheprovider test_numerics.py test_store.py test_adapter.py test_limits.py test_accounting_v2.py test_first_click.py
```

For the interactive example install the optional dependency and run the viewer. Use a desktop Matplotlib backend, such as TkAgg.

```powershell
& $py -m pip install -r requirements-viewer.txt
& $py -B linked_viewer.py
```

In the linked demo, press **B** and hover over UV (780, 200). The score should be about +0.9998. Move to (840, 200) to see it drop to about +0.0335. A click changes the reference, while hovering keeps it fixed. Run `viewer.py` for the single-field version.

The small command-line toy has 960 pixels. Expect 699 valid, 36 missing geometry and 225 without the needed token support. Open `toy/cosine.tif` as float32 and `toy/valid.tif` as uint8. The toy checks the result against an independent float64 reference. The [clean installation audit](research/clean.md) used an empty environment with offline cached wheels. The [replay guide](REPRODUCE.md) covers real inputs and CPU builds.

## Query the fixed real fields

The fixed study needs a local directory containing the four pinned w00 files and the 134-pair cache made by [store.py](store.py). The command below generates the two local example ZIPs. Neither source data nor real maps are bundled. For a full replay, first follow [input preparation](REPRODUCE.md#prepare-only-the-pinned-inputs). Use a new output directory.

```powershell
$mesh = "originals/20260220213127-on-20250821151531-9.366um.tifxyz"
& $py -B surface_cli.py $mesh --cache cache --out maps --click A 768 2816 --click B 512 1408
```

Each click produces one ZIP. The A and B folders contain `cosine.tif` with float32 scores in [−1,1] and NaN elsewhere, and `valid.tif` with 255 for valid and 0 for no data. Keep `query.json` with both folders for the absolute pixel origins, score ranges, source click, native position, snapshot and credit. No prototype vectors are exported. A click outside support fails explicitly. The example ZIPs each carry the same projection into **both** windows.

| Field | Absolute origin (u,v) | Width × height | Valid pixels |
|---|---|---:|---:|
| A, interior | (256, 2304) | 1024 × 1024 | 1,048,576 |
| B, boundary | (256, 1152) | 512 × 512 | 150,816 |
| C, empty check | (0, 0) | 256 × 256 | 0 |

Surface u increases along columns, v along rows. Array access uses `map[v-v0, u-u0]` at unit step. The C check has no clickable pixels and makes zero chunk reads. The A8 check samples A at step eight over the same footprint. All examples use zero normal offset, no UV half-pixel shift and native L0 voxels in the 9.366 µm scan.

## Connect a click handler or notebook

```python
from surface import Study
study = Study("originals/20260220213127-on-20250821151531-9.366um.tifxyz", "cache")
maps, info = study.query("A", 768, 2816)
score, valid = maps["B"], study.views["B"].mask
print(float(score[256, 256]), bool(valid[256, 256]))  # about 0.17131047, True

# Reuse the same index for a new point or a caller-supplied prototype.
p = study.views["B"].prototype(512, 1408)
a = study.views["A"].score(p)
```

The API returns unscaled numeric values. The two-window Study retains the native coordinate arrays as well as both indexes. A [separate smoke replay](evidence/session.json) built the portable two-window session in 2.27 s and returned both maps in 31–35 ms per click for A, B, A with no additional chunk reads. It peaked at 247 MiB including re-reading the example TIFFs. This is one run. Single-field timings exclude a viewer and export. The CLI sets numerical thread limits before import. For comparable notebook performance set `OPENBLAS_NUM_THREADS=1` before starting Python. Use `native=True` only after compiling the optional library yourself.

## Use existing Villa points

If you already have an H × W × 3 XYZ raster, enter at `SurfaceIndex.from_villa_xyz`. Pass the actual absolute origin and positive UV step. Supply a boolean validity mask for geometry, not a brightness image. The caller is responsible for the transform and source identity. A coordinate array alone cannot prove its registration.

```python
from geometry import W00
from store import LocalStore
from surface import SurfaceIndex

# xyz and valid are the 128 × 128 A8 raster from villa_points.raster().
index = SurfaceIndex.from_villa_xyz(LocalStore("cache"), xyz, valid,
    uv=(256, 2304), step_uv=(8, 8), mesh_name=W00)
assert index.pixel(264, 2312) == (1, 1)
p = index.prototype(768, 2816)
cosine = index.score(p)
```

An off-lattice click such as (257, 2305) is rejected. [villa_points.py](villa_points.py) obtains the real arrays with `vc_reader.tifxyz.Surface.points_at` using linear patches. [check_villa.py](check_villa.py) repeats the numerical checks on exactly those positions. The optional compiled Gram kernel and the Villa surface reader are independent components.

## Boundaries and implementation

- The pinned inputs are TIFXYZ grids already in PHerc. 841 / 20250821151531 L0. The example CLI deliberately restricts its cache and mesh. The lower-level index permits bounded windows on registered inputs from the three pinned meshes. The pilot measured only w00.
- Each view has at most 1,024 pixels per axis, 131,072 unique cells and 160 chunk pairs. Process larger work as successive windows. The low-level bank accepts at most 64 simultaneous queries with at most 256 MiB of returned scores. A whole-slide request or a model is unnecessary.
- [Geometry](research/geometry.md), [store semantics](research/store.md), [algorithm](research/sparse.md), [controls](research/controls.md), [independent audit](research/audit.md), [frozen design](PROTOCOL.md), [prior work and rights](research/rights.md) and [raw medians](evidence/summary.csv) document the claim. `native` in the timing tables means the compiled projection kernel. Only the separate Villa comparison changes the input coordinates.
