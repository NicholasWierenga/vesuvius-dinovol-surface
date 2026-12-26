# Registering the PHerc. 841 surface

The pilot uses the **w00** mesh, segment `20260220213127`, transformed to level 0 of volume `20250821151531`. These coordinates already belong to the 9.366 µm scan. Apply no additional transform or pyramid factor. For example, to read field A from a local directory containing the original public mesh folder, use

```python
from pathlib import Path
from geometry import W00, load_mesh

mesh = load_mesh(Path("originals") / W00)
zyx, valid = mesh.sample(2304, 256, 1024, 1024)  # v0, u0, height, width
assert valid.sum() == 1_048_576
```

Give the planner both arrays. `zyx` is float64 in scan voxel-index coordinates with shape (height, width, 3). `valid` is a boolean geometry mask. Every invalid entry has three NaNs. The feature mask can be smaller if required tokens have no data. Each call accepts up to 1,024 pixels per side and a unit UV step. Iterate windows to cover a larger region. The complete 1,024² coordinate and mask arrays require 25 MiB together, excluding the small mesh and interpolation workspace.

## Source and scope

[The public PHerc. 841 record](https://scrollprize.org/data_browser/PHerc0841) identifies the 9.366 µm ESRF Grenoble acquisition `20250719115350`, energy 113 keV, and its volume `20250821151531`. The [original catalog](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json) snapshot has SHA-256 `0a354596fb522753a1099151794b5b86b0090317c6813d78ebc1846549238876`. Its three public-read transformed TIFXYZ records target this volume. Native shape is (19400, 7703, 7703) in ZYX order. Treat spacing as 9.366 µm on each axis, consistent with Villa's scalar spacing for this level. The renderer uses zero physical normal offset throughout, so no conversion of distances to anisotropic voxel displacements occurs. No other scan or resolution is supported.

The following keys are relative to `s3://vesuvius-challenge-open-data/PHerc0841/segments/`. In each row, append `/mesh/<ID>-on-20250821151531-9.366um.tifxyz/`, taking the leading 14 digits of the segment name as `<ID>`. Each folder contains exactly `meta.json`, `x.tif`, `y.tif` and `z.tif`.

| Segment key | Grid rows × columns | Valid vertices | Source bytes |
|---|---:|---:|---:|
| `20260220213127-w00` | 211 × 238 | 36,829 | 603,300 |
| `20260220214732-auto_grown_20260220144552896` | 232 × 236 | 37,027 | 657,718 |
| `20260221022814-auto_grown_20260220174252405` | 188 × 245 | 34,875 | 553,406 |

All 1,814,424 original bytes were already local. We verified the 12 object lengths and SHA-256 digests against the prior frame manifest (`source/frame841.json`, SHA-256 `62a80e6a0ec5afe308884862d4411b20d77ec0dc674f582df9439de3a29c5dbd`). [geometry.py](../geometry.py) contains the twelve individual pins. It checks bounded byte strings before decoding and verifies the XYZ extrema against the original metadata. Each source vertex is a positive, in-bounds float32 triple or the complete missing triple (−1, −1, −1). There is no sidecar mask. A modified file, added sidecar, unknown segment or changed frame fails verification. The repeated placeholder UUID in these files cannot identify a mesh. Only w00 supplied field coordinates. The other two meshes were checked for provenance and loader compatibility.

## Mapping and masks

1. An output row `r` and column `c` refer to absolute full-resolution UV pixel indices `(u,v) = (u0+c, v0+r)`. The grid position in row-column order is `(v/20,u/20)` because metadata gives row and column scales (0.05, 0.05). There is no half-pixel shift in this UV mapping. See Villa at [f182f60, scale](https://github.com/ScrollPrize/villa/blob/f182f60/vc_reader/src/cpp/sources/surface_reader.cpp#L145-L153) and [raster construction](https://github.com/ScrollPrize/villa/blob/f182f60/vc_reader/src/cpp/sources/surface_reader.cpp#L338-L364).
2. Take the floor cell and bilinearly interpolate the stored **XYZ** coordinates. [Villa's cell test](https://github.com/ScrollPrize/villa/blob/f182f60/vc_reader/src/cpp/grid/points.hpp#L95-L138) requires four valid vertices, even at internal cell boundaries. At the final vertex use the preceding cell with fraction one. Outside the control grid, return no data. Remainders modulo 20 give the exact fractional numerators here. This preserves the grid point convention across tile boundaries. No valid pilot pixel had degenerate tangents.
3. Reorder the interpolated point to **ZYX** for the array. Villa's [surface renderer](https://github.com/ScrollPrize/villa/blob/f182f60/dinovol/dinovol_2/eval/render_surface_embeddings.py#L238-L268) gives the same level-0 registration and zero offset. Its floating token storage is a separate convention from the bucket.
4. The producer's [point-to-patch transform](https://github.com/ScrollPrize/villa/blob/4ea26d9cbfc1778c68e0875c21c1f670922deba1/dinovol/dinovol_2/ops/point_embeddings.py#L10-L21) gives continuous token indices `(zyx + 0.5)/8 - 0.5`. Thus integer token `i` represents the voxel indices from `8i` through `8i+7`, centered at `8i+3.5`. The extra half voxel occurs only when converting a voxel center to a block center. Check the native domain before clamping to the physical token extent (2425, 963, 963). The bucket stores 2448 Z positions including slab padding. Its [documented per-vector scale](https://github.com/ChaseHendrick/Scrolls/blob/main/docs/tools/dinovol-embeddings.md) belongs to each separate neighboring token. Decode active neighbors before interpolation, then normalize the interpolated vector for a cosine query.

## Geometry-only measurements

The fields were selected from geometry coverage and chunk counts before feature scoring. Both nonempty fields cross depth slab boundaries. Their token chunk sets do not intersect. They share one scroll and mesh and cannot establish between-scroll generalization.

| Field | Absolute (u,v) | Size | Geometry-valid pixels | Z chunk indices | Feature / scale pairs | Decoded bytes |
|---|---|---:|---:|---|---:|---:|
| A, interior | (256, 2304) | 1024² | 1,048,576 | 75–80 | 113 | 188,234,496 |
| B, edge | (256, 1152) | 512² | 150,816 | 70–72 | 21 | 34,981,632 |
| C, outside | (0, 0) | 256² | 0 | none | 0 | 0 |

The byte counts assume 24 × 12 × 12 cells per chunk, 480 int8 components plus one float16 scale per cell. They describe decoded payload sizes. Network traffic also depends on compression, missing objects, redirects and metadata. C should trigger no feature reads. A8 takes `[::8, ::8]` on A for a 128² sample at the same origin.

For an offline check from the study directory, run

```powershell
.venv/Scripts/python.exe -B geometry_work/audit.py ../fibers/reuse/frame841/originals evidence/keys.json
```

The independent calculation forms all four area weights as integers on the original float32 XYZ planes and divides their sum of weighted coordinates by 400. Maximum absolute coordinate disagreement was 1.819 × 10⁻¹² voxel across every valid pixel of A and B. All three masks agreed exactly. Direct enumeration of the lower and upper token neighbors reproduced all 134 planned chunk addresses. Splitting the fields into 123 × 187 windows with partial final tiles preserved every coordinate and mask bit. Corruption, unexpected sidecars, the wrong frame, excessive window dimensions, negative starts, missing quads and the exact final vertex are covered. An additional NumPy float32 reconstruction of the [nested interpolation](https://github.com/ScrollPrize/villa/blob/f182f60/vc_reader/src/cpp/sampling_math.hpp#L140-L146) differed by at most 0.00212 voxel. This last comparison estimates sensitivity to rounding. It does not certify bitwise identity with a compiled native reader.

The SHA-256 digests of the row-major uint8 geometry masks (0 or 1) are

| Field | SHA-256 |
|---|---|
| A | `ee78cd29d3a534713b36e6ff6fa3668c8a8f851a542d5eb2401c25ca4e057d02` |
| B | `06c7b8e682474e6ee94e8a82b5ab0ed0f6b37fe6bed3dfc5c503265ea4ce77bc` |
| C | `de2f256064a0af797747c2b97505dc0b9f3df0de4f489eac731c23ae9ca9cc31` |

## Attribution and changes

Geometry from Vesuvius Challenge, Giorgio Angelotti and coauthors, *CT Scans of Herculaneum Papyri*, ESRF Grenoble, [project citation guidance](https://scrollprize.org/data#how-to-cite). [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The coordinate windows and masks are derived through the interpolation and reordering above. The public meshes remain unchanged. Credit Chase Hendrick (SharpMeow) for [the precomputed DINOVOL bucket](https://huggingface.co/buckets/SharpMeow/dinovol-embeddings) and the Vesuvius Challenge DINOVOL and Villa contributors. The loader, audit and notes were prepared with OpenAI Codex. This private check establishes numerical registration only. It does not evaluate ink, text or the accuracy of the underlying segmentation.

