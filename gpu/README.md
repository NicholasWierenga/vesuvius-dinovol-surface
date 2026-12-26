# CUDA comparison for a single surface window

On the 1,024 × 1,024 interior window, **compressed sparse row (CSR) multiplication returned a warm cosine map in 2.270 ms**. Projection took 3.125 ms and used 319 MiB of recorded peak allocation versus 460 MiB for CSR. On the smaller boundary window, dense caching saved 0.094 ms per warm click over CSR while using 577 MiB versus 130 MiB. These results describe one GPU and two windows on the same PHerc. 841 surface.

**Never transfer a click ID from A to B or from B to A.** An ID is a flat row-major address in one window. Twelve of A’s 16 IDs exceed B’s size. Even an in-range ID selects a different position. The [two-window CPU query API](../README.md#connect-a-click-handler-or-notebook) computes one source vector and applies it to both windows. The basic [viewer](../VIEWER.md) uses one selected field. The [linked viewer](../LINKED_VIEWER.md) uses the two-window CPU method. Neither interface uses CUDA. This comparison measures only queries within the source window.

## What was timed

All times are milliseconds and include returning float32 scores to the host. **Build + 16** includes cache construction, the first map with its mask, then 15 successive maps. **Warm one** is the median of 16 individually synchronized calls after setup. **Fused 16** submits all 16 known clicks together on a warm cache. Each A and B row reports the median of three rotations in one process. Peak is the largest recorded PyTorch allocation in MiB, including common tensors.

| Session | Window | Method | Build + 16 | Warm one | Fused 16 | Peak MiB |
|---|---|---|---:|---:|---:|---:|
| Initial | A | Tiled | 1,770.982 | 105.670 | 118.505 | 340.2 |
| Initial | A | Dense | 195.283 | 3.965 | 26.245 | 2,200.0 |
| Initial | A | Projection | 152.737 | 2.812 | 24.048 | 318.9 |
| Initial | B | Tiled | 407.458 | 26.165 | 30.544 | 143.4 |
| Initial | B | Dense | 53.693 | 1.148 | 4.645 | 577.4 |
| Initial | B | Projection | 62.807 | 2.072 | 5.636 | 129.7 |
| Initial | A8 | Tiled | 61.010 | 3.323 | 3.611 | 166.7 |
| Initial | A8 | Dense | 9.354 | 0.233 | 0.960 | 165.7 |
| Initial | A8 | Projection | 31.215 | 1.889 | 1.392 | 165.7 |
| Supplement | A | CSR | 169.900 | 2.270 | 24.060 | 460.0 |
| Supplement | A | Dense | 229.374 | 5.022 | 23.330 | 2,200.0 |
| Supplement | A | Projection | 164.452 | 3.125 | 26.569 | 318.9 |
| Supplement | B | CSR | 61.194 | 1.608 | 5.222 | 129.7 |
| Supplement | B | Dense | 66.130 | 1.514 | 4.999 | 577.4 |
| Supplement | B | Projection | 70.097 | 2.139 | 6.239 | 129.7 |
| Supplement | A8 | CSR | 26.815 | 1.245 | 1.759 | 165.7 |
| Supplement | A8 | Dense | 10.566 | 0.301 | 0.579 | 165.7 |
| Supplement | A8 | Projection | 33.343 | 1.894 | 2.041 | 165.7 |

Compare methods **within a session**. The initial process rotated tiled, dense and projection. A separate process compared CSR, dense and projection after an untimed tiled reference. On A, CSR beat projection in all three warm 16-click sequences and only one of three sequences including the build. On B, dense beat CSR in all three warm sequences and only one of three with the build.

In the initial process the first tiled call on A took 16.33 seconds. In the supplement, building CSR and returning its first 16 maps on A took 490.47, 169.90 and 159.70 ms. Omitting the first rotation for every method reverses the small projection advantage over CSR for this measure. All rotations remain in the table.

Recorded imports and CUDA initialization took 2.393 and 2.235 seconds respectively. Local preparation and upload added 1.708 and 1.763 seconds for A, and 0.289 and 0.315 seconds for B. These shared costs, network acquisition, verification and display are outside the table. All click IDs were resident before scoring. No cold-start or viewer speedup follows.

## Reproduction protocol

1. Use authorized local inputs from the [study protocol](../PROTOCOL.md) and the original 16 ordered probes per populated window in the [field plan](../evidence/plan.json). The w00 surface is registered to volume `20250821151531` at 9.366 µm. A starts at absolute (u,v) = (256,2304), with 1,048,576 of 1,048,576 pixels supported. B starts at (256,1152), with 150,816 of 262,144 supported. A8 takes every eighth A row and column, remaps the same positions exactly, and has one exploratory rotation per process at 128². Empty C skipped upload and scoring in both processes.
2. Use complete bilinear mesh quads at zero offset. Convert voxel centers to token indices by `(zyx + 0.5)/8 − 0.5`. For each positive-weight corner, multiply its 480 int8 components by its own float16 scale before trilinear interpolation. Require a nonzero code and finite positive scale there. Normalize the mixed vector once. Unsupported geometry or a norm at or below 10⁻⁸ gives NaN plus a false mask.
3. **Tiled** reconstructs up to 16,384 vectors at a time on every call. **Dense** stores a normalized vector per pixel. **Projection** caches inverse norms, dots unique token vectors with the normalized clicked vector and interpolates the scalar results before applying the inverse norm. **CSR** stores the positive interpolation weights divided by each row’s norm as a sparse matrix and multiplies it by the token scores. CSR shares projection’s norm calculation. PyTorch labels CSR support beta.
4. Use synchronized wall time around each call. The measurements used Windows, one RTX 5080 Laptop GPU, PyTorch 2.9.1+cu128, CUDA 12.8, FP32 inference, TF32 disabled and one CPU thread. Keep the common arrays resident across methods. Peak counters cover construction, first return and warm work. The reset before warm testing may miss a transient peak during intervening calls. Driver and host memory are excluded. These measurements cannot enforce a memory ceiling.

All 42 method runs passed the 0.00002 error criterion. The largest recorded difference against tiled was 1.669 × 10⁻⁶. Independent float64 reconstruction sampled 4,096 locations in each of A and B, with 102,320 finite score comparisons, matching support and maximum error 1.053 × 10⁻⁶. A8 used its prepared arrays for all 262,144 float64 comparisons, with maximum error 1.238 × 10⁻⁶. These checks concern feature similarity. They establish no ink detection, text reading or acceleration of Villa’s reader.

## Check the table offline

[Rotations](rotations.csv) contains one row per method run, ordered by session, window and method. Rotation and position start at one. [Summary](summary.csv) gives the table values before display rounding. Timing and added persistent cache use medians. Allocated and reserved peaks and maximum absolute errors use maxima. Run this Python code from the project root to verify the aggregation. It requires only the standard library and does not run a device benchmark.

```python
import csv
from itertools import groupby
from statistics import median

def read(name):
    with open("gpu/" + name, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))

header, *runs = read("rotations.csv")
out = [header[:3] + ["runs"] + header[5:]]
for label, group in groupby(runs, key=lambda row: row[:3]):
    rows = list(group)
    values = []
    for i in range(5, len(header)):
        reduce = max if header[i] in {"peak_mib", "reserved_mib", "tiled_error", "reference_error"} else median
        values.append(str(reduce(float(row[i]) for row in rows)))
    out.append(label + [str(len(rows))] + values)
if len(runs) != 42 or len(out) != 19 or out != read("summary.csv"):
    raise ValueError("Inconsistent comparison tables")
print("Verified 42 runs and 18 summary rows")
```

## Credits

The Vesuvius Challenge and G. Angelotti and coauthors supplied the PHerc. 841 scan reference and geometry. Chase Hendrick / SharpMeow (© 2026) supplied the precomputed features based on the Vesuvius Challenge DINOVOL authors’ work. The study selected, dequantized, interpolated, normalized, masked and compared those features. See the [project notices](../NOTICE.md) and [CC BY-NC 4.0 terms for the source data](https://creativecommons.org/licenses/by-nc/4.0/).

OpenAI Codex and AI agents wrote and checked the experiment, analysis and original aggregation example for this project. No independent human verification is claimed. See the [project software terms](../LICENSE). This supplement grants no additional rights to software, models or data and contains only measurements, documentation and the aggregation example.
