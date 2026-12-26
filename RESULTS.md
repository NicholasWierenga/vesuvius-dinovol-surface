# What changes when a researcher moves the click?

**The index is useful when memory or time to a first map matters.** In the strongest direct comparison on the large window, the compiled int8 index lowered median peak working set by 71.3 MiB and the 16-click local run by 0.36 s. Keeping a decoded float32 table after the same Gram setup gave almost identical time, but needed 61.6 MiB more peak memory. On the smaller window the three peaks were effectively tied. Clicks after setup were sometimes faster with decoded vertices.

This is a CPU implementation of one operation on precomputed, openly identified noncommercial data. The operator exports scalar maps with exact support and absolute UV positions. It does not solve multichannel rendering in general, establish visual interpretability or address the synchronized CUDA request on [Villa #2971](https://github.com/ScrollPrize/villa/pull/2971). No speedup over another author's executable is claimed.

## What was measured

One Windows x86-64 system with an Intel Core Ultra 9 275HX, Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and one numerical thread. GCC 16.1.0 built the optional C kernels with normal floating-point rules. The registered w00 windows cover disjoint Z slabs of one scan. A and B start at absolute UV (256,2304) and (256,1152). C at (0,0) is entirely invalid. A8 subsamples A at step eight, preserving its footprint. [Protocol](PROTOCOL.md) SHA-256 `647decc961a57fec123e78d67d4495939d2a3e8916d3267525e7a5526d4e80d4` was recorded before downloading the features.

Each fresh process built the same stencil, read each compressed chunk pair once, and gathered only the required vertices. The clock starts before loading the mesh and ends with the returned scalar array. It excludes interpreter startup, imports, plan parsing, networking, plots, TIFF export and the viewer. Peak means process high-water working set through the sequential queries. Timings are medians of three fresh processes except the slow gather and tiled sequential controls, each run once. Warm means the median over clicks 2–16 within each run and then across runs. The fused column measures a separate fresh process given all clicks at once. The OS file cache and other workloads were uncontrolled. Runs overlap in range. No significance test or workstation-wide speed guarantee is implied.

### Predeclared workload

| Field and method | First local s | 16 local s | 16 CPU s | Warm ms | Peak MiB | Fused 16 s |
|---|---:|---:|---:|---:|---:|---:|
| A · NumPy gather | 2.966 | 25.054 | 24.828 | 1474.56 | 238.6 | 3.648 |
| A · Tiled CSR | 2.942 | 24.594 | 24.406 | 1447.13 | 240.8 | 3.512 |
| A · Cached norms and decoded vertices | 3.048 | 3.310 | 3.250 | 17.00 | 256.4 | 3.086 |
| A · Portable Gram | 2.024 | 2.486 | 2.469 | 30.59 | 183.9 | 2.091 |
| A · Compiled Gram | 1.359 | 1.648 | 1.625 | 18.33 | 183.5 | 1.422 |
| B · NumPy gather | 0.520 | 4.533 | 4.484 | 270.68 | 121.0 | 0.579 |
| B · Tiled CSR | 0.454 | 4.306 | 4.266 | 272.68 | 120.9 | 0.533 |
| B · Cached norms and decoded vertices | 0.470 | 0.525 | 0.531 | 3.48 | 121.1 | 0.486 |
| B · Portable Gram | 0.338 | 0.414 | 0.422 | 4.92 | 120.8 | 0.346 |
| B · Compiled Gram | 0.233 | 0.293 | 0.297 | 3.87 | 121.3 | 0.254 |

### Additional challenge after the first measurements

These runs test whether an advantage survives an equally compiled alternative. The direct control streams the 480-vector reconstruction once in C, using 32 accumulation lanes and blank-row skipping, and subsequently reuses its row norms. The hybrid uses the proposed compiled Gram setup but caches all decoded vertices. The low-memory method keeps int8 codes and individual multipliers. Compare within this table. The slower local reads here also affected the repeated compiled arm.

| Field and method | First local s | 16 local s | Warm ms | Peak MiB | Setup + 16 calls s | Fused 16 s |
|---|---:|---:|---:|---:|---:|---:|
| A · Direct compiled + reuse | 1.830 | 2.135 | 19.90 | 255.9 | 0.799 | 1.771 |
| A · Compiled Gram + int8 | 1.503 | 1.777 | 18.47 | 184.7 | 0.426 | 1.529 |
| A · Compiled Gram + decoded table | 1.527 | 1.802 | 18.28 | 246.3 | 0.442 | 1.585 |
| B · Direct compiled + reuse | 0.264 | 0.322 | 3.71 | 121.4 | 0.108 | 0.283 |
| B · Compiled Gram + int8 | 0.240 | 0.298 | 3.95 | 120.9 | 0.082 | 0.269 |
| B · Compiled Gram + decoded table | 0.275 | 0.327 | 3.70 | 121.2 | 0.091 | 0.273 |

On A, the compiled int8 method used 27.84% less peak memory than compiled direct reuse and 25.02% less than the hybrid. Its end-to-end local time was 1.20× faster than direct reuse and within 1.5% of the hybrid. The twofold compute target was met against repeated re-interpolation only. The portable operator lost warm latency to portable cached norms and also lost overall to the separate compiled direct control. At constant measured warm rates the portable advantage over portable cached norms would disappear around 69 clicks in A, well beyond the observed 16. See [independent audit](research/audit.md) for break-even assumptions, other losses, CPU and peak details. [Raw summary](evidence/summary.csv) is computed from 88 records.

## Data and memory costs

Cold acquisition took 93.94 s including startup on one connection schedule. There were 544 serialized HTTPS GETs including redirects and metadata, totaling 175,804,452 response-body bytes (167.66 MiB). This excludes transport overhead and [preliminary metadata and source review](research/store.md). The 134 pairs used 175,536,363 compressed bytes and expanded cumulatively to 223,216,128 bytes. Local reads were 147,940,836 bytes for A and 27,595,527 for B, excluding metadata. Changing the click reads zero further chunk bytes and makes zero requests. The operator cannot hide the initial network cost.

A has 46,428 unique 480-vectors for 1,048,576 output rows. B has 5,835 for 262,144 output rows, including 111,328 invalid rows. The retained sparse index uses 94.43 MiB and 20.94 MiB respectively. The full per-pixel float32 vector image alone would take 1,920 MiB or 480 MiB. That lower bound was computed before running. The CPU comparators also avoid full images. An actual materialized control was limited to the 30 MiB A8 matrix and agreed within 5.37 × 10⁻⁷. A8 still touches all 113 input chunk pairs. Lower output resolution does not necessarily save transfer.

## Accuracy gates

Every query uses its own normalized interpolation as a prototype. Every active corner contributes its own q × scale. The eight interpolation coefficients also determine the vector norm through their tiny Gram matrix. Computing one dot per distinct vertex then interpolating those scalars is accurate only with the mixed norm restored. [Algorithm and fallback](research/sparse.md) describe the blocked evaluation.

- **Whole maps.** All seven implementations had the same support and the same winning prototype across 1,199,392 supported locations. In 298 A pixels and 91 B pixels the two leading scores were within 0.00004. The maximum difference from tiled reconstruction was 7.153 × 10⁻⁷ for both sparse variants and 7.749 × 10⁻⁷ across all methods. This includes 40,841 and 5,573 rows within four voxels of a 192-slice seam. Existing discontinuities in the publisher's features are preserved.
- **Independent reference.** The float64 path starts from voxel positions, constructs weights separately, gathers by address and sums each component accurately. It checked all 16 prototypes on 4,627 sampled A and 4,616 sampled B rows, including boundary and seam cases. Of these 4,627 and 2,861 had support. Sparse batch errors were below 3.08 × 10⁻⁷. Single-query outputs and self scores were checked separately. The two exported cross-field click examples also passed [TIFF round-trip tests](evidence/roundtrip.json) with maximum sampled error below 2 × 10⁻⁷.
- **Deliberately wrong operations.** Dropping individual scales changed A cosine by as much as 0.132. Omitting normalization changed it by up to 0.408. A positive half-voxel shift on all three axes changed matched A values by up to 0.080 and lost 400 comparisons outside the compact vertex set. B lost 3,236 comparisons, including one unavailable shifted prototype. These are consequences of the counterfactual shift, not source omissions.
- **Missing and unstable data.** The real fields had no missing feature vertices. Geometry accounted for every invalid pixel. The smallest mixed norms were 0.642 and 0.700. No real row needed the cancellation fallback. Synthetic tests cover absent pairs, zero codes, invalid scales, tiny vectors, active versus zero weights, holes, edges and cancellation. Float32 weight rounding can erase a tiny residual between nearly opposite vectors before fallback. No universal exact-arithmetic claim is warranted.

## Native position sensitivity

The Python binding for compiled [Villa 54e1f07](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader) generated the alternative linear positions in CPU-only WSL. [Native evidence](evidence/villa-control.json) shows identical support. In A and B, 238 and 30 positive-corner sets changed. Using Villa positions instead of float64 bilinear positions for both endpoints changed 799,154 of 16,777,216 and 65,820 of 2,413,056 valid scores by at least 0.00002. Maxima were 0.0001623 and 0.0001513. With identical Villa inputs, the sampled independent reference differed by less than 3.79 × 10⁻⁷. A8 agreed with the corresponding Villa full-resolution subset within 5.37 × 10⁻⁷. C required no chunks. The default bicubic geometry is a different experiment. No equivalence to it is claimed.

## Interpretation

The observed benefit is lower startup cost and peak memory on the larger registered field. A correctly cached alternative can match or beat the time for subsequent individual clicks. The smaller window has a smaller gain. Initial feature transfer, measurement of geometry from other programs and screen drawing have separate costs. [Gupta’s renderer](https://github.com/shi1720/scroll-feature-renderer) already supports quantized surface rendering. [Other relevant work](research/rights.md) includes geometry reuse, channel rendering and direct feature viewers. The [separate GPU study](gpu/README.md) concerns within-window queries only.
