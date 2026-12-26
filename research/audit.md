# Independent audit of the CPU pilot

An AI subagent reviewed the saved evidence and source code. This was a second arithmetic and methods check, with no new benchmarks, downloads or feature-cache reads. The evidence supports a smaller retained index and faster setup on the larger field. It does not establish the fastest steady-state click or a universal twofold speedup.

## What was checked

All 16 rows of `evidence/summary.csv` agree with independent calculations from the 88 per-process JSON records to the reported rounding. Each record matched its field's support count, local read statistics and one reported BLAS thread. The transfer ledger independently sums to 544 HTTP GETs including 272 redirects and 175,804,452 response-body bytes, of which 175,536,363 were compressed feature pairs. This excludes HTTP headers and preliminary source and metadata inspection. Fields A and B read 113 and 21 local pairs respectively, totaling 223,216,128 decoded bytes. This shared transfer is outside all local timings.

Each sequence contains 16 separate click extractions and scores. Compute time is the median of setup plus the sum of those calls per process. Local elapsed time also covers geometry, local reads, decoding and loop overhead. The timer starts after interpreter startup, imports and plan parsing. Batch elapsed time comes from distinct fresh processes with 16 queries available together. Warm time is the median of per-process medians for clicks 2–16. The process peak is the median high-water working set through the sequence, before its subsequent warm batch. It includes the runtime and geometry preparation. It is not a measurement of a two-field viewer or a GPU renderer.

## Strongest comparisons

Each supplemental row has three sequences and three fresh batches. The fast control reconstructs each valid 480-vector directly in C once for its norm, caches those norms and reuses float32 vertices. The hybrid shares the compiled Gram setup with the proposed native path and retains float32 vertices for the queries. Both are stronger comparators than reconstructing vectors on every click. All methods use identical preplanned clicks, support rules and local chunk reuse. All timings below are medians.

| Field | Supplemental method | First local s | Compute 16 s | Local 16 s | CPU 16 s | Warm ms | Fresh batch s | Seq peak MiB | Batch peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | Fast direct + reuse | 1.830 | 0.799 | 2.135 | 2.109 | 19.90 | 1.771 | 255.9 | 292.5 |
| A | Native Gram + int8 | 1.503 | 0.426 | 1.777 | 1.750 | 18.47 | 1.529 | 184.7 | 228.4 |
| A | Hybrid Gram + float32 | 1.527 | 0.442 | 1.802 | 1.781 | 18.28 | 1.585 | 246.3 | 291.5 |
| B | Fast direct + reuse | 0.264 | 0.108 | 0.322 | 0.328 | 3.71 | 0.283 | 121.4 | 120.9 |
| B | Native Gram + int8 | 0.240 | 0.082 | 0.298 | 0.297 | 3.95 | 0.269 | 120.9 | 120.7 |
| B | Hybrid Gram + float32 | 0.275 | 0.091 | 0.327 | 0.313 | 3.70 | 0.273 | 121.2 | 120.7 |

On A, native versus fast gives 1.875× compute, 1.201× local sequence, 1.158× fresh batch and 27.84% lower sequential peak. Versus hybrid the corresponding figures are 1.037×, 1.014×, 1.037× and 25.02% lower peak. The hybrid's warm fused batch was faster at 141.66 ms versus 149.80 ms. On B, native versus fast gives 1.315× compute and 1.079× local, with peak differences under 0.5 MiB. All three A warm ranges overlap. The native 16-click local range on A overlaps each competitor's range. Run order alternated, OS caching was uncontrolled, and three trials do not establish significance.

In the original series, portable sparse versus portable cached norms gave 1.575× compute and 1.331× local on A, 1.523× and 1.267× on B. A portable warm clicks were slower at 30.59 versus 17.00 ms. The native A compute result of 0.422 s versus 23.319 s for tiled repeated reconstruction clears the stated twofold target against re-interpolation. The tiled and gather sequential controls each had only one run. The target does not hold against the strongest compiled cached controls. Avoid mixing native timing across the original and supplemental series.

The dense float32 field alone would occupy 1,920 MiB on A or 480 MiB on B, an arithmetic lower bound. The measured A8 dense check used 30 MiB. The retained native array payloads were 94.43 and 20.94 MiB. Peak comparisons above are more representative of what the process needs.

## When a faster warm click could repay setup

For each method estimate the compute cost of k clicks as the median of setup plus first call, then add (k − 1) times its warm median. This removes differing local file times. The first whole click where the alternative becomes cheaper under that model is shown below. Every crossing extrapolates beyond the observed 16 clicks and is sensitive to small latency changes.

| Initially cheaper | Alternative | A | B |
|---|---|---:|---:|
| Portable sparse | Portable cached norms | 69 | 88 |
| Native | Fast direct + reuse | No crossing at measured medians | 120 |
| Native | Hybrid | 151 | 50 |

For example, on B the native and hybrid first compute times were 22.23 and 34.36 ms. The hybrid then saved about 0.25 ms per click. These are planning estimates only.

## Accuracy and limits

The seven methods agreed on finite support and the winning prototype for all valid pixels of the 16-map batch, compared with tiled scoring. The largest all-method batch discrepancy was 7.75e-7. Single-query maps were checked against that tiled batch for the five optimized methods. The independent native-coordinate float64 checks used 4,627 supported A rows and 2,861 supported B rows among 4,616 sampled B rows. The worst sampled batch discrepancy was below 5.86e-7. This validates arithmetic for shared input positions, with a common decoded token table. It cannot independently establish anatomical registration, model quality or feature semantics.

| Deliberate change at both endpoints | A median absolute error | B median absolute error | Lost comparisons A / B |
|---|---:|---:|---:|
| Omit scales | 0.00462 | 0.00367 | 0 / 0 |
| Raw dot without final normalization | 0.04080 | 0.03224 | 0 / 0 |
| Add 0.5 native voxels on all axes | 0.00893 | 0.00808 | 400 / 3,236 |

Shift errors use only jointly supported pairs. The shift required vertices outside the original compact table. On B, 42,540 surviving comparisons imply 2,836 supported rows and 15 supported clicks. This loss reflects fixed support for the counterfactual. It does not indicate missing source data. Real A and B vertices were all usable, so missing-cell and near-cancellation behavior depends on synthetic tests. No field row required the compensated fallback. Minimum regular norms were 0.642 and 0.700. For adversarial opposite vectors the initial float32 weight rounding can still remove a small residual before arithmetic recovery.

The separate Villa comparison in `evidence/villa-control.json` is material. Changing the source of positions from float64 bilinear evaluation to Villa linear samples changed 799,154 of 16,777,216 A scores and 65,820 of 2,413,056 B scores by at least 2e-5. Maximum changes were 1.62e-4 and 1.51e-4. With identical Villa positions, sampled discrepancies fell below 3.79e-7. Report which position source was used. The shared arithmetic tolerance cannot be applied across geometry conventions.
