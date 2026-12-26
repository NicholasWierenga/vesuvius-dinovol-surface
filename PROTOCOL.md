# Frozen design before reading features

Private CPU pilot for PHerc. 841, L0 20250821151531 (9.366 µm isotropic), TIFXYZ 20260220213127. All points use absolute full-resolution UV pixel indices, bilinear complete native quads, zero normal offset. No learned parameter, supervised task or semantic claim. Restrict to the public int8 480-channel tokens with float16 per-cell scales. SharpMeow metadata SHA256 392aeda7b1cd21a9ad67311fb1d871efa5f81feba3e4e808e84671e14f1e177a, producer Villa 4ea26d9cbfc1778c68e0875c21c1f670922deba1.

## Windows chosen on geometry and cost alone

* A starts at (u,v)=(256,2304), shape 1024 × 1024, continuous valid surface. It tests a full-size zero-offset tile.
* B starts at (256,1152), shape 512 × 512, disjoint z chunks. It tests a real broken boundary with invalid quads.
* C starts at (0,0), shape 256 × 256, expected blank. Require no data requests and explicit no-data behavior.
* A8 uses every eighth UV row and column in A. This is a fixed-footprint consistency check, not 1024² at a larger footprint or synchronized CUDA testing.
* No sliding to a more favorable field. First 16 probes per nonempty field chosen as the central pixel first and the other locations by regular 4 × 4 cell centers in row-major order, taking the closest unused geometry-valid pixel by squared Euclidean distance with row-major tie breaking. If a feature there is invalid record it and use closest supported replacement. No value-based selection.

## Contract

Map voxel indices to token coordinates via (ZYX + 0.5)/8 − 0.5, clamp in-volume points to physical tokens [0..2424, 0..962, 0..962], exclude out-of-volume points and padding. Compute x-fastest trilinear weights. Each active corner must have finite positive scale and nonzero q. Unknown chunk or unverifiable bytes are errors. Require reconstructed norm >1e-8. Zero-weight invalid corners are ignored. Interpolate q × scale before normalization, use cosine with the normalized clicked vector. Invalid output is NaN plus explicit mask. Pixel values have no demonstrated relation to ink or text.

## Evaluation

Check whole masks and 16 score maps against a streamed, correctly dequantized float32 control. Check against independently computed float64 native-coordinate results at deterministic seed 841, up to 4096 sampled pixels plus clicks and boundaries. Require exact support, NaN agreement, max absolute score discrepancy <2e-5 and self-similarity within 2e-5. Stress zero, tiny and nonfinite scale, cancellation, nonunit vectors, missing cells, axes, last edges, negative and padded coordinates, empty input, corrupt cache, cap before allocation or network. Compare deliberately wrong omitting relative scales, no final normalization and a half-voxel shift on supported samples to quantify why conventions matter.

Measure separate fresh CPU processes, one numerical thread, identical plan and local chunk reuse for every method. Record live cold network body bytes and calls once, compressed file reads and decoded bytes, full preparation time, first useful result, 15 subsequent single clicks, 16 fused clicks, CPU, wall time and process peak RSS. Use three runs for main competitive comparisons (median), single exploratory runs for slow tiled/gather controls if needed. Exclude test-oracle and plotting time. Report dense output lower bound before running, never allocate a full H×W×480 feature image. Separate true network cold, local process cold (OS cache uncontrolled), and repeated clicks with no I/O. No CUDA, cross-hardware comparison, or claims about vc_reader timing.

Proceed only with useful scientific software. A practical win would be <100 ms median warm click on A within 1 GiB process peak and at least a 2× reduction in cumulative compute vs correct re-interpolation over 16 sequential clicks, plus an explicit comparison to the stronger cached-norm and fused-batch controls. Adopt the simpler method if it wins. No novelty claim for projection algebra or resolving #2968. Report any loss vs best alternative, including break-even and limits. Stop if no practically useful gain or a duplicate solution. Public prior art includes shi1720/scroll-feature-renderer at ad67cd2d5656cf17b548245024eaa71ea691adf9 which already handles q × scale on real surfaces, but emits feature tensors.

Live pilot constrained to authorized pairs. Anonymous serialized fetch only, preflight and ledger with conservative caps (target 260,000,000 response body bytes, 580 HTTP GETs with redirects for 134 pairs plus metadata, hard total under 512 MiB), no model, raw scans, label, text, annotation or training downloads. Refuse broad unbounded inputs. No redistribution of fetched features.
