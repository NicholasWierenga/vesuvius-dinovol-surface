# Matched shortlist controls

`baseline.controls(scores, zyx, valid, click_zyx, k, *, origin_uv, click_uv)` ranks one target field of a `Study.query` result. Pass the corresponding `SurfaceIndex.zyx`, `SurfaceIndex.mask` and `SurfaceIndex.uv`. The click may be in another field. Both fields must use the same absolute UV convention with unit steps, and the same registered, isotropic level-zero voxel frame. This implementation uses NumPy only.

Every method starts with the same candidates, the valid positions with finite scores. Each candidate and the click need a finite ZYX position. The raw order is descending score with the smaller row-major flat index first on ties. The output is a dictionary of lists of `(flat_index, score, raw_rank)`. Rank starts at one **before** removing the exact query UV from suggestions. Each list ends at k or exhaustion. The shortlist never pads or repeats entries. The implementation sorts once and streams through the whole order in blocks, so a block size does not impose a candidate limit.

| Key | Selection rule |
|---|---|
| `raw` | Take the first k remaining candidates. |
| `peaks3` | Keep only candidates ranked first within their clipped 3 × 3 neighborhood in the original map. Include the click in the neighborhood comparison, then exclude it from output. |
| `uv16`, `uv32`, `uv64` | Greedily exclude the closed square of radius 16, 32 or 64 absolute UV pixels around each anchor. Maximum axis difference must be strictly greater than the radius. |
| `xyz8`, `xyz16` | Require Euclidean displacement of at least 8 or 16 native voxels from every anchor. |
| `linf16` | Require maximum native axis displacement of at least 16 voxels from every anchor. |
| `floor2` | Require maximum axis difference of at least two between lower token bins for a candidate and every anchor. |

Each greedy list starts with the query as its only anchor and adds each accepted candidate as an anchor. The local maximum rule breaks ties within each 3 × 3 patch. A winding plateau can have more than one local winner. None of the methods reads feature vectors, token IDs, interpolation weights or labels. A method can return fewer than k candidates. Compare counts along with scores and ranks.

## Why the two maximum-axis controls matter

For `floor2`, compute each native lower bin as `floor(clip((zyx + 0.5) / 8 - 0.5, 0, [2424,962,962]))` for this specific level-zero grid. Each trilinear axis can use at most that bin and its successor. If lower bins on one axis differ by two or more, no interpolation vertex can be shared. For non-clamped samples with all eight weights positive, this condition is also necessary. It can therefore equal a more detailed support check. Exactly zero weights, including at a clamped boundary, can make the lower-bin rule reject extra candidates.

In the physical grid used here, an interior token can have positive influence only within eight native voxels of its center on each axis. The clamped boundary intervals are narrower than sixteen voxels. Thus requiring a difference of at least sixteen on any native axis is another sufficient separation rule. Euclidean distance of sixteen alone has no such guarantee since that distance can be distributed across axes.

These comparisons describe score concentration and geometric separation. They do not measure whether locations depict the same material. Run the synthetic checks with `python -B -m unittest shortlist_tests.test_baseline`. No real score maps are needed.
