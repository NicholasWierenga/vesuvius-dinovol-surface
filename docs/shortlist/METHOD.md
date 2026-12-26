# Disjoint interpolation support for a review list

Call `shortlist(scores, zyx, valid, click_zyx, k, click_valid=True)` for one target field. Pass a two-dimensional floating score map, the original `(H,W,3)` native level-zero ZYX array used to build it, and the scorer's boolean mask for valid embeddings. Each call handles at most 1,048,576 pixels. `k` is an integer from 1 to 100.

Obtain the query from the same registered 20250821151531 coordinate frame. Check the click feature first. Set `click_valid=False` for a missing or unsupported query to raise an error. The operator cannot infer feature completeness from geometry alone. A missing active feature, invalid scale or degenerate interpolated norm must already have invalidated the scorer's row. Handle incomplete or unverified input chunks upstream.

The output is a list of Python tuples `(flat_index, score, raw_rank)`. Recover `(row,column)` with `divmod(flat_index, scores.shape[1])`. Raw rank starts at 1 among finite, mask-true, in-volume rows in decreasing score order. Exact ties use increasing row-major index. Rank counts candidates later skipped for intersection, including a same-field query. The selector uses the supplied score precision and allows negative scores.

## What the check guarantees

`support(zyx)` returns eight int64 IDs per sample, with `-1` for inactive corners. Each ID is a physical ZYX grid address flattened in C order with shape `(2425,963,963)`. Equal addresses refer to the same 480-dimensional input token within this frame. A point outside the native volume receives eight `-1` entries. For in-volume points, use the exact original coordinates. Saving them as float32 can change which corners participate.

The operator evaluates `(ZYX + 0.5)/8 - 0.5` in float64 and clamps to the physical grid. It multiplies the three axis factors in Z,Y,X order and rounds once to float32 as in the B8 bank. Strictly positive stored products participate, including subnormals under ordinary IEEE arithmetic. Zero-weight neighbors at a seam and zero-weight padding are ignored.

The occupied set begins with every active query token. Only rows disjoint from that set are accepted. Adding the entire accepted support before inspecting further candidates gives pairwise disjoint active tokens within a call. Rejected rows leave the occupied set unchanged. Independently produced lists can collide across calls. Greedy selection does not maximize the total score or number of candidates, and it can return fewer than requested. Default mode tests support alone. With `spaced=True`, the operator also rejects a point if its largest absolute axis difference from the query or any hit is below 16 native voxels. Both modes leave statistical dependence and retrieval accuracy unmeasured.

Ranking inspects progressively larger prefixes. Each prefix contains every score strictly above its cutoff followed by just enough tied rows in original flat order. This recovers the same stable descending sequence as a complete sort. The search continues until `k` acceptances or exhaustion. Ranking uses linear workspace in the target size. Only 4,096 candidate supports are computed at once.

## Synthetic checks

Run `python -B -m unittest -v shortlist_tests.test_distinct` with NumPy installed. Independent scalar tests cover empty and masked inputs, clipping, exact and nearby seams, float32 subnormal rounding, ties spanning successive prefixes and randomized comparisons.

From the repository root, run `python -B -m shortlist_bench.check_grid`. This compares global active IDs directly against `grid.stencil` using only synthetic coordinates. No feature arrays, model, saved scores, labels or network access are needed.
