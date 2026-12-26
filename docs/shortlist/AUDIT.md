# Independent accounting for existing shortlists

This audit checks returned locations and their scores. It never selects
queries, computes feature vectors or chooses the shortlist. Apply it to
already available cosine fields. This is a retrospective study of a search
interface. Reusing a mesh, token lattice, feature snapshots or old maps
does not produce new independent physical evidence. Geometric breadth and
nonoverlapping interpolation inputs do not establish semantic diversity,
correct retrieval, ply identity or readability.

## Audit interface

`audit.metrics(scores, zyx, valid, click_zyx, rows, k, *, origin_uv, click_uv)`
uses a unit-step H × W floating cosine field, H × W × 3 native level-zero
ZYX coordinates and an H × W boolean mask. Scores are finite on the mask
and NaN outside it. Supply absolute (u,v) origin and click, with the
query's native coordinate even when querying from another field. Each hit
is (zero-based flat index, original score, one-based raw rank). Ranks refer
to the full valid field before exclusions. The caller verifies full rank
order and ties. The audit checks range, uniqueness and original scores.
It does not mutate the supplied maps. K must be between 1 and 10.

| Metrics | Interpretation |
|---|---|
| `max_n16`, `max_n8`, `max_n32` | Largest subset of returned hits separated by at least the stated Euclidean distance in native voxels from the query and from every other member. The query is excluded from the count. All subsets are considered. |
| `max_token_disjoint` | Largest subset sharing no active interpolation address with one another or with the query. |
| `query_shared`, `shared_pairs`, `token_union` | Hits overlapping the query, unordered overlapping hit pairs, and the size of the returned hits' address union. |
| `uv32_cells` | Occupied 32 × 32 UV tiles, with a fixed global origin at (0,0). |
| `min_native_pair`, `min_uv_pair` | Minimum Euclidean spacing among returned hits, in voxels or pixels respectively. |
| `median_native_nn`, `median_uv_nn` | Median, over returned hits, of the nearest other returned hit's distance. |
| `min_native_query`, `min_uv_query` | Smallest Euclidean distance to the click in the stated units. |
| `valid_count`, `eligible_count`, `no_data` | Supported field size, supported size after removing the exact query UV, and an indicator that no such reference remains. |
| `k`, `filled`, `unfilled`, `fill_rate` | Requested, returned and empty counts, and fraction of slots filled. |
| `cosine_regret`, `worst_slot_loss` | Mean over K slots and maximum single-slot cosine drop relative to the raw prefix. Both lists are sorted by score and padded with −1 to length K. |
| `paired_loss`, `worst_loss` | Mean and maximum drop on returned slots only, compared with the same number of top raw scores. |
| `last_raw_rank` | Largest original rank among returned hits. |

The raw reference removes only the exact query UV. It retains neighbors
and all their similarity scores. Padding is a declared accounting penalty,
never a data value. An empty reference and an empty return have zero
padded regret by construction. Report those cases separately and do not
count them as successful retrieval. Undefined distances, filled-only
losses and absent last ranks use JSON null.

Global token addresses are reconstructed directly from the original
coordinates. Map each axis by (coordinate + 0.5)/8 − 0.5, clamp to the
physical token lattice, and count corners with strictly positive float32
trilinear weights. A zero-weight corner cannot cause overlap. Addresses
are global ZYX tuples, avoiding local-ID aliasing across independently
indexed fields and avoiding signed 32-bit flattening overflow.

Run `python -B -m unittest -v shortlist_tests.test_audit` from the repository root with NumPy.
The tests create synthetic arrays only.
