# Ten review slots on two local fields

**The main benefit is navigation.** One click yields a set of inspectable, replayable addresses. The simple neighboring-bin rule returned the same ordered ten locations as exact greedy support exclusion on all 48 real lists. No new retrieval method or improvement in scientific accuracy is established.

The baseline Study already produces both maps, and the updated linked viewer already switches between them. The extra action is to visit separate score-ranked sites in the visible map while retaining the current query. The measurements below evaluate candidate lists, not human time saved.

## Retrospective comparison

The [plan](STUDY.md) was fixed before querying. We reused the two original w00 windows. The earlier examples and pilot motivated this check and are spent. We reserved 12 supported clicks per field using fixed spatial strata, geometry, masks and exclusion of known prior click neighborhoods. The first eight per field were measured first. The remaining four per field were opened only after primary addressing and replay checks passed. Each source click was scored once for both fields during evaluation. This gives 24 cross-field and 24 within-field lists per method. No clicks were discarded. These are related measurements from existing fields, with no new material or human judgments.

A slot is one of ten returned positions. **Disjoint count** is the largest subset sharing no positive-weight input token with the query or another member. **Spacing count** is the largest subset at Euclidean distance at least 16 native voxels from one another and from the query. These subsets may differ. Both were found by checking all necessary subsets of the ten slots. Full lists meet the disjoint criterion in all ten positions. Cosine loss averages the difference from the raw top ten after sorting the ten scores in each list. The exact query UV itself is excluded. Every method filled all slots here. Unfilled slots would be scored as −1 and logged separately.

### Cross-field, 12 clicks in each direction

| Method | Mean disjoint count | Full lists / 24 | Mean spacing count | Mean cosine loss | Mean deepest rank |
|---|---:|---:|---:|---:|---:|
| Raw score order | 1.08 | 0 | 1.08 | 0 | 10 |
| Ordinary 3×3 peaks | 6.04 | 0 | 5.50 | 0.0535 | 1,054 |
| UV exclusion ±16 | 9.00 | 5 | 9.21 | 0.0662 | 1,832 |
| UV exclusion ±32 | 9.96 | 23 | 9.88 | 0.0955 | 4,543 |
| UV exclusion ±64 | 9.96 | 23 | 9.96 | 0.1241 | 10,518 |
| Native Euclidean ≥8 | 4.46 | 0 | 4.29 | 0.0330 | 548 |
| Native Euclidean ≥16 | 8.88 | 5 | 10 | 0.0635 | 1,582 |
| Native maximum axis ≥16 | 10 | 24 | 10 | 0.0704 | 2,015 |
| Lower-bin difference ≥2 on one axis | 10 | 24 | 6.96 | 0.0590 | 1,388 |
| Greedy positive-token exclusion | 10 | 24 | 6.96 | 0.0590 | 1,388 |
| Score-blind 2×5 spatial grid | 10 | 24 | 10 | 0.5008 | 538,107 |

Mean raw overlap was 43.63 of the 45 possible pairs. Ordinary local peaks still averaged 7.04 overlapping pairs. Peaks retained more cosine than exact greedy on 18 of 24 cross-field lists. The maximum-axis rule met both requirements at a mean additional cosine cost of 0.0114 over greedy. All 24 cross-field queries paid some extra cost, ranging from 0.0022 to 0.0306 per list. A native Euclidean radius of 16 alone permits diagonal displacement across overlapping neighborhoods. UV separation is affected by how the surface is parameterized.

### Replication and adverse cases

| Cross-field panel | Queries | Raw disjoint count | Peaks disjoint count | Greedy cosine loss | Maximum-axis loss |
|---|---:|---:|---:|---:|---:|
| Initial | 16 | 1.00 | 5.94 | 0.0643 | 0.0756 |
| Reserved | 8 | 1.25 | 6.25 | 0.0486 | 0.0601 |

The two fields had different costs. Greedy A→B lost 0.0680 cosine on average, B→A lost 0.0501. A single slot lost as much as 0.2873. The closest greedy cross-field pair was 8.84 voxels apart. Some lists contained only six hits meeting the 16-voxel spacing test. The maximum-axis rule's worst slot lost 0.3115. A separation metric that a rule enforces is a contract check, not a measure of relevance.

In the 24 **same-field** lists, every raw top-ten hit shared at least one input with its query, even after removing the click itself. Raw disjoint count was zero. Greedy reached ten, but lost 0.1344 mean cosine and retained only 4.96 slots meeting the 16-voxel test, as few as three. Losses were 0.0799 on A and 0.1890 on B. Maximum-axis spacing reached ten in both metrics at mean loss 0.1744, including 0.2435 within B. The worst greedy slot lost 0.4405. Greedy is a ranking heuristic with no global optimum guarantee.

The [aggregate CSV](comparison.csv) includes both panels and each direction, nearest distances, raw rank, token union, pair counts, overlap with the query, 8/16/32-voxel breadth, UV coverage, unfilled positions and losses. The scoring and mask contract is in [AUDIT.md](AUDIT.md).

## Reuse across queries

Overlap suppression starts fresh for each query and each target list. In an additional retrospective count, 111 of 240 default cross-field hits shared an input token with a hit on another list in the same target field. This affected 73 of 120 hits from A to B and 38 of 120 from B to A. Two records repeated an exact position from another list. The count includes each affected hit once, regardless of order. It is a measure of shared inputs, not the number of duplicate locations.

## Replay and resource checks

* A separate full stable sort with Study's stored weights and local bank IDs matched the exact greedy list element by element on all 48 targets. The two fields' native token bounding ranges were checked disjoint first. The operator always uses global int64 token addresses. Compact IDs from different banks cannot be compared directly.
* All 48 default-mode private receipts and 480 hits matched fresh Study queries and reranking with exact float32 score digests, masks and positions. A separate integration pass compared the two packaged choices against their predeclared controls, with identical ordered rows on all 48 lists per choice. It did not create additional independent observations. A real paired-data test exercised 40 navigation steps and four saves without a renderer, blocking rescoring and reselection during navigation and save. All four receipts replayed. Only generated fields were used in Matplotlib callback tests. No human reviewer or interactive desktop was tested.
* Field A had 1,048,576 supported features. B had 150,816 of 262,144. A blank C geometry returned no hits under the explicit empty mask. Invalid B and out-of-window source clicks were rejected. Grid parity tests covered 34,598 generated rows across float32 and float64 with zero, subnormal and boundary weights.
* On one Windows CPU process per panel with a single numerical thread, portable Study preparation took 2.172 and 2.165 seconds. Warm median query time for **both** maps was 35.0 ms in each panel. Primary postprocessing medians after the first call were 16.4 ms for A and 6.0 ms for B. Reserved medians were 16.4 and 6.1 ms. Total observed process peaks were 255.8 and 254.4 MiB including controls. Timings exclude imports, display refresh and receipt saving from the query and shortlist intervals. OS cache state was uncontrolled.
* Spacing was packaged after evaluation as a direct implementation of the predeclared maximum-axis comparator. In a follow-up parity pass using the same queries, median selector-only times were 16.7 ms on A and 6.2 ms on B for default, and 18.5 ms and 8.0 ms with spacing. These are single-machine observations. They do not establish a speed advantage against other implementations, or a faster human review.

This study makes no claim of generalization, physical independence, scientific retrieval quality or priority for simple suppression rules. Treat it as an optional local workflow improvement.
