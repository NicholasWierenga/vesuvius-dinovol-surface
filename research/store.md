# Reading the PHerc. 841 token store

**Scope.** Private noncommercial research on level 0 of `20250821151531-9.366um-1.2m-113keV-masked.zarr`. The reader accepts only the 480-channel token array and its matching scales. It reads neither a CT volume nor a checkpoint. The outputs describe feature similarity and cannot identify ink or recover text.

[Chase Hendrick / SharpMeow's bucket](https://huggingface.co/buckets/SharpMeow/dinovol-embeddings) and [release guide](https://github.com/ChaseHendrick/Scrolls/blob/847d6855a179c43bea87c5fcd4f0b5ecf0a41842/docs/tools/dinovol-embeddings.md) designate this precomputed feature release [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Credit the Vesuvius Challenge for the scan, the DINOVOL authors for the model and © 2026 Chase Hendrick for the embeddings. The pilot selects windows, dequantizes, interpolates, masks, normalizes and projects the vectors. Keep the cache private. See [source credits, terms and AI disclosure](rights.md) for the full notices. OpenAI Codex agents wrote and tested the reader.

## Coordinates and values

[Group metadata](https://huggingface.co/buckets/SharpMeow/dinovol-embeddings/resolve/PHerc0841/20250821151531-dinovol_8um_ps192_102126.zarr/.zattrs) identifies Villa revision `4ea26d9cbfc1778c68e0875c21c1f670922deba1`, teacher step 640000, robust volume-wide normalization and a ZYX volume of 19,400 × 7,703 × 7,703. The voxel spacing is 9.366 µm in each direction. The token grid has step (8, 8, 8) voxels or 74.928 µm, with block origin (0, 0, 0). The 192-voxel inference tile, 96-voxel tile stride and 32-voxel margin/ramp describe inference. They do not shift the output lattice. The producer notes possible small changes at the boundaries between independent 192-slice slabs.

* An 8-voxel block covers integer voxel indices 8i through 8i+7. Its center is index 8i+3.5, equivalently position 8i+4 in coordinates measured from the leading voxel face. The [tile blending code](https://github.com/ScrollPrize/villa/blob/4ea26d9cbfc1778c68e0875c21c1f670922deba1/dinovol/dinovol_2/eval/embed_volume.py#L437-L440) and [dense point coordinates](https://github.com/ScrollPrize/villa/blob/4ea26d9cbfc1778c68e0875c21c1f670922deba1/dinovol/dinovol_2/eval/embed_volume.py#L618-L623) make the distinction explicit. The separate 4-voxel outputs use centers 4i+1.5. They were excluded.
* For a valid native voxel-index coordinate p, map each axis to (p+0.5)/8−0.5. [Villa's point operator](https://github.com/ScrollPrize/villa/blob/4ea26d9cbfc1778c68e0875c21c1f670922deba1/dinovol/dinovol_2/ops/point_embeddings.py#L11-L48) clamps grid positions and orders corners with x changing fastest. Here bounds come from the **physical** grid 2,425 × 963 × 963. The backing Zarr shape has **2,448** z cells because slabs extend to voxel 19,584. Exclude out-of-volume points before clamping. A final partial y or x cell still belongs to the scan. See [the locked protocol](../PROTOCOL.md) for strict support and edge policy.
* [The quantizer](https://github.com/ScrollPrize/villa/blob/4ea26d9cbfc1778c68e0875c21c1f670922deba1/dinovol/dinovol_2/eval/embed_volume.py#L344-L358) derives each scale from the vector's absolute maximum divided by 127, rounded to float16. It rounds the scaled components to signed integers in [−127,127]. An all-zero vector and zero scale indicate no support. Restore each neighbor as float32(q) × float32(scale) before combining neighbors, or fold its scale into its own weight. Recompute the mixed norm before cosine evaluation. Small deviations from unit length occur even at original grid points.
* The store is Zarr v2, C order with slash separators, no filters, zero fill and level-3 Zstandard compression. A token chunk has 24 × 12 × 12 × 480 signed bytes and a matching 24 × 12 × 12 array of little-endian float16 scales. Each pair expands to 1,665,792 bytes. Chunk triples are integer token indices divided componentwise by (24, 12, 12) and rounded down. The two relative paths are `tokens_unit/Z/Y/X/0` and `tokens_unit_scale/Z/Y/X`. Compute the union over **all positive-weight corners**. Grouping by a point's containing chunk alone can miss adjacent cells.

## Reproduction and failure handling

Run in the study directory with NumPy and zstandard. Only the explicit fetch action needs requests and its urllib3 dependency. The keys file is a JSON list of chunk triples. The cold pilot used the following commands.

```text
python -B store.py plan --keys evidence/keys.json
python -B store.py fetch --keys evidence/keys.json --root cache --max-bytes 260000000 --max-gets 580
python -B store.py verify --keys evidence/keys.json --root cache
```

`plan` uses no network. The fetch action pins the root and metadata, deduplicates keys, checks remaining bounds before any transfer and performs serialized anonymous HTTPS GETs with timeouts. Each encoded payload can have one redirect to a permitted Hugging Face endpoint. There is no automatic retry. Explicitly stated limits apply cumulatively to the root's ledger. A complete rerun with the same keys verifies local bytes with zero additional GETs. Do not run two writers, delete the ledger or switch roots to evade a cap. If a crash leaves `.inflight`, reconcile the last attempted request before unlocking. Budget counts refer to response bodies, excluding headers and transport overhead. A failed attempt with unknown consumption is charged a conservative object maximum. Signed locations and redirect contents are never saved.

The [release](https://huggingface.co/buckets/SharpMeow/dinovol-embeddings/tree/PHerc0841/20250821151531-dinovol_8um_ps192_102126.zarr) is mutable. The reader pins all four metadata hashes. On first fetch it matches advertised object lengths and Xet redirect identifiers to the returned objects and records SHA-256 over each encoded file. An Xet identifier is distinct from a payload SHA-256. Subsequent reads verify against `cache/.store.json`. For the pilot key set, compare its digest to the one below before treating a fresh snapshot as identical. Internal checks alone cannot prove the identity of a later first fetch.

`LocalStore(root).gather(zyx)` takes N × 3 integer token addresses and returns int8[N,480] and float16[N] in input order. It groups reads by chunk and defaults to 262,144 rows per call with no decoded chunk cache. An optional bounded LRU retains complete pairs. Each pair is hash checked and decompressed with size and frame checks. A missing file, missing manifest entry, network error, inconsistent zero mask or invalid scale stops the read. The publisher omits fully masked chunks. This strict reader cannot distinguish a missing object from an intentional omission, so it does not synthesize support or silently fill unknown chunks with zeros. A general Zarr reader may silently fill uncached regions of this partial snapshot. Always use the manifest-aware path for measurements.

## Measured transfer, 26 December 2026 UTC

Before feature selection, direct screening used 5,994 bytes of group, array and path-listing responses plus 54,088 bytes of producer source, excluding redirects and documentation page views. The independent metadata screen did not request chunks. The pilot's cold plan covered 113 pairs in A, 21 in B and zero in C. The declared worst case was 227,266,745 body bytes and 544 GETs. The measured ledger ran from 03:35:10 UTC to 03:36:43 UTC.

| Payload | GETs | Body bytes |
|---|---:|---:|
| Metadata | 4 | 4,281 |
| Tokens | 134 | 174,838,150 |
| Scales | 134 | 698,213 |
| Redirects | 272 | 263,808 |
| **Total** | **544** | **175,804,452** |

The 134 unique pairs expand to 223,216,128 bytes in aggregate. This is cumulative decoded volume, independent of peak memory. The application can discard each complete pair after selecting the requested vectors.

| Item | SHA-256 |
|---|---|
| .zattrs | 392aeda7b1cd21a9ad67311fb1d871efa5f81feba3e4e808e84671e14f1e177a |
| .zgroup | 6aee85109b7809df90ffc6ac6675996b8d1f4bfae89a422149374cc5362838ec |
| tokens_unit/.zarray | 2e1989a5915c5588438cfd89a5d68cf00c777d86816edb1b19cf93467d254778 |
| tokens_unit_scale/.zarray | ca87bce3339284cf7ceb765086aba60c303026ac9a0b54eaf8dad6c596967d8a |
| evidence/keys.json | 5fda3aec7d2b22aeeaee5ab2c330e58eb87bb10f361ca3461be847f59f9a48d0 |
| cache/.store.json | 6db6fc8ff849a35ad0c6cec05a72a5da4b14c1febd5ce1a0a33cda5a67a55c9d |
| cache/.requests.jsonl | f6b6c74911d710f9437809593140965db28fb4cd1cc62b29d6fb82d1cbf04868 |
| embed_volume.py at producer revision | 05cb8b99b6a253cc6342afbb46239dd5bfc9f8ef97ae76067ce3c76736b2c749 |
| point_embeddings.py at producer revision | 53a5496624205b44a33a139c8ea9f4e72f17b0919ff883acfbcd1f8960ffd483 |
| store.py used for cold fetch | 1b8525ade60ff579da1c1b282f5a5e6effb8bc98bcc019c120165d12eb5a18d5 |

After the live run, the reader gained zero-request empty plans, stricter malformed-key and HTTP-header handling, and earlier size checks. These changes leave the measured pilot keys, stored bytes, decoding and interpolation unchanged. Eight synthetic offline tests exercised request caps, resume, integrity, bad redirects, status errors, order and duplicates, missing or inconsistent pairs, invalid coordinates, compressed size and metadata drift.
