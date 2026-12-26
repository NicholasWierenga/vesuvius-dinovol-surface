# CPU controls for repeated surface similarity

These controls test whether a cheaper method helps someone who moves a probe around one registered surface. All methods share the same geometry, eight-corner stencils and compact table of requested vertices. They receive `int8` vectors and each vector's own `float16` scale from [SharpMeow's release](https://github.com/ChaseHendrick/Scrolls/blob/847d6855a179c43bea87c5fcd4f0b5ecf0a41842/docs/tools/dinovol-embeddings.md). The common loader fetches, decompresses and selects vertices once. No control writes a dense feature volume or rereads chunks per click.

For a row of trilinear weights `w`, let `X[j] = float32(q[j]) * float32(scale[j])` at each vertex. A valid surface feature is `f = w @ X` with `||f|| > 1e-8`. For unit query `p`, its cosine is `(f @ p) / ||f||`. Interpolating unit-vector cosines alone drops the per-pixel denominator. Applying a single scale to a mixture changes its direction when the original scales differ.

| Control in [controls.py](../controls.py) | Work performed | Why include it |
|---|---|---|
| `GatherBank` | NumPy gathers eight corners into a reusable 96-row buffer and contracts them by `einsum`. | A portable vectorized interpolation control. Its largest default gather holds 1,440 KiB. |
| `TiledBank` | SciPy compresses the trilinear matrix by row (CSR). Each 256-row block multiplies the decoded vertex table and scores all available queries at once. | A strong tiled implementation without the eight-corner feature buffer. Each default block yields at most 480 KiB of reconstructed features. |
| `ReuseBank` | The same tiled pass computes inverse norms once. A new query matrix `P` then costs `W @ (X @ P.T)` followed by row scaling. | A straightforward alternative for repeat clicks. It spends extra memory on decoded vertices to avoid per-query conversion. |

All three cache row norms after the first vector pass. A missing, zero or malformed active corner invalidates the row. A zero-weight corner has no effect. An invalid output has both a false mask and NaN score. A valid score of zero remains distinguishable. Each bank accepts at most 1,048,576 rows, 131,072 compact vertices and 64 prototypes per call. The score allocation is at most 256 MiB. Inputs are borrowed and must remain unchanged.

## Numerical tests

The triangle inequality gives a per-row upper bound `U = sum(w[j] * ||X[j]||)`. For supported rows whose reconstructed norm is at most `U/8` or at most `2e-8`, the controls recompute the vector and cosine in batches of up to 64 rows with compensated float64 summation. The clicked feature uses the same high-precision path. Normal results use float32, including the normalized query matrix. Scores are clipped to the cosine range.

One deliberately severe test places a tiny two-channel vector between large opposite terms. The first and third vectors have respective channel-zero codes +127 and −127, both with scale 65,504 and weight 0.5. The middle vector starts with codes (1, 1), scale 1 and weight 1.2e−8. Its unit direction must be (1/√2, 1/√2). Ordinary float64 accumulation missed one coordinate by about 0.00315 on the test machine. Neumaier summation corrected it. This is an arithmetic stress case. No assertion is made about its frequency in the public features.

Run the controls against the independent float64 oracle with the following offline command in the study environment.

```powershell
.venv/Scripts/python.exe -B -m pytest -q -p no:cacheprovider -k controls test_numerics.py
```

## Interpreting costs

For field A, 46,428 decoded 480-component vertices occupy 89,141,760 bytes (85.012 MiB). The two 1,048,576 × 8 stencil arrays occupy another 64 MiB. After preparation, the CSR controls retain about 159.012 MiB in arrays including the stencil, plus indices of exceptional rows. `memory_bytes()` excludes the caller's original quantized table, interpreter, BLAS state, allocator overhead, temporary arrays and returned scores. Use process peak RSS for the end-to-end memory comparison. A hypothetical full 1,024 × 1,024 × 480 float32 layer occupies 1,920 MiB. A tiled implementation need never allocate that layer.

For each timing, construct a fresh object on the same deduplicated inputs. Keep BLAS threads fixed at one. For the two streaming controls, call `prototype(i)` for a predetermined click, then `score(p)` before inspecting `valid`. Asking for the mask first triggers a full norm pass. For the cached control, charge that pass to construction. Charge any required preparation to time-to-first-map. Time the other clicks separately. For a known-upfront batch, pass all prototypes together so each tile is reconstructed just once. A later fused pass with cached norms measures warm batch throughput. Label these cases separately.

The speed of an independent control does not measure the speed of [Gupta's full-channel renderer](https://github.com/shi1720/scroll-feature-renderer/tree/ad67cd2d5656cf17b548245024eaa71ea691adf9) or address the CUDA timing request in [Villa #2971](https://github.com/ScrollPrize/villa/pull/2971). Similarity measures feature agreement only. See the [study protocol](../PROTOCOL.md) and [provenance, CC BY-NC terms and AI disclosure](rights.md).
