# Reusing a surface for 480-channel cosine queries

[`SparseBank`](../sparsebank.py) implements one CPU index for a bounded, registered PHerc. 841 surface. It retains the quantized vertices, sparse interpolation rows and a scalar inverse norm per regular pixel. Changing a click reads no chunks and constructs no full surface feature tensor. The returned map measures agreement in DINOVOL feature space. It cannot identify ink, text, fibers or a sheet boundary.

## Use with the pinned local inputs

Run this from the study directory after preparing the verified local subset. Supply the original pinned mesh directory as `sys.argv[1]`. The example selects the center of the 1,024-square A window and returns scores and validity on that window's UV grid.

```python
import sys
from geometry import load_mesh
from fields import FIELDS, window
from sparsebank import SparseBank
from store import LocalStore

mesh = load_mesh(sys.argv[1])
zyx, mask, vertices, ids, weights = window(mesh, FIELDS["A"])
q, scales = LocalStore("cache").gather(vertices)
bank = SparseBank(ids, weights, q, scales)
i = 512 * mask.shape[1] + 512
valid = bank.valid.reshape(mask.shape)
cosine = bank.score(bank.prototype(i)).reshape(mask.shape)
```

`prototype(i)` returns the unit vector at a **flat row-major pixel index** and rejects unsupported clicks. `score(p)` accepts a real 480-vector with finite Euclidean norm greater than `1e-8`. `score(P)` also accepts a matrix of one to 64 such prototypes, one per row. It returns float32 scores of shape `[N]` or `[N,P]`. Pixels outside support have a false mask and NaN scores. The result carries no display mapping, so a true zero remains distinct from missing data. Keep the inputs unchanged while the bank is in use.

## Calculation

Use the [producer's](https://github.com/ChaseHendrick/Scrolls/blob/847d6855a179c43bea87c5fcd4f0b5ecf0a41842/docs/tools/dinovol-embeddings.md) individual half-precision scale at every active corner. For a stencil of eight local vertex indices `J`, define `Xᵢ = s[Jᵢ] q[Jᵢ]`, where `q` is the signed int8 vector of length 480. Let `w` contain the trilinear weights in ZYX order, x fastest. The target feature is `f = Σᵢ wᵢ Xᵢ`.

1. Compute the small Gram matrix `Gᵢⱼ = Xᵢ · Xⱼ` for each distinct stencil in a block. Then `‖f‖² = wᵀ G w`. This recovers the row norm without constructing the 480-component mixture for each pixel. Products of int8 codes can be summed exactly as float32 or int32 because `480 × 128² = 7,864,320 < 2²⁴`. Apply both scales and evaluate the quadratic form in float64.
2. Require every positive-weight corner to have a nonzero code vector and a finite, positive scale. Reject malformed weights, blank rows and norms at or below `1e-8`. Geometry and volume bounds are handled [before indexing](../grid.py). All local ids must be in range even for unused slots, which may safely point at vertex zero. An entirely blank field can use an empty table and zero ids.
3. For a unit query `p`, compute `d[j] = s[j] (q[j] · p)` once per distinct vertex. Sparse interpolation followed by multiplication by the cached inverse norm yields `(Σᵢ wᵢ d[Jᵢ]) / ‖f‖`. Applying one shared scale after interpolation or skipping the row norm can change the result. Ordinary queries use float32 sparse products, clipped to the cosine range.
4. Guard against cancellation using `U = Σᵢ wᵢ ‖Xᵢ‖`. Rows with `‖f‖ ≤ U / 8` or `‖f‖ ≤ 2e-8` receive direct compensated float64 reconstruction. The same path computes each clicked prototype. It preserves small terms even when large opposing contributions are separated in the summation order. Supported exceptional rows are reconstructed again at query time in groups of at most 128. If many rows nearly cancel, memory stays bounded but latency rises.

The portable path groups up to 32,768 rows by the first id and checks all eight ids before reusing a Gram matrix. A collision triggers exact grouping on the complete eight-id records. Gram generation expands up to 128 stencils at once. Per-click projection uses blocks of 256 quantized vertices and at most 16 prototypes. Multiple blocks are concatenated only along the score axis.

## Optional local C acceleration

The default requires NumPy and SciPy. To use the optional [C source](../sparse_kernel.c), compile it locally in a trusted study directory and pass `native=True` to `SparseBank(...)`. The Python module never compiles or downloads code. It loads the adjacent library only when explicitly selected and checks its ABI. Only use a library you built and trust. The CPU-specific binary should stay on its build machine.

```powershell
gcc -std=c11 -O3 -march=native -shared -Wall -Wextra -Werror -o sparse_kernel.dll sparse_kernel.c
```

On Linux, add `-fPIC`, use the output name `sparse_kernel.so` and link `-lm`. The macOS loader expects `sparse_kernel.dylib`. The measured build used MinGW-W64 GCC 16.1.0 on Windows. Keep normal IEEE arithmetic and avoid fast-math. The C setup uses a temporary 8,192-slot cache keyed by the first id modulo 8,192 and verifies all eight ids on every hit. A mismatch causes recomputation. Single-click projection uses 32 double accumulators per vertex. Multi-query projection, sparse interpolation, fallback and mask handling are shared with the portable version.

## Memory and tradeoffs

For a nonempty bank, let `N` be pixels, `V` unique vertices and `R` valid rows requiring direct reconstruction. `bank.memory_bytes()` counts shared arrays once, for a total of `73N + 484V + 4R + 4` bytes. The two eight-corner arrays cost 64 bytes per pixel. Each vertex retains 480 code bytes and one float32 scale. The other terms cover the CSR row pointers, float32 inverse norms, validity and exceptional-row indices. With field A's 46,428 vertices and 1,048,576 pixels, this is **94.43 MiB plus four bytes per exceptional row**. A full float32 480-vector per pixel would occupy 1,920 MiB. The [tiled controls](controls.md) also avoid that allocation.

The caps are 1,048,576 pixels, 131,072 vertices and 64 prototypes. A float32 score result can occupy up to 256 MiB. `bank.workspace_bytes(prototypes=1)` gives a conservative query estimate including the returned scores. Neither estimate measures interpreter, allocator, library or I/O overhead. Use the benchmark's observed process peak for end-to-end memory. Build scratch includes at most 16 MiB of distinct double Gram matrices on the portable path or about 4.31 MiB of temporary Gram cache in the tested C build, plus staging and validation arrays.

The setup advantage depends on nearby pixels sharing corners. For widely separated samples the number of distinct stencils can approach the pixel count. The `ReuseBank` control pays for expanded float32 vertices once, which can lower the cost of later clicks. Compare setup, sequential clicks and known-upfront batches separately using [the study protocol](../PROTOCOL.md).

## Recheck numerics

Run the deterministic tests with one numerical thread. The second test run requires the locally compiled extension. Both commands operate on synthetic inputs.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
.venv/Scripts/python.exe -B -m pytest -p no:cacheprovider -q test_numerics.py -k Sparse
$env:DINOVOL_TEST_NATIVE = "1"
.venv/Scripts/python.exe -B -m pytest -p no:cacheprovider -q test_numerics.py -k "Sparse or native"
```

This private study used AI-assisted code and analysis. Credit Chase Hendrick / SharpMeow for the precomputed embeddings and the Vesuvius Challenge scan, geometry and DINOVOL teams for their work. See [provenance, CC BY-NC 4.0 terms and AI disclosure](rights.md).
