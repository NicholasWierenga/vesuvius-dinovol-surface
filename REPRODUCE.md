# Reproduce the CPU study

The published study ran before the additional download-interruption and cache-identity checks. The release preserves the original numerical inputs, successful request record, geometry and score calculation. It now keeps its transfer guard in place when a request cannot be fully accounted for. Reconcile actual use before resuming an interrupted transfer. See [the small-crop guide](QUICKSTART.md) and [the original request record](evidence/requests.jsonl).

Run commands from the unpacked source directory. Use an empty destination for each new export. For the [offline toy and tests](README.md#try-it-offline) all you need is the Python environment. The portable path was verified on Windows x86-64 with CPython 3.12.16. Other systems have not been tested. Do not use optimized Python (`-O`) for the audit scripts, which include assertions.

## Prepare only the pinned inputs

Read [the notice](NOTICE.md) and [data terms](research/rights.md) first. No model, CT, text, annotation, ink or dense-head array is needed. In this study an already-local mesh was opened read-only. The only acquired feature data was the 134-pair selection recorded in [keys.json](evidence/keys.json). The cache and mesh are excluded from this repository. If you have them already, set the two paths and skip all acquisition commands.

```powershell
$py = ".venv/Scripts/python.exe"
$mesh = "originals/20260220213127-on-20250821151531-9.366um.tifxyz"
$cache = "cache"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
```

For a new authorized noncommercial replay, the [official w00 directory](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz/meta.json) is the parent of this metadata object. Place only `meta.json`, `x.tif`, `y.tif` and `z.tif` in the named folder, totaling 603,300 bytes. The loader checks their exact hashes before decoding. These **optional network commands** show how to retrieve those four specific objects when absent. This mesh transfer was not repeated in this pilot.

```powershell
if (Test-Path -LiteralPath $mesh) { throw "Use the existing mesh or an empty new destination" }
New-Item -ItemType Directory -Path $mesh | Out-Null
$base = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/segments/20260220213127-w00/mesh/20260220213127-on-20250821151531-9.366um.tifxyz"
foreach ($name in "meta.json","x.tif","y.tif","z.tif") {
    curl.exe --fail --silent --show-error --max-filesize 201006 --max-time 30 --output "$mesh/$name" "$base/$name"
    if ($LASTEXITCODE -ne 0) { throw "Geometry transfer failed" }
}
```

Verify geometry and regenerate the plan without retrieving features. The pinned union has 134 pairs with a conservative preflight of 544 GETs and 227,266,745 response-body bytes including redirects. An empty field requires zero feature requests.

```powershell
& $py -B fields.py $mesh --out replay
if ($LASTEXITCODE -ne 0) { throw "Planning failed" }
& $py -B -c "import json,pathlib,sys; read=lambda p:json.loads(pathlib.Path(p).read_bytes()); sys.exit(0 if read('replay/keys.json') == read('evidence/keys.json') else 1)"
if ($LASTEXITCODE -ne 0) { throw "Unexpected plan" }
& $py -B store.py plan --keys evidence/keys.json
```

For a single cropped result, the [first-click guide](QUICKSTART.md) gives a smaller alternative. The acquisition command for the full two-field replay follows. Skip it for a complete local cache. This reader is serialized, has no implicit retries and refuses an unbounded fetch. The ledger charges attempts cumulatively. A failed, interrupted, rate-limited or missing response stops the current command. An ordinary charged timeout can be resumed explicitly from the same root. After a cleanup, accounting or disk failure, preserve the ledger and any .inflight marker and stop for reconciliation. Never remove a marker or reset spending to bypass a stop. See [store handling](research/store.md) for limits and resume rules. Do not infer support from unverified partial Zarr directories.

```powershell
& $py -B store.py fetch --keys evidence/keys.json --root $cache --max-bytes 260000000 --max-gets 580
```

Verify the local objects. A content change in the mutable bucket or any extra manifest entries invalidates this exact replay.

```powershell
if ((Get-FileHash "$cache/.store.json").Hash -ne (Get-FileHash evidence/payload-pins.json).Hash) { throw "Snapshot changed" }
& $py -B store.py verify --keys evidence/keys.json --root $cache
if ($LASTEXITCODE -ne 0) { throw "Snapshot verification failed" }
& $py -B surface_cli.py $mesh --cache $cache --out examples --click A 768 2816 --click B 512 1408
& $py -B check_examples.py $mesh $cache
& $py -B session_check.py $mesh $cache
```

`check_examples.py` checks both cross-field scores against independent arithmetic and verifies all masks, data types, NaNs and metadata. The optional preview script `figure.py` also requires Matplotlib 3.11.2. Its private figure uses a shared [−0.4,1] display range that covers these four maps. TIFFs contain the original values.

## Native geometry and accelerated scoring are independent

The main pilot uses exact float64 bilinear arithmetic on the stored control grid. To test the installed [Villa reader](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader), run `python -B villa_points.py MESH --out native_work` in that reader's environment. The verified build used Linux x86-64 CPython 3.12 in WSL, CPU only. Only the original w00 mesh, NumPy and vc_reader are needed at that step. Keep the derived coordinate files local. Then in the study environment run the following.

```powershell
& $py -B check_villa.py $mesh --cache $cache --inputs native_work --out replay
```

This tests `Surface.points_at(rows, cols, interpolation="linear")` at the same positions as the registered windows. It also tests the stride-eight selection and rejects an off-lattice click. Directly supplied XYZ grids must be in this same native voxel-index frame. Other readers may have different defaults or units. The C kernel below accelerates the **feature calculation** on Windows. It does not change surface interpolation.

## Test the optional C kernels

Build only from reviewed source in a trusted working directory. No executable or shared library is packaged. The tested build used MinGW-w64 GCC 16.1.0, no fast-math. The `-march=native` output is specific to the machine that compiled it.

```powershell
gcc -std=c11 -O3 -march=native -shared -Wall -Wextra -Werror -o sparse_kernel.dll sparse_kernel.c
gcc -std=c11 -O3 -march=native -shared -o fastcontrol_kernel.dll fastcontrol.c -lm
$env:DINOVOL_TEST_NATIVE = "1"
$env:DINOVOL_TEST_EXTRA = "1"
& $py -B -m pytest -q -p no:cacheprovider test_numerics.py test_store.py test_adapter.py test_limits.py
& $py -B synthetic.py
```

The portable tests numbered 90 and the expanded suite 123. Only `sparse_kernel.dll` is required for `surface_cli.py --native`. The other kernel is a comparator. Never load another person's binary. For an unsupported Unix build, use `-fPIC` and the matching `.so` or `.dylib` name next to the module.

## Repeat the tests on real fields

Preserve the original evidence. Use a new `replay` folder containing the regenerated plan above and a copy of the original payload pins. `verify.py` without `--native` checks all four portable paths. `--native` adds three compiled comparisons. Do not time other intensive local operations alongside the benchmark.

```powershell
Copy-Item evidence/payload-pins.json replay/payload-pins.json
& $py -B verify.py $mesh --cache $cache --out replay --native
& $py -B bench.py $mesh --cache $cache --out replay --methods tiled gather reuse sparse
& $py -B bench.py $mesh --cache $cache --out replay --methods gather tiled reuse sparse --batch
& $py -B bench.py $mesh --cache $cache --out replay --methods native
& $py -B bench.py $mesh --cache $cache --out replay --methods native --batch
& $py -B bench.py $mesh --cache $cache --out replay --methods fast native hybrid --prefix challenge
& $py -B bench.py $mesh --cache $cache --out replay --methods fast native hybrid --prefix challenge --batch
& $py -B summarize.py replay
```

The full sequence reproduces the 88-process structure. The main compiled results ran as their own block, and the supplemental comparison alternated method order. The optional independent geometry check `python -B geometry_work/audit.py originals evidence/keys.json` additionally requires the two other pinned official mesh directories described in [geometry.md](research/geometry.md). They were already local in the study. They are unnecessary for all main results. [The saved audit](evidence/geometry-audit.txt) includes the retile, masks and exact planned-address check.
