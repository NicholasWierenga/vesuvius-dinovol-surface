# Reproduce the checks

Run commands from the root of this repository. The array operator alone needs NumPy. The full test used Windows CPython 3.12.16, NumPy 2.5.5, SciPy 1.18.1, tifffile 2026.12.12, zstandard 0.26.0, Matplotlib 3.11.2 and pytest. Use an already provisioned CPU environment. No installer, binary, upstream source or data is included.

## Generated checks

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
python -B -m pytest -p no:cacheprovider -q shortlist_tests
python -B -m shortlist_bench.check_grid
python -B shortlist_demo.py --spaced
```

Use a new shell without the forced Agg backend for the interactive viewer. Without desktop dependencies, the underlying array algorithm, matched controls and audit tests can still run with NumPy alone.

```sh
python -B -m unittest shortlist_tests.test_distinct shortlist_tests.test_baseline shortlist_tests.test_audit shortlist_tests.test_timing
```

The full checks cover stable ties, exhausted and empty support, padded and clamped axes, float32 underflow, disjointness at exact cell boundaries, synthetic viewer input and stale query protection, score digest and coordinate integrity, no-overwrite receipts and strict replay. The synthetic viewer does not represent real labels. The included linked viewer is required for `shortlist_demo.py`, `browse_hits.py` and `test_browse.py`.

## Existing private inputs only

The CLI uses the CPU Study, which verifies the w00 mesh and requires the exact feature-cache snapshot. It has no download command. Keep the inputs unchanged. Code fingerprints for the tested versions appear in [engine.json](engine.json). The source checksums match the files in this release. Use the separately obtained, fully verified cache for both fields. A different backend, ordering of floating operations, geometry version or metadata can invalidate exact replay. Keep the original software versions.

Use [SHORTLIST.md](../../SHORTLIST.md) to save and verify one list. Verify any existing receipt with the independently retained digest before use. To compare multiple private clicks supply a JSON array of triples, each containing uppercase field name, absolute U and absolute V. Choose positions on supported points on the original fields before looking at their scores. In PowerShell, for example, with variables already set to approved positions, run

```powershell
$points = @(@('A', $uA, $vA), @('B', $uB, $vB))
ConvertTo-Json -InputObject $points -Depth 4 | Set-Content -Encoding ascii $clicks
python -B -m shortlist_bench.evaluate --mesh $mesh --cache $cache --clicks $clicks
```

Use a fresh private filename for `$clicks`. The comparison emits aggregate CSV to standard output. Avoid sharing even aggregate rows from a single private click. It exercises the score-blind spatial grid, spatial suppression controls, local peaks and the greedy operator on both output fields. It checks the full-order greedy control and receipt agreement in memory. The comparison requires the pinned Study bank layout, including its private ID and weight tables. Normal shortlist operation does not inspect these arrays. This benchmark intentionally requires more memory and time than interactive use.

The original primary and replication panels remain private. The supplied aggregate CSV can be inspected without any data. The procedure and relative performance can be checked on another predeclared panel. Exact reproduction of the reported numbers requires the original private panel and inputs. The [study plan](STUDY.md) describes the reservation and the exclusions. Only known prior query locations could be excluded. Do not interpret this as a new blind scan or representative random sample.

The study compared lists at K=10, including the score-blind reference. `cross` groups AB and BA, `same` groups AA and BB. AB means query A with target B. Cross and same groups share queries. Initial and reserved panels are separate. The combined rows pool them, so never count all CSV rows as independent observations. Read [the controls](BASELINES.md) and [the audit](AUDIT.md) for details.

## Limits of replay

The desktop extension depends on the upstream viewer's current selection, cached maps, field coordinate methods and internal Study metadata. A new linked viewer release may require updating the adapter. The numeric CLI has no viewer dependency. On Windows the writer stages and renames a new file. On POSIX its exclusive link operation requires a filesystem supporting hard links. No existing receipt is replaced. The receipt does not include any score matrix or embeddings, but its hashes, scores and detailed locations still belong in a private workspace.
