# Offline installation and reproducibility

This record covers the original CPU benchmark. The release also includes an optional desktop viewer, local first-click path and stricter transfer accounting, with their own checks.

**26 December 2026 UTC, Windows x86-64.** A fresh CPython 3.12.16 virtual environment installed 17 packages from the local uv wheel cache. The dependency check passed. The final run passed **90 tests in 3.14 s** with third-party pytest plugin autoloading disabled. The run used NumPy and SciPy, without compiled study kernels, registered geometry, feature files, a checkpoint or network access. Mock responses exercise the downloader. A stub exercises the optional Villa interface. This run establishes an offline synthetic workflow. Real-surface accuracy, live transfers, compiled controls and timings require their separate checks.

## What ran

* The first two suites passed 57 tests. The final source snapshot added the adapter and limit checks. At the final run all 21 copied Python sources and the requirements file matched the study directory byte for byte. The SHA-256 of `requirements.txt` was `68b928c0ff521879044eb414ece8e22cfeab39d1c5bb4dd21e0058d03894ab7c`.
* `synthetic.py --out demo` ran two clicks on a 40 × 24 raster with 61 token locations. It found 699 supported pixels, 36 missing geometry pixels and 225 missing token-support pixels. The largest absolute score difference was 2.38 × 10⁻⁷ against the tiled implementation and 1.72 × 10⁻⁷ against the float64 oracle. Omitting per-token scales changed the first map by up to 0.2153. Both the float32 cosine TIFF and uint8 mask TIFF passed exact read-back.
* The two command-line help screens loaded. A separate import check located 15 modules inside the isolated source directory. An in-memory four-point `SurfaceIndex.from_villa_xyz` example assigned two orthogonal vectors with scales 1/128 and 1/512. Clicking the first returned [1, 0.97014248, 0, NaN] at the first endpoint, midpoint, other endpoint and masked location. The expected midpoint was 4/√17. The API rejected a click at the masked location.

## Command log

The experiment used uv 0.14.0 (5fa93ac02), the existing interpreter as a base and a fresh environment with system site packages disabled. The following PowerShell sequence reproduces the final checks from the study root on this workstation. It requires a populated offline package cache. The environment is separate from the study's original environment. Start with an unused destination for a fresh run.

```powershell
$clean = "store_work/clean"
New-Item -ItemType Directory -Path $clean | Out-Null
$uv = (Resolve-Path ../env/tools/bin/uv.exe).Path
$env:UV_CACHE_DIR = (Resolve-Path .uv).Path
$env:UV_OFFLINE = "1"
$env:UV_PYTHON_DOWNLOADS = "never"
$env:UV_PYTHON_INSTALL_DIR = (Resolve-Path ../env/py).Path
$env:PYTHONNOUSERSITE = "1"
$env:PYTHONPATH = ""
$env:DINOVOL_TEST_NATIVE = "0"
$env:DINOVOL_TEST_EXTRA = "0"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
$env:TEMP = (Resolve-Path $clean).Path
$env:TMP = $env:TEMP
& $uv venv --offline --python .venv/Scripts/python.exe "$clean/.venv"
$files = @(
    "bench.py", "check_examples.py", "check_villa.py", "controls.py",
    "fastcontrol.py", "fields.py", "geometry.py", "grid.py", "hybrid.py",
    "oracle.py", "sparsebank.py", "store.py", "surface.py", "surface_cli.py",
    "synthetic.py", "test_adapter.py", "test_limits.py", "test_numerics.py",
    "test_store.py", "verify.py", "villa_points.py", "requirements.txt"
)
Copy-Item -LiteralPath $files -Destination $clean
Set-Location $clean
$py = ".venv/Scripts/python.exe"
& $uv pip install --offline --python $py --link-mode copy -r requirements.txt
& $uv pip check --offline --python $py
& $uv pip freeze --offline --python $py
& $py -B -m pytest -q -p no:cacheprovider --basetemp=.pytest-new test_store.py test_numerics.py test_adapter.py test_limits.py
& $py -B synthetic.py --out demo
& $py -B surface_cli.py --help
& $py -B store.py --help
```

## Resolved packages

The nine direct requirements are pinned. For the precise tested environment, preserve the following additional dependency versions as well. Different operating systems can require different wheel builds and optional packages.

```text
certifi==2026.11.20
charset-normalizer==3.5.3
colorama==0.4.6
idna==3.22
iniconfig==2.3.1
numpy==2.5.5
packaging==26.4
pluggy==1.7.0
psutil==7.2.2
pygments==2.21.1
pytest==9.2.0
requests==2.34.2
scipy==1.18.1
threadpoolctl==3.8.0
tifffile==2026.12.12
urllib3==2.8.1
zstandard==0.26.0
```

AI-assisted verification by OpenAI Codex. This installation check provides no independent human or maintainer validation.
