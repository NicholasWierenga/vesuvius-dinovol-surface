# Start with a local DINOVOL crop

Choose one UV pixel on the verified PHerc. 841 w00 surface and render a square around it. The output includes a viewable cosine map and quantitative TIFFs. The command computes one prototype through the NumPy tiled path. It needs no C build, SciPy, model, CT, GPU or desktop viewer.

**Input scope.** The mesh must be the original local directory named `20260220213127-on-20250821151531-9.366um.tifxyz`, containing exactly `x.tif`, `y.tif`, `z.tif` and `meta.json`. This is the w00 segment on the [PHerc. 841 level-zero scan](https://scrollprize.org/data_browser/PHerc0841). The directory and file hashes are checked before decoding. Supply the directory itself. The tool never downloads geometry. It reads the [SharpMeow DINOVOL release](https://huggingface.co/buckets/SharpMeow/dinovol-embeddings) using a private, manifest-aware local cache. Use the verified source terms below.

## Install once

Start in the source directory of a fresh local checkout. Keep your data outside version control. Use a trusted CPython 3.12 interpreter. The commands below assume `python` is that interpreter. On Windows check `py -0p` if necessary. If the short `py -3.12` selector fails, use the full path to the listed 3.12 executable, such as `& "C:/path to/python.exe" -m venv .venv`. Unix users can run `python3.12 -m venv .venv` and substitute `.venv/bin/python` for the Windows interpreter below.

```powershell
python --version
python -m venv .venv
$py = ".venv/Scripts/python.exe"
& $py -m pip install -r requirements-preview.txt
& $py -B test_first_click.py
```

The test uses synthetic data only. For a fully offline installation, supply previously obtained wheels with `--no-index --find-links PATH`. The minimal path uses NumPy, tifffile and zstandard. Use `requirements-fetch.txt` instead if you also need the optional network action. These tested Windows versions are pinned. Availability on other systems may vary. The original full-field CLI and viewer have additional dependencies.

## Start with one registered click

Point to the existing mesh directory and to the existing cache **root**. Absolute paths work. The root holds `.store.json`, `.requests.jsonl`, the four Zarr metadata files and the verified token and scale objects. Preserve hidden files and the original directory layout together. Do not reconstruct the ledger. The pins file identifies the expected snapshot and is insufficient on its own to score a pixel. No copying or re-fetching is necessary if the files are already accessible. This short path projects a 64-square patch around the center of the boundary window.

```powershell
$mesh = "originals/20260220213127-on-20250821151531-9.366um.tifxyz"
$cache = "cache"
$pins = "evidence/payload-pins.json"
& $py -B first_click.py $mesh 512 1408 --cache $cache --pins $pins --out maps/first
```

Open **maps/first/index.html**. Expect 3,856 valid pixels and zero GETs with an existing complete cache. Its embedded PNG uses a fixed cosine scale from −1 to 1. The ring marks the click and gray pixels lack support. `cosine.tif` stores float32 scores with NaN for missing values. `valid.tif` uses 255 for supported and 0 for missing. Keep `query.json` with these files for coordinates, source, subset digest and credit. The HTML is a static result. To change a prototype within this same crop, supply `--click OTHER_U OTHER_V` and a new output directory. To widen the view use `--side 128` or `--side 256`. Previously verified objects can be reused.

The default 64 × 64 crop has unit UV step. Its origin is (u − 32, v − 32), and the center click is at local row and column 32. The location determines request cost. This operation returns only the selected crop. It makes no promise about a full field. It uses complete bilinear geometry quads, zero offset, native voxel centers, trilinear feature interpolation and a separate float16 scale per int8 vector. Similarity alone cannot identify ink, text, sheet membership or model quality.

Change the query without moving the crop. The first two coordinates keep the window fixed. The new click uses the same feature and scale chunks in this example.

```powershell
& $py -B first_click.py $mesh 512 1408 --click 523 1401 --cache $cache --pins $pins --out maps/second
```

Open **maps/second/index.html**. Both examples use the same 3,856 supported pixels. They compare those pixels with different reference vectors. The one-pair footprint is particular to this location. Across 32 tested 64 × 64 crops, the count ranged from one to eight pairs. Run the planning command for your crop.

## When objects are absent

The ordinary command is offline. Inspect the cold bounds before acquiring anything. The plan reads the local mesh only. It reports all dependencies, including those that may already be cached.

```powershell
& $py -B first_click.py $mesh 512 1408 --pins $pins --plan
```

For the specified crop the plan requires one feature/scale pair and four metadata objects. With redirects its cold ceiling is 12 GETs and 1,732,793 body bytes. If the four mesh files are absent, see the [exact input preparation](REPRODUCE.md#prepare-only-the-pinned-inputs) and obtain just the authorized geometry first. The mesh transfer is separate from this cost.

Only for a missing feature subset, if accessing the public feature source is appropriate for your use, install the optional fetch dependencies and explicitly add `--fetch` to the render command. This action requires the accounting-corrected `store.py` with `STORE_ACCOUNTING_VERSION >= 2` when any object is missing. It uses anonymous HTTPS and no tokens. At most 24 pairs are permitted per crop. The cumulative cache-root caps for the preview action are 136 GETs and 52,000,000 response-body bytes, including redirects and conservative charges for failures. Headers and lower-level network overhead are excluded. A complete cache can still be read offline. Use a dedicated preview cache if sampling arbitrary areas. Extra objects change any workflow that expects one exact full-cache manifest.

Already recorded objects are rechecked. A failed transfer is never retried automatically. After an ordinary recorded timeout, rerun the original command against the same root with the same caps. The reader restarts missing objects, including a missing scale partner. Respect service limits. If a marker remains, a payload is untracked or a ledger or integrity check fails, stop and reconcile the local state. Do not delete the marker, reset accounting or bypass a stop. Use only one writer. The fix does not guarantee recovery after power loss or disk failure.

The source bucket can change. `--pins` checks the trusted pilot manifest itself and verifies that the whole requested subset belongs to the pilot before fetching. Every selected record must then match, and each local object is length and hash checked. A mismatching remote payload may only be discovered after a transfer. The 64, 128 and 256 square crops at (512,1408) are subsets of the original selection. Use the same root to expand later with the [full 134-pair recipe](REPRODUCE.md#prepare-only-the-pinned-inputs). This defers transfers and saves nothing if every pair is eventually needed. The full CLI requires the complete snapshot.

For an unrelated crop, use a separate root. To reproduce such a crop use `--expect HEX_DIGEST` from a trusted previous `query.json` in place of `--pins`. The digest covers each required path, encoded length and SHA-256, including metadata. A first run without either flag checks fixed metadata and records the observed feature hashes, but cannot establish identity with a previous release.

## Credit and terms

Data and derived maps have separate [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/). Credit the Vesuvius Challenge, Angelotti et al. for the [scan and geometry](https://scrollprize.org/data#how-to-cite), the DINOVOL authors and © 2026 Chase Hendrick / SharpMeow for the [precomputed features](https://huggingface.co/buckets/SharpMeow/dinovol-embeddings). Changes include selection, dequantization, surface interpolation, normalization, masking and display mapping. No warranty or endorsement. No model weights, source assets or worked real examples are bundled. OpenAI Codex assisted with implementation and validation.
