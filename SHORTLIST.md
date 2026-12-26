# Review up to ten locations on a surface

Given a click on one field, step through high-scoring locations on either field while keeping the original query fixed. Each location uses a set of positive-weight 480D input tokens disjoint from the query and all earlier hits in that list. Return fewer locations if the field runs out. Save a small private receipt with each address and replay the whole ranking on the original CPU Study.

This is a **supplemental, retrospective** tool for inspecting feature similarity. Disjoint interpolation inputs can still be close in the scan and strongly correlated. They establish no match, continuity, statistical independence, sheet identity, ink or text. The [measurements](docs/shortlist/RESULTS.md) show a tie with simple lower-bin suppression on every real list tested.

## Try it on generated fields

Follow the [CPU and viewer installation guide](README.md#try-it-offline). Run commands from the root of this repository. Use NumPy, SciPy, tifffile and zstandard. The interactive viewer also needs Matplotlib and Tk. No network access, model or GPU is used.

```powershell
python -B shortlist_demo.py
python -B browse_hits.py --spaced
```

The generated example uses the existing linked demonstration. The initial absolute click in A is (280, 600). Press **B**, then **N**. The first synthetic location is (780, 200), cosine approximately 0.9998. The generated demo prints numeric UV, XYZ, cosine and original rank for ten locations. The exact mode reached raw rank 598 for its last hit in the tested environment.

| Action | Key |
|---|---|
| Show a field without changing the query | A or B |
| Next or previous candidate in the visible field, wrapping at the ends | N or P |
| Commit the current cursor as a new query | Enter |
| Return to the query | C |
| Record the full visible-field shortlist for a real Study | R |
| Save the underlying viewer's paired map export separately | S |

**N** and **P** pan and zoom to the location. They do not call the scoring engine. The rank is shown only when the cursor is on the active proposal. Zooming over another pixel or panning clears the rank. Enter commits the current cursor, so check the displayed location first. A new successful query invalidates both cached lists. Only hits in a single list are checked against one another and the query. Separate lists can revisit the same locations or input tokens. The viewer recomputes the selected addresses when saving a receipt and checks that they still agree with the visible list. Synthetic mode permits the upstream synthetic pair export and disables real receipts.

## Choose the spacing rule

* **Default** keeps the highest remaining cosine with disjoint active tokens. It usually retains more similarity. The first candidate may be much farther down the original ranking than expected.
* **`--spaced`** also requires a separation of at least 16 native voxels along at least one axis from the query and every previous candidate. Use this when nearby locations are less useful for inspection. In the pinned isotropic frame this implies Euclidean separation of at least 149.856 µm. It does not imply separation along the papyrus surface. This option implements the simple predeclared maximum-axis control, with an explicit token check.

Both modes preserve the original cosine and use stable ascending row-major tie breaks. Neither maximizes the sum of similarities nor guarantees that a requested number of hits can be packed. Negative scores are allowed. The shortlist is deterministic for fixed numeric inputs.

## Use the existing local Study

Use the original registered w00 TIFXYZ folder and the complete verified feature cache of 134 pairs. A one-pair preview cannot drive this tool. Choose an existing private destination outside those inputs. Keep receipts, coordinates, exported maps and credentials private. Use the same CPU backend and numeric environment for exact replay. Use environment variables or substitute paths and an authorized click in the following PowerShell examples.

```powershell
python -B browse_hits.py --mesh $mesh --cache $cache --output-dir $private --spaced
$out = Join-Path $private 'locations.json'
$summary = python -B shortlist_cli.py --mesh $mesh --cache $cache pick A $u $v --target B --k 10 --spaced --out $out | ConvertFrom-Json
$summary
python -B shortlist_cli.py --mesh $mesh --cache $cache verify $out --sha256 $summary.sha256
```

The command defaults to the opposite target and supports same-field selection too. Use an unused filename. Save the printed SHA-256 separately. A receipt contains the source and target, original click, absolute UV, local row and column, native XYZ and ZYX, cosine, original raw rank, global active token IDs, policy, backend, cache and mesh pins, both score-map and validity-mask digests, and credit. It contains no score raster or feature vectors. Verification recomputes the original query and ordered list. Even a change to an unselected score can invalidate it. An external digest detects a changed file. It cannot authenticate an untrusted producer. No calibrated location should be inferred from the synthetic demo.

## Inside an existing CPU session

```python
from distinct import shortlist
import replay

# u and v are integer absolute surface coordinates in A.
result = study.query("A", u, v)
maps, meta = result
target = study.views["B"]
hits = shortlist(maps["B"], target.zyx, target.mask, meta["zyx"], 10, spaced=True)
for flat, cosine, rank in hits:
    row, col = divmod(flat, target.mask.shape[1])
    uv = (target.uv[0] + col * target.step_uv[0], target.uv[1] + row * target.step_uv[1])
    xyz = target.zyx[row, col, ::-1]
    # Use the coordinates and score within the private review session.
doc = replay.create(study, "A", u, v, "B", 10, result=result, spaced=True)
```

Passing the cached result avoids an extra query. Supply the **original float64** coordinates and the actual scorer mask. A mask cannot be reconstructed from finite geometry alone. Only `distinct.py` and NumPy are required for the array-level function. See [method](docs/shortlist/METHOD.md) and [checks](docs/shortlist/REPRODUCE.md). The linked viewer subclass relies on the linked viewer’s UI methods and real-pair metadata. The CLI and array operation do not require a graphical environment.

## Attribution and limits

Engineering study developed and tested by OpenAI Codex, with no human annotation or expert endorsement. This tool extends the CPU Study and linked viewer. See [NOTICES and terms](NOTICE.md). [Vesuvius Challenge and Angelotti et al.](https://scrollprize.org/data#how-to-cite) provided PHerc. 841 geometry, volume 20250821151531, level 0, 9.366 µm. Embeddings © 2026 [Chase Hendrick / SharpMeow](https://huggingface.co/buckets/SharpMeow/dinovol-embeddings), produced using the Vesuvius Challenge [DINOVOL](https://github.com/ScrollPrize/villa/tree/4ea26d9cbfc1778c68e0875c21c1f670922deba1/dinovol) authors' work. The upstream study identifies geometry and embeddings as [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain credits and upstream notices with any authorized private derived material. The base engine selects and interpolates precomputed vectors, normalizes, masks and scores them. This add-on ranks, suppresses overlaps and summarizes those scores. No raw scans, meshes, real query positions, real detailed candidates, feature values, images, pretrained weights or upstream source are included in this add-on.
