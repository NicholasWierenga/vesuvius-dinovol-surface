# Compare two surface fields with one query

Use **View A** and **View B** to inspect both cosine maps for a single 480-component reference. Switching fields keeps the query fixed. **Clicking a valid sample changes the query** and updates both maps. High cosine indicates feature similarity alone. It cannot establish physical continuity, winding identity, ink or text.

![Synthetic comparison with the query in A at UV 280,600 and the cursor in B at UV 780,200.](docs/linked-synthetic.png)

## Try it offline

Use the numerical engine environment with the matching [single-field viewer](VIEWER.md) and its [optional Matplotlib dependency](requirements-viewer.txt). Run from the repository root with a desktop backend such as TkAgg or QtAgg.

~~~sh
python -B linked_viewer.py
~~~

The starter generates two different synthetic surfaces locally. Keep the initial A query at absolute UV (280, 600). Press **B** and hover, without clicking.

| Absolute UV in B | Expected reading |
|---|---|
| 780, 200 | About +0.9998 |
| 840, 200 | About +0.0335 |
| 801, 114 | Missing feature |
| 844, 264 | No surface |

Press **S** to save this comparison. To reverse it, click B at (780, 200), press **A** and hover over (280, 600). The cosine should agree in both directions.

- **A**, **B** or **Tab** switch fields, fit the view and clear the cursor. The ring appears only on the query's own field. **C** returns to that query.
- Hover or use the arrow keys to inspect a sample. **Enter** commits a valid cursor location. Missing samples leave the previous query and maps intact.
- Scroll to zoom, drag to pan and press **F** to fit. UV means column then row. Local UV starts at zero in each window. An index in A implies no correspondence in B.

## Use the prepared local fields

Supply the verified PHerc. 841 w00 mesh and cache from the numerical engine. Choose an existing private output directory outside both inputs. The viewer loads the two complete fields with the CPU Study. It has no network or model download step.

~~~sh
python -B linked_viewer.py --mesh /path/to/20260220213127-on-20250821151531-9.366um.tifxyz --cache /path/to/cache --output-dir /path/to/private
~~~

A covers 1024 × 1024 samples from UV (256, 2304). B covers 512 × 512 from (256, 1152). Both use step one and zero normal offset. A new selection calls `Study.query` with the source field and absolute UV. Switching and hovering use the two cached maps.

## Verify a save

**Save pair** writes a new NPZ and a matching JSON receipt. Keep both files together. Record the full SHA-256 printed in the terminal separately so you can check that you reopened the intended click. The display shows a prefix. An interrupted write can leave a receipt alone.

Each field has float32 `scores_A` or `scores_B`, a Boolean feature-valid `mask_A` or `mask_B`, and independent geometry `support_A` or `support_B`. Arrays use local [row, column]. Scores are NaN outside the feature mask. Zero is a valid score. The receipt identifies the query's `source`, the opposite `target`, the field `visible` at save time, UV, native ZYX, the prototype digest, both coordinate frames and the array digests. Hovering leaves the saved query unchanged.

To verify the first synthetic save above, run this in Python from the same directory, adjusting the generated filename if needed.

~~~python
from pair_export import load_pair

fingerprint = input("Full fingerprint recorded at save time? ").strip()
maps, masks, support, receipt = load_pair(
    "pair-A-u280-v600-viewB.npz",
    expected_source="A",
    expected_visible="B",
    expected_query=(280, 600),
    expected_fingerprint=fingerprint,
)
print(maps["B"][140, 140])  # absolute UV (780, 200)
~~~

For real fields, saving checks the public Study export header and the pinned local Zarr attributes. The receipt includes the approved cache manifest digest, input and credit, model and checkpoint, `tokens_unit` layer, volume and voxel frame. Token centers start at voxel ZYX (3.5, 3.5, 3.5) with stride 8. Synthetic receipts omit these registered sources. Hash checks detect mix-ups and changes. They cannot authenticate an untrusted producer.

Keep real inputs, exports and screenshots private. PHerc. 841 geometry credit goes to Vesuvius Challenge / Angelotti et al. Embeddings © 2026 Chase Hendrick / SharpMeow under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), with credit to the DINOVOL authors. The engine dequantizes and interpolates features on the surface, normalizes them and masks unavailable samples. The illustration uses generated shapes only. This AI-developed interface has no expert validation or endorsement.

Run both synthetic test suites with `python -B -m pytest -q viewer_tests linked_tests`.
