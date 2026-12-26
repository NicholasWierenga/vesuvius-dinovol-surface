# PHerc. 841 surface search · credits and scope

**Code and data have separate terms.** Original software and documentation are [MIT licensed](LICENSE). Source geometry and precomputed embeddings are subject to CC BY-NC 4.0. Keep the data notices with derived maps, masks and exports. This repository contains no scan volumes, feature chunks, trained weights or real similarity maps. The desktop illustration comes from a generated numerical example.

## Data and changes

* **Vesuvius Challenge** supplied the [PHerc. 841 scan reference and surface geometry](https://scrollprize.org/data_browser/PHerc0841), ESRF Grenoble, volume `20250821151531`, level 0, 9.366 µm. Both example fields use the public `w00` TIFXYZ segment `20260220213127`, already transformed into this frame. See [mesh paths and registration](research/geometry.md).
* **Chase Hendrick / SharpMeow, © 2026** ([ORCID](https://orcid.org/0009-0002-9754-6087)) produced the [precomputed embeddings](https://huggingface.co/buckets/SharpMeow/dinovol-embeddings/tree/PHerc0841/20250821151531-dinovol_8um_ps192_102126.zarr) using the **Vesuvius Challenge DINOVOL authors’** `scrollprize/dinovol_8um_ps192_102126`, teacher step 640000 ([producer code](https://github.com/ScrollPrize/villa/tree/4ea26d9cbfc1778c68e0875c21c1f670922deba1/dinovol), [release notice](https://github.com/ChaseHendrick/Scrolls/blob/847d6855a179c43bea87c5fcd4f0b5ecf0a41842/spaces/dinovol-embeddings/NOTICE)). This study used precomputed outputs only. No rights to model weights are asserted.
* The sources identify the geometry and embeddings as [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The study selected windows, dequantized neighboring vectors individually, interpolated onto the surface at zero offset, normalized, masked and computed prototype cosine scores. Retain these credits, [terms and warranty disclaimer](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en) and each archive’s `query.json` with its TIFFs. The maps show feature similarity only. They establish neither ink nor text.

[Scan citation](https://scrollprize.org/data#how-to-cite) — G. Angelotti, S. Parsons, S. Johnson, E. R. Dal Prà, J. Rudolph, P. Tafforeau, A. Mirone, P. Henderson, H. Schilling, F. McDonald, D. Josey, Y. Nader, C. S. Parker and W. B. Seales. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. Vesuvius Challenge.

## Shortlist evidence

The [comparison table](docs/shortlist/comparison.csv) summarizes rankings and overlap statistics derived from the PHerc. 841 geometry and embeddings credited above. Retain their [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/). No real-query list, detailed click record or input token array accompanies the table.

## Software and disclosure

The optional geometry check uses [Villa’s vc_reader](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99/vc_reader). Dependencies retain their own terms. See [prior work and pinned sources](research/rights.md) for Shivam Gupta’s renderer, Ryan Campbell’s Villa work, V Swarm, Bruno Pavei and Chase Hendrick’s viewers. [Feature provenance](research/store.md) records the storage convention and checks.

OpenAI Codex and AI subagents carried out research, programming, validation and writing. No independent human verification, external endorsement or award is claimed.
