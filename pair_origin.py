"""Source fields for the approved w00 pair. No network, model or feature reads.

The public Study ZIP names the approved cache snapshot. The checkpoint and
layer fields come from the independently pinned local Zarr attributes.
"""

import io
import json
import zipfile
from hashlib import sha256
from pathlib import Path

STUDY = {
    "backend": "NumPy/SciPy",
    "center_zyx": [3.5, 3.5, 3.5],
    "credit": "PHerc. 841, Vesuvius Challenge / Angelotti et al. and DINOVOL authors. Embeddings © 2026 Chase Hendrick / SharpMeow. CC BY-NC 4.0 https://creativecommons.org/licenses/by-nc/4.0/ . Region selected, dequantized, projected to the mesh, normalized and masked. Feature similarity only. No endorsement or warranty. AI-assisted software.",
    "dimensions": 480,
    "input": "https://huggingface.co/buckets/SharpMeow/dinovol-embeddings/resolve/PHerc0841/20250821151531-dinovol_8um_ps192_102126.zarr/",
    "interpretation": "Cosine of interpolated vectors. No ink, text or sheet labels.",
    "level": 0,
    "mesh": "20260220213127-on-20250821151531-9.366um.tifxyz",
    "mesh_source": "https://scrollprize.org/data_browser/PHerc0841",
    "normal_offset_voxels": 0,
    "similarity": "cosine",
    "snapshot_sha256": "6db6fc8ff849a35ad0c6cec05a72a5da4b14c1febd5ce1a0a33cda5a67a55c9d",
    "token_stride": 8,
    "uv_step": 1,
    "volume": "20250821151531",
    "voxel_um_zyx": [9.366, 9.366, 9.366],
}
TOKENS = {
    "attributes_sha256": "392aeda7b1cd21a9ad67311fb1d871efa5f81feba3e4e808e84671e14f1e177a",
    "model": "scrollprize/dinovol_8um_ps192_102126",
    "branch": "teacher",
    "checkpoint": "teacher_step_640000.pt",
    "checkpoint_sha256": "2354c493f050070e17ea0cda5cd3c1a6ebdde19a70a9c28bc9d368b80faabb86",
    "layer": "tokens_unit",
    "producer_commit": "4ea26d9cbfc1778c68e0875c21c1f670922deba1",
    "token_coordinate": "(voxel_zyx + 0.5) / 8 - 0.5",
    "quantization": "int8 q times per-token float16 scale",
}
ORIGIN = {**STUDY, **TOKENS}


def confirmed_origin(study, selection, query, cache):
    """Use only the header of an in-memory Study export on explicit save."""
    with (Path(cache) / ".zattrs").open("rb") as f:
        raw = f.read(65537)
    if len(raw) > 65536 or sha256(raw).hexdigest() != TOKENS["attributes_sha256"]:
        raise ValueError("unverified feature metadata")
    try:
        with zipfile.ZipFile(io.BytesIO(study.export(dict(selection.maps), dict(query)))) as z:
            header = json.loads(z.read("query.json"))
    except (KeyError, TypeError, zipfile.BadZipFile) as exc:
        raise ValueError("missing public Study metadata") from exc
    expected = dict(STUDY, field=selection.field, uv=list(selection.uv), zyx=list(selection.zyx))
    if not isinstance(header, dict) or json.dumps(
        {name: header.get(name) for name in expected}, sort_keys=True, allow_nan=False
    ) != json.dumps(expected, sort_keys=True, allow_nan=False):
        raise ValueError("unconfirmed source frame, snapshot or query")
    return dict(ORIGIN)
