"""Reproduce the three fixed pilot windows without reading any features."""
import argparse
import json
from pathlib import Path

import numpy as np

from geometry import load_mesh
from grid import stencil
from store import chunk_keys, plan

FIELDS = {"A": (256, 2304, 1024), "B": (256, 1152, 512), "C": (0, 0, 256)}


def window(mesh, spec, stride=1):
    u, v, side = spec
    xyz, mask = mesh.sample(v, u, side, side)
    xyz, mask = xyz[::stride, ::stride], mask[::stride, ::stride]
    vertices, ids, weights = stencil(xyz.reshape(-1, 3), mask.ravel())
    return xyz, mask, vertices, ids, weights


def probes(mask):
    """Deterministic positions from support alone. Return row-major flat IDs."""
    rows, cols = mask.shape
    y, x = np.nonzero(mask)
    if len(y) < 16:
        raise ValueError("need at least 16 valid pixels for benchmark")
    available = np.ones(len(y), bool)
    centers = [(rows // 2, cols // 2)] + [
        ((2 * j + 1) * rows // 8, (2 * i + 1) * cols // 8)
        for j, i in np.ndindex(4, 4)]
    indexes = []
    for r, c in centers[:16]:
        distances = (y - r) ** 2 + (x - c) ** 2
        distances[~available] = rows ** 2 + cols ** 2
        k = distances.argmin()
        available[k] = False
        indexes.append(int(y[k] * cols + x[k]))
    return indexes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    mesh = load_mesh(args.mesh)
    union, result = set(), {}
    for name, spec in FIELDS.items():
        xyz, mask, vertices, ids, weights = window(mesh, spec)
        keys = chunk_keys(vertices)
        if not union.isdisjoint(keys):
            raise ValueError("benchmark fields unexpectedly share chunks")
        union.update(keys)
        metrics = plan(keys) if keys else {"pairs": 0, "max_gets": 0, "max_bytes": 0}
        result[name] = dict(uv_side=list(spec), valid=int(mask.sum()), vertices=len(vertices),
                            dense_bytes=mask.size * 480 * 4, **metrics,
                            clicks=probes(mask) if mask.any() else [])
        del xyz, mask, vertices, ids, weights
    result["union"] = plan(union)
    result["mesh"] = mesh.name
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "keys.json").write_text(json.dumps(sorted(union)) + "\n")
    info = json.dumps(result, indent=2)
    (args.out / "plan.json").write_text(info + "\n")
    print(info)


if __name__ == "__main__":
    main()

