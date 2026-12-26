"""Offline synthetic surface and two clicks. No scan, features or DLLs needed.

Run python -B synthetic.py for numerical checks only.
Add --out DIR to write the first synthetic similarity map and its mask.
"""
import argparse
from pathlib import Path

import numpy as np

from controls import TiledBank
from grid import stencil
import oracle
from sparsebank import SparseBank


_CLICKS_UV = ((11, 5), (33, 19))
_ATOL = 2e-5


def example():
    """Invent a tilted surface. Pixel (u,v) is array element [v,u]."""
    v, u = np.indices((24, 40), dtype=np.float64)
    # Convert token coordinates back to voxel centers using the 8-voxel grid.
    token = np.stack((3 + (u - 2*v) / 64, 5 + v / 8, 7 + u / 8), axis=-1)
    zyx = (8 * token + 3.5).reshape(-1, 3)
    mesh = np.ones(u.shape, bool)
    mesh[1:5, 1:10] = False  # A missing patch of surface geometry.
    vertices, ids, weights = stencil(zyx, mesh.ravel())

    # Four signed channels with distinct spatial slopes. Use different
    # powers of two as per-vertex scales to make their effect measurable.
    z, y, x = (vertices - (3, 5, 7)).T
    q = np.zeros((len(vertices), 480), np.int8)
    q[:, 0] = 80 - 24*x
    q[:, 1] = 12 + 21*y
    q[:, 47] = 37*z - 8*y
    q[:, 479] = -50 + 11*x + 7*y
    scales = np.exp2(-8 + (x + 2*y + 3*z) % 4).astype(np.float16)
    absent = (z == 0) & (y == 1) & (x == 3)
    q[absent] = 0
    scales[absent] = 0
    # The missing token has positive weight strictly inside this rectangle.
    # Its zero-weight neighbors on the perimeter must remain supported.
    expected = mesh & ~((16 < u) & (u < 32) & (0 < v) & (v < 16))
    return zyx, mesh, vertices, ids, weights, q, scales, expected


def run():
    zyx, mesh, vertices, ids, weights, q, scales, expected = example()
    height, width = mesh.shape
    clicks = [v * width + u for u, v in _CLICKS_UV]
    bank = SparseBank(ids, weights, q, scales)
    tiled = TiledBank(ids, weights, q, scales)
    query = np.stack([bank.prototype(i) for i in clicks])
    tiled_query = np.stack([tiled.prototype(i) for i in clicks])
    oracle_query = np.stack([
        oracle.sample_prototype(zyx[i], vertices, q, scales) for i in clicks
    ])
    for vectors in (query, tiled_query):
        np.testing.assert_allclose(vectors, oracle_query, rtol=0, atol=_ATOL)

    scores = bank.score(query)
    streamed = tiled.score(tiled_query)
    ref = oracle.sample(zyx, mesh.ravel(), vertices, q, scales, oracle_query)
    for mask in (bank.valid, tiled.valid):
        np.testing.assert_array_equal(mask, expected.ravel())
    for values in (scores, streamed, ref):
        for column, click in enumerate(clicks):
            np.testing.assert_array_equal(np.isnan(values[:, column]), ~expected.ravel())
            np.testing.assert_allclose(values[click, column], 1, rtol=0, atol=_ATOL)
    for values in (scores, streamed):
        np.testing.assert_allclose(values, ref, rtol=0, atol=_ATOL, equal_nan=True)
    first = bank.score(query[0])
    np.testing.assert_allclose(first, scores[:, 0], rtol=0, atol=_ATOL, equal_nan=True)

    # Negative control. Keep the absent cell but erase relative cell scales.
    wrong = TiledBank(ids, weights, q, (scales > 0).astype(np.float16))
    wrong_scores = wrong.score(wrong.prototype(clicks[0]))
    omitted_error = np.nanmax(np.abs(first - wrong_scores))
    if not omitted_error > 0.01:
        raise AssertionError("toy example failed to expose the missing scales")

    print(f"SYNTHETIC | {width} x {height} pixels | {len(vertices)} token locations")
    print(f"Clicks (u,v) {_CLICKS_UV} | {expected.sum()} valid | "
          f"{(~mesh).sum()} missing geometry | {(mesh & ~expected).sum()} missing token support")
    print(f"Max absolute difference vs tiled {np.nanmax(np.abs(scores-streamed)):.3g} | "
          f"vs float64 oracle {np.nanmax(np.abs(scores-ref)):.3g}")
    print(f"Ignoring per-token scales changed the first map by up to {omitted_error:.4f}")
    print("PASS | Both clicks, masks, NaNs and repeated single-click scores checked")
    return first.reshape(mesh.shape), bank.valid.reshape(mesh.shape)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="write synthetic cosine.tif and valid.tif")
    args = parser.parse_args()
    cosine, valid = run()
    if args.out is None:
        return
    import tifffile

    args.out.mkdir(parents=True, exist_ok=True)
    files = {"cosine.tif": cosine, "valid.tif": valid.astype(np.uint8) * 255}
    for name, data in files.items():
        path = args.out / name
        tifffile.imwrite(path, data, photometric="minisblack",
                         metadata={"axes": "YX", "synthetic": True, "click_uv": _CLICKS_UV[0]})
        restored = tifffile.imread(path)
        np.testing.assert_array_equal(restored, data, strict=True)
        print(f"Verified synthetic {data.dtype} TIFF {path}")


if __name__ == "__main__":
    main()
