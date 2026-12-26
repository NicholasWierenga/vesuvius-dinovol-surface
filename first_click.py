"""Render a verified small PHerc. 841 DINOVOL cosine map. Offline by default."""
import argparse
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import tempfile
import zlib

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import tifffile

from controls import GatherBank
from geometry import W00, load_mesh
from grid import stencil
import store

# Bound the requested crop and cumulative public-bucket spend per cache.
MAX_PAIRS = 24
MAX_GETS = 136
MAX_BYTES = 52_000_000
VERSION = 1
PILOT_SHA256 = "6db6fc8ff849a35ad0c6cec05a72a5da4b14c1febd5ce1a0a33cda5a67a55c9d"
CREDIT = ("PHerc. 841, Vesuvius Challenge / Angelotti et al. and DINOVOL authors. "
          "Embeddings (c) 2026 Chase Hendrick / SharpMeow. CC BY-NC 4.0 "
          "https://creativecommons.org/licenses/by-nc/4.0/ . "
          "Cropped, dequantized, interpolated, normalized and masked. "
          "Feature similarity only. No endorsement or warranty. AI-assisted software.")


def records_digest(records):
    data = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(data).hexdigest()


def _pinned_records(path, names):
    """Refuse unknown versions and crops outside the pilot before any fetch."""
    data = store._read(Path(path), 1 << 20)
    if hashlib.sha256(data).hexdigest() != PILOT_SHA256:
        raise ValueError("unexpected pilot pin file")
    manifest = json.loads(data)
    if manifest["source"] != store.BASE or any(k not in manifest["files"] for k in names):
        raise ValueError("crop is outside the pinned feature selection")
    return {k: manifest["files"][k] for k in names}


def subset_pin(path, names):
    return records_digest(_pinned_records(path, names))


def plan_crop(mesh_path, center, side, click=None):
    if side not in (64,128,256) or len(center)!=2 or any(type(i) is not int for i in center):
        raise ValueError("use integer (u,v) center and side 64, 128 or 256")
    mesh = load_mesh(mesh_path)
    if mesh.name != W00:
        raise ValueError("the preview requires the verified w00 TIFXYZ directory")
    u, v = center
    u0, v0 = u - side // 2, v - side // 2
    if click is not None:
        u, v = click
    if not (type(u) is int and type(v) is int and u0 <= u < u0+side and v0 <= v < v0+side):
        raise ValueError("absolute click outside this crop")
    zyx, mask = mesh.sample(v0, u0, side, side)
    if not mask[v-v0, u-u0]:
        raise ValueError("no valid geometric support at this click")
    vertices, ids, weights = stencil(zyx.reshape(-1, 3), mask.ravel())
    keys = store.chunk_keys(vertices)
    if not keys or len(keys) > MAX_PAIRS:
        raise ValueError("unexpected plan size, choose a smaller supported crop")
    info = dict(center_uv=list(center), side=side, origin_uv=[u0,v0], click_uv=[u,v],
                click_zyx=zyx[v-v0,u-u0].tolist(), geometry_valid=int(mask.sum()),
                vertices=len(vertices), keys=keys, cold_bound=store.plan(keys),
                cache_caps=dict(max_gets=MAX_GETS,max_bytes=MAX_BYTES))
    return info, vertices, ids, weights


def render_png(scores, support):
    """Display-only RGB. Blue to ivory to red on a fixed [-1,1], gray for missing."""
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag+data))
    vals = np.where(support, scores, 0)
    rgb = np.stack([np.interp(vals, [-1, 0, 1], triplet)
                    for triplet in ((27,252,154), (78,246,27), (139,228,49))], axis=-1)
    rgb[~support] = (117, 126, 135)
    rgb = np.rint(rgb).astype(np.uint8)
    rows = b"".join(b"\x00" + row.tobytes() for row in rgb)
    header = struct.pack(">IIBBBBB", scores.shape[1], scores.shape[0], 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) +
            chunk(b"tEXt", b"Description\0"+CREDIT.encode("ascii")) +
            chunk(b"IDAT", zlib.compress(rows, 4)) + chunk(b"IEND", b""))


def output(target, info, scores, support):
    u0,v0 = info["origin_uv"]
    u,v = info["click_uv"]
    n = info["side"]
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        folder=Path(tmp)/"result"
        folder.mkdir()
        for name, a in [("cosine",scores), ("valid",support.astype(np.uint8)*255)]:
            tifffile.imwrite(folder/(name+".tif"), a, metadata=None, photometric="minisblack",
                             description=CREDIT+" See query.json.")
        image = render_png(scores,support)
        (folder/"preview.png").write_bytes(image)
        embedded = base64.b64encode(image).decode("ascii")
        (folder/"query.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<title>PHerc. 841 surface cosine</title>
<style>body{{font:16px/1.5 system-ui;color:#192d37;max-width:34rem;margin:3vh auto;padding:0 1rem}}
h1{{font-size:1.55rem;margin-bottom:0}}small{{color:#405767}}figure{{position:relative;margin:1rem 0}}
img{{width:100%;display:block;image-rendering:pixelated}}i{{position:absolute;left:{100*(u-u0+.5)/n}%;
top:{100*(v-v0+.5)/n}%;transform:translate(-50%,-50%);border:2px solid white;box-shadow:0 0 0 2px #152532;
border-radius:50%;width:13px;height:13px}}aside{{height:10px;background:linear-gradient(to right,#1b4e8b,#fcf6e4,#9a1b31)}}
div{{display:flex;justify-content:space-between}}a{{color:#135770}}</style>
<h1>PHerc. 841 · {n} × {n} crop</h1>
<small>w00 · UV origin ({u0}, {v0}) · {info['supported']:,} valid pixels</small>
<figure><img src="data:image/png;base64,{embedded}" alt="Cosine map with missing pixels in gray"><i></i></figure>
<aside></aside><div><span>−1</span><span>0</span><span>+1</span></div>
<p>The ring marks the click at UV ({u}, {v}). Gray marks missing pixels.
Color shows 480-dimensional feature similarity. It cannot establish ink or text.</p>
<p><a href="cosine.tif">Float TIFF</a> · <a href="valid.tif">Validity mask</a> ·
<a href="query.json">Registration and sources</a></p><small>{CREDIT}</small></html>"""
        (folder/"index.html").write_text(html,encoding="utf-8")
        if target.exists():
            raise FileExistsError(target)
        folder.rename(target)


def run(mesh, cache, out, center, side=64, click=None, *, fetch=False, plan=False, expect=None, pins=None):
    """By default only local, individually verified payloads are read."""
    info, vertices, ids, weights = plan_crop(mesh, center, side, click)
    keys = info["keys"]
    names = list(store.META) + [p for key in keys for p in store._paths(key)]
    if pins is not None:
        if expect is not None:
            raise ValueError("choose one pin source")
        trusted = _pinned_records(pins, names)
        expect = records_digest(trusted)
        info["pilot_manifest_sha256"] = PILOT_SHA256
    if expect is not None and (len(expect)!=64 or any(c not in "0123456789abcdef" for c in expect)):
        raise ValueError("expected a lowercase SHA256 digest")
    info["expected_subset_sha256"] = expect
    if plan:
        return info
    if out is None:
        raise ValueError("provide --out with a new output directory")
    if Path(out).is_symlink():
        raise ValueError("refusing symbolic link as output")
    target = Path(out).resolve()
    cache = Path(cache).resolve()
    geometry = Path(mesh).resolve()
    if (target.exists() or target.is_relative_to(cache) or target.is_relative_to(geometry)
            or cache.is_relative_to(geometry)):
        raise ValueError("use a new output directory separate from mesh and cache")
    if (cache/".inflight").exists():
        raise RuntimeError("cache has an unresolved writer or interrupted request")
    files = store._load(cache, new=True)
    # Stop before fetching missing neighbors if an existing record already conflicts.
    if pins is not None and any(k in files and files[k] != trusted[k] for k in names):
        raise ValueError("cached records differ from --pins")
    if not all(k in files for k in names):
        if not fetch:
            raise ValueError("preview data missing. Offline mode made no requests. Check --plan")
        if getattr(store,"STORE_ACCOUNTING_VERSION",0) < 2:
            raise RuntimeError("network action requires the reviewed accounting fix in store.py")
        if any(importlib.util.find_spec(name) is None for name in ("requests","urllib3")):
            raise RuntimeError("install requests and urllib3 for explicit --fetch, or use a populated cache offline")
        print(json.dumps(dict(cold_bound=info["cold_bound"],cache_caps=info["cache_caps"])), flush=True)
        info["transfer"] = store.fetch(cache, keys, max_gets=MAX_GETS, max_bytes=MAX_BYTES)
    else:
        info["transfer"] = dict(gets=0, bytes_charged=0)
    reader = store.LocalStore(cache)
    pin = records_digest({k:reader.files[k] for k in names})
    if expect is not None and pin != expect:
        raise ValueError("selected payload records differ from --expect")
    q, scales = reader.gather(vertices)
    bank = GatherBank(ids, weights, q, scales)
    u,v = info["click_uv"]
    u0,v0 = info["origin_uv"]
    index = (v-v0)*side + u-u0
    scores = bank.score(bank.prototype(index)).reshape(side,side)
    valid = bank.valid.reshape(side,side)
    if not np.array_equal(np.isfinite(scores),valid) or abs(scores.flat[index]-1)>2e-5:
        raise ValueError("invalid result")
    info.update(operator_version=VERSION, expected_digest_checked=expect is not None, supported=int(valid.sum()), source=store.BASE, subset_sha256=pin, mesh=W00,
        geometry_source="https://scrollprize.org/data_browser/PHerc0841",
        volume="20250821151531", level=0, voxel_um=9.366, offset=0, uv_step=1, dimensions=480,
        method="complete bilinear quad, per-cell dequantization, trilinear, cosine",
        missing="NaN, valid.tif 0 missing / 255 supported, preview gray",credit=CREDIT)
    output(target, info, scores, valid)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mesh",type=Path,help="local verified w00 TIFXYZ directory")
    p.add_argument("center",type=int,nargs=2,metavar="UV",help="absolute center column u, then row v")
    trust = p.add_mutually_exclusive_group()
    trust.add_argument("--expect",help="canonical subset SHA256 from a trusted previous query")
    trust.add_argument("--pins",type=Path,help="check required subset against local evidence/payload-pins.json")
    p.add_argument("--side",type=int,choices=(64,128,256),default=64)
    p.add_argument("--click",nargs=2,metavar=("U","V"),type=int,help="absolute pixel inside crop")
    p.add_argument("--cache",type=Path,default=Path("cache"))
    p.add_argument("--out",type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--plan",action="store_true",help="geometry only, no feature reads or writes")
    mode.add_argument("--fetch",action="store_true",help="opt in to bounded anonymous missing-payload requests")
    a = p.parse_args()
    try:
        result = run(**vars(a))
    except (OSError,RuntimeError,ValueError,KeyError) as exc:
        p.error(str(exc))
    print(json.dumps(result,indent=2))
    if a.out and not a.plan:
        print("Open",a.out/"index.html")


if __name__=="__main__":
    main()

