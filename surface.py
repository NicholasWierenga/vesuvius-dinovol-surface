"""Offline query API. No model, remote reader, checkpoint or volume required."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import io
import json
import time
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import tifffile

from geometry import W00, load_mesh, _PINS
from fields import FIELDS
from grid import stencil
from sparsebank import SparseBank
from store import BASE, LocalStore, chunk_keys

CREDIT = ("PHerc. 841, Vesuvius Challenge / Angelotti et al. and DINOVOL authors. "
          "Embeddings © 2026 Chase Hendrick / SharpMeow. CC BY-NC 4.0 "
          "https://creativecommons.org/licenses/by-nc/4.0/ . "
          "Region selected, dequantized, projected to the mesh, normalized and masked. "
          "Feature similarity only. No endorsement or warranty. AI-assisted software.")
MANIFEST = "6db6fc8ff849a35ad0c6cec05a72a5da4b14c1febd5ce1a0a33cda5a67a55c9d"


@dataclass
class SurfaceIndex:
    """A feature bank plus its original surface addresses."""
    bank: SparseBank
    zyx: np.ndarray
    uv: tuple
    mesh_name: str
    geometry: str
    step_uv: tuple

    @classmethod
    def from_points(cls, store, zyx, support, *, uv, step_uv, mesh_name, convention, native=False):
        """Use already registered L0 points. No shift, alignment or scaling is hidden."""
        if mesh_name not in _PINS:
            raise ValueError("explicit mesh identity must match a pinned 841 segment name")
        if (len(uv) != 2 or len(step_uv) != 2
                or any(type(i) is not int for i in (*uv,*step_uv))
                or min(step_uv) < 1 or max(step_uv) > 1024):
            raise ValueError("expected integer UV origin and positive (du,dv) step")
        coords = np.asarray(zyx)
        if (coords.ndim != 3 or coords.shape[-1] != 3 or
                not all(1 <= n <= 1024 for n in coords.shape[:2])
                or coords.shape[:2] != np.shape(support) or np.asarray(support).dtype != bool):
            raise ValueError("expected [H,W,3] and bool[H,W], up to 1024 per side")
        if coords.dtype.kind not in 'fiu':
            raise ValueError('expected real numeric voxel addresses')
        coords = np.array(coords, dtype=np.float64, order='C', copy=True)
        coords.flags.writeable = False
        vertices, ids, weights = stencil(coords.reshape(-1,3), np.asarray(support).ravel())
        keys = chunk_keys(vertices)
        if len(keys) > 160:
            raise ValueError('too many chunks for this bounded view')
        q,s = (store.gather(vertices) if len(vertices) else
               (np.empty((0,480), np.int8),np.empty(0,np.float16)))
        index = SparseBank(ids, weights, q, s, native=native)
        return cls(index, coords, tuple(uv), mesh_name, convention, tuple(step_uv))

    @classmethod
    def from_villa_xyz(cls, store, xyz, valid, *, uv, step_uv, mesh_name, native=False):
        """Accept a native UV raster in XYZ order with a separate bool point mask.

        Caller supplies already-registered native L0, zero-normal-offset samples in
        the 20250821151531 frame. Declare the absolute (u,v) origin, (du,dv)
        raster step and exact mesh directory name. This API cannot infer the
        source frame from point coordinates or verify how they were computed.
        """
        return cls.from_points(store, np.asarray(xyz)[...,::-1], valid, uv=uv,step_uv=step_uv,
                               mesh_name=mesh_name, convention='caller-supplied Villa XYZ', native=native)

    @property
    def mask(self):
        return self.bank.valid.reshape(self.zyx.shape[:2])

    def pixel(self, u, v):
        if any(type(i) is not int for i in (u,v)):
            raise ValueError('expected integer absolute surface pixel')
        row, rv = divmod(v - self.uv[1], self.step_uv[1])
        col, ru = divmod(u - self.uv[0], self.step_uv[0])
        if rv or ru:
            raise ValueError("UV point is off the sampling lattice")
        h,w = self.mask.shape
        if not (0 <= row < h and 0 <= col < w and self.mask[row,col]):
            raise ValueError('no valid feature at this UV pixel')
        return row, col

    def prototype(self, u, v):
        row,col = self.pixel(u,v)
        return self.bank.prototype(row*self.mask.shape[1]+col)

    def score(self, p):
        if np.shape(p) != (480,):
            raise ValueError('expected one 480-dimensional prototype')
        return self.bank.score(p).reshape(self.mask.shape)


class Study:
    """Link A and B under a shared prototype. All spatial coordinates are absolute."""
    def __init__(self, mesh, cache, native=False):
        mesh = load_mesh(mesh)
        if mesh.name != W00:
            raise ValueError('fixed example requires the verified w00 mesh')
        self.store = LocalStore(cache)
        path = Path(cache)/'.store.json'
        with path.open('rb') as f:
            if hashlib.sha256(f.read(2**20 + 1)).hexdigest() != MANIFEST:
                raise ValueError('example requires the exact pilot snapshot; check payload-pins.json')
        self.views = {}
        for key in ('A','B'):
            u,v,side = FIELDS[key]
            pos,mask = mesh.sample(v,u,side,side)
            self.views[key] = SurfaceIndex.from_points(
                self.store,pos,mask,uv=(u,v),step_uv=(1,1),mesh_name=W00,
                convention='bilinear complete quad, absolute UV/20, float64',native=native)
        self.native = native

    def query(self, key, u, v):
        if key not in self.views:
            raise ValueError('unknown field')
        source = self.views[key]
        t = time.perf_counter()
        p = source.prototype(u,v)
        maps = {k:scene.score(p) for k,scene in self.views.items()}
        seconds = time.perf_counter() - t
        coords = source.zyx[source.pixel(u,v)]
        meta = dict(field=key, uv=[u,v], zyx=coords.tolist(), seconds=seconds,
                    dimensions=480, similarity='cosine', backend='compiled CPU' if self.native else 'NumPy/SciPy')
        return maps, meta

    def export(self, maps, meta):
        """Return a ZIP of float32 TIFF, uint8 support and registration provenance."""
        stream = io.BytesIO()
        details = dict(meta, views={}, level=0, volume='20250821151531', voxel_um_zyx=[9.366]*3,
                       mesh=W00, uv_step=1, normal_offset_voxels=0, token_stride=8,
                       center_zyx=[3.5]*3, input=BASE, snapshot_sha256=MANIFEST, credit=CREDIT,
                       mesh_source='https://scrollprize.org/data_browser/PHerc0841',
                       nodata='NaN, valid.tif uses 255 for supported and 0 for no data',
                       interpretation='Cosine of interpolated vectors. No ink, text or sheet labels.')
        with ZipFile(stream, 'w', compression=ZIP_DEFLATED, compresslevel=2) as package:
            for key,index in self.views.items():
                arr = maps[key]
                valid = index.mask
                if not isinstance(arr, np.ndarray) or arr.shape != valid.shape or arr.dtype != np.float32:
                    raise ValueError('scores must be float32 maps with the registered surface shape')
                if (not np.array_equal(np.isfinite(arr),valid) or np.isinf(arr).any()
                        or np.any(np.abs(arr)>1)):
                    raise ValueError('scores and support disagree')
                has_data = valid.any()
                details['views'][key] = dict(origin_uv=index.uv, step_uv=index.step_uv, shape_yx=list(arr.shape),
                    valid=int(valid.sum()),geometry=index.geometry,
                    min=float(np.nanmin(arr)) if has_data else None,
                    max=float(np.nanmax(arr)) if has_data else None)
                for name,data in [('cosine',arr),('valid',valid.astype(np.uint8)*255)]:
                    buf=io.BytesIO()
                    tifffile.imwrite(buf,data,photometric='minisblack',metadata=None,
                                     description=CREDIT.replace('©','(c)')+' See query.json for coordinates.')
                    package.writestr(f'{key}/{name}.tif',buf.getvalue())
            package.writestr('query.json',json.dumps(details,indent=2,allow_nan=False)+'\n')
        return stream.getvalue()

