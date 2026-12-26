"""Optional CPU Villa integration. Generate exact w00 raster inputs with vc_reader."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from vc_reader import tifxyz

W00 = "20260220213127-on-20250821151531-9.366um.tifxyz"
PINS = {"x.tif":"e9ecdbe1481d9d50303cefe51d83e65dfa129f32e9921a4d28adc5b689326b9e",
        "y.tif":"ba2567e70adfa7a12b72448aa3b39f176a4156896085b429938e491507eff97f",
        "z.tif":"14a84cadd3a2216b0a32b3d3cc3852877f17a73c3564041779b95d5496c50762",
        "meta.json":"cd1cb9722578a2fa2af59e3e32b0fdf1a6a9dc154d2169211e5884f9a2a43e5a"}


def raster(surface, uv, side, step):
    """Villa's argument order is row then column. Its returned points are XYZ."""
    u, v = uv
    rows,cols = np.mgrid[v:v+side:step,u:u+side:step]
    xyz, mask = surface.points_at(np.ascontiguousarray(rows/20, np.float32),
                                  np.ascontiguousarray(cols/20, np.float32),
                                  interpolation='linear')
    return xyz, np.asarray(mask, dtype=bool)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mesh',type=Path)
    p.add_argument('--out',type=Path,default=Path('native_work'))
    args=p.parse_args()
    if args.mesh.name != W00 or set(obj.name for obj in args.mesh.iterdir()) != set(PINS):
        raise ValueError('requires exact local w00 mesh')
    for name,digest in PINS.items():
        with (args.mesh/name).open('rb') as f:
            if hashlib.sha256(f.read(201007)).hexdigest()!=digest:
                raise ValueError('mesh hash mismatch')
    surf = tifxyz.read(str(args.mesh.resolve()))
    args.out.mkdir(exist_ok=True,parents=True)
    result={}
    for key,u,v,side,step in [('A',256,2304,1024,1),('B',256,1152,512,1),('C',0,0,256,1),('A8',256,2304,1024,8)]:
        xyz,valid=raster(surf,(u,v),side,step)
        print(key,xyz.shape,valid.shape,int(valid.sum()),flush=True)
        if valid.shape!=(side//step,)*2 or xyz.shape!=(*valid.shape,3):
            raise ValueError("unexpected vc_reader return shape")
        np.testing.assert_array_equal(np.isfinite(xyz).all(-1),valid)
        np.save(args.out/f'{key}.npy',xyz,allow_pickle=False)
        result[key]=dict(mesh=W00,uv=[u,v],step_uv=[step,step],shape=list(valid.shape),
                         valid=int(valid.sum()),sha256=hashlib.sha256(xyz.tobytes()).hexdigest())
    (args.out/'villa.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()

