"""Validate adapters on genuine vc_reader samples. Run after villa_points.py."""
import argparse
import hashlib
import json
from pathlib import Path

from bench import newbank
from fields import FIELDS, window
from geometry import W00, load_mesh
from grid import stencil
import numpy as np
import oracle
from store import LocalStore
from surface import SurfaceIndex
from verify import compare


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mesh',type=Path)
    ap.add_argument('--cache',type=Path,default=Path('cache'))
    ap.add_argument('--inputs',type=Path,default=Path('native_work'))
    ap.add_argument('--out',type=Path,default=Path('evidence'))
    args=ap.parse_args()
    mesh=load_mesh(args.mesh)
    spec=json.loads((args.inputs/'villa.json').read_text())
    plan=json.loads((args.out/'plan.json').read_text())
    result={}
    for name in ('A','B','C','A8'):
        src=spec[name]
        path=args.inputs/f'{name}.npy'
        if path.stat().st_size>13*1024*1024:
            raise ValueError('oversized raster')
        xyz=np.load(path,allow_pickle=False,mmap_mode='r')
        u,v,side=FIELDS[name[0]]
        step=8 if name=='A8' else 1
        if (src['mesh']!=W00 or mesh.name!=W00 or src['uv']!=[u,v]
                or src['step_uv']!=[step,step] or xyz.shape!=(side//step,side//step,3)
                or xyz.dtype!=np.float32 or hashlib.sha256(xyz.tobytes()).hexdigest()!=src['sha256']):
            raise ValueError('incorrect raster source, coordinates, dimensions, dtype or checksum')
        mask=np.isfinite(xyz).all(-1)
        if src['valid']!=int(mask.sum()) or src['shape']!=list(mask.shape):
            raise ValueError('incorrect raster shape or validity metadata')
        store=LocalStore(args.cache)
        view=SurfaceIndex.from_villa_xyz(store,xyz,mask,uv=(u,v),step_uv=(step,step),mesh_name=W00)
        original, valid, vertices, ids, w = window(mesh,FIELDS[name[0]],step)
        np.testing.assert_array_equal(mask,valid)
        np.testing.assert_array_equal(view.mask,valid)
        data=dict(**src,requests=store.stats['requests'])
        result[name]=data
        if name=='C':
            assert not valid.any() and not store.stats['requests']
            continue
        if step==8:
            assert view.pixel(u+8,v+8)==(1,1)
            try:
                view.pixel(u+1,v+1)
            except ValueError:
                pass
            else:
                raise AssertionError('off-lattice selection')
        old=original.reshape(-1,3)
        alt=xyz[...,::-1].reshape(-1,3).astype(np.float64)
        fl=np.flatnonzero(mask)
        clicks=plan[name[0]]['clicks']
        click_uv=[(u+i%side,v+i//side) for i in clicks]
        new_clicks=[i//side//step*(side//step)+(i%side)//step for i in clicks]
        oldbank=newbank('sparse',ids,w,*store.gather(vertices))
        oldp=np.stack([oldbank.prototype(i) for i in new_clicks])
        newp=np.stack([view.prototype(*uv) for uv in click_uv])
        aa=oldbank.score(oldp)
        bb=view.bank.score(newp)
        delta=np.abs(aa-bb)
        loc0=(old[fl]-3.5)/8
        loc1=(alt[fl]-3.5)/8
        shifted=fl[np.any((np.floor(loc0)!=np.floor(loc1))|(np.ceil(loc0)!=np.ceil(loc1)),axis=1)]
        chosen=np.unique(np.r_[new_clicks,shifted,fl[np.linspace(0,len(fl)-1,min(1024,len(fl)),dtype=int)]])
        zyx=alt[chosen]
        vv,_,_=stencil(zyx,np.ones(len(chosen),bool))
        q,s=store.gather(vv)
        pp=np.stack([oracle.sample_prototype(alt[i],vv,q,s) for i in new_clicks])
        expected=oracle.sample(zyx,np.ones(len(chosen),bool),vv,q,s,pp)
        data.update(same_input_oracle_max=compare(bb[chosen],expected),oracle_pixels=len(chosen),
            voxel_max=float(np.nanmax(np.abs(old-alt))),shifted_stencils=len(shifted),
            different_geometry_max=float(np.nanmax(delta)),scores_changed_at_least_2e_5=int((delta>=2e-5).sum()),
            comparisons=int(np.isfinite(delta).sum()),mask_difference=0)
        if name=='A':
            a8=bb.reshape(side,side,16)[::8,::8].copy().reshape(-1,16)
        if name=='A8':
            data['stride_check_max']=compare(bb,a8)
        del aa,bb,view,oldbank,vertices,ids,w
        print(name,data,flush=True)
    (args.out/'villa-control.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()

