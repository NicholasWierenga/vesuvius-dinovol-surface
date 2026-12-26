"""Read-only cross-field round-trip test. No feature vectors are exported."""
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import tifffile as tf
from fields import FIELDS, window
from geometry import load_mesh
import oracle
from store import LocalStore
from surface import MANIFEST


def read_example(path):
    with ZipFile(path) as archive:
        meta=json.loads(archive.read('query.json'))
        assert meta['snapshot_sha256']==MANIFEST and meta['dimensions']==480
        scores={}
        for key in ('A','B'):
            u,v,n=FIELDS[key]
            desc=meta['views'][key]
            assert desc['origin_uv']==[u,v] and desc['step_uv']==[1,1]
            arr,ok=(tf.imread(io.BytesIO(archive.read(f'{key}/{file}.tif'))) for file in ('cosine','valid'))
            assert arr.shape==ok.shape==(n,n) and arr.dtype==np.float32 and ok.dtype==np.uint8
            assert set(np.unique(ok)).issubset({0,255}) and np.array_equal(ok==255,np.isfinite(arr))
            assert np.isnan(arr[ok==0]).all() and np.nanmax(np.abs(arr))<=1.
            assert int((ok>0).sum())==desc['valid']
            scores[key]=arr
    return meta,scores


def main():
    mesh=load_mesh(Path(sys.argv[1]))
    source=LocalStore(Path(sys.argv[2]) if len(sys.argv)>2 else 'cache')
    picks=[]
    exported={}
    for k in ('A','B'):
        u,v,n=FIELDS[k]
        pos=(u+n//2,v+n//2)
        meta,maps=read_example(Path('examples')/f'841-{k}-{pos[0]}-{pos[1]}.zip')
        assert meta['field']==k and meta['uv']==list(pos)
        zyx,ok,vertices,_,_=window(mesh,FIELDS[k])
        np.testing.assert_allclose(zyx[n//2,n//2],meta['zyx'],atol=1e-10,rtol=0)
        q,s=source.gather(vertices)
        picks.append(oracle.sample_prototype(zyx[n//2,n//2],vertices,q,s))
        exported[k]=maps
    result={}
    for k in ('A','B'):
        zyx,ok,vertices,_,_=window(mesh,FIELDS[k])
        q,s=source.gather(vertices)
        i=np.linspace(0,ok.size-1,num=1024,dtype=int)
        ref=oracle.sample(zyx.reshape(-1,3)[i],ok.ravel()[i],vertices,q,s,np.stack(picks))
        actual=np.column_stack([exported[a][k].ravel()[i] for a in ('A','B')])
        np.testing.assert_allclose(actual,ref,atol=2e-5,rtol=0,equal_nan=True)
        result[k]=dict(sampled=len(i),supported=int(ok.ravel()[i].sum()),
                       oracle_max=float(np.nanmax(np.abs(actual-ref))))
    cross=[float(exported['A']['B'][256,256]),float(exported['B']['A'][512,512])]
    assert abs(cross[0]-cross[1])<2e-5
    result['reciprocal_centers']=cross
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()

