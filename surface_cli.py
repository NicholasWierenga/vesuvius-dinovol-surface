"""Project one or several clicks across the fixed A and B fields, entirely offline."""
import argparse
import json
import os
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

from surface import Study


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mesh',type=Path,help='verified 20260220213127 w00 TIFXYZ directory')
    p.add_argument('--cache',type=Path,default=Path('cache'))
    p.add_argument('--native',action='store_true',help='use your locally compiled sparse_kernel')
    p.add_argument('--out',type=Path,required=True,help='destination directory, never overwrite an export')
    p.add_argument('--click',nargs=3,metavar=('FIELD','U','V'),action='append',
                   help='absolute UV click. Repeat this flag to reuse one index. Default A 768 2816')
    a=p.parse_args()
    picks=a.click or [('A','768','2816')]
    if len(picks)>16:
        p.error('at most 16 clicks per invocation')
    study=Study(a.mesh,a.cache,native=a.native)
    paths={}
    for key,u,v in picks:
        if key not in study.views:
            p.error('field must be A or B')
        u,v=int(u),int(v)
        study.views[key].pixel(u,v)
        target=a.out/f'841-{key}-{u}-{v}.zip'
        if target in paths or target.exists():
            p.error(f'duplicate or existing export: {target.name}')
        paths[target]=(key,u,v)
    a.out.mkdir(parents=True,exist_ok=True)
    for path,pick in paths.items():
        maps,meta=study.query(*pick)
        payload=study.export(maps,meta)
        with path.open('xb') as f:
            f.write(payload)
        print(json.dumps(dict(file=path.name,**meta),allow_nan=False))


if __name__=='__main__':
    main()

