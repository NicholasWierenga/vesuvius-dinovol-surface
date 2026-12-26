"""One offline smoke replay of the exported example queries through the two-field API."""
import json
import os
import sys
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
import psutil

from check_examples import read_example
from surface import Study


def main():
    start=perf_counter()
    study=Study(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'cache')
    t1=perf_counter()
    counts=study.store.stats.copy()
    timings=[]
    for k,u,v in [('A',768,2816),('B',512,1408),('A',768,2816)]:
        maps,meta=study.query(k,u,v)
        timings.append(meta['seconds'])
        ref,expected=read_example(f'examples/841-{k}-{u}-{v}.zip')
        np.testing.assert_array_equal(meta['zyx'],ref['zyx'])
        for field in ('A','B'):
            np.testing.assert_allclose(maps[field],expected[field],rtol=0,atol=2e-5,equal_nan=True)
    if study.store.stats!=counts:
        raise RuntimeError("unexpected chunk activity after preparation")
    mem=psutil.Process().memory_info()
    print(json.dumps(dict(setup_s=t1-start,query_seconds=timings,setup_io=counts,
                          query_io_pairs=0,peak_including_reread_bytes=getattr(mem,'peak_wset',None),
                          checks='A center, B center, A center both fields against exported TIFFs'),indent=2))


if __name__=='__main__':
    main()

