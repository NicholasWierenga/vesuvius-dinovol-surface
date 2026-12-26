"""Fresh process CPU benchmark. Run after fields.py and store.py."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[name] = '1'

import numpy as np
import psutil
from threadpoolctl import threadpool_info

from controls import TiledBank, GatherBank, ReuseBank
from sparsebank import SparseBank
from hybrid import FloatBank
from fastcontrol import FastReuseBank
from fields import FIELDS, window
from geometry import load_mesh
from store import LocalStore


def newbank(method, ids, weights, q, s):
    if method in ('sparse', 'native'):
        return SparseBank(ids, weights, q, s, native=method == 'native')
    cls = dict(tiled=TiledBank, gather=GatherBank, reuse=ReuseBank, fast=FastReuseBank, hybrid=FloatBank)[method]
    return cls(ids, weights, q, s)


def peak():
    mem = psutil.Process().memory_info()
    if hasattr(mem, 'peak_wset'):
        return mem.peak_wset
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == 'darwin' else 1024)


def measure(args):
    field, method = args.one
    clicks = json.loads((args.out / 'plan.json').read_text())[field]['clicks']
    t = time.perf_counter
    cpu = time.process_time
    initial = psutil.Process().memory_info().rss
    c0, t0 = cpu(), t()
    xyz, support, vertices, ids, weights = window(load_mesh(args.mesh), FIELDS[field])
    geo = t()
    store = LocalStore(args.cache)
    q, scales = store.gather(vertices)
    read = t()
    n = support.size
    del xyz, support, vertices
    bank = newbank(method, ids, weights, q, scales)
    del ids, weights, q, scales
    ready = t()
    times, checks = [], []
    result = dict(method=method, field=field, pid=os.getpid(), geometry_s=geo-t0,
                  local_io_s=read-geo, setup_s=ready-read, initial_rss_bytes=initial,
                  io=store.stats)
    if not args.batch:
        for i in clicks:
            start = t()
            score = bank.score(bank.prototype(i))
            done = t()
            times.append(done - start)
            checks.append(float(score[i]))
            del score
        result.update(seq16_cpu_s=cpu()-c0, seq16_s=done-t0, seq_peak_bytes=peak(),
                      first_total_s=ready-t0+times[0], query_s=times,
                      warm_median_s=float(np.median(times[1:])))
        if not np.allclose(checks, 1, rtol=0, atol=2e-5):
            raise AssertionError('inaccurate self score')
    b0 = t()
    batch = bank.score(np.stack([bank.prototype(i) for i in clicks]))
    b1 = t()
    if args.batch:
        result.update(batch_total_s=b1-t0, projection_s=b1-read, batch_cpu_s=cpu()-c0)
    else:
        result.update(warm_batch16_s=b1-b0)
    result.update(peak_bytes=peak(), valid=int(bank.valid.sum()),
                  threads=[{k:p[k] for k in ('internal_api','version','num_threads')}
                           for p in threadpool_info()])
    if batch.shape != (n, 16) or not np.allclose(batch[clicks, np.arange(16)], 1, rtol=0, atol=2e-5):
        raise AssertionError('inaccurate batch')
    if any(p['num_threads'] != 1 for p in result['threads']):
        raise RuntimeError('thread budget mismatch')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mesh', type=Path)
    p.add_argument('--cache', type=Path, default=Path('cache'))
    p.add_argument('--out', type=Path, default=Path('evidence'))
    p.add_argument('--one', nargs=2, metavar=('FIELD','METHOD'))
    p.add_argument('--methods', nargs='+', default=['gather','tiled','reuse','sparse'])
    p.add_argument('--fields', nargs='+', default=['A','B'])
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--batch', action='store_true')
    p.add_argument('--prefix', default='run')
    args = p.parse_args()
    if args.one:
        print(json.dumps(measure(args), allow_nan=False))
        return
    for j in range(args.runs):
        order = args.methods if j % 2 == 0 else list(reversed(args.methods))
        for field in args.fields:
            for method in order:
                if j and method in ('gather','tiled') and not args.batch:
                    continue
                cmd = [sys.executable, '-B', __file__, str(args.mesh), '--out', str(args.out),
                       '--cache', str(args.cache), '--one', field, method]
                if args.batch:
                    cmd.append('--batch')
                res = json.loads(subprocess.check_output(cmd, text=True))
                prefix = args.prefix + ('-batch' if args.batch else '')
                fn = args.out / f'{prefix}-{field}-{method}-{j+1}.json'
                fn.write_text(json.dumps(res, indent=2) + '\n')
                duration = res.get('seq16_s', res.get('batch_total_s'))
                print(f'{fn.name}  {duration:.4f} s  {res["peak_bytes"]/1048576:.1f} MiB', flush=True)


if __name__ == '__main__':
    main()

