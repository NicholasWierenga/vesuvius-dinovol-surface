"""Offline verification of all scored pixels, with independent native-coordinate probes."""
import argparse
import hashlib
import json
from pathlib import Path

from bench import newbank
import numpy as np
import oracle
from fields import FIELDS, window
from geometry import load_mesh
from store import LocalStore

TOL = 2e-5


def compare(test, ref):
    if not np.array_equal(np.isnan(test), np.isnan(ref)) or not np.array_equal(np.isfinite(test), np.isfinite(ref)):
        raise AssertionError('mask mismatch')
    err = float(np.nanmax(np.abs(test - ref)))
    if not err < TOL:
        raise AssertionError(f'absolute error {err} exceeds {TOL}')
    return err


def rankings(x, ref):
    """Rank among 16 fixed prototypes, with margins from the reference."""
    different, low_margin, gap = 0, 0, 0.
    for start in range(0, len(x), 16384):
        y = ref[start:start+16384]
        ok = np.isfinite(y[:, 0])
        a, b = x[start:start+16384][ok], y[ok]
        if len(a):
            k = np.argmax(a, axis=1)
            changed = k != np.argmax(b, axis=1)
            different += int(changed.sum())
            gap = max(gap, float((b.max(axis=1) - b[np.arange(len(b)), k]).max()))
            top = np.partition(b, -2, axis=1)[:, -2:]
            low_margin += int((np.diff(top, axis=1) <= 2*TOL).sum())
    return dict(changed=different, max_lost_cosine=gap, margin_at_most_4e_5=low_margin)


def sample_indices(xyz, valid, clicks):
    rng = np.random.default_rng(841)
    n, m = valid.shape
    z = xyz[...,0]
    seam = valid & (np.abs((z + .5 + 96) % 192 - 96) < 4)
    edge = np.zeros_like(valid)
    for axis in (0,1):
        for d in (-1,1):
            edge |= valid & ~np.roll(valid,d,axis)
    edge[[0,-1],:] = valid[[0,-1],:]
    edge[:,[0,-1]] = valid[:,[0,-1]]
    indices = np.unique(np.concatenate([clicks, [0,m-1,(n-1)*m,n*m-1],
        rng.choice(n*m,4096,replace=False),
        *[rng.choice(np.flatnonzero(b), min(256, int(b.sum())), replace=False)
          for b in (seam, edge)]]))
    return indices, seam.ravel(), edge.ravel()


def run(args, field):
    mesh = load_mesh(args.mesh)
    xyz, mask, vertices, ids, w = window(mesh, FIELDS[field])
    if not len(vertices):
        assert not mask.any() and not w.any() and field == 'C'
        empty = newbank('sparse', ids, w, np.empty((0,480),np.int8), np.empty(0,np.float16))
        assert not empty.valid.any() and np.isnan(empty.score(np.ones(480))).all()
        return dict(geometry=0, valid=0, requests=0, pixels=mask.size)
    source = LocalStore(args.cache)
    q, s = source.gather(vertices)
    plan = json.loads((args.out / 'plan.json').read_text())[field]
    clicks = plan['clicks']
    zyx = xyz.reshape(-1,3)
    sample, seam, edge = sample_indices(xyz, mask, clicks)
    click_xyz = zyx[clicks]
    refs = np.stack([oracle.sample_prototype(pt, vertices, q, s) for pt in click_xyz])
    ref = oracle.sample(zyx[sample], mask.ravel()[sample], vertices, q, s, refs)
    wrong = oracle.negative_controls(zyx[sample], mask.ravel()[sample], vertices, q, s, click_xyz)
    neg = {}
    for name, values in wrong.items():
        both = np.isfinite(values) & np.isfinite(ref)
        errors = np.abs(values[both] - ref[both])
        neg[name] = dict(paired=int(both.sum()), lost=int((np.isfinite(ref) & ~both).sum()),
                         median=float(np.median(errors)), p95=float(np.percentile(errors,95)),
                         max=float(errors.max()))
    data = dict(pixels=mask.size, geometry=int(mask.sum()), vertices=len(q),
                invalid_vertices=int((s == 0).sum()), source=dict(source.stats),
                sampled_rows=len(sample), sampled_supported=int(np.isfinite(ref[:,0]).sum()),
                seam_count=int(seam.sum()), seam_samples=int(seam[sample].sum()),
                edge_samples=int(edge[sample].sum()), negatives=neg, methods={})
    norms = np.sqrt(np.einsum('ij,ij->i',q,q,dtype=np.float64)) * s
    data['scale_range'] = [float(s.min()),float(s.max())]
    data['vertex_norm_range'] = [float(norms.min()),float(norms.max())]
    baseline = None
    methods = ['tiled','gather','reuse','sparse'] + (['native','hybrid','fast'] if args.native else [])
    for method in methods:
        bank = newbank(method, ids,w,q,s)
        p = np.stack([bank.prototype(i) for i in clicks])
        scores = bank.score(p)
        if baseline is None:
            baseline = scores
            data['valid'] = int(bank.valid.sum())
            data['mask_sha256'] = hashlib.sha256(bank.valid.tobytes()).hexdigest()
        np.testing.assert_array_equal(np.isfinite(scores[:,0]), bank.valid)
        np.testing.assert_array_equal(bank.valid, np.isfinite(baseline[:,0]))
        np.testing.assert_array_equal(np.isfinite(scores), np.broadcast_to(bank.valid[:,None], scores.shape))
        info = dict(memory_bytes=bank.memory_bytes(), ref_max=compare(scores[sample],ref),
                    prototype_max=compare(p,refs), tiled_max=compare(scores,baseline),
                    seam_max=compare(scores[seam],baseline[seam]),
                    self_error=compare(scores[clicks,np.arange(16)],np.ones(16)),
                    winning_prototype=rankings(scores,baseline))
        if method in ('sparse','native','reuse','fast','hybrid'):
            info['single_max'] = max(compare(bank.score(p[i]), baseline[:,i]) for i in range(16))
            info['oracle_single_max'] = max(compare(bank.score(p[i])[sample],ref[:,i]) for i in range(16))
        if method == 'sparse':
            data['rescued'] = len(bank._redo)
            data['regular_min_mixture_norm'] = float(1/np.nanmax(bank._inv))
            if field=='A':
                _,submask,v8,i8,w8 = window(mesh,FIELDS[field],8)
                q8,s8 = source.gather(v8)
                subbank = newbank(method,i8,w8,q8,s8)
                subscore = subbank.score(p)
                info['stride8_max'] = compare(subscore, scores.reshape(*mask.shape,16)[::8,::8].reshape(-1,16))
                np.testing.assert_array_equal(subbank.valid, bank.valid.reshape(mask.shape)[::8,::8].ravel())
                data['stride8_pixels'] = submask.size
                # A small, explicitly bounded materialized matrix control for A8 only.
                if submask.size*480*4 > 32*2**20:
                    raise MemoryError("dense control bound")
                from scipy.sparse import csr_array
                mat = csr_array((w8.ravel(),i8.ravel(),np.arange(0,i8.size+1,8,dtype=np.int32)),
                                shape=(len(i8),len(q8)))
                dense = mat @ (q8.astype(np.float32)*s8.astype(np.float32)[:,None])
                dense /= np.linalg.norm(dense,axis=1)[:,None]
                info['stride8_dense_max'] = compare(subscore,dense@p.T)
                data['stride8_dense_bytes'] = dense.nbytes
                del dense
        data['methods'][method] = info
        del bank, scores
    data['source'] = {k:v for k,v in data['source'].items()}
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mesh',type=Path)
    parser.add_argument('--cache', type=Path, default=Path('cache'))
    parser.add_argument('--out', type=Path, default=Path('evidence'))
    parser.add_argument('--native',action='store_true')
    args=parser.parse_args()
    snapshot = json.loads((args.cache/'.store.json').read_text())
    if snapshot != json.loads((args.out/'payload-pins.json').read_text()):
        raise ValueError("benchmark snapshot changed")
    for field in FIELDS:
        data = run(args,field)
        (args.out/f'check-{field}.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
        print(field, data['valid'], data.get('methods',{}), flush=True)


if __name__=='__main__':
    main()

