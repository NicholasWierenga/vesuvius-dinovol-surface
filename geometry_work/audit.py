"""Offline audit. Run from the pilot directory with python -B geometry_work/audit.py MESH_ROOT."""
from pathlib import Path
import hashlib, itertools, json, sys, tempfile
from unittest.mock import patch
import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import geometry

ROOT = Path(sys.argv[1])
CASES = {"A": (2304, 256, 1024), "B": (1152, 256, 512), "C": (0, 0, 256)}
CANON = (1048576, 150816, 0)
def sha(obj):
    return hashlib.sha256(obj).hexdigest()

def expect(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return
    raise AssertionError(f"{fn.__name__} failed to reject invalid input")

def per_row(xyz, y, x, size, j):
    """A second construction using raw XYZ, four integer area weights and one division."""
    i, a = divmod(y+j,20)
    u, b = np.divmod(np.arange(x, x + size), 20)
    c = np.stack([xyz[i,u], xyz[i,u+1], xyz[i+1,u], xyz[i+1,u+1]], axis=0)
    ok = np.isfinite(c).all(axis=(0,2)) & (c != -1).all(axis=(0,2))
    w = np.stack([(20-a)*(20-b), (20-a)*b, a*(20-b), a*b])
    val = np.einsum("ijk,ij->jk", c, w, dtype=np.float64, optimize=False) / 400.0
    # Form gradients from adjacent samples. Reject any degenerate tangent pair.
    du = (c[1]-c[0])*(20-a)+(c[3]-c[2])*a
    dv = (c[2]-c[0])*(20-b[:,None])+(c[3]-c[1])*b[:,None]
    assert (np.cross(du[ok],dv[ok]) != 0).any(axis=1).all()
    # Reconstruct local float raster positions, then nested arithmetic like
    # sampling_math.hpp bilinear. NumPy has no fused multiply-add here.
    px = np.float32((x*.05 - np.floor(x*.05)) + np.arange(size)*.05)
    py = np.float32((y*.05 - np.floor(y*.05)) + j*.05)
    assert np.all(np.floor(px)+x//20 == u) and np.floor(py)+y//20 == i
    fx,fy = (px-np.floor(px))[:,None], py-np.floor(py)
    a0 = c[0]*(1-fx) + c[1]*fx
    b0 = c[2]*(1-fx) + c[3]*fx
    f = a0*(1-fy) + b0*fy
    assert f.dtype == np.float32
    return val[:,::-1], ok, f[:,::-1]

def audit(k, field, mesh, xyz):
    y,x,size = CASES[k]
    zyx,ok = mesh.sample(y,x,size,size)
    assert ok.sum() == CANON[field]
    assert ok.dtype == np.bool_ and zyx.dtype == np.float64
    assert np.array_equal(np.isnan(zyx), np.repeat((~ok)[...,None],3,axis=-1))
    err = err32 = 0.
    for j in range(size):
        exact,good,approx = per_row(xyz,y,x,size,j)
        assert np.array_equal(good,ok[j])
        err=max(err,abs(zyx[j,good]-exact[good]).max(initial=0.))
        err32=max(err32,abs(zyx[j,good]-approx[good]).max(initial=0.))
    assert err < 1e-10 and err32 < .005
    for top in range(0,size,123):
        for left in range(0,size,187):
            s,t = min(123,size-top), min(187,size-left)
            local, mask = mesh.sample(y+top,x+left,s,t)
            sl = np.s_[top:top+s, left:left+t]
            assert np.array_equal(local,zyx[sl],equal_nan=True)
            assert np.array_equal(mask,ok[sl])
    data=dict(case=k,pixels=int(ok.sum()),mask_sha256=sha(ok.astype("u1").tobytes()),max_abs_vox=err,approx_f32_vox=err32)
    if ok.any():
        data["min_zyx"]=zyx[ok].min(axis=0).tolist()
        data["max_zyx"]=zyx[ok].max(axis=0).tolist()
        data["center_zyx"]=zyx[size//2,size//2].tolist()
    hits=set()
    for row in range(0,size,32):
        row_slice = slice(row,row+32)
        q = (zyx[row_slice][ok[row_slice]]-3.5)/8
        lo,hi = np.floor(q).astype(int),np.ceil(q).astype(int)
        for idx in itertools.product([0,1],repeat=3):
            cells = np.where(idx,hi,lo)
            hits.update(np.unique((cells // [24,12,12]) @ [10000,100,1]).tolist())
    data.update(pairs=len(hits),decoded=len(hits)*24*12*12*482)
    if hits:
        data.update(z_slabs=sorted({val//10000 for val in hits}))
    print(json.dumps(data))
    return hits

def checks(mesh):
    for args in [(0,0,1025,1), (0,0,1,99999999), (0,0,1,0), (0,0,-1,1), (0,2**62,1,1)]:
        expect(ValueError,mesh.sample,*args)
    for args in [(True,0,1,1),(1,0.5,1,1),(0,1,1,1.0)]:
        expect(TypeError,mesh.sample,*args)
    for args in [(-64,-64,64,64),(100000,0,32,32),(4201,0,32,32),(0,4741,32,32)]:
        z,m=mesh.sample(*args)
        assert np.isnan(z).all() and not m.any()
    # Exercise an outer-vertex endpoint and an exact interior cell boundary.
    g=np.arange(27,dtype=np.float64).reshape(3,3,3)+100
    valid=np.ones((3,3),dtype=bool)
    synth=geometry.Mesh("synthetic",g,valid)
    z,v=synth.sample(39,39,3,3)
    assert np.array_equal(z[1,1],g[-1,-1]) and v.sum()==4
    valid[2,2]=False
    z,v=synth.sample(19,19,2,2)
    assert v.sum()==3 and not v[1,1] and np.isnan(z[1,1]).all()
    # Mocks supply invalid data, no copy of official geometry is written.
    expect(ValueError,geometry.load_mesh,ROOT/"20260220213127-on-20250821151531-8um.tifxyz")
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
        d=Path(tmp)/geometry.W00
        d.mkdir()
        for f in ("meta.json","x.tif","y.tif","z.tif"):
            (d/f).write_bytes(b"0"*282)
        with patch.object(tifffile,"imread",side_effect=AssertionError("decoded before verifying file")):
            expect(ValueError,geometry.load_mesh,d)
            (d/"mask.tif").touch()
            expect(ValueError,geometry.load_mesh,d)

if __name__=="__main__":
    for d in sorted(geometry._PINS):
        mesh=geometry.load_mesh(ROOT/d)
        print(json.dumps(dict(folder=d,shape=mesh.valid.shape,vertices=int(mesh.valid.sum()))))
    mesh=geometry.load_mesh(ROOT/geometry.W00)
    xyz=np.stack([tifffile.imread(ROOT/geometry.W00/f"{ax}.tif",maxworkers=1) for ax in "xyz"],axis=-1)
    checks(mesh)
    a,b,c=[audit(k,f,mesh,xyz) for f,k in enumerate(CASES)]
    assert len(a)==113 and len(b)==21 and not (a&b or c)
    if len(sys.argv) == 3:
        planned = set(map(tuple,json.loads(Path(sys.argv[2]).read_bytes())))
        expected = {(k // 10000,(k // 100) % 100,k % 100) for k in a|b|c}
        assert planned == expected
        print("Verified", len(planned), "pilot planner chunk coordinates")
    print("PASS")

