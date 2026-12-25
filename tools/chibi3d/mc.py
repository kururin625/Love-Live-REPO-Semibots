import sys, numpy as np
sys.path.insert(0, sys.argv[1]); import vox
from scipy import ndimage
from skimage import measure
occ, o, h = vox.load(sys.argv[2])
sig = float(sys.argv[4]) if len(sys.argv) > 4 else 0.9
f = ndimage.gaussian_filter(occ.astype(np.float32), sig)
if len(sys.argv) > 5:
    e = np.unpackbits(np.load(sys.argv[5])['edit'])[:occ.size].reshape(occ.shape).astype(np.float32)
    w = np.clip(ndimage.gaussian_filter(e, 2.0)*1.5, 0, 1)
    fb = ndimage.gaussian_filter(occ.astype(np.float32), float(sys.argv[6]) if len(sys.argv) > 6 else 3.0)
    f = f*(1-w) + fb*w
v, t, nrm, _ = measure.marching_cubes(f, 0.5, spacing=(h, h, h))
v = v + o
t = t[:, ::-1]   # outward winding
np.savez_compressed(sys.argv[3], v=v.astype(np.float32), t=t.astype(np.int32))
print(len(v), len(t))
