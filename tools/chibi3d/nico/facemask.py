# facemask.py W : visible face-skin columns (front view) by flood fill from the cheeks without crossing depth steps
import sys, numpy as np
from scipy import ndimage
from PIL import Image
W = sys.argv[1]
ff = np.load(f'{W}/data/facefit.npz'); fd = np.load(f'{W}/data/face_depth.npz')['D']
fb = ff['box']; fpx = float(ff['px']); FCX, FCZ, FRX, FRZ = ff['oval']; fS = ff['S']
xs = fb[0] + (np.arange(fd.shape[0]) + 0.5)*fpx; zs = fb[2] + (np.arange(fd.shape[1]) + 0.5)*fpx
XX, ZZ = np.meshgrid(xs, zs, indexing='ij')
oval = ((XX - FCX)/(FRX*1.04))**2 + ((ZZ - FCZ)/(FRZ*1.04))**2 < 1
D = np.where(np.isfinite(fd), fd, 200.0)
# depth steps between neighbours
st = np.zeros(D.shape, bool); thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.12
for a in (0, 1):
    dd = np.abs(np.diff(D, axis=a))
    s = dd > thr
    if a == 0: st[1:] |= s; st[:-1] |= s
    else: st[:, 1:] |= s; st[:, :-1] |= s
free = oval & ~st & np.isfinite(fd) & (np.abs(fd - fS) < 3.0)
lab, nl = ndimage.label(free)
seeds = [(97.0, 42.0), (92.0, 43.5), (102.5, 43.5), (97.0, 47.5), (90.5, 47.0), (104.5, 46.0)]
keep = set()
for sx, sz in seeds:
    i = int((sx - fb[0])/fpx); k = int((sz - fb[2])/fpx); keep.add(lab[i, k])
keep.discard(0)
face = np.isin(lab, list(keep))
face = ndimage.binary_closing(face, iterations=2)
face = ndimage.binary_fill_holes(face)
face = ndimage.binary_dilation(face, iterations=1) & oval
np.save(f'{W}/data/facemask.npy', face)
import os
if os.path.exists(f'{W}/out/fd_shade.png'):            # optional preview over a shaded depth image
    im = np.asarray(Image.open(f'{W}/out/fd_shade.png').convert('RGB')).astype(float)
    mm = np.kron(np.flipud(face.T), np.ones((2, 2), bool)); im[mm] = im[mm]*0.55 + np.array([255, 120, 80])*0.45
    Image.fromarray(im.astype(np.uint8)).save(f'{W}/out/fd_facemask.png')
print('face px', face.sum())
