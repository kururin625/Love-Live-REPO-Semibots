# facefit.py face_depth.npz out.npz : smooth face surface S(x,z) fitted to the skin, + skin classification
import sys, numpy as np
from scipy import ndimage
d = np.load(sys.argv[1]); D = d['D']; box = d['box']; px = float(d['px'])
xs = box[0] + (np.arange(D.shape[0]) + 0.5)*px; zs = box[2] + (np.arange(D.shape[1]) + 0.5)*px
XX, ZZ = np.meshgrid(xs, zs, indexing='ij')
CX, CZ, RX, RZ = 97.3, 46.8, 10.6, 9.6
oval = ((XX-CX)/RX)**2 + ((ZZ-CZ)/RZ)**2 < 1
valid = np.isfinite(D)
# initial skin samples: lower face cheeks/chin, avoiding hands, mouth and eyes
seed = oval & valid & (ZZ < 50) & (np.abs(D - 115.5) < 3.5)
seed &= ~((XX > 94.5) & (XX < 102) & (ZZ > 38.8) & (ZZ < 44.3))     # mouth
seed &= ~((XX > 99.5) & (XX < 106.5) & (ZZ > 45.5) & (ZZ < 53))     # open eye
seed &= ~((XX > 88) & (XX < 95) & (ZZ > 46) & (ZZ < 51))            # wink
seed &= ~((XX < 91.5) & (ZZ < 46.5)) & ~((XX > 103.5) & (ZZ < 46.5))  # hands
def basis(x, z):
    u = (x - CX)/RX; v = (z - CZ)/RZ
    return np.stack([np.ones_like(u), u, v, u*u, u*v, v*v, u*u*v, u*v*v, v**3, u**4, v**4, u*u*v*v], -1)
m = seed.copy()
for it in range(8):
    A = basis(XX[m], ZZ[m]); c, *_ = np.linalg.lstsq(A, D[m], rcond=None)
    S = basis(XX, ZZ) @ c
    r = D - S
    m = seed & (np.abs(r) < (0.6 if it < 3 else 0.3))
    print(it, m.sum(), np.abs(r[m]).mean())
# skin: inside oval, not protruding (hair/hands in front), allow carved recess
r = np.where(valid, D - S, 9)
skin = oval & valid & (r > -0.45) & (r < 3.0)
np.savez_compressed(sys.argv[2], S=S, skin=skin, coef=c, box=box, px=px, oval=np.array([CX, CZ, RX, RZ]))
