# face_fit.py W : smooth polynomial fit of the sculpt's face skin (eyes, brows, mouth, nose, strands excluded)
# plus the nose as a small analytic bump measured from the sculpt. Writes data/face_poly.json
import sys, json, numpy as np
from scipy import ndimage
W = sys.argv[1]
fd = np.load(f'{W}/data/face_depth.npz'); D = fd['D']; box = fd['box']; px = float(fd['px'])
m = np.load(f'{W}/data/facemask.npy') & np.isfinite(D)
xs = box[0] + np.arange(D.shape[0])*px; zs = box[2] + np.arange(D.shape[1])*px
X, Z = np.meshgrid(xs, zs, indexing='ij')
def ell(cx, cz, rx, rz): return ((X - cx)/rx)**2 + ((Z - cz)/rz)**2 < 1
feat = ell(91.8, 47.8, 3.9, 2.3) | ell(102.7, 48.3, 3.2, 3.5) | ell(103.0, 51.6, 3.8, 1.3) \
     | ell(91.0, 53.8, 3.4, 1.2) | ell(99.2, 55.0, 3.2, 1.2) | ell(97.5, 41.6, 3.0, 2.4) | ell(97.2, 44.9, 1.6, 1.5)
XS, ZC, RX, RZ = 97.5, 46.5, 10.0, 9.0
def basis(x, z, deg=4):
    u = (x - XS)/RX; v = (z - ZC)/RZ
    return np.stack([u**i*v**j for i in range(deg + 1) for j in range(deg + 1 - i) if i % 2 == 0], -1)   # even in u: symmetric
good = m & ~feat
for it in range(4):
    A = basis(X[good], Z[good]); c, *_ = np.linalg.lstsq(A, D[good], rcond=None)
    F = basis(X, Z) @ c
    good = m & ~feat & (D - F > -0.35) & (D - F < 0.6)
res = (D - F)[good]; print('fit rms %.3f' % np.sqrt((res**2).mean()), 'terms', len(c))
# nose: peak forward offset relative to the smooth fit, and its extent
r = np.where(m & ell(97.2, 44.9, 1.6, 1.5), D - F, 0)
k = np.argmin(r); nx, nz = X.flat[k], Z.flat[k]; nh = -r.flat[k]
print('nose tip x %.2f z %.2f height %.2f' % (nx, nz, nh))
# widths at half height
row = r[:, int((nz - box[2])/px)]; col = r[int((nx - box[0])/px), :]
wx = (row < -nh/2).sum()*px; wz = (col < -nh/2).sum()*px
print('nose half-height width x %.2f z %.2f' % (wx, wz))
for z in (40, 42, 44, 46, 48, 50, 52, 54):
    print(z, ' '.join('%.2f' % (basis(np.array([x]), np.array([z]))@c)[0] for x in (88, 90, 92, 94, 96, 97.5, 99, 101, 103, 105, 107)))
json.dump(dict(coef=c.tolist(), XS=XS, ZC=ZC, RX=RX, RZ=RZ, deg=4, nose=[float(nx), float(nz), float(nh), float(wx), float(wz)]),
          open(f'{W}/data/face_poly.json', 'w'), indent=1)
