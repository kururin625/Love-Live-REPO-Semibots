# face_outline.py W : front-view half-widths of the face (sculpt FACE label vs base SDF) per height, y split in bands
import sys, numpy as np
W = sys.argv[1]
t = np.load(f'{W}/data/tpose.npz'); lab = t['lab']; o = t['origin']; h = float(t['h'])
b = np.load(f'{W}/data/base.npz'); sdf = b['sdf'].astype(np.float32)
def hw(occ, z, y0, y1):
    k = int(round((z - o[2])/h)); sl = occ[:, max(0, int((y0 - o[1])/h)):int((y1 - o[1])/h), k]
    xs = o[0] + np.nonzero(sl.any(1))[0]*h; xs = xs[np.abs(xs - 97.5) < 16]
    return (97.5 - xs.min(), xs.max() - 97.5) if len(xs) else (np.nan, np.nan)
print('z     sculpt(L,R) y<122   base y<122   | sculpt y<126  base y<126')
for z in [38.4, 38.7, 39.0, 39.5, 40, 41, 42, 43, 44, 45, 46, 47, 48, 50]:
    a = hw(lab == 1, z, 108, 122); c = hw(sdf < 0, z, 108, 122); a2 = hw(lab == 1, z, 108, 126); c2 = hw(sdf < 0, z, 108, 126)
    print(f'{z:5.1f}  {a[0]:5.1f} {a[1]:5.1f}   {c[0]:5.1f}   |  {a2[0]:5.1f} {a2[1]:5.1f}  {c2[0]:5.1f}')
