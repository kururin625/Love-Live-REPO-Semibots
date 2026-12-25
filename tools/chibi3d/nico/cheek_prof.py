# cheek_prof.py W : sculpt face skin depth (front y of the FACE label) vs base SDF depth across the cheeks
import sys, numpy as np
W = sys.argv[1]
t = np.load(f'{W}/data/tpose.npz'); lab = t['lab']; o = t['origin']; h = float(t['h'])
b = np.load(f'{W}/data/base.npz'); sdf = b['sdf'].astype(np.float32)
def front(occ, x, z):
    i = int(round((x - o[0])/h)); k = int(round((z - o[2])/h)); c = occ[i, :, k]
    j = np.nonzero(c)[0]; return o[1] + j[0]*h if len(j) else np.nan
face = lab == 1; body = sdf < 0
xs = [86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97.5, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109]
print('z \\ x ' + ' '.join(f'{x:6.1f}' for x in xs))
for z in [39.0, 40.0, 41.0, 42.0, 43.0, 44.0, 45.5, 47.0]:
    print(f'{z:4.1f} S ' + ' '.join(f'{front(face, x, z):6.1f}' for x in xs))
    print(f'{z:4.1f} B ' + ' '.join(f'{front(body, x, z):6.1f}' for x in xs))
