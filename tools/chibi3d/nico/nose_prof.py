import sys, numpy as np
W = sys.argv[1]
t = np.load(f'{W}/data/face_depth.npz'); D = t['D']; px = float(t['px'])
def sd(x, z): return D[int(round((x-80)/px)), int(round((z-34)/px))]
b = np.load(f'{W}/data/base.npz'); sdf = b['sdf'].astype(np.float32); o = b['origin']; h = float(b['h'])
def bd(x, z):
    i = int(round((x-o[0])/h)); k = int(round((z-o[2])/h)); col = sdf[i, :, k]
    j = np.nonzero(col < 0)[0]
    if len(j) == 0: return np.nan
    j = j[0]; return o[1] + h*(j - 1 + col[j-1]/(col[j-1]-col[j]))
print('vertical x=97.1: z  sculpt  base')
for z in np.arange(38, 53.1, 0.5): print(f'{z:5.1f} {sd(97.1,z):7.2f} {bd(97.1,z):7.2f}')
print('horizontal z=44.9: x sculpt base')
for x in np.arange(92, 103.1, 0.5): print(f'{x:5.1f} {sd(x,44.9):7.2f} {bd(x,44.9):7.2f}')
print('horizontal z=41.5 (mouth level, cheeks): x sculpt base')
for x in np.arange(86, 109.1, 1.0): print(f'{x:5.1f} {sd(x,41.5):7.2f} {bd(x,41.5):7.2f}')
