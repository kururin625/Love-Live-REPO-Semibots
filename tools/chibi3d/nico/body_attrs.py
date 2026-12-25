# body_attrs.py W : per-vertex part id and "hidden under a layer" flag for the quad base body
import sys, numpy as np
from scipy import ndimage
W = sys.argv[1]
q = dict(np.load(f'{W}/data/body_quads.npz'))
b = np.load(f'{W}/data/base.npz'); P = b['part']; o = b['origin']; h = float(b['h']); SDF = b['sdf'].astype(np.float32)
lab = np.load(f'{W}/data/tpose_layers.npz')['lab']
V = q['v']
# part: nearest inside voxel
inside = SDF < 0
_, ind = ndimage.distance_transform_edt(~inside, return_indices=True)
vi = np.clip(np.round((V - o)/h).astype(int), 0, np.array(P.shape) - 1)
ii = tuple(ind[k][vi[:, 0], vi[:, 1], vi[:, 2]] for k in range(3))
q['part'] = P[ii]
cover = ndimage.binary_dilation((lab > 0) & ~inside, iterations=3)
q['hidden'] = ndimage.map_coordinates(cover.astype(np.float32), ((V - o)/h).T, order=1) > 0.5
np.savez_compressed(f'{W}/data/body_quads.npz', **q)
print('body verts', len(V), 'hidden frac %.2f' % q['hidden'].mean(), 'parts', np.bincount(q['part'], minlength=13)[:13])
