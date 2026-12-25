# Part labelling of points on the chibi surface (used for mesh faces and for texels)
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy import ndimage
import vox
PART = dict(hair=0, face=1, skin=2, hand=3, torso=4, sleeve=5, skirt=6, leg=7, shoe=8, ribbon=9)
class Labeler:
    def __init__(self, W):
        self.occ, self.o, self.h = vox.load(f'{W}/honoka_vox.npz')
        d = np.load(f'{W}/honoka_src.npz'); self.src = d['src']; self.FD = d['FD']; self.FD15 = d['FD15']
        _, self.ind = ndimage.distance_transform_edt(self.src == 0, return_indices=True)
    def __call__(self, V):
        o, h, src = self.o, self.h, self.src
        ijk = np.clip(np.round((V - o)/h).astype(int), 0, np.array(src.shape)-1)
        n = self.ind[:, ijk[:,0], ijk[:,1], ijk[:,2]]
        s = src[n[0], n[1], n[2]]
        x, y, z = V.T
        fd = self.FD[ijk[:,0], ijk[:,2]]
        p = np.full(len(V), PART['hair'])
        p[s == 7] = PART['face']
        jaw = (s == 1) & (z < 9.8) & (z > 2.4) & (y < -4.0) & ((x/10.5)**2 + ((z - 10.6)/6.3)**2 <= 1.04)
        fd15 = self.FD15[ijk[:,0]]
        forehead = (s == 1) & (z < 27.0) & (z > 11.0) & (np.abs(x) < 9.4) & (y < -6.0) & (fd15 < 50)
        p[jaw | forehead] = PART['face']
        p[np.isin(s, [4, 8])] = PART['skin']
        p[s == 5] = PART['hand']
        p[s == 2] = PART['torso']
        p[s == 3] = PART['sleeve']
        p[s == 9] = PART['ribbon']
        p[s == 12] = PART['hair']
        r = np.isin(s, [1, 10, 11]) & (z < 2.4)
        low = r & ~((y > 4.0) & (z > -1.5))
        p[low & (z >= -12.0)] = PART['torso']
        p[low & (z < -12.0) & (s == 10)] = PART['skirt']
        p[low & (z < -12.0) & (s != 10)] = PART['leg']
        p[low & (z < -27.2)] = PART['shoe']
        return p
if __name__ == '__main__':
    import sys
    W = sys.argv[1]; V = np.load(f'{W}/{sys.argv[2]}')['v']
    p = Labeler(W)(V); np.save(f'{W}/{sys.argv[3]}', p.astype(np.uint8))
    json.dump(PART, open(f'{W}/parts.json', 'w'))
    print({k: int((p == v).sum()) for k, v in PART.items()})
