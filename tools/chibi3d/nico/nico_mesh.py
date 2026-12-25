# nico_mesh.py W : T-pose label volume -> base body mesh (closed) + layer meshes (open where buried)
import sys, json, numpy as np
from scipy import ndimage
from skimage import measure
W = sys.argv[1]
d = np.load(f'{W}/data/tpose.npz'); lab = d['lab']; o = d['origin']; h = float(d['h'])
rig = json.load(open(f'{W}/data/rig.json')); MAT = rig['MAT']
BASE = [MAT[k] for k in ('FACE', 'HAND', 'LEG', 'SHOE', 'FILL')]
LAYERS = {'HairFront': [MAT['HAIR_F']], 'HairBack': [MAT['HAIR_B']], 'TailL': [MAT['TAIL_L']], 'TailR': [MAT['TAIL_R']],
          'Bows': [MAT['BOW']], 'Uniform': [MAT['UNIFORM']], 'Skirt': [MAT['SKIRT']], 'Shoes': [MAT['SHOE']]}
U0 = lab > 0
# drop loose specks (keep components > 400 voxels)
lb, nn = ndimage.label(U0); sz = ndimage.sum(U0, lb, range(1, nn + 1))
small = np.isin(lb, 1 + np.nonzero(sz < 400)[0]); lab[small] = 0
print('components', nn, 'dropped', int((sz < 400).sum()))
def mc(mask, sig=0.75):
    # pad so the surface is closed
    f = ndimage.gaussian_filter(mask.astype(np.float32), sig)
    f = np.pad(f, 2)
    v, t, nrm, _ = measure.marching_cubes(f, 0.5)
    v = (v - 2)*h + o
    return v, t[:, ::-1].copy()
def sample(vol, V, order=1):
    return ndimage.map_coordinates(vol, ((V - o)/h).T, order=order, mode='nearest')
def nearest_label(V, labs):
    m = np.isin(lab, labs)
    _, ind = ndimage.distance_transform_edt(~m, return_indices=True)
    vi = np.clip(np.round((V - o)/h).astype(int), 0, np.array(lab.shape) - 1)
    return lab[ind[0][vi[:, 0], vi[:, 1], vi[:, 2]], ind[1][vi[:, 0], vi[:, 1], vi[:, 2]], ind[2][vi[:, 0], vi[:, 1], vi[:, 2]]]
out = {}
# ---- the shared smooth base body (base_sdf.py) replaces the sculpt's base; the old base labels go away
bs = np.load(f'{W}/data/base.npz'); SDF = bs['sdf'].astype(np.float32); PART = bs['part']
brig = json.load(open(f'{W}/data/base_rig.json')); XS = brig['XS']; BJ = brig['J']
body = SDF < 0
# shoes: the sculpt's right shoe, turned to point straight forward and centred on the base leg, mirrored for the left
SEG = rig['SEG']; seg = d['seg']
rs = (lab == MAT['SHOE']) & (seg == SEG['R_FOOT'])
Uold = lab > 0                      # the sculpt's solid: layer faces buried in it stay deleted
# a side-lock strand tip that touches the right sleeve was labelled as jacket: give it back to the hair
_ZZ = (o[2] + np.arange(lab.shape[2])*h)[None, None, :]; _XX = (o[0] + np.arange(lab.shape[0])*h)[:, None, None]
_st = (lab == MAT['UNIFORM']) & (_ZZ > 38.3) & (np.abs(_XX - 97.5) > 11.0)
lab[_st] = MAT['HAIR_F']; print('jacket->hair strand voxels', int(_st.sum()))
# the bows' upright top loops stand above the hair cap and were labelled as back hair: give them back to the bows
_YY = (o[1] + np.arange(lab.shape[1])*h)[None, :, None]
_out = ((_XX - 97.5)/14.6)**2 + ((_YY - 130.5)/16.5)**2 + ((_ZZ - 50.0)/18.0)**2 > 1.0
_nb = ndimage.distance_transform_edt(lab != MAT['BOW'])*h < 2.5
_bl = (lab == MAT['HAIR_B']) & _out & _nb
lab[_bl] = MAT['BOW']; print('hair->bow loop voxels', int(_bl.sum()))
lab[np.isin(lab, [MAT['FACE'], MAT['HAND'], MAT['LEG'], MAT['FILL'], MAT['SHOE']])] = 0
P = o + np.argwhere(rs)*h
c = P[:, :2].mean(0); C = np.cov((P[:, :2] - c).T); ev, evec = np.linalg.eigh(C); ax = evec[:, 1]
if ax[1] < 0: ax = -ax
ang = np.arctan2(ax[0], ax[1])                 # angle of the toe axis from +y
ca, sa = np.cos(ang), np.sin(ang)
lx = XS - BJ['hip_x']
def shoe_dst(Q, side):
    q = Q.copy(); q[:, :2] -= c
    x = ca*q[:, 0] - sa*q[:, 1]; y = sa*q[:, 0] + ca*q[:, 1]
    q[:, 0] = x + lx; q[:, 1] = y + c[1]
    q[:, 2] += 0.0
    if side == 'L': q[:, 0] = 2*XS - q[:, 0]
    return q
for side in ('R', 'L'):
    # sample destination grid inside the box by inverse mapping
    Q = shoe_dst(P, side); lo = Q.min(0) - 0.6; hi = Q.max(0) + 0.6
    gi = [np.arange(int((lo[k] - o[k])/h), int((hi[k] - o[k])/h) + 1) for k in range(3)]
    G = np.stack(np.meshgrid(*gi, indexing='ij'), -1).reshape(-1, 3); Gp = o + G*h
    q = Gp.copy()
    if side == 'L': q[:, 0] = 2*XS - q[:, 0]
    q[:, 0] -= lx; q[:, 1] -= c[1]
    x = ca*q[:, 0] + sa*q[:, 1]; y = -sa*q[:, 0] + ca*q[:, 1]
    q[:, 0] = x + c[0]; q[:, 1] = y + c[1]
    si = np.round((q - o)/h).astype(int); ok = np.all((si >= 0) & (si < np.array(lab.shape)), 1)
    m = np.zeros(len(G), bool); m[ok] = rs[si[ok, 0], si[ok, 1], si[ok, 2]]
    G = G[m]; lab[G[:, 0], G[:, 1], G[:, 2]] = MAT['SHOE']
print('shoe toe angle deg %.1f' % np.degrees(ang))
U = (lab > 0) | body | Uold
depthU = ndimage.distance_transform_edt(U)*h
depthN = ndimage.distance_transform_edt((lab > 0) | body)*h      # shoes: closed against the new body only
v, t, _, _ = measure.marching_cubes(np.pad(SDF, 1, constant_values=50.0), 0.0); v = (v - 1)*h + o; t = t[:, ::-1].copy()
vi = np.clip(np.round((v - o)/h).astype(int), 0, np.array(lab.shape) - 1)
vpart = PART[vi[:, 0], vi[:, 1], vi[:, 2]]
layers_all = (lab > 0) & ~body
cover = ndimage.binary_dilation(layers_all, iterations=2)
hidden = sample(cover.astype(np.float32), v, 0) > 0.5
out['Body'] = dict(v=v, t=t, mat=vpart, hidden=hidden)
print('Body', len(v), len(t), 'hidden frac %.2f' % hidden.mean())
np.savez_compressed(f'{W}/data/tpose_layers.npz', lab=lab, origin=o, h=h)
# ---- layers: extend under neighbours, then delete buried faces
erU = ndimage.binary_erosion(U, iterations=2)
for nm, ms in LAYERS.items():
    L = np.isin(lab, ms)
    if not L.any(): continue
    Lx = L | (ndimage.binary_dilation(L, iterations=3) & erU)
    v, t = mc(Lx)
    c = v[t].mean(1)
    dep = sample((depthN if nm == 'Shoes' else depthU).astype(np.float32), c)
    keep = dep < 0.32
    t = t[keep]
    used = np.unique(t); remap = -np.ones(len(v), int); remap[used] = np.arange(len(used))
    v = v[used]; t = remap[t]
    # drop tiny islands
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    r = np.concatenate([t[:, 0], t[:, 1], t[:, 2]]); cc = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
    A = coo_matrix((np.ones(len(r)), (r, cc)), shape=(len(v), len(v)))
    ncomp, cl = connected_components(A, directed=False)
    cnt = np.bincount(cl[t[:, 0]], minlength=ncomp)
    goodc = cnt >= 60
    t = t[goodc[cl[t[:, 0]]]]
    used = np.unique(t); remap = -np.ones(len(v), int); remap[used] = np.arange(len(used))
    v = v[used]; t = remap[t]
    out[nm] = dict(v=v, t=t, mat=np.full(len(v), ms[0]), hidden=np.zeros(len(v), bool))
    print(nm, len(v), len(t), 'islands kept', int(goodc.sum()))
np.savez_compressed(f'{W}/data/meshes.npz', **{f'{k}_{a}': b for k, dd in out.items() for a, b in dd.items()}, names=np.array(list(out.keys())))
