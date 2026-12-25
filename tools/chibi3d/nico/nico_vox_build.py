# nico_vox_build.py W
# Sculpt (original pose) -> labelled T-pose voxel model.
#  1. limbs (upper arm, forearm, thigh, shin) become radial tubes around their axes; the sides that the
#     sculpt fused to other parts (torso, the folded-back forearm) are inpainted round from the free sides.
#     Hands and feet are rigid chunks of the sculpt.
#  2. the rest (head, hair, tails, bows, torso, skirt, hips) stays where it is and gets material labels.
#  3. hidden base is filled: skull under the hair, neck, torso core, armpits, hips, arm cores in the sleeves.
#  4. limbs are rotated about their joints into a T-pose (arms out along X, palms down; legs straight down,
#     feet flat) and joints are patched with spheres.
# Writes W/tpose.npz: lab (uint8 materials), seg (uint8 segment ids), origin, h, rig (json: joints/rotations).
import sys, json, numpy as np
import os
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import vox, limbs
from scipy import ndimage
W = sys.argv[1]
MAT = dict(FACE=1, HAIR_F=2, HAIR_B=3, TAIL_L=4, TAIL_R=5, BOW=6, UNIFORM=7, HAND=8, SKIRT=9, LEG=10, SHOE=11, FILL=13)
SEG = dict(STATIC=0, R_UA=1, R_FA=2, R_HAND=3, L_UA=4, L_FA=5, L_HAND=6, R_TH=7, R_SH=8, R_FOOT=9, L_TH=10, L_SH=11, L_FOOT=12)
J = {}; exec(open(os.path.join(HERE, 'joints.py')).read())
J = {k: np.array(v, float) for k, v in J.items()}
occ, o, h = vox.load(f'{W}/data/nico_vox.npz')
n = occ.shape
X, Y, Z = [c.astype(np.float32) for c in vox.coords(occ, o, h)]
occ[:, :, Z < 3.75] = False                                   # print base disc
F = ndimage.gaussian_filter(occ.astype(np.float32), 0.6)
CX = 97.6                                                    # body centre line
def idx(v, a): return int(round((v - o[a])/h))
XX0 = X[:, None, None]; YY0 = Y[None, :, None]; ZZ0 = Z[None, None, :]
def grid_pts(i0, i1, j0, j1, k0, k1):
    gi, gj, gk = np.meshgrid(np.arange(i0, i1), np.arange(j0, j1), np.arange(k0, k1), indexing='ij')
    return gi.ravel(), gj.ravel(), gk.ravel()
def box_ijk(lo, hi):
    lo = np.maximum(np.floor((np.asarray(lo) - o)/h).astype(int), 0); hi = np.minimum(np.ceil((np.asarray(hi) - o)/h).astype(int) + 1, np.array(n))
    return lo, hi
def pos(gi, gj, gk): return np.stack([o[0] + gi*h, o[1] + gj*h, o[2] + gk*h], 1)

# ------------------------------------------------------------------ left foot: register the mirrored right shoe
# The left foot is pointed down on tiptoe, half fused to the shin. The right shoe (flat on the base) is used as a
# template: mirrored and fitted (trimmed ICP) onto the left lower leg, which gives the left ankle and the rotation
# that brings the left shoe flat in the T-pose.
from scipy.spatial import cKDTree
def surf_pts(mask):
    m = mask & ~ndimage.binary_erosion(mask)
    return pos(*np.nonzero(m))
def Mx(P): P = np.array(P, float); P[..., 0] = 2*CX - P[..., 0]; return P
rshoe = occ & (XX0 >= 90.0) & (XX0 <= 99.5) & (YY0 >= 116.0) & (YY0 <= 129.5) & (ZZ0 < 7.0)
TPL = Mx(surf_pts(rshoe)); tc = TPL.mean(0)
tgt_mask = occ & (XX0 > 99.3) & (ZZ0 < 13.5) & (YY0 > 116.0)
TG = surf_pts(tgt_mask); tree = cKDTree(TG)
def icp(R0, t0, iters=40, keep=0.75):
    R, t = R0.copy(), t0.copy()
    for it in range(iters):
        P = TPL @ R.T + t; d, j = tree.query(P)
        k = d <= np.quantile(d, keep)
        A = TPL[k]; B = TG[j[k]]
        ca, cb = A.mean(0), B.mean(0); H = (A - ca).T @ (B - cb)
        U, S_, Vt = np.linalg.svd(H); D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T; t = cb - R @ ca
    d, j = tree.query(TPL @ R.T + t)
    return R, t, np.sort(d)[:int(len(d)*keep)].mean()
def rx(a): a = np.radians(a); return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
def rz(a): a = np.radians(a); return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
tg_c = pos(*np.nonzero(tgt_mask & (ZZ0 < 9.0))).mean(0)
best = None
for ax_ in (55, 70, 85, 100, 115):
    for az in (-25, 0, 25):
        R0 = rz(az) @ rx(ax_); t0 = tg_c - R0 @ tc
        R_, t_, e = icp(R0, t0)
        if best is None or e < best[2]: best = (R_, t_, e, ax_, az)
REG_R, REG_t, err, a0, z0 = best
print('left shoe ICP err %.3f mm (init rx %d rz %d)' % (err, a0, z0))
J['L_ankle'] = REG_R @ Mx(J['R_ankle']) + REG_t
print('registered L_ankle', np.round(J['L_ankle'], 2))
REG_TPL = TPL @ REG_R.T + REG_t
# ------------------------------------------------------------------ limb tubes (sculpt pose)
LIMBS = {
 'R_UA': ('R_shoulder', 'R_elbowU', -5.5, 2.2, 0.8, 4.6, 2.3),
 'R_FA': ('R_elbowF', 'R_wrist', -2.2, 0.3, -2.2, 4.6, 2.0),
 'L_UA': ('L_shoulder', 'L_elbowU', -5.5, 2.2, 0.8, 4.6, 2.3),
 'L_FA': ('L_elbowF', 'L_wrist', -2.2, 0.3, -2.2, 4.6, 2.0),
 'R_TH': ('R_hip', 'R_knee', -3.0, 1.0, 1.6, 4.6, 2.2),
 'R_SH': ('R_knee', 'R_ankle', -1.2, 0.4, -0.6, 4.6, 2.0),
 'L_TH': ('L_hip', 'L_knee', -3.0, 1.0, 1.6, 4.6, 2.2),
 'L_SH': ('L_knee', 'L_ankle', -1.2, 0.4, -0.6, 4.6, 2.0),
}   # name: (p0, p1, t0, t1 beyond L, claim from t, rlim, rmin)
TUBE = {}
for nm, (a, b, t0, t1x, c0, rlim, rmin) in LIMBS.items():
    P0, P1 = J[a], J[b]; ax, e1, e2, L = limbs.frame(P0, P1)
    if nm.endswith('UA'):
        # the upper arms are pressed into the torso side and hidden behind the folded forearm: the sculpt
        # gives no usable free surface, so they become plain sleeve tubes sized from the bump they leave
        ts = np.arange(t0, L + t1x + 1e-6, 0.2)
        prof = np.interp(ts, [t0, 0, L, L + t1x], [3.3, 3.3, 3.05, 2.2])
        Ri = np.repeat(prof[:, None], limbs.NTH, 1); valid = np.ones_like(Ri, bool)
    else:
        ts, R, valid = limbs.radial_map(F, o, h, P0, P1, t0, L + t1x, 0.2, rlim=rlim, rmin=rmin)
        Ri, rowok = limbs.inpaint(R, valid, smooth=(1.6, 1.6) if nm[2:] in ('TH', 'SH') else (0.8, 0.8))
    TUBE[nm] = dict(P0=P0, P1=P1, L=L, ts=ts, R=Ri, c0=c0, t1=L + t1x, ax=ax, e1=e1, e2=e2)
    print(nm, 'L %.2f' % L, 'valid %.2f' % valid.mean(), 'R mean %.2f' % Ri.mean())
# claims
claim = np.zeros(n, np.uint8); ratio = np.full(n, 9.0, np.float32)
for nm, tb in TUBE.items():
    if nm.endswith('UA'): continue
    ends = [tb['P0'] + tb['ax']*tb['c0'], tb['P0'] + tb['ax']*tb['t1']]
    rm = tb['R'].max() + 0.3
    lo, hi = box_ijk(np.minimum(*ends) - rm, np.maximum(*ends) + rm)
    gi, gj, gk = grid_pts(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    keep = occ[gi, gj, gk]; gi, gj, gk = gi[keep], gj[keep], gk[keep]
    t, r, th = limbs.local(pos(gi, gj, gk), tb['P0'], tb['P1'])
    Rv = limbs.tube_R(tb['ts'], tb['R'], t, th)
    ins = (t >= tb['c0']) & (t <= tb['t1']) & (r < Rv)
    q = np.where(ins, r/np.maximum(Rv, 1e-3), 9)
    better = q < ratio[gi, gj, gk]
    s = better & ins
    claim[gi[s], gj[s], gk[s]] = SEG[nm]; ratio[gi[s], gj[s], gk[s]] = q[s]
# upper arms: the bump on the torso side, cut off by a sagittal plane (the torso side is rebuilt later)
for nm, sg in (('R_UA', -1), ('L_UA', 1)):
    tb = TUBE[nm]; xcut = J[nm[0] + '_shoulder'][0] + sg*0.0
    lo, hi = box_ijk((min(xcut, xcut + sg*9), 117.5, 27.0), (max(xcut, xcut + sg*9), 130.0, 37.2))
    gi, gj, gk = grid_pts(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    P = pos(gi, gj, gk)
    t, r, th = limbs.local(P, tb['P0'], tb['P1'])
    seg_d = np.linalg.norm(P - (tb['P0'] + np.clip(t, 0, tb['L'])[:, None]*tb['ax']), axis=1)
    m = occ[gi, gj, gk] & (claim[gi, gj, gk] == 0) & (sg*(P[:, 0] - xcut) > 0) & (seg_d < 4.8)
    claim[gi[m], gj[m], gk[m]] = SEG[nm]
    print(nm, 'claimed', int(m.sum()))
# ------------------------------------------------------------------ face surface (front depth fit)
ff = np.load(f'{W}/data/facefit.npz'); coef = ff['coef']; FCX, FCZ, FRX, FRZ = ff['oval']
def face_S(x, z):
    u = (x - FCX)/FRX; v = (z - FCZ)/FRZ
    B = np.stack([np.ones_like(u), u, v, u*u, u*v, v*v, u*u*v, u*v*v, v**3, u**4, v**4, u*u*v*v], -1)
    return B @ coef
XZx, XZz = np.meshgrid(X, Z, indexing='ij')
S2 = face_S(XZx, XZz).astype(np.float32)                    # [i,k]
fb = ff['box']; fpx = float(ff['px'])
def skin_at(x, z):
    i = np.clip(((x - fb[0])/fpx).astype(int), 0, ff['skin'].shape[0]-1); k = np.clip(((z - fb[2])/fpx).astype(int), 0, ff['skin'].shape[1]-1)
    inb = (x >= fb[0]) & (x < fb[1]) & (z >= fb[2]) & (z < fb[3])
    return ff['skin'][i, k] & inb
oval2 = ((XZx - FCX)/FRX)**2 + ((XZz - FCZ)/FRZ)**2 < 1
# skin columns: skin classification, with the hair strands that cross the face excluded; protrusions that are
# isolated islands (nose, iris, lashes) count as face
fsk = ff['skin']; fS = ff['S']
fd = np.load(f'{W}/data/face_depth.npz')['D']
prot = np.isfinite(fd) & (fd - fS < -0.45)
fxs = fb[0] + (np.arange(fsk.shape[0]) + 0.5)*fpx; fzs = fb[2] + (np.arange(fsk.shape[1]) + 0.5)*fpx
FXX, FZZ = np.meshgrid(fxs, fzs, indexing='ij')
foval = ((FXX - FCX)/FRX)**2 + ((FZZ - FCZ)/FRZ)**2 < 1
lab2, nl = ndimage.label(prot)
touch = np.unique(lab2[(prot) & (~foval | (FZZ > 53.0))])
hairprot = np.isin(lab2, touch[touch > 0]) | (prot & ~foval)
# hands in front of the face are not face
handzone = ((FXX < 91.6) | (FXX > 103.4)) & (FZZ < 46.5)
facecol_f = foval & ~ndimage.binary_dilation(hairprot, iterations=2) & ~(handzone & (prot | ~fsk)) & (FZZ > 37.6) & np.isfinite(fd)
facecol_f = ndimage.binary_opening(facecol_f, iterations=2)
def facecol_at(x, z):
    i = np.clip(((x - fb[0])/fpx).astype(int), 0, fsk.shape[0]-1); k = np.clip(((z - fb[2])/fpx).astype(int), 0, fsk.shape[1]-1)
    inb = (x >= fb[0]) & (x < fb[1]) & (z >= fb[2]) & (z < fb[3])
    return facecol_f[i, k] & inb
facecol_f = np.load(f'{W}/data/facemask.npy')
FC2 = facecol_at(XZx, XZz)
# ------------------------------------------------------------------ hands and feet (rigid chunks)
def chunk(seg_name, tube, beyond, rad, box_lo, box_hi, extra=None):
    tb = TUBE[tube]
    lo, hi = box_ijk(box_lo, box_hi)
    gi, gj, gk = grid_pts(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    P = pos(gi, gj, gk)
    t, r, th = limbs.local(P, tb['P0'], tb['P1'])
    m = occ[gi, gj, gk] & (claim[gi, gj, gk] == 0) & (t > tb['L'] + beyond) & (r < rad)
    if extra is not None: m &= extra(P)
    sub = np.zeros(hi - lo, bool); sub[gi[m]-lo[0], gj[m]-lo[1], gk[m]-lo[2]] = True
    lb, nn = ndimage.label(sub)
    sz = ndimage.sum(sub, lb, range(1, nn+1)); keep = 1 + np.argmax(sz)
    sub = lb == keep
    full = np.zeros(n, bool); full[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = sub
    claim[full] = SEG[seg_name]
    print(seg_name, 'voxels', int(full.sum()), 'components', nn, 'sizes', np.sort(sz)[-3:])
    return full
def not_face(P):
    x, y, z = P.T
    Sv = face_S(x, z)
    return ~((y > Sv - 0.25) & facecol_at(x, z)) & (y < 119.6)
HAND = {}
HAND['R'] = chunk('R_HAND', 'R_FA', -0.4, 7.5, (82.0, 109.0, 35.5), (93.0, 121.0, 47.5), not_face)
HAND['L'] = chunk('L_HAND', 'L_FA', -0.4, 7.5, (102.0, 109.0, 35.5), (113.0, 121.0, 47.5), not_face)
FOOT = {}
FOOT['R'] = chunk('R_FOOT', 'R_SH', -0.3, 8.0, (88.0, 114.0, 3.7), (101.0, 132.0, 9.5))
_tt = cKDTree(REG_TPL)
def near_tpl(P): return _tt.query(P)[0] < 0.9
FOOT['L'] = chunk('L_FOOT', 'L_SH', -1.5, 9.0, (98.0, 116.0, 3.7), (111.0, 133.0, 14.0), near_tpl)
# ------------------------------------------------------------------ static part labels
stat = occ & (claim == 0)
XX = X[:, None, None]; YY = Y[None, :, None]; ZZ = Z[None, None, :]
lab = np.zeros(n, np.uint8)
headside = stat & ((ZZ >= 38.6) | ((ZZ >= 33.0) & (YY >= 128.8)) | ((ZZ >= 31.5) & ((XX < 88.3) | (XX > 106.9))))
# keep only head-side bits connected to the head
lb, nn = ndimage.label(headside); sz = ndimage.sum(headside, lb, range(1, nn+1))
big = 1 + np.argsort(-sz)[:3]
print('headside comps', nn, np.sort(sz)[-5:])
headside = np.isin(lb, [k for k in big if sz[k-1] > 2000])
HC = np.array([97.2, 129.4, 52.6]); HR = np.array([14.4, 17.4, 15.6])
qh = np.sqrt(((XX-HC[0])/HR[0])**2 + ((YY-HC[1])/HR[1])**2 + ((ZZ-HC[2])/HR[2])**2)
BOWS = [np.array([82.6, 130.5, 62.0]), np.array([111.8, 126.0, 62.0])]
bow = np.zeros(n, bool)
for bc in BOWS:
    qb = np.sqrt(((XX-bc[0])/5.6)**2 + ((YY-bc[1])/6.2)**2 + ((ZZ-bc[2])/6.4)**2)
    bow |= (qb < 1.0) & (qh > 0.93)
bow &= headside
tail = headside & ~bow & (qh > 1.0) & (np.abs(XX - HC[0]) > 13.2) & (ZZ > 31.0)
facev = headside & FC2[:, None, :] & (YY <= S2[:, None, :] + 4.5)
qf = np.sqrt(((XX - 97.3)/11.2)**2 + ((YY - 125.5)/9.6)**2 + ((ZZ - 46.3)/9.0)**2)
facev |= headside & (qf < 1.0) & (YY < 124.5) & (ZZ < 49.0) & (ZZ > 37.5)
# hair strands lying over the face stay hair (the eyes and nose relief stay face)
relief = (((XX > 99.3) & (XX < 106.8) & (ZZ > 44.8) & (ZZ < 53.8)) | ((XX > 87.3) & (XX < 95.8) & (ZZ > 45.5) & (ZZ < 52.2))
          | ((XX > 95.5) & (XX < 99.0) & (ZZ > 43.5) & (ZZ < 47.5)) | (ZZ < 44.0))
facev &= ~((YY < S2[:, None, :] - 0.8) & ~relief)
jaw = headside & (ZZ < 42.0) & (ZZ >= 36.5) & (np.abs(XX - CX) < 8.8) & (YY < 125.5) & (YY > 114.5)
jaw &= ~((np.abs(XX - CX) > 6.5) & (ZZ > 40.0))
facev |= jaw
lab[headside] = MAT['HAIR_B']
lab[headside & (YY < 124.5)] = MAT['HAIR_F']
lab[tail & (XX > HC[0])] = MAT['TAIL_L']; lab[tail & (XX < HC[0])] = MAT['TAIL_R']
lab[bow] = MAT['BOW']
lab[facev & ~bow & ~tail] = MAT['FACE']
torso = stat & ~headside
lab[torso] = MAT['UNIFORM']
# hips core: the body under the skirt (ellipse per z, measured from slices)
hipcore = (((XX - CX)/7.9)**2 + ((YY - 124.0)/5.6)**2 < 1.0)
skirt = torso & (ZZ < 23.2) & ~hipcore
lab[skirt] = MAT['SKIRT']
lab[torso & (ZZ < 23.2) & hipcore] = MAT['FILL']
# small loose bits of skirt/torso below the hips
lab[torso & (ZZ < 13.0)] = 0
lab[torso & (ZZ < 16.6) & (YY < 127.5)] = 0
lab[torso & (ZZ < 17.6) & hipcore] = 0
for s in ('R', 'L'):
    lab[HAND[s]] = MAT['HAND']; lab[FOOT[s]] = MAT['SHOE']
print('static labels', {k: int((lab == v).sum()) for k, v in MAT.items()})
# ------------------------------------------------------------------ hidden base fill (sculpt pose)
base = np.isin(lab, [MAT['FACE'], MAT['FILL']])
headsolid = headside & ~tail & ~bow
skull = ndimage.binary_erosion(headsolid, iterations=int(1.5/h))
skull = ndimage.binary_opening(skull, iterations=int(2.0/h))
# face fill behind the smooth face surface (under the bangs), within the head
ffill = ndimage.binary_erosion(headsolid, iterations=3) & oval2[:, None, :] & (YY >= S2[:, None, :] + 0.15) & (YY <= S2[:, None, :] + 6.0) & (ZZ > 38.4)
base |= skull | ffill
# neck
neck = ((XX - CX)**2 + ((YY - 122.6)/1.1)**2 < 3.5**2) & (ZZ > 33.0) & (ZZ < 42.0)
base |= neck
# torso core + armpit fill: per z slice radial inpaint of the torso where the arms were cut away
armclaim = np.isin(claim, [SEG['R_UA'], SEG['R_FA'], SEG['L_UA'], SEG['L_FA']])
armnear = ndimage.binary_dilation(armclaim, iterations=3)
tor = (lab == MAT['UNIFORM'])
NT = 180; th = np.arange(NT)*2*np.pi/NT; rs = np.arange(0, 13, 0.1)
fill_t = np.zeros(n, bool)
c0 = np.array([CX, 124.6])
k0, k1 = idx(26.5, 2), idx(38.0, 2)
for k in range(k0, k1):
    sl = tor[:, :, k]; an = armnear[:, :, k]
    if not sl.any(): continue
    px = c0[0] + np.cos(th)[:, None]*rs; py = c0[1] + np.sin(th)[:, None]*rs
    ii = np.clip(np.round((px - o[0])/h).astype(int), 0, n[0]-1); jj = np.clip(np.round((py - o[1])/h).astype(int), 0, n[1]-1)
    v = sl[ii, jj]; a = an[ii, jj]
    R = np.zeros(NT); ok = np.zeros(NT, bool)
    for j in range(NT):
        if not v[j, 0]: continue
        e = np.argmin(v[j]) if not v[j].all() else len(rs)-1
        R[j] = rs[e]; ok[j] = not a[j, max(0, e-3):e+4].any()
    if ok.sum() < 20: continue
    jv = np.nonzero(ok)[0]
    Ri = np.interp(np.arange(NT), np.concatenate([jv-NT, jv, jv+NT]), np.concatenate([R[jv]]*3))
    bad = ~ok
    # fill: points within Ri in the bad sectors
    gx, gy = np.meshgrid(X, Y, indexing='ij')
    dx, dy = gx - c0[0], gy - c0[1]; rr = np.hypot(dx, dy); tt = np.mod(np.arctan2(dy, dx), 2*np.pi)
    jb = (tt/(2*np.pi)*NT).astype(int) % NT
    fill_t[:, :, k] = bad[jb] & (rr < Ri[jb] - 0.15)
fill_t &= ~headside
fill_t = ndimage.binary_opening(fill_t, iterations=2)
lab[fill_t & (lab == 0)] = MAT['UNIFORM']
tor = (lab == MAT['UNIFORM']) | fill_t
core = ndimage.binary_erosion(tor | (lab == MAT['FILL']), iterations=int(0.8/h))
base |= core | (lab == MAT['FILL'])
# hips core continues up into the torso core
base |= hipcore & (ZZ > 17.6) & (ZZ < 26.0) & ndimage.binary_erosion(stat | fill_t, iterations=2)
base &= ~np.isin(lab, [MAT['TAIL_L'], MAT['TAIL_R'], MAT['BOW']])
# write: base voxels that are not visible face become FILL
lab[base & ~np.isin(lab, [MAT['FACE']])] = MAT['FILL']
print('base fill voxels', int((lab == MAT['FILL']).sum()))
np.savez_compressed(f'{W}/data/sculpt_lab.npz', lab=lab, claim=claim, origin=o, h=h)
# ------------------------------------------------------------------ re-pose to T-pose
def rot_between(a, b):
    a = a/np.linalg.norm(a); b = b/np.linalg.norm(b); v = np.cross(a, b); c = a @ b
    if np.linalg.norm(v) < 1e-8: return np.eye(3) if c > 0 else -np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K@K*(1/(1 + c))
def rot_axis(axis, ang):
    axis = axis/np.linalg.norm(axis); K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(ang)*K + (1 - np.cos(ang))*K@K
def frame_rot(f_src, n_src, f_dst, n_dst):
    def orth(f, nn):
        f = f/np.linalg.norm(f); nn = nn - (nn@f)*f; nn /= np.linalg.norm(nn); return np.stack([f, nn, np.cross(f, nn)], 1)
    return orth(f_dst, n_dst) @ orth(f_src, n_src).T
def hinge_rot(R_parent, a_par, a_child):
    ang = np.arccos(np.clip(a_par @ a_child, -1, 1))
    if ang < np.radians(3): return R_parent @ rot_between(a_child, a_par)
    nrm = np.cross(a_child, a_par)
    return R_parent @ rot_axis(nrm, ang)
POSE = {}   # seg -> (R, P_src, P_dst)
def pca_long(mask, ref_pt):
    P = pos(*np.nonzero(mask)); c = P.mean(0); U, S_, Vt = np.linalg.svd(P - c, full_matrices=False)
    f = Vt[0]
    if (c - ref_pt) @ f < 0: f = -f
    return f, c
for s, sg in (('R', -1), ('L', 1)):
    ua, fa = TUBE[f'{s}_UA'], TUBE[f'{s}_FA']
    d = np.array([sg, 0, 0.0])
    R_ua = rot_between(ua['ax'], d)
    R_fa = hinge_rot(R_ua, ua['ax'], fa['ax'])
    Sh = J[f'{s}_shoulder']; E1 = Sh + d*ua['L']; F0 = E1 + d*0.5; Wr = F0 + d*fa['L']
    POSE[f'{s}_UA'] = (R_ua, Sh, Sh); POSE[f'{s}_FA'] = (R_fa, fa['P0'], F0)
    f = fa['ax']
    nrm = np.array([0, -1.0, 0])
    R_h = frame_rot(f, nrm, d, np.array([0, 0, -1.0]))
    POSE[f'{s}_HAND'] = (R_h, J[f'{s}_wrist'], Wr)
    print(s, 'hand finger dir', np.round(f, 2), 'elbow bend deg', np.degrees(np.arccos(ua['ax'] @ fa['ax'])).round(1))
    th_, sh_ = TUBE[f'{s}_TH'], TUBE[f'{s}_SH']
    dn = np.array([0, 0, -1.0])
    Hp = J[f'{s}_hip']; Hp_dst = np.array([Hp[0], 123.9, Hp[2]])
    if s == 'L':   # same ankle height as the right leg: move the whole left leg a little along z
        Hp_dst[2] = A1_R[2] + TUBE['L_TH']['L'] + TUBE['L_SH']['L']
        print('left hip pivot dz %.2f' % (Hp_dst[2] - Hp[2]))
    R_th = rot_between(th_['ax'], dn); R_sh = hinge_rot(R_th, th_['ax'], sh_['ax'])
    K1 = Hp_dst + dn*th_['L']; A1 = K1 + dn*sh_['L']
    if s == 'R': A1_R = A1.copy()
    POSE[f'{s}_TH'] = (R_th, Hp, Hp_dst); POSE[f'{s}_SH'] = (R_sh, sh_['P0'], K1)
    if s == 'R':
        R_f = frame_rot(np.array([0.05, -1.0, 0]), np.array([0, 0, -1.0]), np.array([0, -1.0, 0]), np.array([0, 0, -1.0]))
        R_fR = R_f
    else:
        M = np.diag([-1.0, 1, 1]); R_f = M @ R_fR @ M @ REG_R.T
    POSE[f'{s}_FOOT'] = (R_f, J[f'{s}_ankle'], A1)
# feet: put both soles at the right foot's sculpt sole height
def posed_pts(segname, mask):
    R, Ps, Pd = POSE[segname]; P = pos(*np.nonzero(mask)); return (P - Ps) @ R.T + Pd
soleR = posed_pts('R_FOOT', FOOT['R'])[:, 2].min(); soleL = posed_pts('L_FOOT', FOOT['L'])[:, 2].min()
print('sole z R %.2f L %.2f' % (soleR, soleL))

# ------------------------------------------------------------------ build T-pose volume
labT = np.zeros(n, np.uint8); segT = np.zeros(n, np.uint8)
statmask = (claim == 0) & (lab > 0) & ~np.isin(lab, [MAT['TAIL_L'], MAT['TAIL_R']])
labT[statmask] = lab[statmask]
# static base fill from the claimed (moved) regions must not stay behind
segT[statmask] = 0
SLEEVE_T = 0.7
def place_tube(segname, tb, matin, matout, thick, extend_core=0.0):
    R, Ps, Pd = POSE[segname]
    ax = R @ tb['ax']
    P0d = Pd + R @ (tb['P0'] - Ps)
    rm = tb['R'].max() + 0.5
    ends = [P0d + ax*tb['ts'][0], P0d + ax*(tb['ts'][-1] + extend_core)]
    lo, hi = box_ijk(np.minimum(*ends) - rm, np.maximum(*ends) + rm)
    gi, gj, gk = grid_pts(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    Q = pos(gi, gj, gk)
    Psrc = (Q - Pd) @ R + Ps                        # inverse map into the sculpt
    t, r, th = limbs.local(Psrc, tb['P0'], tb['P1'])
    Rv = limbs.tube_R(tb['ts'], tb['R'], np.clip(t, tb['ts'][0], tb['ts'][-1]), th)
    inrange = (t >= tb['ts'][0]) & (t <= tb['ts'][-1])
    outer = inrange & (r < Rv)
    if thick > 0:
        inner = (t >= tb['ts'][0]) & (t <= tb['ts'][-1] + extend_core) & (r < np.maximum(np.minimum(Rv - thick, 2.0 if extend_core else 99), 1.1))
    else:
        inner = outer
    sel = outer & ~inner
    m = sel & (labT[gi, gj, gk] == 0)
    labT[gi[m], gj[m], gk[m]] = matout; segT[gi[m], gj[m], gk[m]] = SEG[segname]
    cur = labT[gi, gj, gk]
    m = inner & (np.isin(cur, [0, MAT['FILL'], matin]) | (segname.endswith('UA') & (t < 0.5) & (cur == MAT['UNIFORM'])))
    labT[gi[m], gj[m], gk[m]] = matin; segT[gi[m], gj[m], gk[m]] = SEG[segname]
def place_chunk(segname, mask, mat):
    R, Ps, Pd = POSE[segname]
    P = pos(*np.nonzero(mask)); Pp = (P - Ps) @ R.T + Pd
    lo, hi = box_ijk(Pp.min(0) - 0.5, Pp.max(0) + 0.5)
    gi, gj, gk = grid_pts(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    Q = pos(gi, gj, gk); Psrc = (Q - Pd) @ R + Ps
    si = np.round((Psrc - o)/h).astype(int)
    ok = np.all((si >= 0) & (si < np.array(n)), 1)
    m = np.zeros(len(Q), bool); m[ok] = mask[si[ok, 0], si[ok, 1], si[ok, 2]]
    labT[gi[m], gj[m], gk[m]] = mat; segT[gi[m], gj[m], gk[m]] = SEG[segname]
def sphere(c, r, mat, segname, only_empty=True, notmats=()):
    lo, hi = box_ijk(c - r, c + r)
    gi, gj, gk = grid_pts(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    Q = pos(gi, gj, gk); m = np.linalg.norm(Q - c, axis=1) < r
    cur = labT[gi, gj, gk]
    if only_empty: m &= (cur == 0)
    if notmats: m &= ~np.isin(cur, notmats)
    labT[gi[m], gj[m], gk[m]] = mat; segT[gi[m], gj[m], gk[m]] = SEG[segname]
for s in ('R', 'L'):
    place_chunk(f'{s}_HAND', HAND[s], MAT['HAND'])
    place_chunk(f'{s}_FOOT', FOOT[s], MAT['SHOE'])
    place_tube(f'{s}_UA', TUBE[f'{s}_UA'], MAT['FILL'], MAT['UNIFORM'], SLEEVE_T)
    place_tube(f'{s}_FA', TUBE[f'{s}_FA'], MAT['FILL'], MAT['UNIFORM'], SLEEVE_T, extend_core=0.9)
    place_tube(f'{s}_TH', TUBE[f'{s}_TH'], MAT['LEG'], MAT['LEG'], 0)
    place_tube(f'{s}_SH', TUBE[f'{s}_SH'], MAT['LEG'], MAT['LEG'], 0)
    # joint spheres
    ua, fa = TUBE[f'{s}_UA'], TUBE[f'{s}_FA']
    R_ua, Sh, _ = POSE[f'{s}_UA']; R_fa, _, F0 = POSE[f'{s}_FA']
    ce = F0 - (R_ua @ ua['ax'])*0.25
    re = 0.5*(ua['R'][np.searchsorted(ua['ts'], ua['L']-0.5)].mean() + fa['R'][np.searchsorted(fa['ts'], 0.5)].mean())
    sphere(ce, re - SLEEVE_T - 0.05, MAT['FILL'], f'{s}_FA', only_empty=False, notmats=(MAT['HAND'],))
    sphere(ce, re*0.97, MAT['UNIFORM'], f'{s}_FA')
    th_, sh_ = TUBE[f'{s}_TH'], TUBE[f'{s}_SH']
    _, _, K1 = POSE[f'{s}_SH']
    rk = 0.5*(th_['R'][np.searchsorted(th_['ts'], th_['L']-0.4)].mean() + sh_['R'][np.searchsorted(sh_['ts'], 0.4)].mean())
    sphere(K1, rk*0.96, MAT['LEG'], f'{s}_SH')
    R_f, Asrc, A1 = POSE[f'{s}_FOOT']
    ra = sh_['R'][np.searchsorted(sh_['ts'], sh_['L'] - 0.3)].mean()
    sphere(A1 + np.array([0, 0, 0.3]), ra*0.92, MAT['LEG'], f'{s}_SH')
# ---- left leg = mirror of the right leg (the kicked-back left leg is too fused in the sculpt to rebuild cleanly)
XM = 0.5*(J['R_hip'][0] + J['L_hip'][0])            # mirror plane: right hip lands on the left hip
lsegs = [SEG['L_TH'], SEG['L_SH'], SEG['L_FOOT']]; rsegs = [SEG['R_TH'], SEG['R_SH'], SEG['R_FOOT']]
old = np.isin(segT, lsegs)
hipz = ZZ0 >= 17.6
labT[old & hipz] = MAT['FILL']; segT[old & hipz] = 0
labT[old & ~hipz] = 0; segT[old & ~hipz] = 0
rl = np.isin(segT, rsegs) & np.isin(labT, [MAT['LEG'], MAT['SHOE']])
ii, jj, kk = np.nonzero(rl)
xs = o[0] + ii*h; im_ = np.round((2*XM - xs - o[0])/h).astype(int)
ok = (im_ >= 0) & (im_ < n[0]); ii2, jj2, kk2 = im_[ok], jj[ok], kk[ok]
cur = labT[ii2, jj2, kk2]; w_ = np.isin(cur, [0, MAT['FILL'], MAT['LEG']])
src_l = labT[ii[ok], jj[ok], kk[ok]]; src_s = segT[ii[ok], jj[ok], kk[ok]]
mp = {SEG['R_TH']: SEG['L_TH'], SEG['R_SH']: SEG['L_SH'], SEG['R_FOOT']: SEG['L_FOOT']}
labT[ii2[w_], jj2[w_], kk2[w_]] = src_l[w_]
segT[ii2[w_], jj2[w_], kk2[w_]] = np.vectorize(mp.get)(src_s[w_])
# close small gaps the rounding left (mirror of a voxel grid with a non-integer offset)
lm = np.isin(segT, lsegs)
cl = ndimage.binary_closing(lm, iterations=1) & (labT == 0)
labT[cl] = MAT['LEG']; segT[cl] = SEG['L_TH']
def mir(p): p = np.array(p, float); p[0] = 2*XM - p[0]; return p
for k, kr in (('L_TH', 'R_TH'), ('L_SH', 'R_SH'), ('L_FOOT', 'R_FOOT')):
    R_, Ps_, Pd_ = POSE[k]; POSE[k] = (R_, Ps_, mir(POSE[kr][2]))
print('left leg mirrored about x=%.2f' % XM)
# ---- crotch / inner thighs: close the base between the legs under the skirt
zlo, zhi = idx(12.5, 2), idx(21.0, 2); xlo, xhi = idx(XM - 7.5, 0), idx(XM + 7.5, 0)
sub = labT[xlo:xhi, :, zlo:zhi]
bsub = np.isin(sub, [MAT['LEG'], MAT['FILL']])
clo = ndimage.binary_closing(bsub, structure=np.ones((3, 3, 3)), iterations=3) & (sub == 0)
zz_ = Z[zlo:zhi][None, None, :]
clo &= zz_ > 15.2                       # keep the gap between the legs below the crotch
sub[clo] = MAT['FILL']
print('crotch fill voxels', int(clo.sum()))
# soften the hidden hips/thigh tops under the skirt (FILL may be removed, empty may be filled)
zlo, zhi = idx(14.5, 2), idx(23.0, 2)
sub = labT[xlo:xhi, :, zlo:zhi]
bm_ = np.isin(sub, [MAT['LEG'], MAT['FILL']])
sm_ = ndimage.gaussian_filter(bm_.astype(np.float32), 1.0/h) > 0.5
zz_ = Z[zlo:zhi][None, None, :]
add = sm_ & (sub == 0) & (zz_ > 16.0); rem = ~sm_ & (sub == MAT['FILL'])
sub[add] = MAT['FILL']; sub[rem] = 0
print('hip smoothing +%d -%d' % (int(add.sum()), int(rem.sum())))
# arm cores that reach the torso surface at the shoulder: show sleeve there, not skin
uaseg = np.isin(segT, [SEG['R_UA'], SEG['L_UA']]) & (labT == MAT['FILL'])
expo = uaseg & ndimage.binary_dilation(labT == 0, iterations=2)
labT[expo] = MAT['UNIFORM']
print('shoulder core exposed -> uniform', int(expo.sum()))
# twin tails: swing a tail back about its root (x axis through the bow) just enough to clear the T-posed arm
armT = np.isin(segT, [SEG[k] for k in ('R_UA', 'R_FA', 'R_HAND', 'L_UA', 'L_FA', 'L_HAND')])
armT = ndimage.binary_dilation(armT, iterations=3)
TAILROT = {}
for tm, bc in ((MAT['TAIL_R'], BOWS[0]), (MAT['TAIL_L'], BOWS[1])):
    src = (lab == tm) & (claim == 0)
    P = pos(*np.nonzero(src)); piv = bc + np.array([0, 1.0, -3.0])
    for ang in range(0, 42, 2):
        Rt = rot_axis(np.array([1.0, 0, 0]), np.radians(ang))
        Q = (P - piv) @ Rt.T + piv
        qi = np.round((Q - o)/h).astype(int); ok = np.all((qi >= 0) & (qi < np.array(n)), 1)
        hit = armT[qi[ok, 0], qi[ok, 1], qi[ok, 2]].sum()
        if hit == 0: break
    print('tail', tm, 'swing back deg', ang, 'hits', int(hit))
    TAILROT[int(tm)] = (Rt, piv, ang)
    lo, hi = box_ijk(Q.min(0) - 0.5, Q.max(0) + 0.5)
    gi, gj, gk = grid_pts(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
    Qg = pos(gi, gj, gk); Ps_ = (Qg - piv) @ Rt + piv
    si = np.round((Ps_ - o)/h).astype(int); ok = np.all((si >= 0) & (si < np.array(n)), 1)
    m = np.zeros(len(Qg), bool); m[ok] = src[si[ok, 0], si[ok, 1], si[ok, 2]]
    m &= labT[gi, gj, gk] == 0
    labT[gi[m], gj[m], gk[m]] = tm; segT[gi[m], gj[m], gk[m]] = 20 + tm
print('T-pose labels', {k: int((labT == v).sum()) for k, v in MAT.items()})
rig = dict(J={k: v.tolist() for k, v in J.items()},
           POSE={k: dict(R=v[0].tolist(), Ps=v[1].tolist(), Pd=v[2].tolist()) for k, v in POSE.items()},
           SEG=SEG, MAT=MAT, CX=CX, TAILROT={k: dict(R=v[0].tolist(), piv=v[1].tolist(), deg=v[2]) for k, v in TAILROT.items()}, BOWS=[b.tolist() for b in BOWS])
json.dump(rig, open(f'{W}/data/rig.json', 'w'), indent=1)
np.savez_compressed(f'{W}/data/tpose.npz', lab=labT, seg=segT, origin=o, h=h)
print('done')
