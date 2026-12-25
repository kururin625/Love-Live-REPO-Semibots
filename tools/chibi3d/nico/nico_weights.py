# nico_weights.py W : bones (T-pose, mm) + skin weights + per-vertex material / sculpt-space position for all meshes
import sys, json, numpy as np
from scipy import ndimage
W = sys.argv[1]
rig = json.load(open(f'{W}/data/rig.json')); MAT = rig['MAT']; SEG = rig['SEG']; CX = rig['CX']
P = {k: (np.array(v['R']), np.array(v['Ps']), np.array(v['Pd'])) for k, v in rig['POSE'].items()}
t = np.load(f'{W}/data/tpose.npz'); seg = t['seg']; o = t['origin']; h = float(t['h'])
MODE = sys.argv[2] if len(sys.argv) > 2 else 'nico'
lab = np.load(f'{W}/data/tpose_layers.npz')['lab']
if MODE == 'base': lab = np.zeros_like(lab)
bs = np.load(f'{W}/data/base.npz'); body = bs['sdf'].astype(np.float32) < 0; PART = bs['part']
brig = json.load(open(f'{W}/data/base_rig.json')); XS = brig['XS']; BJ = brig['J']; PN = brig['parts']
CX = XS
dec = np.load(f'{W}/data/dec.npz' if MODE == 'nico' else f'{W}/data/dec_base.npz'); names = [str(x) for x in dec['names']]
n = lab.shape
X = o[0] + np.arange(n[0])*h; Y = o[1] + np.arange(n[1])*h; Z = o[2] + np.arange(n[2])*h
XX, YY, ZZ = X[:, None, None], Y[None, :, None], Z[None, None, :]
# ---------------------------------------------------------------- bones (T-pose, mm)
B = {}
AY, AZ = BJ['arm_y'], BJ['arm_z']; LY = BJ['leg_y']
B['Hips'] = ((XS, 124.0, 19.5), (XS, 124.0, 24.0), None)
B['Spine'] = ((XS, 124.0, 24.0), (XS, 124.2, 29.5), 'Hips')
B['Chest'] = ((XS, 124.2, 29.5), (XS, 124.4, 36.0), 'Spine')
B['Neck'] = ((XS, 124.4, 36.0), (XS, 124.3, 40.0), 'Chest')
B['Head'] = ((XS, 124.3, 40.0), (XS, 125.5, 60.0), 'Neck')
for side, sg in (('Right', -1), ('Left', 1)):
    Sh = np.array([XS + sg*BJ['shoulder'], AY, AZ]); El = np.array([XS + sg*BJ['elbow'], AY, AZ]); Wr = np.array([XS + sg*BJ['wrist'], AY, AZ])
    B[f'{side}Shoulder'] = ((XS + sg*2.2, 124.9, 35.6), tuple(Sh), 'Chest')
    B[f'{side}UpperArm'] = (tuple(Sh), tuple(El), f'{side}Shoulder')
    B[f'{side}LowerArm'] = (tuple(El), tuple(Wr), f'{side}UpperArm')
    B[f'{side}Hand'] = (tuple(Wr), tuple(Wr + [sg*6.5, 0, 0]), f'{side}LowerArm')
    T0 = Wr + [sg*1.3, -1.1, -0.2]; T1 = Wr + [sg*2.4, -2.0, -0.25]; T2 = Wr + [sg*3.6, -2.9, -0.3]
    B[f'{side}ThumbProximal'] = (tuple(T0), tuple(T1), f'{side}Hand')
    B[f'{side}ThumbIntermediate'] = (tuple(T1), tuple(T2), f'{side}ThumbProximal')
    lx = XS + sg*BJ['hip_x']
    Hp = np.array([lx, LY, BJ['hip_z']]); K1 = np.array([lx, LY, BJ['knee_z']]); A1 = np.array([lx, LY, BJ['ankle_z']])
    B[f'{side}UpperLeg'] = (tuple(Hp), tuple(K1), 'Hips')
    B[f'{side}LowerLeg'] = (tuple(K1), tuple(A1), f'{side}UpperLeg')
    B[f'{side}Foot'] = (tuple(A1), (lx, 121.0, 4.5), f'{side}LowerLeg')
    B[f'{side}Toes'] = ((lx, 121.0, 4.5), (lx, 118.4, 4.5), f'{side}Foot')
# tails: 3-bone chains from the root under the bow to the tip
TAILS = {}
for tm, nm in (((MAT['TAIL_L'], 'TailL'), (MAT['TAIL_R'], 'TailR')) if MODE == 'nico' else ()):
    pts = o + np.argwhere(lab == tm)*h
    bow = np.array(rig['BOWS'][1 if nm == 'TailL' else 0])
    root = bow + np.array([0, 2.0, -2.5])
    dist = np.linalg.norm(pts - root, axis=1); L = np.percentile(dist, 99)
    chain = [root]
    for f in (0.36, 0.68, 1.0):
        m = np.abs(dist - f*L) < 1.5
        chain.append(pts[m].mean(0))
    TAILS[nm] = chain
    par = 'Head'
    for i in range(3):
        bn = f'{nm}{i+1}'; B[bn] = (tuple(chain[i]), tuple(chain[i+1]), par); par = bn
BN = list(B.keys()); BI = {b: i for i, b in enumerate(BN)}
# ---------------------------------------------------------------- bone index per voxel
U = (lab > 0) | body
bi = np.full(n, 255, np.uint8)
def zrule(m):
    bi[m & (ZZ < 23.5)] = BI['Hips']; bi[m & (ZZ >= 23.5) & (ZZ < 29.0)] = BI['Spine']; bi[m & (ZZ >= 29.0)] = BI['Chest']
    bi[m & (ZZ >= 31.0) & (XX > XS + 5.6)] = BI['LeftShoulder']; bi[m & (ZZ >= 31.0) & (XX < XS - 5.6)] = BI['RightShoulder']
# layers (sculpt T-pose segments)
st = (lab > 0) & (seg == 0)
headm = np.isin(lab, [MAT['HAIR_F'], MAT['HAIR_B'], MAT['BOW']])
zrule(st)
bi[st & headm & (ZZ > 36.0)] = BI['Head']; bi[st & (ZZ >= 40.0)] = BI['Head']
for s_, side in (('R', 'Right'), ('L', 'Left')):
    L_ = lab > 0
    bi[L_ & (seg == SEG[f'{s_}_UA'])] = BI[f'{side}UpperArm']; bi[L_ & (seg == SEG[f'{s_}_FA'])] = BI[f'{side}LowerArm']
    bi[L_ & (seg == SEG[f'{s_}_HAND'])] = BI[f'{side}Hand']
    bi[L_ & (seg == SEG[f'{s_}_TH'])] = BI[f'{side}UpperLeg']; bi[L_ & (seg == SEG[f'{s_}_SH'])] = BI[f'{side}LowerLeg']
for side, sg in (('Right', -1), ('Left', 1)):
    ax_ = (XX - XS)*sg; L_ = (lab > 0) & np.isin(seg, [SEG['R_UA'] if sg < 0 else SEG['L_UA']])
    bi[L_ & (ax_ < 5.6)] = BI['Chest']; bi[L_ & (ax_ >= 5.6) & (ax_ < BJ['shoulder'])] = BI[f'{side}Shoulder']
sh = lab == MAT['SHOE']
for side, sg in (('Right', -1), ('Left', 1)):
    m = sh & ((XX - XS)*sg > 0)
    bi[m] = BI[f'{side}Foot']; bi[m & (YY < 120.6)] = BI[f'{side}Toes']
# base body parts (override inside the body)
pid = {k: i for i, k in enumerate(PN)}
P_ = np.where(body, PART, 255)
zrule(P_ == pid['torso'])
nk = P_ == pid['neck']; bi[nk] = BI['Neck']; bi[nk & (ZZ >= 40.0)] = BI['Head']; bi[nk & (ZZ < 35.0)] = BI['Chest']
bi[P_ == pid['head']] = BI['Head']
for s_, side, sg in (('R', 'Right', -1), ('L', 'Left', 1)):
    ax_ = (XX - XS)*sg
    m = P_ == pid[f'{s_}_arm']
    bi[m & (ax_ < 5.6)] = BI['Chest']
    bi[m & (ax_ >= 5.6) & (ax_ < BJ['shoulder'])] = BI[f'{side}Shoulder']
    bi[m & (ax_ >= BJ['shoulder']) & (ax_ < BJ['elbow'])] = BI[f'{side}UpperArm']
    bi[m & (ax_ >= BJ['elbow']) & (ax_ < BJ['wrist'])] = BI[f'{side}LowerArm']
    bi[m & (ax_ >= BJ['wrist'])] = BI[f'{side}Hand']
    bi[P_ == pid[f'{s_}_hand']] = BI[f'{side}Hand']
    th = P_ == pid[f'{s_}_thumb']
    bi[th] = BI[f'{side}ThumbProximal']; bi[th & (ax_ >= BJ['wrist'] + 2.4)] = BI[f'{side}ThumbIntermediate']
    lg = P_ == pid[f'{s_}_leg']
    bi[lg & (ZZ >= BJ['knee_z'])] = BI[f'{side}UpperLeg']; bi[lg & (ZZ < BJ['knee_z'])] = BI[f'{side}LowerLeg']
    bi[lg & (ZZ < BJ['ankle_z'] - 0.3)] = BI[f'{side}Foot']
    ft = P_ == pid[f'{s_}_foot']
    bi[ft] = BI[f'{side}Foot']; bi[ft & (YY < 120.6)] = BI[f'{side}Toes']
for tm, nm in (((MAT['TAIL_L'], 'TailL'), (MAT['TAIL_R'], 'TailR')) if MODE == 'nico' else ()):
    m = lab == tm; idx = np.argwhere(m); pts = o + idx*h
    ch = TAILS[nm]
    best = np.zeros(len(pts), int); bd = np.full(len(pts), 1e9); tpar = np.zeros(len(pts))
    for i in range(3):
        a, b = ch[i], ch[i+1]; ab = b - a; tt = np.clip((pts - a) @ ab/(ab @ ab), 0, 1)
        dd = np.linalg.norm(pts - (a + tt[:, None]*ab), axis=1)
        bt = dd < bd; best[bt] = i; bd[bt] = dd[bt]; tpar[bt] = tt[bt]
    v = np.array([BI[f'{nm}{i+1}'] for i in range(3)])[best]
    v[(best == 0) & (tpar < 0.12)] = BI['Head']
    bi[idx[:, 0], idx[:, 1], idx[:, 2]] = v
print('unassigned solid voxels', int((U & (bi == 255)).sum()))
bi[U & (bi == 255)] = BI['Chest']
# ---------------------------------------------------------------- blurred weight fields sampled at vertices
SIG = {'default': 0.9/h}
Uf = ndimage.gaussian_filter(U.astype(np.float32), SIG['default'])
allV = {nm: dec[f'{nm}_v'] for nm in names}
def samp(vol, V):
    return ndimage.map_coordinates(vol, ((V - o)/h).T, order=1, mode='nearest')
Wv = {nm: np.zeros((len(V), len(BN)), np.float32) for nm, V in allV.items()}
den = {nm: np.maximum(samp(Uf, V), 1e-4) for nm, V in allV.items()}
for b in range(len(BN)):
    m = bi == b
    if not m.any(): continue
    bn_ = BN[b]
    sig = SIG['default']*(0.6 if bn_.startswith('Tail') else 0.5 if 'Thumb' in bn_ else 1.7 if ('Shoulder' in bn_ or 'UpperArm' in bn_) else 1.0)
    f = ndimage.gaussian_filter(m.astype(np.float32), sig)
    for nm, V in allV.items(): Wv[nm][:, b] = samp(f, V)/den[nm]
# side masks: a left bone never drives a right-side vertex and vice versa
for nm, V in allV.items():
    w = Wv[nm]; x = V[:, 0]
    for b, bn in enumerate(BN):
        if bn.startswith('Left'): w[x < CX - 0.3, b] = 0
        if bn.startswith('Right'): w[x > CX + 0.3, b] = 0
    if nm in ('HairFront', 'HairBack', 'Bows'):
        w[:] = 0; w[:, BI['Head']] = 1
    if nm in ('TailL', 'TailR'):
        keep = [BI['Head']] + [BI[f'{nm}{i+1}'] for i in range(3)]
        mk = np.zeros(len(BN), bool); mk[keep] = True; w[:, ~mk] = 0
        w[w.sum(1) < 1e-3, BI['Head']] = 1
    if nm == 'Skirt':
        z = V[:, 2]
        hem = np.clip((21.5 - z)/4.0, 0, 1)
        w[:] = 0; w[:, BI['Hips']] = 1
        for side, sg in (('Left', 1), ('Right', -1)):
            sidef = np.clip(0.5 + sg*(x - CX)/5.0, 0, 1)
            w[:, BI[f'{side}UpperLeg']] = 0.45*hem*sidef
        w[:, BI['Hips']] = 1 - w[:, BI['LeftUpperLeg']] - w[:, BI['RightUpperLeg']]
    # top 4, normalise
    if w.shape[1] > 4:
        thr = -np.sort(-w, 1)[:, 3:4]; w[w < thr] = 0
    w[w < 0.01] = 0
    s = w.sum(1, keepdims=True); bad = s[:, 0] < 1e-6
    w[bad, BI['Chest']] = 1; s = w.sum(1, keepdims=True); w /= s
    print(nm, 'verts', len(V), 'no-weight', int(bad.sum()))
# body under the blazer follows the blazer: hidden torso/arm skin takes the weights of the nearest jacket vertex
# (blended out from 1.0 to 2.2 mm), so posed arms cannot push the skin through the sleeves and shoulders
if MODE == 'nico' and 'Uniform' in allV:
    from scipy.spatial import cKDTree
    Vb = allV['Body']; Vu = allV['Uniform']
    dd, ii = cKDTree(Vu).query(Vb)
    f = np.clip((2.2 - dd)/1.2, 0, 1)*(np.abs(Vb[:, 0] - CX) < 21.3)*(Vb[:, 2] > 22.5)*(Vb[:, 2] < 37.5)
    wb = Wv['Body']*(1 - f[:, None]) + Wv['Uniform'][ii]*f[:, None]
    thr = -np.sort(-wb, 1)[:, 3:4]; wb[wb < thr] = 0; wb /= wb.sum(1, keepdims=True)
    Wv['Body'] = wb; print('body verts following the blazer', int((f > 0).sum()))
# ---------------------------------------------------------------- material + sculpt-space position per vertex
_, ind = ndimage.distance_transform_edt(~U, return_indices=True)
INV = {}
for k, (R, Ps, Pd) in P.items(): INV[SEG[k]] = (R, Ps, Pd)
TR = {int(k): (np.array(v['R']), np.array(v['piv'])) for k, v in rig['TAILROT'].items()}
out = {}
for nm, V in allV.items():
    vi = np.clip(np.round((V - o)/h).astype(int), 0, np.array(n) - 1)
    ii = (ind[0][vi[:, 0], vi[:, 1], vi[:, 2]], ind[1][vi[:, 0], vi[:, 1], vi[:, 2]], ind[2][vi[:, 0], vi[:, 1], vi[:, 2]])
    L = lab[ii]; S = seg[ii]
    src = V.copy()
    for sid, (R, Ps, Pd) in INV.items():
        m = S == sid
        if m.any(): src[m] = (V[m] - Pd) @ R + Ps
    for tm, (R, piv) in TR.items():
        m = S == 20 + tm
        if m.any(): src[m] = (V[m] - piv) @ R + piv
    if nm == 'Body':
        _, ib = ndimage.distance_transform_edt(~body, return_indices=True) if 'IB' not in globals() else (None, IB)
        globals()['IB'] = ib
        L = PART[ib[0][vi[:, 0], vi[:, 1], vi[:, 2]], ib[1][vi[:, 0], vi[:, 1], vi[:, 2]], ib[2][vi[:, 0], vi[:, 1], vi[:, 2]]]
    out[f'{nm}_w'] = Wv[nm]; out[f'{nm}_lab'] = L; out[f'{nm}_seg'] = S; out[f'{nm}_src'] = src
np.savez_compressed(f'{W}/data/weights.npz' if MODE == 'nico' else f'{W}/data/weights_base.npz', **out)
json.dump(dict(bones={b: [list(map(float, B[b][0])), list(map(float, B[b][1])), B[b][2]] for b in BN}, order=BN),
          open(f'{W}/data/bones.json' if MODE == 'nico' else f'{W}/data/bones_base.json', 'w'), indent=1)
print('bones', len(BN))
