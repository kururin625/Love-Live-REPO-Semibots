# Compose chibi Honoka in voxel space from the Ruby (head/hair/skirt/legs) and Nico (torso) bases.
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1]); import vox
from scipy import ndimage
W = sys.argv[2]
R, o, h = vox.load(f'{W}/ruby_vox.npz')
N, on, hn = vox.load(f'{W}/nico_vox.npz')
X, Y, Z = vox.coords(R, o, h)
XX, YY, ZZ = np.meshgrid(X, Y, Z, indexing='ij')
out = R.copy()
# source labels: 1 ruby, 2 nico torso, 3 sleeve, 4 arm skin, 5 hand, 6 ponytail, 7 face fill, 8 neck
src = np.where(R, 1, 0).astype(np.uint8)

# 1. base
out[ZZ < -32.1] = False

# 2. head envelope + twin tails
HC = np.array([-0.5, 2.25, 19.5]); HR = np.array([17.6, 16.8, 17.2])
q = np.sqrt(((XX-HC[0])/HR[0])**2 + ((YY-HC[1])/HR[1])**2 + ((ZZ-HC[2])/HR[2])**2)
def tailmask(ax):
    return ((ax > 16.0) & (YY > 3.8) & (ZZ > 13.0)) | ((ax > 11) & (ZZ > 22) & (q > 1.0) & (YY > -1.5)) | ((ax > 20.8) & (ZZ > 2))
tailL = out & tailmask(-XX)
tailR = out & tailmask(XX)
srcTail = R & tailmask(-XX)   # Honoka's side ponytail is on her right (-X): reuse Ruby's -X tail
q2 = np.sqrt(((XX+0.5)/17.0)**2 + ((YY-2.25)/16.0)**2 + ((ZZ-19.5)/16.8)**2)
bowR = out & (XX > 12.5) & (ZZ > 22) & (YY > -2.5) & (q2 > 1)
tailR |= bowR
srcTail |= R & (XX < -12.5) & (ZZ > 22) & (YY > -2.5) & (q2 > 1)
out[tailL] = False; out[tailR] = False
# smooth head shell where the tails were attached
q2 = np.sqrt(((XX+0.5)/17.0)**2 + ((YY-2.25)/16.0)**2 + ((ZZ-19.5)/16.8)**2)
near = ndimage.binary_dilation(tailL | tailR, iterations=int(2.5/h))
shell = (q2 <= 1) & near & (ZZ > 12.5)
out[shell] = True; src[shell] = 1
# keep only the biggest connected piece later; record ponytail source
P0 = np.array([-16.0, 6.0, 30.0]); P1 = np.array([-15.0, 5.0, 28.3]); M = np.array([0.82, 0.78, 0.66])
ti = np.argwhere(srcTail); tp = o + ti*h
c1 = P1 + (tp.min(0) - P0)*M; c2 = P1 + (tp.max(0) - P0)*M
lo = np.minimum(c1, c2) - 1; hi = np.maximum(c1, c2) + 1
sel = (XX >= lo[0]) & (XX <= hi[0]) & (YY >= lo[1]) & (YY <= hi[1]) & (ZZ >= lo[2]) & (ZZ <= hi[2])
pts = np.stack([XX[sel], YY[sel], ZZ[sel]], 1)
sp = P0 + (pts - P1) / M
idx = np.round((sp - o) / h).astype(int)
ok = np.all((idx >= 0) & (idx < np.array(R.shape)), 1)
val = np.zeros(len(pts), bool); val[ok] = srcTail[idx[ok,0], idx[ok,1], idx[ok,2]]
# ribbon = front part of the tail root (the bow): y<3.8 & z>23 in source coords
rib = val & (sp[:,1] < 3.8) & (sp[:,2] > 22.5)
pony = np.zeros_like(out); pony[sel] = val
ribbon = np.zeros_like(out); ribbon[sel] = rib

# 3. remove Ruby torso/arms/hands/heart band, keep back + side hair
band = ((ZZ >= -10.3) | ((ZZ >= -12.3) & (YY > 1.5))) & (ZZ <= 4.6)
keep = ((YY > 4.0) & (ZZ > -1.5)) | ((np.abs(XX) > 11.2) & (ZZ > 2.6))
out[band & ~keep] = False
# hand remnants in front of the jaw
out[(ZZ > 4.6) & (ZZ < 7.6) & (YY < -7.5) & (np.abs(XX) > 7.5) & (np.abs(XX) < 11.8)] = False

# 4. flat rounded face: heavily smoothed depth map of the skin (eyes/mouth/nose inpainted)
fx0, fx1, fz0, fz1 = -11.6, 11.6, 3.0, 17.0
i0, i1 = int(round((fx0-o[0])/h)), int(round((fx1-o[0])/h)); k0, k1 = int(round((fz0-o[2])/h)), int(round((fz1-o[2])/h))
sub = out[i0:i1+1, :, k0:k1+1]
has = sub.any(1); D = np.where(has, Y[np.argmax(sub, axis=1)], 0.0)
gx = X[i0:i1+1][:, None] + 0*D; gz = Z[k0:k1+1][None, :] + 0*D
valid = has & (D > -16.5) & (D < -8.0) & (gz > 5.0) & (gz < 15.4) & (np.abs(gx) < 10.6)
valid &= ~((np.abs(gx) < 3.4) & (gz < 12.2))        # mouth + nose
sig = 1.3/h
Ds = ndimage.gaussian_filter(D*valid, sig) / np.maximum(ndimage.gaussian_filter(valid*1.0, sig), 1e-6)
Ds = ndimage.gaussian_filter(Ds, 0.6/h)
# make it a touch flatter towards the centre (chibi faces are flat-fronted)
Ds = Ds + 0.9*np.clip(6.8 - gz, 0, None)**2   # round the chin under
Ds = Ds + 0.55*np.clip(np.abs(gx) - 7.2, 0, None)**2   # cheeks curve back instead of ending in a wall
print('face depth range', Ds[np.abs(gx) < 8].min(), Ds[np.abs(gx) < 8].max())
ext = has & (D > -16.5) & (D < -8.0) & (np.abs(Ds - D) < 2.5)
ext = ndimage.binary_erosion(ext, iterations=2) | (has & (np.abs(gx) < 3.6) & (gz > 4.6) & (gz < 12.5))
Ds_raw = Ds.copy()
Ds = np.where(ext, Ds, 99.0)
FD = np.full(out.shape[::2], 99.0); FD[i0:i1+1, k0:k1+1] = Ds
fyz = FD[:, None, :]
core = (np.abs(XX) < 8.8) & (ZZ > 4.7) & (ZZ < 15.3) & (YY < -5)
fill = (np.abs(XX) < 9.6) & (ZZ > 4.6) & (ZZ < 15.9) & (YY < -5)
facesolid = YY >= fyz + 0.05
out[core] = facesolid[core]
add = fill & facesolid & ~out; out[add] = True; src[add] = 7
src[core & facesolid] = 7
c = np.zeros(1)

# 4b. Honoka's bob: back/side hair below the ears is shortened (compressed upward) and slimmed, not cut;
#     the hair hanging in front of the shoulders (the side locks framing the face) stays long but gets thinner.
#     One continuous mapping (no seams): back weight wb = 1 behind the ears, 0 in front of the face.
Zc = 14.5; ZS = 21.0; KZ = 0.60
hairlow = out & (src == 1) & (ZZ < ZS) & (ZZ > -2.5)
out[hairlow] = False
skull = ((XX/11.4)**2 + ((YY - 1.5)/12.8)**2 + ((ZZ - 15.5)/11.0)**2 <= 1) & (ZZ < ZS + 1)
add = skull & ~out; out[add] = True; src[add] = 1
jaw = (np.abs(XX) < 12.6) & (ZZ < 9.6) & (ZZ > 1.5) & (YY < 2.0)
jaw &= (XX/10.4)**2 + ((ZZ - 10.6)/6.2)**2 > 1
out[jaw] = False
def _sm(e0, e1, t): t = np.clip((t - e0)/(e1 - e0), 0, 1); return t*t*(3 - 2*t)
tg = (ZZ < ZS) & (ZZ > -2.6)
P_ = np.stack([XX[tg], YY[tg], ZZ[tg]], 1)
wb = _sm(-4.5, -1.0, P_[:, 1])
sc_ = 1 - 0.27*np.clip((ZS - P_[:, 2])/15.0, 0, 1)*wb
zsrc = np.where(P_[:, 2] < Zc, Zc - (Zc - P_[:, 2])/KZ, P_[:, 2])
zsrc = wb*zsrc + (1 - wb)*P_[:, 2]
ax_ = np.abs(P_[:, 0])
xlock = np.where(ax_ > 9.5, 9.5 + (ax_ - 9.5)/0.62, ax_)*np.sign(P_[:, 0])
xsrc = wb*(P_[:, 0]/sc_) + (1 - wb)*np.where(P_[:, 2] < 15.0, xlock, P_[:, 0])
ysrc = 1.5 + (P_[:, 1] - 1.5)/sc_
S_ = np.stack([xsrc, ysrc, zsrc], 1)
ii = np.round((S_ - o)/h).astype(int); okk = np.all((ii >= 0) & (ii < np.array(out.shape)), 1)
vv = np.zeros(len(P_), bool); vv[okk] = hairlow[ii[okk, 0], ii[okk, 1], ii[okk, 2]]
bm_ = np.zeros_like(out); bm_[tg] = vv
add = bm_ & ~out; out[add] = True; src[add] = 1

# 4c. bangs as geometry: the front fringe is rebuilt as overlapping locks that split into points,
#     one long lock between the eyes; they start high on the crown so there is no ledge.
k15 = int(round((15.0 - fz0)/h))
FDx = np.full(out.shape[0], 99.0); FDx[i0:i1+1] = Ds_raw[:, k15]
def fore(x, z):
    # forehead/skull front surface: face depth up to z=15, then a sphere-like crown
    qq = np.clip(1 - ((x + 0.5)/16.6)**2 - ((z - 19.5)/16.4)**2, 0, None)
    yc = 2.25 - 15.9*np.sqrt(qq)
    f15 = FDx[np.clip(np.round((x - o[0])/h).astype(int), 0, len(FDx) - 1)]
    yc15 = 2.25 - 15.9*np.sqrt(np.clip(1 - ((x + 0.5)/16.6)**2 - ((15.0 - 19.5)/16.4)**2, 0, None))
    return yc + (f15 - yc15)*np.clip((20.0 - z)/5.0, 0, 1)
ZT = 27.0
YF = fore(XX, ZZ)
oldfr = out & (src == 1) & (np.abs(XX) < 11.4) & (ZZ > 14.0) & (ZZ < ZT) & (YY < YF - 0.15)
# how far the old fringe stood out at the top, per x (so the new locks meet it flush)
kT = int(round((ZT - o[2])/h))
colT = out[:, :, kT]
yfront = np.where(colT.any(1), Y[np.argmax(colT, axis=1)], 99.0)
thT = np.clip(fore(X, ZT) - yfront + 0.2, 0.8, 4.5)
out[oldfr] = False
add = (np.abs(XX) < 11.4) & (ZZ > 14.0) & (ZZ < ZT) & (YY >= YF - 0.15) & (YY < -2.0) & ((XX/11.4)**2 + ((YY - 1.5)/16.0)**2 < 1) & ~out
out[add] = True; src[add] = 1          # forehead backing
BANGS = [(-10.2, -0.9, 16.2, 3.4), (-7.3, -0.8, 13.8, 4.0), (-4.3, -0.3, 14.2, 3.9), (-1.3, 0.7, 10.9, 3.9),
         (1.7, 0.4, 13.7, 3.9), (4.7, 0.6, 14.1, 4.0), (7.6, 0.9, 14.9, 3.9), (10.3, 1.0, 16.8, 3.0)]
bangm = np.zeros_like(out)
thTx = thT[:, None, None]
for x0, bend, tip, w0 in BANGS:
    t = np.clip((ZT - ZZ)/(ZT - tip), 0, 1)
    cx = x0 + bend*t**2
    hw = 0.5*w0*(1 - t**1.6)**0.85
    th = 0.5 + (thTx - 0.5)*(1 - t)**1.1 + 0.5*np.sin(np.pi*t)*(1 - t)
    m = (ZZ <= ZT + 0.4) & (ZZ >= tip) & (np.abs(XX - cx) < hw) & (YY > YF - th) & (YY < YF + 0.6)
    bangm |= m
out[bangm] = True; src[bangm] = 12

def put(mask, label):
    m = mask & ~out; out[mask] = True; src[m] = label
# 5. Nico torso -> Ruby space
s = np.array([0.84, 0.93, 0.84]); NA = np.array([98.3, 124.0, 22.0]); RA = np.array([0.0, 0.0, -11.3])
nb = (XX > -10) & (XX < 10) & (YY > -8.5) & (YY < 6) & (ZZ > -10.7) & (ZZ < 3.2)
pts = np.stack([XX[nb], YY[nb], ZZ[nb]], 1); sp = NA + (pts - RA)/s
idx = np.round((sp - on)/hn).astype(int)
ok = np.all((idx >= 0) & (idx < np.array(N.shape)), 1)
v = np.zeros(len(pts), bool); v[ok] = N[idx[ok,0], idx[ok,1], idx[ok,2]]
nx, ny, nz = sp[:,0], sp[:,1], sp[:,2]
inbox = (nx > np.where(nz < 27, 87.5, 91.5)) & (nx < np.where(nz < 27, 109.5, 105.5)) & (ny > 115.5) & (ny < np.where(nz < 31, 133.0, 130.0)) & (nz > 21.8) & (nz < 38.6)
hands = (nz > 33.0) & ((ny < 120.3) & ((nx < 92.5) | (nx > 104.0)))
backhair = (nz > 33.0) & (ny > 128.5)
v &= inbox & ~hands & ~backhair
torso = np.zeros_like(out); torso[nb] = v
put(torso, 2)

# waist: fill the step between the vest hem and the skirt top with a straight-sided band
kz_a = int(round((-9.7 - o[2])/h)); kz_b = int(round((-12.9 - o[2])/h))
xin = (np.abs(X) < 9.0)[:, None]
prof = ndimage.binary_fill_holes((out[:, :, kz_a] | out[:, :, kz_b]) & xin)
prof = ndimage.binary_opening(prof, iterations=2)
for k in range(kz_b, kz_a + 1):
    add = prof & ~out[:, :, k]
    out[:, :, k] |= prof
    src[:, :, k][add] = 2 if Z[k] > -12.0 else 10

# 6. neck and arms (A-pose, 35 deg from vertical)
def capsule(a, b, ra, rb):
    a = np.asarray(a, float); b = np.asarray(b, float); ab = b - a; L2 = ab @ ab
    lo_ = np.minimum(a, b) - max(ra, rb) - 0.5; hi_ = np.maximum(a, b) + max(ra, rb) + 0.5
    m = (XX >= lo_[0]) & (XX <= hi_[0]) & (YY >= lo_[1]) & (YY <= hi_[1]) & (ZZ >= lo_[2]) & (ZZ <= hi_[2])
    P = np.stack([XX[m], YY[m], ZZ[m]], 1) - a
    t = np.clip(P @ ab / L2, 0, 1); d = np.linalg.norm(P - t[:,None]*ab, axis=1)
    res = np.zeros_like(out); res[m] = d <= ra + (rb - ra)*t; return res
def ellipsoid(cn, axes, radii):
    cn = np.asarray(cn, float); rm = max(radii) + 0.5
    m = (np.abs(XX-cn[0]) < rm) & (np.abs(YY-cn[1]) < rm) & (np.abs(ZZ-cn[2]) < rm)
    P = np.stack([XX[m], YY[m], ZZ[m]], 1) - cn
    qq = sum(((P @ np.asarray(ax))/r)**2 for ax, r in zip(axes, radii))
    res = np.zeros_like(out); res[m] = qq <= 1; return res
put(capsule([0, -1.4, -1.0], [0, -2.2, 6.0], 2.7, 2.6), 8)
joints = {}
ang = np.radians(32)
for sgn in (-1, 1):
    S = np.array([sgn*5.6, -0.4, 0.0])
    d = np.array([sgn*np.sin(ang), -0.06, -np.cos(ang)]); d /= np.linalg.norm(d)
    E = S + 4.3*d; Wr = E + 3.6*d; Hc = Wr + 2.0*d
    side = np.cross(d, [0, 1, 0]); side /= np.linalg.norm(side)   # palm normal (towards the leg)
    fwd = np.cross(side, d)                                      # towards -y-ish front
    if fwd[1] > 0: fwd = -fwd
    put(capsule(S, S + 3.4*d, 2.55, 2.65), 3)       # short shirt sleeve
    put(capsule(S - 1.0*d, S, 2.5, 2.55), 3)
    put(capsule(S + 2.5*d, Wr, 1.95, 1.75), 4)      # stubby arm
    put(ellipsoid(Hc, [d, side, fwd], [2.5, 1.4, 2.15]), 5)   # mitten hand
    put(ellipsoid(Wr + 0.6*d, [d, side, fwd], [1.2, 1.35, 1.8]), 5)   # wrist-to-palm
    put(capsule(Wr + 1.0*d + 1.3*fwd, Wr + 2.4*d + 2.0*fwd + 0.3*side, 0.85, 0.72), 5)  # thumb
    joints['L' if sgn > 0 else 'R'] = dict(shoulder=S.tolist(), elbow=E.tolist(), wrist=Wr.tolist(), hand=(Hc + 2.0*d).tolist())

# 7. side ponytail: a rounded, tied tail with volume, rising up and out then falling, with split tips
def tube(pts, rads, n=60):
    pts = np.asarray(pts, float); rads = np.asarray(rads, float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
    m = np.zeros_like(out)
    for tt in np.linspace(0, cum[-1], n):
        c = np.array([np.interp(tt, cum, pts[:, k]) for k in range(3)]); r = np.interp(tt, cum, rads)
        m |= ellipsoid(c, [np.array([1., 0, 0]), np.array([0, 1., 0]), np.array([0, 0, 1.])], [r, r, r])
    return m
TIE = np.array([-17.6, 4.2, 31.4])
pony = tube([[-14.2, 4.0, 28.6], [-16.4, 4.1, 30.6], TIE, [-20.2, 4.4, 33.0], [-23.2, 4.6, 32.4], [-25.2, 4.6, 29.4], [-25.8, 4.3, 25.4], [-24.6, 3.8, 21.2]],
            [2.4, 1.9, 1.65, 2.9, 3.2, 2.9, 2.0, 0.45], 90)
pony |= tube([[-22.8, 5.2, 32.0], [-26.4, 6.2, 29.0], [-27.8, 6.6, 25.6], [-27.4, 6.4, 22.6]], [1.9, 1.7, 1.0, 0.3], 50)
pony |= tube([[-21.8, 2.6, 31.6], [-23.6, 1.4, 28.0], [-23.4, 1.2, 24.6], [-22.2, 1.4, 22.4]], [1.7, 1.4, 0.8, 0.3], 50)
pony |= tube([[-19.8, 4.6, 33.0], [-21.4, 5.0, 34.8], [-23.4, 5.4, 35.2]], [1.5, 1.0, 0.3], 30)
put(pony, 6)
# Honoka's yellow hair ribbon sits on the tie, facing front/outwards (built as a mesh in build.py)
nb_ = np.array([-0.45, -0.85, 0.28]); nb_ /= np.linalg.norm(nb_)
bc = TIE.copy()
for _ in range(80):
    ii = np.round((bc - o)/h).astype(int)
    if not out[ii[0], ii[1], ii[2]]: break
    bc = bc + nb_*0.1
bc = bc - nb_*0.2
a_ = np.array([-0.35, 0.0, 1.0]); a_ -= nb_*(a_ @ nb_); a_ /= np.linalg.norm(a_)
b_ = np.cross(nb_, a_)
meta_bow = dict(center=bc.tolist(), normal=nb_.tolist(), a=a_.tolist(), b=b_.tolist())

# keep the largest connected component
lab, nl = ndimage.label(out)
sizes = ndimage.sum(out, lab, range(1, nl+1)); big = 1 + int(np.argmax(sizes))
print('components', nl, 'sizes', sorted(sizes)[-5:])
out = lab == big
src[~out] = 0
# Ruby lower body: skirt hem height per angle from the outer radius profile (biggest inward step going down)
NB = 72
th = np.arctan2(XX, -(YY - 0.5)); rr3 = np.hypot(XX, YY - 0.5)
tb = ((th + np.pi)/(2*np.pi)*NB).astype(int) % NB
zs_ = np.arange(-12.0, -19.6, -0.2)
rout = np.zeros((NB, len(zs_)))
for zi, zz in enumerate(zs_):
    k = int(round((zz - o[2])/h)); sl = R[:, :, k]
    if sl.any():
        np.maximum.at(rout[:, zi], tb[:, :, k][sl], rr3[:, :, k][sl])
renv = rout[:, (zs_ < -18.6)].max(1)            # leg envelope well below the hem
above = rout > (renv[:, None] + 0.9)
lastk = np.array([np.nonzero(a_)[0].max() if a_.any() else 0 for a_ in above])
zh = zs_[lastk] - 0.1
zh = ndimage.median_filter(zh, 7, mode='wrap')
print('hem z per angle (front..)', np.round(zh[::6], 1))
hemz = zh[tb]
low1 = (src == 1) & (ZZ < -12.0) & (ZZ > -27.2)
src[low1 & (ZZ > hemz)] = 10
src[low1 & (ZZ <= hemz)] = 11
src[(src == 1) & (ZZ <= -27.2)] = 11
thb = np.abs(th)                                   # 0 = front, pi = back
ext = 1.9*np.clip((thb - 1.75)/0.7, 0, 1)
slab = out & (src == 10) & (ZZ < hemz + 0.7)
for st in range(1, int(1.9/h) + 1):
    dz = st*h
    mv = np.roll(slab & (ext >= dz), -st, axis=2)
    add = mv & ~out; out[add] = True; src[add] = 10
print('skirt hem z, back..front..back', np.round(zh[::6], 1))
cut = ndimage.binary_dilation(R & ~out, iterations=2) & out
labs = [l for l in np.unique(src) if l]
dil = {l: ndimage.binary_dilation(src == l, iterations=2) for l in labs}
junc = np.zeros_like(out)
for i, a in enumerate(labs):
    for b in labs[i+1:]:
        if 9 in (a, b) or 12 in (a, b): continue
        junc |= dil[a] & dil[b]
edit = ndimage.binary_dilation(cut | junc | (src == 7), iterations=2)
edit &= ~((src == 1) & (ZZ < -12.5))
edit &= ~ndimage.binary_dilation(src == 12, iterations=3)
vox.save(f'{W}/honoka_vox.npz', out, o, h)
np.savez_compressed(f'{W}/honoka_edit.npz', edit=np.packbits(edit))
np.savez_compressed(f'{W}/honoka_src.npz', src=src, FD=FD, FD15=FDx)
json.dump(dict(joints=joints, bow=meta_bow, face_coef=c.tolist()), open(f'{W}/honoka_meta.json', 'w'), indent=1)
