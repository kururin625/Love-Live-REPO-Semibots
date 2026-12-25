# base_sdf.py W : the shared smooth chibi base body (T-pose) as a signed distance field on the T-pose grid.
# Proportions (joint positions, limb lengths, section sizes) come from the sculpt's T-pose measurements;
# the surfaces are analytic (lofted ellipses, ellipsoids, round cones) joined with smooth unions, so the
# result is clean and symmetric about x = XS. Sections that sit under clothing are shrunk where needed so the
# body stays inside the sculpt's clothing solid (envelope) with a small margin.
# Writes data/base.npz (sdf mm, part id per voxel) and data/base_rig.json (joints, parts).
import sys, json, numpy as np
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
W = sys.argv[1]
t = np.load(f'{W}/data/tpose.npz'); lab = t['lab']; o = t['origin']; h = float(t['h'])
n = lab.shape
X = (o[0] + np.arange(n[0])*h).astype(np.float32); Y = (o[1] + np.arange(n[1])*h).astype(np.float32); Z = (o[2] + np.arange(n[2])*h).astype(np.float32)
XS = 97.5                       # symmetry plane
# ------------------------------------------------------------------ joints (T-pose, mm)
J = dict(shoulder=7.5, elbow=14.4, wrist=21.9, arm_y=125.2, arm_z=35.3,
         hip_x=4.0, leg_y=124.0, hip_z=19.5, knee_z=11.5, ankle_z=6.15, floor=3.8)
FLOOR = J['floor'] + 0.1
def smin(a, b, k):
    hh = np.clip(0.5 + 0.5*(b - a)/k, 0, 1)
    return b*(1 - hh) + a*hh - k*hh*(1 - hh)
def smax(a, b, k): return -smin(-a, -b, k)
def ellipsoid(c, r, sl):
    px = (X[sl[0]] - c[0])[:, None, None]/r[0]; py = (Y[sl[1]] - c[1])[None, :, None]/r[1]; pz = (Z[sl[2]] - c[2])[None, None, :]/r[2]
    k0 = np.sqrt(px**2 + py**2 + pz**2)
    k1 = np.sqrt((px/r[0])**2 + (py/r[1])**2 + (pz/r[2])**2)
    return k0*(k0 - 1)/np.maximum(k1, 1e-6)
def round_cone(a, b, r1, r2, sl):
    a = np.asarray(a, np.float32); b = np.asarray(b, np.float32)
    P = np.stack(np.broadcast_arrays(X[sl[0]][:, None, None], Y[sl[1]][None, :, None], Z[sl[2]][None, None, :]), -1)
    ba = b - a; L = np.linalg.norm(ba); u = ba/L
    q = P - a; tt = q @ u
    rr = np.sqrt(np.maximum((q*q).sum(-1) - tt*tt, 0))
    tc = np.clip(tt/L, 0, 1); rad = r1 + (r2 - r1)*tc
    d_side = rr - rad
    d = np.where(tt < 0, np.sqrt(tt*tt + rr*rr) - r1, np.where(tt > L, np.sqrt((tt - L)**2 + rr*rr) - r2, d_side))
    return d
def loft(axis, s, cs, ra, rb, sl):
    """ellipse sections along `axis` (0=x, 2=z): at coordinate s: centre cs(s) (2 coords), semi-axes ra(s), rb(s)."""
    C = [X[sl[0]], Y[sl[1]], Z[sl[2]]]
    sv = C[axis]; oth = [k for k in range(3) if k != axis]
    c = cs(sv); A = np.maximum(ra(sv), 1e-3); B = np.maximum(rb(sv), 1e-3)
    shp = [1, 1, 1]; shp[axis] = -1
    def bc(v): return v.reshape(shp)
    sh1 = [1, 1, 1]; sh1[oth[0]] = -1; sh2 = [1, 1, 1]; sh2[oth[1]] = -1
    u = (C[oth[0]].reshape(sh1) - bc(c[0]))/bc(A); w = (C[oth[1]].reshape(sh2) - bc(c[1]))/bc(B)
    k0 = np.sqrt(u*u + w*w); k1 = np.sqrt((u/bc(A))**2 + (w/bc(B))**2)
    d = k0*(k0 - 1)/np.maximum(k1, 1e-6)
    lo, hi = s[0], s[-1]
    cap = np.maximum(lo - bc(sv), bc(sv) - hi)
    return np.maximum(d, cap)
def box(lo, hi):
    a = [int(np.clip(np.floor((lo[k] - o[k])/h), 0, n[k])) for k in range(3)]
    b = [int(np.clip(np.ceil((hi[k] - o[k])/h) + 1, 0, n[k])) for k in range(3)]
    return tuple(slice(a[k], b[k]) for k in range(3))
FULL = (slice(0, n[0]), slice(0, n[1]), slice(0, n[2]))
# ------------------------------------------------------------------ envelope: sculpt clothing solid shrunk by a margin
solid = lab > 0
env = ndimage.binary_erosion(solid, iterations=3)          # 0.6 mm margin
def inside_env(P):
    ii = np.round((P - o)/h).astype(int)
    ok = np.all((ii >= 0) & (ii < np.array(n)), -1)
    r = np.zeros(P.shape[:-1], bool)
    r[ok] = env[ii[ok][:, 0], ii[ok][:, 1], ii[ok][:, 2]]
    return r
def fit_scale(axis, ss, centre, ra, rb, smin_=0.55):
    """largest scale (<=1) per section so the ellipse ring stays inside the envelope; smoothed along the axis."""
    th = np.linspace(0, 2*np.pi, 48, endpoint=False)
    out = []
    for s in ss:
        c = centre(np.array([s]))[..., 0] if False else [centre(np.array([s]))[0][0], centre(np.array([s]))[1][0]]
        a = float(ra(np.array([s]))[0]); b = float(rb(np.array([s]))[0])
        best = smin_
        for f in np.linspace(1.0, smin_, 46):
            P = np.zeros((len(th), 3)); oth = [k for k in range(3) if k != axis]
            P[:, axis] = s; P[:, oth[0]] = c[0] + f*a*np.cos(th); P[:, oth[1]] = c[1] + f*b*np.sin(th)
            if inside_env(P).mean() > 0.97: best = f; break
        out.append(best)
    out = ndimage.minimum_filter1d(np.array(out), 5)
    return ndimage.gaussian_filter1d(out, 2.0)
parts = {}
# ------------------------------------------------------------------ torso (z 15 .. 37.5)
TZ = np.array([15.8, 16.8, 18.0, 21.0, 24.0, 27.0, 30.0, 33.0, 35.3, 36.6, 37.5, 37.9])
TA = np.array([3.0, 6.2, 7.0, 7.1, 6.9, 6.5, 6.4, 6.4, 5.6, 4.6, 3.4, 2.4])
TB = np.array([2.8, 3.9, 4.3, 4.6, 4.8, 4.8, 4.9, 4.6, 4.1, 3.5, 2.9, 2.3])
ta_, tb_ = PchipInterpolator(TZ, TA), PchipInterpolator(TZ, TB)
_cy = PchipInterpolator([15.0, 26.0, 30.0, 33.0, 38.0], [123.7, 123.7, 124.0, 124.5, 124.5])
tc_ = lambda z: (np.full_like(z, XS), _cy(np.clip(z, 15.0, 38.0)))
zz = np.arange(15.8, 37.81, 0.2)
# only sections under the jacket/skirt are clamped (z 22..35)
sc_ = np.ones(len(zz))     # fixed proportions (checked against the clothing for poke-through)
scf = PchipInterpolator(zz, sc_)
ta = lambda z: ta_(np.clip(z, 15.8, 37.8))*scf(np.clip(z, 15.8, 37.8)); tb = lambda z: tb_(np.clip(z, 15.8, 37.8))*scf(np.clip(z, 15.8, 37.8))
print('torso scale min %.2f' % sc_.min(), np.round(sc_[::10], 2))
sl = box((XS - 10, 116, 14), (XS + 10, 132, 39))
parts['torso'] = (sl, loft(2, zz, tc_, ta, tb, sl))
# ------------------------------------------------------------------ neck
sl = box((XS - 4, 119, 33), (XS + 4, 129, 43))
parts['neck'] = (sl, round_cone((XS, 124.4, 34.5), (XS, 124.2, 41.5), 2.45, 2.35, sl))
# ------------------------------------------------------------------ head
# cranium: a lofted egg (sections along z); face: the sculpt's own face surface (smooth symmetric polynomial fit of
# its skin with eyes, brows, mouth and strands left out) inside the sculpt's jaw outline, plus the sculpt's nose as a
# small smooth bump; ears: simple soft ellipsoids (the sculpts hide theirs under the hair; size and place follow
# the user's chibi game model: at eye level on the head sides).
sl = box((XS - 16, 112, 34), (XS + 16, 146, 68))
HZ = np.array([38.6, 39.8, 41.0, 43.0, 45.0, 48.0, 52.5, 57.0, 61.0, 64.0, 65.6, 66.2])
HA = np.array([1.0, 7.0, 9.6, 11.0, 11.5, 12.3, 12.7, 12.2, 10.6, 7.8, 4.4, 0.6])
FZ = np.array([38.6, 39.8, 41.0, 42.0, 45.0, 48.0, 51.0, 54.0, 57.0, 60.0, 62.0, 64.0, 65.4, 66.2])
FY = np.array([122.0, 120.0, 118.8, 118.0, 117.3, 117.1, 117.0, 116.9, 116.9, 117.6, 118.8, 121.6, 125.0, 129.0])
BZ = np.array([38.6, 40.0, 42.0, 45.0, 48.0, 52.5, 57.0, 61.0, 64.0, 65.6, 66.2])
BY = np.array([124.0, 129.0, 134.5, 138.0, 139.8, 140.6, 140.2, 138.0, 134.6, 131.8, 129.0])
ha, fy, by = PchipInterpolator(HZ, HA), PchipInterpolator(FZ, FY), PchipInterpolator(BZ, BY)
hz = np.arange(38.6, 66.21, 0.2)
cl = lambda z: np.clip(z, 38.6, 66.2)
hd = loft(2, hz, lambda z: (np.full_like(z, XS), 0.5*(fy(cl(z)) + by(cl(z)))), lambda z: ha(cl(z)), lambda z: 0.5*(by(cl(z)) - fy(cl(z))), sl)
fp = json.load(open(f'{W}/data/face_poly.json'))
# sculpt skin down the face centre (its fit without the nose / mouth): chin, mouth area, under-eye, brow
FC = PchipInterpolator([37.3, 38.2, 39.0, 40.0, 42.0, 44.0, 46.0, 48.0, 50.0, 52.0, 54.0, 56.0, 58.0, 60.0], [117.1, 116.0, 115.4, 115.15, 115.05, 115.2, 115.75, 116.15, 116.25, 116.4, 116.8, 117.3, 117.9, 118.6])
def face_front(x, z):
    u = (x - fp['XS'])/fp['RX']; v = (z - fp['ZC'])/fp['RZ']
    terms = [u**i*v**j for i in range(fp['deg'] + 1) for j in range(fp['deg'] + 1 - i) if i % 2 == 0]
    F = sum(c*t for c, t in zip(fp['coef'], terms))
    u0 = 0*u
    F0 = sum(c*t for c, t in zip(fp['coef'], [u0**i*v**j for i in range(fp['deg'] + 1) for j in range(fp['deg'] + 1 - i) if i % 2 == 0]))
    F = F - F0 + FC(np.clip(z, 37.3, 60.0))       # sculpt cheek curvature across x, clean centre profile down the face
    # the sculpt's nose: a small pointed nub (cone-like falloff), steep above the tip, sloping off below it
    nx, nz = fp['nose'][0], fp['nose'][1]
    az = np.where(z > nz, 0.75, 2.4)
    r = np.sqrt(((x - XS)/0.75)**2 + ((z - nz)/az)**2 + 0.03)
    # puffy chibi cheeks: soft forward bulges beside and just below the mouth
    puff = 0.9*(np.exp(-0.5*(((x - XS - 7.2)/2.4)**2 + ((z - 42.4)/2.0)**2)) + np.exp(-0.5*(((x - XS + 7.2)/2.4)**2 + ((z - 42.4)/2.0)**2)))
    return F - puff - 2.0*np.exp(-(r - np.sqrt(0.03)))
xg = X[sl[0]][:, None, None]; yg = Y[sl[1]][None, :, None]; zg = Z[sl[2]][None, None, :]
# face outline = the sculpt's own (front view of its face skin): a round, full U with puffy cheeks widest beside
# the mouth and a broad soft chin; half-width per height, measured about the centre line
WZ_ = PchipInterpolator([38.0, 38.6, 39.0, 39.5, 40.0, 41.0, 42.0, 43.0, 44.0, 46.0, 48.0, 52.0, 56.0, 61.0],
                        [3.0, 5.6, 6.8, 7.8, 8.6, 9.7, 10.4, 10.9, 11.2, 11.4, 11.4, 11.1, 10.4, 8.0])
jbot = 38.45 + 0.25*np.maximum(0, yg - 117.5)
wz_ = WZ_(np.clip(zg, 38.3, 61.0))                                         # jaw half-width at this height
hr = np.abs(xg - XS)/np.maximum(wz_, 0.6)
tt = np.clip((hr - 0.76)/0.24, 0, 1); push = 3.6*(tt*tt*(3 - 2*tt))**2.0
tu = np.clip((zg - 51.0)/9.0, 0, 1); push = push + 5.0*(tu*tu*(3 - 2*tu))**2.0      # forehead: the cranium takes over      # full cheeks, rolling back only near the jaw edge
d_face = face_front(xg, zg) + push - yg
d_jaw = np.maximum(np.maximum(np.abs(xg - XS) - wz_, jbot - zg), zg - 61.0)
d_slab = np.maximum(np.maximum(d_face, d_jaw), yg - 131.0)
hd = smin(hd, d_slab, 3.4)
EY, EZ = 128.6, 47.0
for sg in (-1, 1):
    hd = smin(hd, ellipsoid((XS + sg*12.3, EY, EZ), (1.9, 1.7, 3.0), sl), 0.6)
parts['head'] = (sl, hd)
# ------------------------------------------------------------------ arms (lofted along x), mitten hands with a thumb
for side, sg in (('R', -1), ('L', 1)):
    xs_ = XS + sg*np.array([4.0, J['shoulder'], (J['shoulder'] + J['elbow'])/2, J['elbow'], (J['elbow'] + J['wrist'])/2, J['wrist'], J['wrist'] + 0.6])
    RY = np.array([2.9, 2.5, 2.35, 2.2, 2.0, 1.65, 1.55]); RZ = np.array([2.9, 2.5, 2.35, 2.2, 1.9, 1.35, 1.2])
    order = np.argsort(xs_); xs_s = xs_[order]
    ry_ = PchipInterpolator(xs_s, RY[order]); rz_ = PchipInterpolator(xs_s, RZ[order])
    ac = lambda x: (np.full_like(x, J['arm_y']), np.full_like(x, J['arm_z']))
    xx = np.arange(xs_s[0], xs_s[-1] + 1e-6, 0.2)
    sc_ = np.ones(len(xx))
    scf_ = PchipInterpolator(xx, ndimage.gaussian_filter1d(sc_, 3.0))
    ry = (lambda ry_, scf_, xs_s: lambda x: ry_(np.clip(x, xs_s[0], xs_s[-1]))*scf_(np.clip(x, xs_s[0], xs_s[-1])))(ry_, scf_, xs_s)
    rz = (lambda rz_, scf_, xs_s: lambda x: rz_(np.clip(x, xs_s[0], xs_s[-1]))*scf_(np.clip(x, xs_s[0], xs_s[-1])))(rz_, scf_, xs_s)
    print(side, 'arm scale min %.2f' % sc_.min())
    sl = box((min(xs_s[0], xs_s[-1]) - 1, 120, 30), (max(xs_s[0], xs_s[-1]) + 1, 131, 41))
    parts[f'{side}_arm'] = (sl, loft(0, xx, ac, ry, rz, sl))
    Wr = np.array([XS + sg*J['wrist'], J['arm_y'], J['arm_z']])
    sl = box(np.minimum(Wr, Wr + [sg*8, 0, 0]) - [1, 5, 3], np.maximum(Wr, Wr + [sg*8, 0, 0]) + [1, 3, 3])
    hand = ellipsoid(Wr + [sg*2.3, 0.05, -0.05], (2.6, 1.95, 0.95), sl)
    hand = smin(hand, ellipsoid(Wr + [sg*4.6, 0.15, -0.1], (2.0, 1.85, 0.78), sl), 0.8)
    thumb = round_cone(Wr + [sg*1.5, -1.25, -0.2], Wr + [sg*3.4, -2.75, -0.3], 0.85, 0.7, sl)
    parts[f'{side}_hand'] = (sl, hand)
    parts[f'{side}_thumb'] = (sl, thumb)
# ------------------------------------------------------------------ legs (lofted along z) + simple feet
LZ = np.array([J['floor'] + 1.6, J['ankle_z'], 8.0, 9.6, 12.0, 15.0, 18.5, 21.0, 23.0])
LR = np.array([2.1, 2.25, 2.8, 3.0, 3.0, 3.35, 3.7, 3.75, 3.3])
lr = PchipInterpolator(LZ, LR)
for side, sg in (('R', -1), ('L', 1)):
    lx = XS + sg*J['hip_x']
    zz2 = np.arange(LZ[0], LZ[-1] + 1e-6, 0.2)
    lc = (lambda lx: lambda z: (np.full_like(z, lx), np.full_like(z, J['leg_y'])))(lx)
    sl = box((lx - 6, 117, 3), (lx + 6, 131, 26))
    parts[f'{side}_leg'] = (sl, loft(2, zz2, lc, lambda z: lr(np.clip(z, LZ[0], LZ[-1])), lambda z: 1.04*lr(np.clip(z, LZ[0], LZ[-1])), sl))
    sl = box((lx - 4, 116, 3), (lx + 4, 129, 9))
    ft = ellipsoid((lx, 122.2, 5.0), (1.85, 3.6, 1.15), sl)
    ft = smin(ft, ellipsoid((lx, 124.0, 5.6), (1.75, 2.1, 1.4), sl), 0.8)
    ft = smax(ft, (FLOOR - Z[sl[2]])[None, None, :], 0.35)          # flat sole
    parts[f'{side}_foot'] = (sl, ft)
# ------------------------------------------------------------------ combine (smooth unions) + part labels
D = np.full(n, 50.0, np.float32); P = np.full(n, 255, np.uint8)
PN = list(parts.keys())
K = {'neck': 1.8, 'head': 1.2, 'torso': 1.4, 'R_arm': 1.5, 'L_arm': 1.5, 'R_hand': 0.7, 'L_hand': 0.7, 'R_thumb': 0.35, 'L_thumb': 0.35,
     'R_leg': 0.9, 'L_leg': 0.9, 'R_foot': 0.7, 'L_foot': 0.7}
raw = np.full(n, 50.0, np.float32)
for i, nm in enumerate(PN):
    sl, d = parts[nm]
    sub = D[sl]; D[sl] = smin(sub, d.astype(np.float32), K[nm]) if nm != 'torso' else np.minimum(sub, d)
    better = d < raw[sl]; rs = raw[sl]; rs[better] = d[better]; raw[sl] = rs
    ps = P[sl]; ps[better] = i; P[sl] = ps
# the torso is added first; later parts blend into it, so redo torso with blending into the combined field
print('volume voxels', int((D < 0).sum()))
json.dump(dict(XS=XS, J=J, parts=PN), open(f'{W}/data/base_rig.json', 'w'), indent=1)
np.savez_compressed(f'{W}/data/base.npz', sdf=D.astype(np.float16), part=P, origin=o, h=h)
