# python -I nico_paint.py W out.png [size] : paints NicoChibi's 1024x1024 atlas.
# Every texel is rasterised from the UV layout of data/dec.npz with its T-pose position and normal, then coloured:
# flat anime cel colours per part, soft fold shading from blurred occupancy, a soft cel terminator, hair sheen,
# striped bow tie, gold buttons, white cuffs and shirt front; the face quarter (top-left, a flat front projection of
# x = XS-12..XS+12, z = 36..60 mm) is drawn as a 2D front image (wink, open crimson eye, blush, open smile).
import sys, json, numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage
W, OUT = sys.argv[1], sys.argv[2]
S = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
XS = json.load(open(f'{W}/data/base_rig.json'))['XS']
d = np.load(f'{W}/data/dec.npz'); names = [str(n) for n in d['names']]
MID = {n: i for i, n in enumerate(names)}

# ---------------------------------------------------------------- rasterise UV space
pos = np.zeros((S, S, 3), np.float32); nrm = np.zeros((S, S, 3), np.float32)
mesh = np.full((S, S), -1, np.int16); face = np.zeros((S, S), bool); regm = np.zeros((S, S), np.int8); cov = np.zeros((S, S), bool)
for nm in names:
    V = d[f'{nm}_v'].astype(np.float64); idx = d[f'{nm}_idx']; sz = d[f'{nm}_sizes']; UV = d[f'{nm}_uv']; REG = d[f'{nm}_reg']
    st = np.concatenate([[0], np.cumsum(sz)[:-1]])
    tri, triuv, tf = [], [], []
    for f, (s0, n) in enumerate(zip(st, sz)):
        for k in range(1, n - 1):
            tri.append([idx[s0], idx[s0 + k], idx[s0 + k + 1]]); triuv.append([s0, s0 + k, s0 + k + 1]); tf.append(f)
    tri = np.array(tri); triuv = np.array(triuv); tf = np.array(tf)
    fn = np.cross(V[tri[:, 1]] - V[tri[:, 0]], V[tri[:, 2]] - V[tri[:, 0]])
    vn = np.zeros_like(V)
    for k in range(3): np.add.at(vn, tri[:, k], fn)
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
    isface = (REG == 0) if nm == 'Body' else np.zeros(len(sz), bool)
    regf = REG if nm == 'Body' else np.ones(len(sz), int)
    for t in range(len(tri)):
        uv = UV[triuv[t]].astype(np.float64)*S - 0.5; uv[:, 1] = (S - 1) - (uv[:, 1])      # image rows go down
        x0, y0 = np.floor(uv.min(0) - 1).astype(int); x1, y1 = np.ceil(uv.max(0) + 1).astype(int)
        x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, S - 1), min(y1, S - 1)
        if x1 < x0 or y1 < y0: continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        a, b, c = uv
        den = (b[1] - c[1])*(a[0] - c[0]) + (c[0] - b[0])*(a[1] - c[1])
        if abs(den) < 1e-12: continue
        l0 = ((b[1] - c[1])*(gx - c[0]) + (c[0] - b[0])*(gy - c[1]))/den
        l1 = ((c[1] - a[1])*(gx - c[0]) + (a[0] - c[0])*(gy - c[1]))/den
        l2 = 1 - l0 - l1
        e = 0.75/max(np.abs(uv.max(0) - uv.min(0)).max(), 1.0)
        m = (l0 >= -e) & (l1 >= -e) & (l2 >= -e)
        if not m.any(): continue
        L = np.clip(np.stack([l0[m], l1[m], l2[m]], 1), 0, None); L /= L.sum(1, keepdims=True)
        yy, xx = gy[m], gx[m]
        inside = (l0[m] >= 0) & (l1[m] >= 0) & (l2[m] >= 0)
        w = inside | ~cov[yy, xx]
        yy, xx, L = yy[w], xx[w], L[w]
        pos[yy, xx] = L @ V[tri[t]]; nn = L @ vn[tri[t]]
        nrm[yy, xx] = nn/(np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9)
        mesh[yy, xx] = MID[nm]; face[yy, xx] = isface[tf[t]]; regm[yy, xx] = regf[tf[t]]; cov[yy, xx] = True
print('coverage', round(float(cov.mean()), 3))
X, Y, Z = pos[..., 0], pos[..., 1], pos[..., 2]; NX, NY, NZ = nrm[..., 0], nrm[..., 1], nrm[..., 2]
DX = X - XS

def hexc(s): return np.array([int(s[i:i + 2], 16) for i in (1, 3, 5)], np.float32)/255
def sstep(a, b, x): t = np.clip((x - a)/(b - a), 0, 1); return t*t*(3 - 2*t)
col = np.zeros((S, S, 3), np.float32)
def put(mask, c):
    col[mask] = c if np.ndim(c) == 1 else c[mask]

# ---------------------------------------------------------------- fold shading (soft ambient occlusion from occupancy)
t = np.load(f'{W}/data/tpose_layers.npz'); o = t['origin']; h = float(t['h'])
occ = (t['lab'] > 0) | (np.load(f'{W}/data/base.npz')['sdf'].astype(np.float32) < 0)
occ = occ.astype(np.float32)
A1 = ndimage.gaussian_filter(occ, 0.8/h); A2 = ndimage.gaussian_filter(occ, 2.0/h)
def samp(G, P):
    c = ((P - o)/h).reshape(-1, 3).T
    return ndimage.map_coordinates(G, c, order=1, mode='nearest').reshape(P.shape[:-1])
P1 = pos + nrm*0.55; P2 = pos + nrm*1.6
ao = 0.55*np.clip((samp(A1, P1) - 0.18)/0.5, 0, 1) + 0.45*np.clip((samp(A2, P2) - 0.12)/0.45, 0, 1)
ao = np.where(cov, ao, 0)
Ld = np.array([0.25, -0.55, 0.8]); Ld /= np.linalg.norm(Ld)
ndl = NX*Ld[0] + NY*Ld[1] + NZ*Ld[2]
cel = sstep(-0.05, 0.25, ndl)                          # 0 = shadow side, 1 = lit (soft edge)

def shade(base, shadow, k_ao=0.55, k_cel=1.0):
    """mix the base colour toward its shadow tone by the fold occlusion and the soft cel terminator"""
    s = np.clip(k_ao*ao + k_cel*0.45*(1 - cel), 0, 1)[..., None]
    return base*(1 - s) + shadow*s

# ---------------------------------------------------------------- colours
# palette: from the painted-figure photo (lit / shadow pixels per region, see photo_samples.py), corrected for the
# preview lighting so that renders at the photo angle land on the photo's colours; PAL env = json overrides
PAL = dict(SKIN='#ddb69c', SKIN_SH='#b38873', HAIR='#211f23', HAIR_SH='#0c0b0e', HAIR_HI='#55585f',
           BOW='#bf3a48', BOW_SH='#6e1a24', BOW_HI='#d0606a', NAVY='#121831', NAVY_SH='#080b17',
           WHITE='#dcdcde', WHITE_SH='#a2a4ae', SKIRT='#9a9aa1', SKIRT_SH='#3e4048', SOCK='#2f353c', SOCK_SH='#121418',
           SHOE='#4a2e25', SHOE_SH='#24140f', SOLE='#1c120e', GOLD='#c9a85a', GOLD_SH='#86672a',
           BT_RED='#952a2a', BT_YEL='#d99a5e', BT_NAVY='#2a2d55')
import os
if os.environ.get('PAL'): PAL.update(json.load(open(os.environ['PAL'])))
SKIN, SKIN_SH = hexc(PAL['SKIN']), hexc(PAL['SKIN_SH'])
HAIR, HAIR_SH, HAIR_HI = hexc(PAL['HAIR']), hexc(PAL['HAIR_SH']), hexc(PAL['HAIR_HI'])
BOW, BOW_SH, BOW_HI = hexc(PAL['BOW']), hexc(PAL['BOW_SH']), hexc(PAL['BOW_HI'])
NAVY, NAVY_SH = hexc(PAL['NAVY']), hexc(PAL['NAVY_SH'])
WHITE, WHITE_SH = hexc(PAL['WHITE']), hexc(PAL['WHITE_SH'])
SKIRT, SKIRT_SH = hexc(PAL['SKIRT']), hexc(PAL['SKIRT_SH'])
SOCK, SOCK_SH = hexc(PAL['SOCK']), hexc(PAL['SOCK_SH'])
SHOE, SHOE_SH, SOLE = hexc(PAL['SHOE']), hexc(PAL['SHOE_SH']), hexc(PAL['SOLE'])
GOLD, GOLD_SH = hexc(PAL['GOLD']), hexc(PAL['GOLD_SH'])
BT_RED, BT_YEL, BT_NAVY = hexc(PAL['BT_RED']), hexc(PAL['BT_YEL']), hexc(PAL['BT_NAVY'])

m_ = lambda n: cov & (mesh == MID[n])
# skin
body = m_('Body'); put(body, shade(SKIN, SKIN_SH, 0.5, 0.55))
# skin hidden under clothes and hair takes the colour of what covers it (it shows only through gaps when posed:
# then it reads as the jacket's lining, the scalp under the hair, the inside of the skirt or sock)
from scipy.spatial import cKDTree
LV = np.concatenate([d[f'{n}_v'] for n in names if n not in ('Body',)]); LM = np.concatenate([np.full(len(d[f'{n}_v']), MID[n]) for n in names if n not in ('Body',)])
hid = body & (regm == 2)
hid &= ~((Z > 39.0) & (Y < 124.0) & (Z < 56.0))          # face sides under the side locks keep their skin colour
dd_, ii_ = cKDTree(LV).query(pos[hid]); near = LM[ii_]
cover = {'HairFront': HAIR_SH, 'HairBack': HAIR_SH, 'TailL': HAIR_SH, 'TailR': HAIR_SH, 'Bows': HAIR_SH, 'Uniform': NAVY*0.78,
         'Skirt': SKIRT_SH, 'Socks': SOCK_SH, 'Shoes': SHOE_SH}
hc_ = col[hid]
for n_, c_ in cover.items():
    if n_ in MID: hc_[near == MID[n_]] = c_
col[hid] = hc_
# hair (front, back, tails): near-black with a blue-grey sheen ring and fine streaks
hair = m_('HairFront') | m_('HairBack') | m_('TailL') | m_('TailR')
hc = shade(HAIR, HAIR_SH, 0.7, 0.6)
HC = np.array([XS, 128.5, 50.0])
rel = pos - HC; rr = np.linalg.norm(rel, axis=-1) + 1e-6
polar = np.degrees(np.arccos(np.clip(rel[..., 2]/rr, -1, 1)))
streak = 0.5 + 0.5*np.sin(np.arctan2(rel[..., 0], -rel[..., 1])*46 + 3*np.sin(np.arctan2(rel[..., 0], -rel[..., 1])*7))
ring = sstep(26, 36, polar)*(1 - sstep(48, 60, polar))*np.clip(NZ*0.6 + 0.6, 0, 1)
tails = m_('TailL') | m_('TailR')
tail_ring = np.clip(ndl, 0, 1)**3*sstep(50, 58, Z)*(1 - sstep(62, 66, Z))
sh_amt = np.where(tails, 0.55*tail_ring, ring)*(0.45 + 0.55*streak)*(1 - np.clip(ao*1.5, 0, 1))
hc = hc*(1 - 0.45*sh_amt[..., None]) + HAIR_HI*(0.45*sh_amt[..., None])
put(hair, hc)
# bows: red with darker folds and a soft highlight on top-facing faces
bows = m_('Bows')
bc = shade(BOW, BOW_SH, 0.8, 0.7); hi = (np.clip(ndl - 0.55, 0, 1)/0.45)**1.5*(1 - np.clip(ao*1.6, 0, 1))
put(bows, bc*(1 - 0.5*hi[..., None]) + BOW_HI*(0.5*hi[..., None]))
# uniform: blazer navy, white shirt front, collar, cuffs; striped bow tie; gold buttons
uni = m_('Uniform')
adx = np.abs(DX)
SLEEVE_END = 22.45
arm = (adx > 9.3) & (Z > 31.0)
cuff = arm & (adx > SLEEVE_END - 2.1)
def lerp(zs, xs, z): return np.interp(z, zs, xs)
zl = [22.0, 24.5, 27.0, 30.0, 33.5, 35.0]
left_edge = lerp(zl, [91.6, 91.8, 92.5, 93.3, 94.0, 93.6], Z); right_edge = lerp(zl, [103.8, 103.6, 102.7, 101.9, 101.2, 101.6], Z)
front = (Y < 124.5) & (NY < 0.35)
shirt = uni & ~arm & front & (X > left_edge) & (X < right_edge) & (Z < 34.4)
collar = uni & ~arm & (Z >= 33.0) & (Z < 38.2) & (adx < 5.2) & (Y < 125.0)
# bow tie: two lobes and a knot centred under the collar
bx, bz = X - 97.6, Z - 35.8
# butterfly outline: lobes widen from the knot to their ends; soft (anti-aliased) edges
abx = np.abs(bx)
bt_d = np.minimum(np.minimum(2.75 - abx, (0.75 + 0.42*abx) - np.abs(bz)), 119.6 - Y)
wbt = (uni & ~arm)*sstep(-0.13, 0.13, bt_d)
bowtie = wbt > 0.5
put(uni, shade(NAVY, NAVY_SH, 0.75, 0.55))
# shirt front: anti-aliased edges along the lapel lines (soft over ~0.1 mm) instead of texel steps
dist_sh = np.minimum(np.minimum(X - left_edge, right_edge - X), 34.4 - Z)
wsh = (uni & ~arm & front & (Z < 34.6)) * sstep(-0.16, 0.16, dist_sh)
whitec = shade(WHITE, WHITE_SH, 0.75, 0.5)
col[:] = col*(1 - wsh[..., None]) + whitec*wsh[..., None]
wcol = (uni & ~arm & front & (Y < 125.0))*sstep(5.15, 4.85, adx)*sstep(33.0, 33.35, Z)*sstep(38.4, 38.1, Z)
col[:] = col*(1 - wcol[..., None]) + whitec*wcol[..., None]
put(uni & cuff, whitec)
# cuff ribbing: fine dark lines across the cuff
rib = cuff & uni & (np.sin(np.arctan2(Z - 35.3, Y - 125.2)*14) > 0.55)
col[rib] *= 0.9
# shirt placket line and buttons (small grey dots) down the centre
plk = shirt & (np.abs(X - 97.7) < 0.09)
col[plk] *= 0.88
for zb in (31.5, 29.0, 26.5):
    col[shirt & ((X - 97.95)**2 + (Z - zb)**2 < 0.18**2)] = hexc('#c9cbd6')
stripe = (bx + bz*0.95)/1.25
ph = stripe - np.floor(stripe)
btc = np.where((ph < 0.1)[..., None], BT_YEL, np.where((ph < 0.24)[..., None], BT_NAVY, np.where((ph < 0.34)[..., None], BT_YEL, BT_RED)))
btc = shade(btc, btc*0.45, 0.6, 0.3)
knot = bowtie & (np.abs(bx) < 0.55)
kn = sstep(0.72, 0.5, abx)[..., None]
btc = btc*(1 - kn) + shade(BT_RED, BT_RED*0.45, 0.8, 0.3)*0.92*kn
col[:] = col*(1 - wbt[..., None]) + btc*wbt[..., None]
# blazer buttons: two at the front closure (viewer's right panel) and one near each cuff
def button(mask, cx, cz, r=0.5, cy=None):
    dd = np.sqrt((X - cx)**2 + (Z - cz)**2)
    a = (mask*sstep(r + 0.06, r - 0.06, dd))[..., None]
    g = GOLD*(1 - 0.3*np.clip(dd/r, 0, 1)**2)[..., None]
    g = np.where((dd > r*0.78)[..., None], GOLD_SH, g)
    col[:] = col*(1 - a) + g*a
blz = uni & ~shirt & ~collar & ~bowtie & ~arm & front
button(blz, 104.6, 26.9); button(blz, 104.7, 24.6)
for sg in (-1, 1):
    ms = uni & arm & ~cuff & (Y < 124.2) & (np.abs(adx - (SLEEVE_END - 3.0)) < 0.6)
    dd = (adx - (SLEEVE_END - 3.0))**2 + (Z - 34.3)**2
    a = (ms & (np.sign(DX) == sg))*sstep(0.42, 0.3, np.sqrt(dd)); col[:] = col*(1 - a[..., None]) + GOLD*a[..., None]
# skirt: grey pleats; darker inside and in the pleat folds
sk = m_('Skirt')
put(sk, shade(SKIRT, SKIRT_SH, 0.95, 0.5))
inner = sk & (NZ < -0.55)
col[inner] = col[inner]*0.7
# socks and shoes
so = m_('Socks'); put(so, shade(SOCK, SOCK_SH, 0.6, 0.6))
sh_ = m_('Shoes'); put(sh_, shade(SHOE, SHOE_SH, 0.7, 0.55))
sole = sh_ & (Z < 3.95 + 0.0) | (sh_ & (NZ < -0.6)); col[sole] = SOLE
hl = sh_ & (np.clip(ndl, 0, 1) > 0.8); col[hl] = col[hl]*0.75 + hexc('#8a6152')*0.25

# ---------------------------------------------------------------- face (top-left quarter = front image of x XS-12..XS+12, z 36..60)
FS = 4*(S//2); ppm = FS/24.0
def F(x, z): return ((x - (XS - 12))*ppm, (60 - z)*ppm)
fimg = Image.new('RGBA', (FS, FS), (251, 227, 211, 0)); dr = ImageDraw.Draw(fimg)
def ell(cx, cz, rx, rz, fill): dr.ellipse([F(cx - rx, cz + rz), F(cx + rx, cz - rz)], fill=fill)
def poly(pts, fill): dr.polygon([F(*p) for p in pts], fill=fill)
def thick(pts, w0, w1, fill):
    """tapered stroke through the points (mm), width w0 -> w1"""
    pts = np.array(pts, float); n = len(pts)
    tg = np.gradient(pts, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True); nv = np.stack([-tg[:, 1], tg[:, 0]], 1)
    w = np.linspace(w0, w1, n)[:, None]*0.5
    poly([tuple(p) for p in np.concatenate([pts + nv*w, (pts - nv*w)[::-1]])], fill)
def arc(cx, cz, rx, rz, a0, a1, n=24):
    a = np.radians(np.linspace(a0, a1, n)); return np.stack([cx + rx*np.cos(a), cz + rz*np.sin(a)], 1)
# blush (soft, under the eyes)
bl = Image.new('L', (FS, FS), 0); bd = ImageDraw.Draw(bl)
BLUSH = [(89.9, 43.7), (105.0, 43.7)]                 # soft airbrushed ovals under the eyes, toward the outside
for cx, cz in BLUSH:
    bd.ellipse([F(cx - 2.6, cz + 1.35), F(cx + 2.6, cz - 1.35)], fill=150)
bl = bl.filter(ImageFilter.GaussianBlur(0.85*ppm))
fimg.paste(Image.new('RGBA', (FS, FS), (236, 128, 128, 255)), (0, 0), bl)
# hatch strokes on the blush
for cx, cz in BLUSH:                                    # a few faint hatch lines on top
    for k in range(3):
        x0 = cx - 0.9 + k*0.75
        thick([(x0, cz - 0.3), (x0 + 0.4, cz + 0.4)], 0.12, 0.12, (214, 104, 108, 90))
# open eye (viewer's right): sclera, iris with gradient, pupil, highlights, lashes
EX, EZ = 102.7, 48.1
sc_pts = np.concatenate([arc(EX + 0.1, EZ + 0.35, 3.25, 3.3, 175, 5), arc(EX + 0.15, EZ + 0.9, 2.95, 3.65, -8, -172)])
poly([tuple(p) for p in sc_pts], (255, 255, 255, 255))
mask = Image.new('L', (FS, FS), 0); ImageDraw.Draw(mask).polygon([F(*p) for p in sc_pts], fill=255)
iris = Image.new('RGBA', (FS, FS), (110, 14, 40, 0)); idr = ImageDraw.Draw(iris)
IRX, IRZ, ICZ = 2.35, 2.95, EZ + 0.1
for i in range(40):                      # vertical gradient: deep crimson at the top, bright rose at the bottom
    f = i/39; zt = ICZ + IRZ - 2*IRZ*f; c = (1 - f)*np.array([112, 36, 52]) + f*np.array([196, 98, 112])
    box = [F(EX - IRX, ICZ + IRZ), F(EX + IRX, ICZ - IRZ)]
    band = Image.new('L', (FS, FS), 0); ImageDraw.Draw(band).ellipse(box, fill=255)
    band2 = Image.new('L', (FS, FS), 0); ImageDraw.Draw(band2).rectangle([F(EX - 3, zt), F(EX + 3, zt - 2*IRZ/39 - 0.02)], fill=255)
    iris.paste(Image.new('RGBA', (FS, FS), tuple(int(v) for v in c) + (255,)), (0, 0), Image.fromarray(np.minimum(np.asarray(band), np.asarray(band2))))
idr = ImageDraw.Draw(iris)
def iell(cx, cz, rx, rz, fill, width=0):
    if width: idr.ellipse([F(cx - rx, cz + rz), F(cx + rx, cz - rz)], outline=fill, width=int(width*ppm))
    else: idr.ellipse([F(cx - rx, cz + rz), F(cx + rx, cz - rz)], fill=fill)
iell(EX, ICZ - 1.0, 1.35, 0.9, (216, 126, 138, 255))          # lower glow
iell(EX, ICZ + 0.25, 0.95, 1.35, (70, 8, 26, 255))            # pupil
iell(EX, ICZ, IRX, IRZ, (60, 10, 24, 255), width=0.22)         # iris rim
iell(EX - 0.85, ICZ + 1.05, 0.62, 0.72, (255, 255, 255, 255))  # highlights
iell(EX + 0.75, ICZ - 1.05, 0.3, 0.3, (255, 255, 255, 255))
iell(EX + 1.15, ICZ + 0.55, 0.16, 0.16, (255, 230, 236, 255))
fimg.paste(iris, (0, 0), Image.fromarray(np.minimum(np.asarray(mask), np.asarray(iris.split()[3]))))
LASH = (40, 22, 30, 255)
thick(arc(EX + 0.1, EZ + 0.35, 3.35, 3.35, 172, 12, 30), 0.38, 0.8, LASH)                 # upper lash line, heavier outside
thick([(EX + 3.0, EZ + 1.15), (EX + 3.7, EZ + 1.9), (EX + 4.0, EZ + 2.5)], 0.5, 0.12, LASH)   # outer flick
thick([(EX + 2.3, EZ + 2.6), (EX + 2.9, EZ + 3.25)], 0.32, 0.08, LASH)
thick([(EX - 2.95, EZ + 0.9), (EX - 3.35, EZ + 0.35)], 0.3, 0.1, LASH)                       # inner corner
thick(arc(EX + 0.15, EZ + 0.9, 2.5, 3.6, -40, -128, 14), 0.12, 0.2, (150, 60, 70, 255))      # lower lash
# wink (viewer's left): a closed arc with lashes at the outer end, and a soft crease under it
WX, WZ = 91.5, 47.2
thick(arc(WX, WZ - 0.6, 3.05, 2.2, 168, 12, 30), 0.72, 0.38, LASH)
for k, (dx_, dz_) in enumerate([(-0.75, 0.55), (-0.95, -0.05), (-0.8, -0.6)]):
    sx, sz = WX - 2.95, WZ - 0.05 + 0.05*k
    thick([(sx, sz), (sx + dx_, sz + dz_)], 0.34, 0.08, LASH)
thick(arc(WX + 0.2, WZ - 0.9, 1.6, 0.7, 200, 330, 12), 0.1, 0.1, (190, 120, 120, 200))
# brows (thin, mostly under the fringe)
thick(arc(91.0, 52.6, 2.2, 1.0, 160, 30, 14), 0.24, 0.16, (60, 40, 46, 255))
thick(arc(100.8, 53.6, 2.0, 0.9, 150, 20, 14), 0.16, 0.24, (60, 40, 46, 255))
# open smile: D-shaped mouth, dark red inside, tongue, a strip of upper teeth
MX = 97.55
mouth = np.concatenate([[(95.25, 43.25)], arc(MX, 43.3, 2.3, 3.45, 182, 358, 30), [(99.85, 43.25)], arc(MX, 43.25, 2.3, 0.35, 0, 180, 12)])
poly([tuple(p) for p in mouth], (166, 66, 70, 255))
mm = Image.new('L', (FS, FS), 0); ImageDraw.Draw(mm).polygon([F(*p) for p in mouth], fill=255)
inner = Image.new('RGBA', (FS, FS), (166, 66, 70, 0)); ird = ImageDraw.Draw(inner)
ird.ellipse([F(MX - 1.75, 41.4), F(MX + 1.75, 39.3)], fill=(226, 128, 126, 255))                     # tongue
ird.polygon([F(*p) for p in np.concatenate([arc(MX, 43.4, 2.25, 0.35, 180, 360, 12), arc(MX, 43.05, 2.0, 0.45, 0, -180, 12)])],
            fill=(255, 255, 255, 255))                                                                   # upper teeth
fimg.paste(inner, (0, 0), Image.fromarray(np.minimum(np.asarray(mm), np.asarray(inner.split()[3]))))
dr = ImageDraw.Draw(fimg)
dr.line([F(*p) for p in mouth] + [F(*mouth[0])], fill=(112, 36, 40, 255), width=int(0.16*ppm))
thick([(94.8, 43.55), (95.3, 43.2)], 0.14, 0.1, (112, 36, 40, 255)); thick([(99.8, 43.2), (100.3, 43.55)], 0.1, 0.14, (112, 36, 40, 255))
# nose: a tiny warm tick
thick([(97.0, 45.0), (97.35, 44.75)], 0.18, 0.1, (214, 140, 128, 200))
fimg = fimg.resize((S//2, S//2), Image.LANCZOS)
fa = np.asarray(fimg).astype(np.float32)/255
# composite onto the face texels (they live in the top-left quarter) and onto the skin near the face, by position
fx = ((X - (XS - 12))/24*(S//2)); fz = ((60 - Z)/24*(S//2))
inq = body & (fx >= 0) & (fx < S//2 - 1) & (fz >= 0) & (fz < S//2 - 1) & (NY < -0.2) & (Y < 122.0)
ix = np.clip(fx.astype(int), 0, S//2 - 1); iz = np.clip(fz.astype(int), 0, S//2 - 1)
samp_ = fa[iz, ix]
al = samp_[..., 3:4]*inq[..., None]
col = col*(1 - al) + samp_[..., :3]*al

# ---------------------------------------------------------------- bleed colours into empty texels, write
idx_ = ndimage.distance_transform_edt(~cov, return_distances=False, return_indices=True)
col = col[idx_[0], idx_[1]]
img = Image.fromarray((np.clip(col, 0, 1)*255 + 0.5).astype(np.uint8), 'RGB')
img.save(OUT); print('painted', OUT, S)
