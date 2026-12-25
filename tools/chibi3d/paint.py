# Paint Honoka's texture atlas: rasterise triangles in UV space and colour each texel from its 3D position + part.
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import parts
from PIL import Image
from scipy import ndimage
W, TEXDIR, out_png = sys.argv[1], sys.argv[2], sys.argv[3]
S = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
d = np.load(f'{W}/dec.npz'); V = d['v']; T = d['t']; FP = d['fp']; UV = d['uv']
PART = json.load(open(f'{W}/parts.json'))
# vertex normals
fn = np.cross(V[T[:,1]] - V[T[:,0]], V[T[:,2]] - V[T[:,0]])
vn = np.zeros_like(V); [np.add.at(vn, T[:,k], fn) for k in range(3)]
vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
pos = np.zeros((S, S, 3), np.float32); nrm = np.zeros((S, S, 3), np.float32)
part = np.full((S, S), -1, np.int16); cov = np.zeros((S, S), bool)
for f in range(len(T)):
    uv = UV[f] * S - 0.5            # pixel centre coordinates
    x0, y0 = np.floor(uv.min(0) - 1).astype(int); x1, y1 = np.ceil(uv.max(0) + 1).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0); x1, y1 = min(x1, S-1), min(y1, S-1)
    if x1 < x0 or y1 < y0: continue
    gx, gy = np.meshgrid(np.arange(x0, x1+1), np.arange(y0, y1+1))
    a, b, c = uv
    den = (b[1]-c[1])*(a[0]-c[0]) + (c[0]-b[0])*(a[1]-c[1])
    if abs(den) < 1e-12: continue
    l0 = ((b[1]-c[1])*(gx-c[0]) + (c[0]-b[0])*(gy-c[1])) / den
    l1 = ((c[1]-a[1])*(gx-c[0]) + (a[0]-c[0])*(gy-c[1])) / den
    l2 = 1 - l0 - l1
    # include texels within ~0.7px of the triangle (conservative) but clamp barycentrics
    e = 0.7 / max(np.abs(uv.max(0) - uv.min(0)).max(), 1.0)
    m = (l0 >= -e) & (l1 >= -e) & (l2 >= -e)
    if not m.any(): continue
    L = np.clip(np.stack([l0[m], l1[m], l2[m]], 1), 0, None); L /= L.sum(1, keepdims=True)
    yy, xx = gy[m], gx[m]
    inside = (l0[m] >= 0) & (l1[m] >= 0) & (l2[m] >= 0)
    # exact-inside texels always win; edge texels only fill empty ones
    w = inside | ~cov[yy, xx]
    yy, xx, L = yy[w], xx[w], L[w]
    pos[yy, xx] = L @ V[T[f]]; nn = L @ vn[T[f]]; nrm[yy, xx] = nn / (np.linalg.norm(nn, axis=1, keepdims=True) + 1e-9)
    part[yy, xx] = FP[f]; cov[yy, xx] = True
print('coverage', cov.mean())
# texel-accurate part labels from the high-res label grid (decimated part borders are jagged)
lab = parts.Labeler(W)
cv = np.nonzero(cov)
gl = lab(pos[cv].astype(np.float64) - 0.3*nrm[cv].astype(np.float64)); ml = part[cv]
# texels standing in front of the face surface are bang locks (hair)
fdv = lab.FD[np.clip(np.round((pos[cv][:, 0] - lab.o[0])/lab.h).astype(int), 0, lab.FD.shape[0]-1), np.clip(np.round((pos[cv][:, 2] - lab.o[2])/lab.h).astype(int), 0, lab.FD.shape[1]-1)]
gl = np.where((gl == parts.PART['face']) & (fdv < 50) & (pos[cv][:, 1] < fdv - 0.3) & (pos[cv][:, 2] > 12.5), parts.PART['hair'], gl)
C = [parts.PART[k] for k in ('skin', 'hand', 'sleeve')]
keep = np.isin(ml, C) & ~np.isin(gl, C)
part[cv] = np.where(keep, ml, gl)
X, Y, Z = pos[..., 0], pos[..., 1], pos[..., 2]
NX, NY, NZ = nrm[..., 0], nrm[..., 1], nrm[..., 2]
def hexc(s): return np.array([int(s[i:i+2], 16) for i in (1, 3, 5)], np.float32) / 255
head = np.asarray(Image.open(f'{TEXDIR}/ch0001_co0012_head.png').convert('RGB'), np.float32) / 255
body = np.asarray(Image.open(f'{TEXDIR}/ch0001_co0012_body.png').convert('RGB'), np.float32) / 255
SKIN = np.median(head[100:220, 120:330].reshape(-1, 3), 0)
HAIR = np.median(head[280:560, 560:900].reshape(-1, 3), 0)
VEST = np.median(body[260:600, 260:700].reshape(-1, 3), 0)
print('skin', SKIN*255, 'hair', HAIR*255, 'vest', VEST*255)
SHIRT = hexc('#f6f7fb'); SOCK = hexc('#1e2448'); SHOE = hexc('#3f2a22'); SOLE = hexc('#2a1c17')
RIB = hexc('#f7cf2c'); LASH = hexc('#3b2219'); MOUTH = hexc('#9c3b3b'); BLUSH = hexc('#f59a9a')
BOWR = hexc('#c3263f'); BOWB = hexc('#2b3d8f')
col = np.zeros((S, S, 3), np.float32)
def sm(e0, e1, x): t = np.clip((x - e0)/(e1 - e0), 0, 1); return t*t*(3 - 2*t)
P = part
# hair: soft vertical gradient, darker undersides, an anime "angel ring" highlight
import vox
occv, ov, hv = vox.load(f'{W}/honoka_vox.npz')
blur = ndimage.gaussian_filter(occv.astype(np.float32), 1.2/hv)
q = pos + nrm*1.0
qi = np.clip(np.round((q - ov)/hv).astype(int), 0, np.array(occv.shape) - 1)
cav = blur[qi[..., 0], qi[..., 1], qi[..., 2]]
AO = np.clip(1 - 0.7*(cav - 0.08), 0.8, 1.0)
m = (P == PART['hair'])
g = 0.98 + 0.1*sm(4, 34, Z)
under = 1 - 0.22*sm(0.0, 0.8, -NZ)
thh = np.arctan2(X + 0.5, -(Y - 2.0))
zc = 29.2 + 0.35*np.sin(thh*13) + 0.2*np.sin(thh*29)
band = np.exp(-((Z - zc)/0.8)**2) * sm(-0.3, 0.2, NZ) * (np.abs(thh) < 2.6) * sm(-0.35, 0.1, np.cos(thh*9 + 0.6))
hl = sm(0.45, 0.62, band)
HL = np.minimum(HAIR*1.12 + 0.12, 1)
hc = HAIR[None, None]*(g*under*AO)[..., None]
hc = hc*(1 - 0.55*hl[..., None]) + HL*(0.55*hl[..., None])
col[m] = hc[m]
col[P == PART['ribbon']] = RIB
for k in ('skin', 'hand'): col[P == PART[k]] = SKIN
col[P == PART['sleeve']] = SHIRT
# torso: cream sweater vest, white shirt in the V-neck and collar, red/blue striped bow
m = P == PART['torso']
tc = np.broadcast_to(VEST, (S, S, 3)).copy()
vneck = (Y < -1.5) & (Z > -3.6 + 1.25*np.abs(X))
collar = Z > 1.35
tc[vneck | collar] = SHIRT
bow = (Y < -2.0) & (np.abs(X) < 2.8) & (np.abs(Z - 0.85) < 0.55 + 0.33*np.abs(X))
tails = (Y < -2.0) & (np.abs(X + 0.35*(Z - 0.4)) < 0.75) & (Z < 0.6) & (Z > -2.6)
bw = bow | tails
stripe = (np.mod((X + Z)*1.6, 1.0) < 0.28)
tc[bw] = BOWR; tc[bw & stripe] = BOWB
tc[bw & (np.abs(X) < 0.6) & (np.abs(Z - 0.85) < 0.55)] = BOWR*0.8
hem = (Z < -9.4) & ~bw
tc[hem] *= 0.93
col[m] = tc[m]
# skirt: SIFAS plaid wrapped around the body axis, pleat shading
m = P == PART['skirt']
pl = body[905:1015, 70:226]            # two plaid periods
th = np.arctan2(X, -(Y - 0.5))
u = (th*11.0/(2*np.pi) * 8.0)            # ~8 mm around per tile? arc-length based
u = (th * 10.5) / 7.6                     # arc length (r~10.5mm) / tile width mm
v = (-Z) / 4.2
ui = (np.mod(u, 1.0) * pl.shape[1]).astype(int) % pl.shape[1]; vi = (np.mod(v, 1.0) * pl.shape[0]).astype(int) % pl.shape[0]
sc = pl[vi, ui]
rad = np.stack([X, Y - 0.5], -1); rad /= np.linalg.norm(rad, axis=-1, keepdims=True) + 1e-6
pleat = 0.78 + 0.22*np.clip(NX*rad[..., 0] + NY*rad[..., 1], 0, 1)
inner = np.clip(-NZ - 0.35, 0, 1)/0.65     # underside of the skirt reads dark
skc = sc*pleat[..., None]*(1 - 0.6*inner[..., None])
col[m] = skc[m]
# legs: skin thighs, navy knee socks
m = P == PART['leg']
lc = np.where((Z < -21.8)[..., None], SOCK, SKIN)
col[m] = lc[m]
m = P == PART['shoe']
col[m] = np.where((Z < -31.3)[..., None], SOLE, SHOE)[m]
# face
m = P == PART['face']
fc = np.broadcast_to(SKIN, (S, S, 3)).copy()
iris = head[395:535, 10:118]           # SIFAS iris sprite (first eye)
ih, iw = iris.shape[:2]
EX, EZ, ERX, ERZ = 4.05, 10.0, 2.1, 2.6
for sgn in (-1, 1):
    cx = sgn*EX
    u = (X - cx)/ERX; w_ = (Z - EZ)/ERZ
    r2 = u*u + w_*w_
    eye = r2 <= 1.0
    # iris sprite fills the eye shape
    su = np.clip(((u*0.92*(1 if sgn < 0 else 1)) + 1)/2*(iw-1), 0, iw-1).astype(int)
    sv = np.clip(((-w_*0.92) + 1)/2*(ih-1), 0, ih-1).astype(int)
    ic = iris[sv, su]
    dark = ic.max(-1) < 0.16
    ic = np.where(dark[..., None], hexc('#18223f'), ic)
    fc[eye] = ic[eye]
    # thick upper lash with a little outer flick
    ul = (u*u/1.18**2 + w_*w_/1.12**2 <= 1.0) & ~eye & (w_ > 0.05)
    flick = (sgn*u > 0.75) & (sgn*u < 1.32) & (w_ > 0.15) & (w_ < 0.75 - 0.55*(sgn*u - 0.75))
    fc[ul | flick] = LASH
    lower = (u*u/1.05**2 + w_*w_/1.07**2 <= 1.0) & ~eye & (w_ < -0.55) & (np.abs(u) < 0.6)
    fc[lower] = LASH*1.25
    # blush
    b = ((X - sgn*6.7)/1.6)**2 + ((Z - 7.5)/0.72)**2
    a = np.clip(1 - b, 0, 1)**1.2 * 0.42
    fc = fc*(1 - a[..., None]) + BLUSH*a[..., None]
# skin peeking between the side locks reads as holes: paint it as hair in shadow
fc[((X/9.3)**2 + (np.clip(Z - 9.0, 0, None)/9.0)**2 > 1) & (Z > 8.0)] = HAIR*0.8
fc[(Z > 15.6) & (np.abs(X) < 11)] = HAIR*0.72        # forehead seen between the bang locks: shadowed hair underside
m_hairfinal = P == PART['hair']
# small closed smile
mz = 6.35 + 0.30*(X/1.0)**2
smile = (np.abs(Z - mz) < 0.085 + 0.03*(1 - np.abs(X))) & (np.abs(X) < 1.0)
fc[smile] = MOUTH
col[m] = fc[m]
# gentle top-down ambient so the flat texture reads in unlit previews (game shader adds its own light)
amb = 0.9 + 0.1*np.clip(NZ*0.5 + 0.5, 0, 1)
facem = P == PART['face']
amb = np.where(facem, 1.0, amb*(0.55 + 0.45*AO))
amb = np.where(m_hairfinal, 1.0, amb)
col *= amb[..., None]
# fill gutters with nearest covered texel; reserve a yellow swatch for the separate bow mesh
_, (iy, ix) = ndimage.distance_transform_edt(~cov, return_indices=True)
col = col[iy, ix]
free = ndimage.binary_erosion(~cov, iterations=10)
fy, fx = np.argwhere(free)[len(np.argwhere(free))//2]
yy, xx = np.mgrid[-8:9, -8:9]
col[fy + yy, fx + xx] = RIB
json.dump(dict(u=(fx + 0.5)/S, v=(fy + 0.5)/S, du=6/S), open(f'{W}/bow_uv.json', 'w'))
cov[fy + yy, fx + xx] = True
_, (iy, ix) = ndimage.distance_transform_edt(~cov, return_indices=True)
col = col[iy, ix]
Image.fromarray((np.flipud(np.clip(col, 0, 1))*255).astype(np.uint8)).save(out_png)  # UV v=0 is the bottom row
np.save(f'{W}/texel_part.npy', part)
print('saved', out_png)
