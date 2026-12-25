# vox_front.py W labels(comma names) out.png x0 x1 z0 z1 [front|back] : shaded first-hit view of the T-pose label grid with an mm grid
import sys, json, numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
W, labs, out = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
x0, x1, z0, z1 = map(float, sys.argv[4:8]); view = sys.argv[8] if len(sys.argv) > 8 else 'front'
t = np.load(f'{W}/data/tpose_layers.npz'); lab = t['lab']; o = t['origin']; h = float(t['h'])
MAT = json.load(open(f'{W}/data/rig.json'))['MAT']
ids = [MAT[l] for l in labs]
i0, i1 = int((x0-o[0])/h), int((x1-o[0])/h); k0, k1 = int((z0-o[2])/h), int((z1-o[2])/h)
sub = lab[i0:i1, :, k0:k1]; occ = sub > 0
if view == 'back': occ = occ[:, ::-1]; sub = sub[:, ::-1]
first = np.argmax(occ, axis=1); has = occ.any(1)
L = np.take_along_axis(sub, first[:, None, :], 1)[:, 0]
D = first*h; D[~has] = np.nan
Df = ndimage.gaussian_filter(np.nan_to_num(D, nan=np.nanmax(D)), 1.0)
gx, gz = np.gradient(Df, h)
nz_ = 1/np.sqrt(1 + gx**2 + gz**2); sh = 0.15 + 0.85*np.clip(nz_*(0.75 + 0.35*gz*nz_ - 0.2*gx*nz_), 0, 1)**2
img = np.clip(sh, 0, 1)
col = np.stack([img]*3, -1)
inl = np.isin(L, ids) & has
col[~inl] *= np.array([0.55, 0.65, 0.9]); col[~has] = 1
if view == 'back': col = col[::-1]
im = (col.transpose(1, 0, 2)[::-1]*255).astype(np.uint8)
sc = 8; im = Image.fromarray(im).resize((im.shape[1]*sc, im.shape[0]*sc), Image.NEAREST); dr = ImageDraw.Draw(im)
H = im.height; ppm = sc/h
for xv in np.arange(np.ceil(x0), x1, 1):
    X = (xv - x0)*ppm if view != 'back' else (x1 - xv)*ppm
    dr.line([(X, 0), (X, H)], fill=(255, 90, 90) if xv % 5 == 0 else (150, 220, 150), width=1)
    if xv % 5 == 0: dr.text((X + 2, 2), str(int(xv)), fill=(255, 0, 0))
for zv in np.arange(np.ceil(z0), z1, 1):
    Z = H - (zv - z0)*ppm; dr.line([(0, Z), (im.width, Z)], fill=(255, 90, 90) if zv % 5 == 0 else (150, 220, 150), width=1)
    if zv % 5 == 0: dr.text((2, Z + 2), str(int(zv)), fill=(255, 0, 0))
im.save(out)
