# python -I face_template.py W out.png : paint template for the ChibiBase texture (1024x1024).
# Shows the UV islands (skin = body, light = face quarter) and, in the face quarter (a flat front projection of
# x = XS-12..XS+12 mm, z = 36..60 mm), guide marks for where eyes, nose, mouth and blush sit on the base head.
import sys, json, numpy as np
from PIL import Image, ImageDraw, ImageFont
W, OUT = sys.argv[1], sys.argv[2]; S = 1024
XS = json.load(open(f'{W}/data/base_rig.json'))['XS']
d = np.load(f'{W}/data/dec_base.npz')
im = Image.new('RGB', (S, S), (40, 40, 46)); dr = ImageDraw.Draw(im)
uv = d['Body_uv']; sz = d['Body_sizes']; reg = d['Body_reg']; st = np.concatenate([[0], np.cumsum(sz)[:-1]])
for f, (s, n) in enumerate(zip(st, sz)):
    p = [(float(u*S), float((1 - v)*S)) for u, v in uv[s:s + n]]
    dr.polygon(p, fill=(251, 227, 211) if reg[f] == 0 else (214, 170, 150) if reg[f] == 1 else (150, 120, 110))
ppm = (S//2)/24.0
def F(x, z): return ((x - (XS - 12))*ppm, (60 - z)*ppm)
for xv in np.arange(XS - 12, XS + 12.01, 1.0):
    dr.line([F(xv, 60), F(xv, 36)], fill=(235, 205, 190) if abs(xv - XS) > 0.01 else (200, 120, 120), width=1)
for zv in np.arange(36, 60.01, 1.0):
    dr.line([F(XS - 12, zv), F(XS + 12, zv)], fill=(235, 205, 190), width=1)
G = (60, 110, 200)
def ell(cx, cz, rx, rz, w=2): dr.ellipse([F(cx - rx, cz + rz), F(cx + rx, cz - rz)], outline=G, width=w)
for cx in (XS - 5.6, XS + 5.2): ell(cx, 48.1, 3.2, 3.3)            # eye boxes (Nico: wink at viewer-left, open eye at viewer-right)
dr.line([F(XS - 11, 48.1), F(XS + 11, 48.1)], fill=G, width=1)       # eye line
ell(XS - 0.3, 44.9, 0.7, 0.7)                                         # nose tip (geometry)
ell(XS, 41.6, 2.4, 1.9)                                               # mouth
for cx in (XS - 7.2, XS + 7.3): ell(cx, 44.0, 2.3, 1.0, 1)           # blush
try: fnt = ImageFont.truetype('/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf', 15)
except Exception: fnt = None
dr.text((8, 488), 'FACE (own material slot): front view, 1 square = 1 mm, red = centre line', fill=(250, 235, 225), font=fnt)
for (x, z, t) in [(XS - 5.6, 52.2, 'eye'), (XS + 5.2, 52.2, 'eye'), (XS + 1.0, 45.6, 'nose'), (XS + 2.7, 40.3, 'mouth'), (XS - 8.2, 46.2, 'blush'), (XS + 6.3, 46.2, 'blush')]:
    dr.text(F(x - 1.0, z), t, fill=G, font=fnt)
dr.text((524, 488), 'BODY skin islands (rest of the base)', fill=(230, 230, 230), font=fnt)
im.save(OUT); print('wrote', OUT)
