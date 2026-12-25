# uvplot.py dec.npz out.png : draw UV islands coloured per mesh/region
import sys, numpy as np
from PIL import Image, ImageDraw
d = np.load(sys.argv[1]); names = [str(x) for x in d['names']]
S = 1024; im = Image.new('RGB', (S, S), (30, 30, 30)); dr = ImageDraw.Draw(im)
pal = [(230, 180, 160), (120, 200, 120), (100, 100, 220), (220, 220, 80), (200, 100, 200), (80, 200, 200), (240, 120, 60), (160, 160, 160), (250, 250, 250), (120, 60, 30), (60, 60, 60)]
for k, nm in enumerate(names):
    uv = d[f'{nm}_uv']; sz = d[f'{nm}_sizes']; reg = d[f'{nm}_reg']; st = np.concatenate([[0], np.cumsum(sz)[:-1]])
    for f, (s, n) in enumerate(zip(st, sz)):
        p = [(float(u*S), float((1 - v)*S)) for u, v in uv[s:s + n]]
        c = pal[k % len(pal)] if not (nm == 'Body' and reg[f] == 0) else (255, 220, 200)
        dr.polygon(p, fill=c)
im.save(sys.argv[2])
