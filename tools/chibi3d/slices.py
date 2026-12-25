# gridded cross-sections: slices.py vox.npz outprefix axis:value ...
import sys, numpy as np
from PIL import Image, ImageDraw
d = np.load(sys.argv[1]); n = d['shape']; o = d['origin']; h = float(d['h'])
occ = np.unpackbits(d['occ'])[:np.prod(n)].reshape(n).astype(bool)
S = 3; names = 'xyz'
for spec in sys.argv[3:]:
    ax, val = spec.split(':'); a = names.index(ax); val = float(val)
    k = int(round((val - o[a]) / h)); sl = np.take(occ, k, axis=a)
    r = [i for i in range(3) if i != a]
    img = np.where(sl, 220, 40).astype(np.uint8)
    im = Image.fromarray(np.flipud(img.T)).convert('RGB').resize((img.shape[0]*S, img.shape[1]*S), Image.NEAREST)
    dr = ImageDraw.Draw(im); W, H = im.size
    for mm in range(int(o[r[0]])-2, int(o[r[0]]+n[r[0]]*h)+2):
        if mm % 2: continue
        x = (mm - o[r[0]])/h*S; c = (200,120,0) if mm % 10 == 0 else (90,90,140)
        dr.line([(x,0),(x,H)], fill=c)
        if mm % 10 == 0: dr.text((x+2,2), str(mm), fill=(255,255,0))
    for mm in range(int(o[r[1]])-2, int(o[r[1]]+n[r[1]]*h)+2):
        if mm % 2: continue
        y = H - (mm - o[r[1]])/h*S; c = (200,120,0) if mm % 10 == 0 else (90,90,140)
        dr.line([(0,y),(W,y)], fill=c)
        if mm % 10 == 0: dr.text((2,y+2), str(mm), fill=(255,255,0))
    dr.text((10, H-14), f'{ax}={val} ({names[r[0]]} right,{names[r[1]]} up)', fill=(0,255,0))
    im.save(f'{sys.argv[2]}_{ax}{val:g}.png')
