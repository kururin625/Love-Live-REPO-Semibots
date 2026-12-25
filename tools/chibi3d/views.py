# depth-shaded orthographic views of an occupancy grid with mm grid lines (for picking coordinates)
import sys, numpy as np
from PIL import Image, ImageDraw
d = np.load(sys.argv[1]); n = d['shape']; o = d['origin']; h = float(d['h'])
occ = np.unpackbits(d['occ'])[:np.prod(n)].reshape(n).astype(bool)
out = sys.argv[2]; S = 3
def shade(depth, valid):
    g = np.gradient(depth)
    nx, ny = -g[0], -g[1]; nzz = np.ones_like(depth)*1.0
    l = (nx*0.4 + ny*0.5 + nzz*0.75) / np.sqrt(nx**2+ny**2+nzz**2)
    img = np.clip(60 + 180*l, 0, 255); img[~valid] = 40
    return img
def save(img2d, name, hax, vax, hlo, vlo):
    # img2d indexed [h, v] with v up
    im = Image.fromarray(np.flipud(img2d.T).astype(np.uint8)).convert('RGB').resize((img2d.shape[0]*S, img2d.shape[1]*S), Image.NEAREST)
    dr = ImageDraw.Draw(im); W, H = im.size
    for mm in range(-40, 41, 5):
        x = (mm - hlo)/h*S
        if 0 <= x < W: dr.line([(x,0),(x,H)], fill=(255,0,0) if mm==0 else (200,120,0), width=1); dr.text((x+2,2), str(mm), fill=(255,255,0))
        y = H - (mm - vlo)/h*S
        if 0 <= y < H: dr.line([(0,y),(W,y)], fill=(255,0,0) if mm==0 else (200,120,0), width=1); dr.text((2,y+2), str(mm), fill=(255,255,0))
    im.save(f'{out}_{name}.png')
# front: look along +y, first occupied y index
any_y = occ.any(1); fy = np.argmax(occ, axis=1).astype(float)
save(shade(-fy, any_y), 'front', 'x', 'z', o[0], o[2])
by = np.argmax(occ[:, ::-1, :], axis=1).astype(float)
save(shade(-by[::-1], any_y[::-1]), 'back', 'x', 'z', -o[0]-n[0]*h, o[2])
# side: look along +x from -x (shows profile, front=-y on the left)
fx = np.argmax(occ, axis=0).astype(float); any_x = occ.any(0)
save(shade(-fx, any_x), 'side', 'y', 'z', o[1], o[2])
