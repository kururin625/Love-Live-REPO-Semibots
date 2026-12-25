# swatch_cmp.py W out.png : photo colour vs model render colour per region (median patches), prints and draws a swatch strip
import sys, numpy as np
from PIL import Image, ImageDraw
W = sys.argv[1]
ph = np.asarray(Image.open(f'{W}/data/photo.png').convert('RGB')).astype(int)
H = np.asarray(Image.open(f'{W}/out/r/H_photo.png').convert('RGB')).astype(int)
Fm = np.asarray(Image.open(f'{W}/out/r/F_photo.png').convert('RGB')).astype(int)
# region: (photo x, y, r), (render, x, y, r)
R = [('skin', (372, 226, 5), (H, 350, 455, 6)), ('skin shadow', (462, 262, 3), (H, 300, 572, 3)),
     ('leg skin', (440, 530, 3), (Fm, 395, 645, 3)),
     ('hair', (330, 95, 5), (H, 290, 190, 6)), ('hair dark', (175, 240, 5), (Fm, 90, 330, 3)), ('hair sheen', (378, 70, 3), (H, 330, 80, 4)),
     ('bow', (492, 48, 3), (H, 560, 120, 4)), ('bow fold', (205, 128, 3), (H, 110, 215, 4)),
     ('bow tie red', (412, 334, 2), (Fm, 380, 445, 1)), ('bow tie stripe', (365, 334, 1), (Fm, 333, 432, 1)),
     ('blazer', (335, 375, 5), (Fm, 280, 525, 5)), ('shirt', (400, 395, 5), (Fm, 345, 500, 5)),
     ('skirt lit', (440, 480, 4), (Fm, 300, 585, 4)), ('skirt shadow', (320, 480, 4), (Fm, 404, 624, 2)),
     ('sock', (450, 556, 3), (Fm, 320, 695, 4)), ('iris top', (445, 200, 2), (H, 452, 412, 2)), ('iris low', (447, 214, 2), (H, 455, 462, 2))]
med = lambda a, x, y, r: np.median(a[y - r:y + r + 1, x - r:x + r + 1].reshape(-1, 3), 0).astype(int)
hx = lambda c: '#%02x%02x%02x' % tuple(c)
strip = Image.new('RGB', (len(R)*84, 128), (255, 255, 255)); d = ImageDraw.Draw(strip)
for i, (nm, p, m) in enumerate(R):
    a = med(ph, *p); b = med(m[0], *m[1:])
    if nm == 'bow tie stripe':          # stripes are ~1 px wide in the render: take the yellow pixels of the bow tie box
        box = H[595:665, 300:420].reshape(-1, 3); yl = box[(box[:, 0] > 150) & (box[:, 1] > 100) & (box[:, 2] < 120)]
        b = np.median(yl, 0).astype(int) if len(yl) else b
    de = np.abs(a - b).mean()
    print(f'{nm:15s} photo {hx(a)}  model {hx(b)}  mean|diff| {de:5.1f}')
    x0 = i*84 + 4; d.rectangle([x0, 4, x0 + 76, 44], fill=tuple(a)); d.rectangle([x0, 44, x0 + 76, 84], fill=tuple(b))
    d.text((x0, 88), nm, fill=(0, 0, 0)); d.text((x0, 100), hx(a), fill=(80, 80, 80)); d.text((x0, 112), hx(b), fill=(80, 80, 80))
strip.save(sys.argv[2])
