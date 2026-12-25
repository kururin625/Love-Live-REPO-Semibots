# photo_samples.py photo.png out.png : marks the colour sample patches on the photo and prints their median colours
import sys, json, numpy as np
from PIL import Image, ImageDraw
im = Image.open(sys.argv[1]).convert('RGB'); a = np.asarray(im).astype(int)
P = {  # name: (x, y, r) in photo pixels (763x572 copy of nico_painted_figure.webp)
 'skin_lit': (372, 226, 5), 'skin_lit2': (418, 250, 4), 'skin_shadow': (462, 262, 3), 'hand_lit': (293, 298, 3),
 'blush': (338, 247, 4), 'hair_lit': (330, 95, 5), 'hair_hi': (378, 70, 3), 'hair_dark': (175, 240, 5),
 'bow_lit': (258, 58, 3), 'bow_lit2': (492, 48, 3), 'bow_dark': (205, 128, 3),
 'bowtie_red': (393, 323, 2), 'bowtie_red2': (412, 334, 2), 'bowtie_yel': (365, 334, 1), 'bowtie_navy': (371, 346, 1),
 'blazer_lit': (335, 375, 5), 'blazer_hi': (500, 342, 3), 'shirt_lit': (400, 395, 5), 'shirt_dark': (420, 425, 3),
 'skirt_lit': (440, 480, 4), 'skirt_dark': (320, 480, 4), 'sock': (450, 556, 3), 'iris_top': (445, 200, 2), 'iris_low': (447, 214, 2),
 'mouth': (397, 268, 2), 'leg_skin': (440, 530, 3), 'button': (447, 422, 1), 'cuff': (485, 318, 3)}
dr = ImageDraw.Draw(im); out = {}
for k, (x, y, r) in P.items():
    patch = a[y - r:y + r + 1, x - r:x + r + 1].reshape(-1, 3); c = np.median(patch, 0).astype(int)
    out[k] = '#%02x%02x%02x' % tuple(c); dr.rectangle([x - r, y - r, x + r, y + r], outline=(0, 255, 0)); dr.text((x + r + 2, y - 5), k, fill=(0, 255, 0))
    print(f'{k:12s} {out[k]}  {tuple(c)}')
im.resize((im.width*2, im.height*2)).save(sys.argv[2])
