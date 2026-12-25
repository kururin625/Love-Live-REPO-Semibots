# sheet.py out.png title "row1title:img,img,..." "row2title:img:label|img:label,..."
import sys
from PIL import Image, ImageDraw, ImageFont
out, title = sys.argv[1], sys.argv[2]; rows = sys.argv[3:]
try: F = ImageFont.truetype('/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf', 22); FT = ImageFont.truetype('/usr/share/fonts/liberation-sans-fonts/LiberationSans-Bold.ttf', 30)
except Exception: F = FT = ImageFont.load_default()
R = []
for r in rows:
    rt, items = r.split('::', 1)
    ims = []
    for it in items.split('|'):
        p, lb = it.split('@') if '@' in it else (it, '')
        ims.append((Image.open(p).convert('RGB'), lb))
    R.append((rt, ims))
H = 70 + sum(max(i.height for i, _ in ims) + 80 for _, ims in R); Wd = max(sum(i.width for i, _ in ims) for _, ims in R)
S = Image.new('RGB', (Wd, H), (236, 237, 242)); d = ImageDraw.Draw(S)
d.text((20, 18), title, fill=(30, 30, 40), font=FT); y = 70
for rt, ims in R:
    d.text((20, y + 6), rt, fill=(60, 60, 90), font=F); y += 40; x = 0
    for im, lb in ims:
        S.paste(im, (x, y)); d.text((x + 12, y + im.height + 4), lb, fill=(40, 40, 50), font=F); x += im.width
    y += max(i.height for i, _ in ims) + 40
S.save(out); print(S.size)
