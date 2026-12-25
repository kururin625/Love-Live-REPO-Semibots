"""Shadow colour maps (<texture>_shade.png) for the toon shader's _ShadowTex.

usage: make_shade.py IMPORT_DIR [IMPORT_DIR ...]      (writes next to every ch*_co*_body/head.png in each dir)
       make_shade.py --one SRC.png DST.png

SIFAS draws its members unlit (the shading is painted into the textures), so the rips come with no shadow
colours. The Uma mod's toon shader (Custom/UmamusumeToon_Clothing) paints a cel shadow with _ShadowTex; with the
main texture there the shadow side was only a dimmer copy of the lit colour and read as grey mud. These maps follow
the Uma mod's own shade textures (measured: ~0.87 R, ~0.78 G, ~0.84 B of the lit colour, saturation up): a warm,
slightly pink anime shade. Near-black pixels (outlines, pupils, painted lines) are left alone.
"""
import glob
import os
import sys

import numpy as np
from PIL import Image

#: per-channel multiply for the shade (Uma shade/main medians: R 0.87, G 0.76-0.81, B 0.76-0.87)
TINT = np.array([0.90, 0.80, 0.84])
#: extra saturation of the shade, as a fraction of the remaining headroom
SAT_BOOST = 0.18


def shade(img):
    a = np.asarray(img.convert("RGBA"), np.float32) / 255.0
    rgb, alpha = a[..., :3], a[..., 3:]
    s = rgb * TINT
    # saturation boost in a cheap linear form: push each channel away from the pixel's mean
    m = s.mean(-1, keepdims=True)
    s = np.clip(m + (s - m) * (1.0 + SAT_BOOST), 0.0, 1.0)
    # leave the very dark painted lines as they are
    dark = (rgb.max(-1, keepdims=True) < 0.12)
    s = np.where(dark, rgb, s)
    out = np.concatenate([s, alpha], -1)
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), "RGBA")


def main(argv):
    if argv[:1] == ["--one"]:
        shade(Image.open(argv[1])).save(argv[2])
        return
    for d in argv:
        for f in sorted(glob.glob(os.path.join(d, "ch*_co*_body.png")) + glob.glob(os.path.join(d, "ch*_co*_head.png"))):
            dst = f[:-4] + "_shade.png"
            if os.path.exists(dst) and os.path.getmtime(dst) >= max(os.path.getmtime(f), os.path.getmtime(__file__)):
                continue
            shade(Image.open(f)).save(dst)
            print(dst)


if __name__ == "__main__":
    main(sys.argv[1:])
