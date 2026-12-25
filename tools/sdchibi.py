"""2D chibi portraits from the official SD art of the arcade game (SIFAC), read from the user's own install.

For every converted model folder Import/<key>/ (made by convert.py, with info.json naming the source
"chNNNN_coNNNN ..." folder) this writes
    previewChibi.png      mouth CLOSED (idle)
    previewChibiTalk.png  mouth OPEN (voice chat); same eyes, only the mouth pixels differ (see face_pair)
on the body of the matching SD costume. The face layer goes BEHIND the body at offset (0, 0): both
layers share one 512x512 canvas (fitting them by the head hole drifts by up to 54 px; do not).

usage: sdchibi.py IMPORT_DIR [SIFAC_DIR]
    SIFAC_DIR defaults to "~/Games/Love Live! School idol festival ~after school ACTIVITY~";
    the game's pac/texture readers come from its SIFAC-Launcher folder.
"""
import glob
import io
import json
import os
import re
import sys

import numpy as np
from PIL import Image, ImageFilter

SIFAC = os.path.expanduser("~/Games/Love Live! School idol festival ~after school ACTIVITY~")
SIZE = 256

# SD costume folders of sd_chr/: 000-004 µ's, 100-106 Aqours. Default = summer school uniform.
DEFAULT_SET = {"muse": "000", "aqours": "100"}
# model costume name (substring, case-insensitive) -> SD costume folder, per group
COSTUME_SETS = {
    "muse": [("uniform (summer)", "000")],
    "aqours": [("uniform (summer)", "100")],
}


def sd_char(ch):
    """SIFAS character number (ch0001 Honoka, ch0101 Chika) -> (sd folder 'c01'/'c11', group) or None."""
    n = int(ch)
    if 1 <= n <= 9:
        return "c%02d" % n, "muse"
    if 101 <= n <= 109:
        return "c%02d" % (n - 90), "aqours"
    return None   # Nijigasaki etc.: not in the arcade game


def load_sd(sifac, cdir):
    """{'faces': [face_01..04 RGBA arrays], 'bodies': {set: RGBA array}} for one character."""
    sys.path.insert(0, os.path.join(sifac, "SIFAC-Launcher"))
    from sifaclauncher import pac, texture  # noqa: E402

    def textures(path):
        with open(path, "rb") as fh:
            arc = pac.Archive(fh.read(), os.path.basename(path))
        out = {}
        for e in arc.entries:
            data = arc.content(e)
            if texture.is_btx(data):
                out[e.key] = np.array(Image.open(io.BytesIO(texture.btx_to_png(data))).convert("RGBA"))
        return out

    faces = textures(os.path.join(sifac, "sd_chr", "common", cdir + ".pac"))
    faces = [faces[k] for k in sorted(faces) if "_face_" in k]
    bodies = {}
    for p in sorted(glob.glob(os.path.join(sifac, "sd_chr", "[0-9]*", cdir + ".pac"))):
        t = textures(p)
        bodies[os.path.basename(os.path.dirname(p))] = next(v for k, v in t.items() if "_body_" in k)
    return {"faces": faces, "bodies": bodies}


# which of the 4 official faces has a CLOSED mouth (1-based); 0 = none: a closed smile is drawn in from DONOR
CLOSED = {"c01": 4, "c02": 1, "c03": 1, "c04": 1, "c05": 4, "c06": 1, "c07": 1, "c08": 0, "c09": 1,
          "c11": 0, "c12": 1, "c13": 1, "c14": 1, "c15": 0, "c16": 0, "c17": 0, "c18": 0, "c19": 0}
# face with the open-mouthed SMILE when face_01 is the closed one (default face_02)
OPEN = {"c16": 4}
# closed smile drawn in for CLOSED == 0: a soft, level official smile of the same group (line only)
DONOR = {"muse": ("c07", 1), "aqours": ("c13", 1)}
SMILE_DROP = 8.5
# characters whose face_01 already has an open-mouthed smile
F1_OPEN = {"c01", "c05", "c08", "c11", "c15", "c17", "c18"}


def _window(f):
    ys, xs = np.nonzero(f[:, :, 3] > 128)
    cx, top, bot = xs.mean(), ys.min(), ys.max()
    yy, xx = np.mgrid[:f.shape[0], :f.shape[1]]
    return (np.abs(xx - cx) < 0.2 * (xs.max() - xs.min())) & (yy > top + 0.76 * (bot - top)) & (yy < bot - 2), cx, bot


def _grow(m, n):
    for _ in range(n):
        g = m.copy()
        g[1:] |= m[:-1]; g[:-1] |= m[1:]; g[:, 1:] |= m[:, :-1]; g[:, :-1] |= m[:, 1:]
        m = g
    return m


def mouth_from(base, src):
    """base with the mouth of src (same character): the whole patch of differing pixels around the mouth,
    blended in softly so no edge shows."""
    win, _, _ = _window(base)
    ys = np.nonzero(base[:, :, 3] > 128)[0]
    low = np.arange(base.shape[0])[:, None] > ys.min() + 0.72 * (ys.max() - ys.min())   # never the eyes
    d = (np.abs(base.astype(int) - src.astype(int)).sum(-1) > 12) & low
    m = d & win
    while True:                                    # everything that differs and is connected to the mouth
        g = _grow(m, 1) & d
        if (g == m).all():
            break
        m = g
    m = _grow(m, 3)
    k = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), float)[:, :, None] / 255.0
    k = np.where(_grow(m, 0)[:, :, None] & (k > 0.98), 1.0, k)
    out = base.astype(float) * (1 - k) + src.astype(float) * k
    out[:, :, 3] = base[:, :, 3]
    return np.round(out).astype(np.uint8)


def _mouth_mask(f):
    win, cx, bot = _window(f)
    inside = ~_grow(f[:, :, 3] < 250, 8)           # keep clear of the face outline
    return win & inside & (f[:, :, :3].min(-1) < 185), cx, bot


def _skin_fill(f, m):
    """f with the masked pixels filled, row by row, from the skin left and right of them."""
    out = f.copy()
    for y in np.unique(np.nonzero(m)[0]):
        row = np.nonzero(m[y])[0]
        x0, x1 = row.min() - 1, row.max() + 1
        t = ((np.arange(x0, x1 + 1) - x0) / float(x1 - x0))[:, None]
        out[y, x0:x1 + 1, :3] = np.round(f[y, x0, :3] * (1 - t) + f[y, x1, :3] * t).astype(np.uint8)
    return out


def drawn_closed(base, opened, donor_closed):
    """base with its mouth painted over with skin and the donor's closed smile put in its place: the donor's
    line is carried over exactly (as its difference from the donor's own skin), centred on the character's
    own open mouth and SMILE_DROP px below that mouth's top edge, where the official closed smiles sit."""
    m, _, _ = _mouth_mask(base)
    out = _skin_fill(base, _grow(m, 3)).astype(float)
    oy, ox = np.nonzero(_mouth_mask(opened)[0])
    dm, _, _ = _mouth_mask(donor_closed)
    dys, dxs = np.nonzero(dm)
    g = _grow(dm, 3)
    delta = donor_closed[:, :, :3].astype(float) - _skin_fill(donor_closed, g)[:, :, :3].astype(float)
    dy = int(round(oy.min() + SMILE_DROP - dys.mean()))
    dx = int(round(ox.mean() - (dxs.min() + dxs.max()) / 2.0))
    ys, xs = np.nonzero(g)
    out[ys + dy, xs + dx, :3] += delta[ys, xs]
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def face_pair(cdir, faces, donors):
    """(mouth closed, mouth open) on the eyes of face_01. donors: {cdir: faces} of the DONOR characters."""
    f1 = faces[0]
    c = CLOSED.get(cdir, 1)
    opened = f1 if cdir in F1_OPEN else mouth_from(f1, faces[OPEN.get(cdir, 2) - 1])
    if c == 0:
        d = DONOR["muse" if cdir < "c10" else "aqours"]
        closed = drawn_closed(f1, opened, donors[d[0]][d[1] - 1])
    else:
        closed = f1 if c == 1 else mouth_from(f1, faces[c - 1])
    return closed, opened


def compose(face, body):
    im = Image.fromarray(face)
    im.alpha_composite(Image.fromarray(body))
    return im


def frame(images):
    """Crop all images to their common alpha box, centre it on a square, scale to SIZE."""
    box = None
    for im in images:
        b = im.getchannel("A").point(lambda a: 255 if a > 8 else 0).getbbox()
        box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3]))
    w, h = box[2] - box[0], box[3] - box[1]
    side = int(max(w, h) * 1.04)
    out = []
    for im in images:
        sq = Image.new("RGBA", (side, side), (0, 0, 0, 0))
        sq.alpha_composite(im.crop(box), ((side - w) // 2, (side - h) // 2))
        out.append(sq.resize((SIZE, SIZE), Image.LANCZOS))
    return out


def pick_set(group, costume, bodies):
    for sub, s in COSTUME_SETS.get(group, []):
        if sub in costume.lower() and s in bodies:
            return s
    return DEFAULT_SET[group]


def main():
    imp = sys.argv[1]
    sifac = sys.argv[2] if len(sys.argv) > 2 else SIFAC
    cache = {}
    for info_p in sorted(glob.glob(os.path.join(imp, "*", "info.json"))):
        d = os.path.dirname(info_p)
        info = json.load(open(info_p, encoding="utf-8"))
        src = info.get("source_dir") or info.get("folder") or ""
        tex = " ".join(s.get("texture", "") for s in info.get("submeshes", []))
        m = re.search(r"ch(\d{4})_co\d{4}", src) or re.search(r"ch(\d{4})_co\d{4}", tex)
        sd = sd_char(m.group(1)) if m else None
        if sd is None:
            print("skip (no SIFAC chibi):", os.path.basename(d))
            continue
        cdir, group = sd
        if cdir not in cache:
            cache[cdir] = load_sd(sifac, cdir)
        art = cache[cdir]
        costume = info.get("costume") or info.get("source", "")
        s = pick_set(group, costume, art["bodies"])
        body = art["bodies"][s]
        for dc, _ in DONOR.values():
            if dc not in cache:
                cache[dc] = load_sd(sifac, dc)
        calm, talk = face_pair(cdir, art["faces"], {dc: cache[dc]["faces"] for dc, _ in DONOR.values()})
        a, b = frame([compose(calm, body), compose(talk, body)])
        a.save(os.path.join(d, "previewChibi.png"))
        b.save(os.path.join(d, "previewChibiTalk.png"))
        print("%s: %s costume set %s" % (os.path.basename(d), cdir, s))


if __name__ == "__main__":
    main()
