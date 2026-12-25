"""Chibi form from LL SIF Puchiguru's 3D nesoberi plushes ("sprawl3d" bundles, downloaded by the game from the
Puchiguru Rescue Project server; see ~/.cache/repo-lovelive/puchiguru).

For every roster prefab Import/<key>/ this writes
    plush.json        mesh in Unity space (v, n, uv, one triangle list per material) + material/texture names
    plush_<tex>.png   the textures those materials use (body 512², face atlas 512² = 2x2 expressions)
LLImport.cs builds the prefab's "Smol" from it (static MeshRenderer, no skeleton).

usage: puchi_plush.py IMPORT_DIR [PUCHI_DIR]
"""
import json
import math
import os
import sys

import numpy as np
import UnityPy
from PIL import Image, ImageDraw, ImageFilter
from UnityPy.helpers.MeshHelper import MeshHandler

PUCHI = os.path.expanduser("~/.cache/repo-lovelive/puchiguru")

# Puchiguru member numbers (last two digits of the model id) for µ's (group 1) and Aqours (group 2)
MUSE = {"Honoka": 1, "Kotori": 2, "Umi": 3, "Maki": 4, "Rin": 5, "Hanayo": 6, "Nico": 7, "Nozomi": 8, "Eli": 9}
AQOURS = {"Chika": 1, "You": 2, "Riko": 3, "Hanamaru": 4, "Ruby": 5, "Yoshiko": 6, "Dia": 7, "Kanan": 8, "Mari": 9}
GROUP = {**{n: 1 for n in MUSE}, **{n: 2 for n in AQOURS}}
MEMBER = {**MUSE, **AQOURS}
# Puchiguru outfit set per (group, prefab suffix): only the outfits whose plush is the same costume (matched by eye,
# 2026-12-20, against SIFAS's own costume thumbnails). µ's: 1 Otonokizaka blazer, 2 Bokura wa Ima no Naka de,
# 3 Snow Halation, 4 It's our miraculous time, 5 Bokura no LIVE Kimi to no LIFE, 7 Dancing stars on me!
# (no summer-uniform plush; 6, 9 and the 1100x specials have no SIFAS costume).
# Aqours: 1 Uranohoshi winter, 2 Aozora Jumping Heart, 3 Happy Party Train, 4 Mirai no Bokura wa Shitteru yo,
# 5 WATER BLUE NEW WORLD, 6 Thank you, FRIENDS!!, 9 Brightest Melody.
SET_FOR = {
    (1, "Winter"): 1, (1, "BokuraWaImaNoNakaDe"): 2, (1, "SnowHalation"): 3, (1, "MiraculousTime"): 4,
    (1, "BokuraNoLive"): 5, (1, "DancingStarsOnMe"): 7,
    (2, "Winter"): 1, (2, "AozoraJumpingHeart"): 2, (2, "HappyPartyTrain"): 3, (2, "MiraiNoBokura"): 4,
    (2, "WaterBlueNewWorld"): 5, (2, "ThankYouFriends"): 6, (2, "BrightestMelody"): 9,
}


def split_key(key):
    """prefab key -> (girl, suffix) or (None, None)"""
    for name in sorted(MEMBER, key=len, reverse=True):
        if key.startswith(name) and (GROUP[name], key[len(name):]) in SET_FOR:
            return name, key[len(name):]
    return None, None


def model_id(key):
    name, suffix = split_key(key)
    if not name:
        return None
    g = GROUP[name]
    return "%d%04d%d%02d" % (g, SET_FOR[(g, suffix)], g, MEMBER[name])


# FACES (user, 2026-12-20): the plush face is the game's own art. Default = both eyes open + closed-mouth smile; the
# expressions and voice-chat talking switch between faces of the same art. Few of the girl's Puchiguru faces are
# exactly what is needed, so each cell is COMBINED from two of her faces: eyes (everything but the mouth) from one,
# mouth from another. Any outfit set can be the source: the base face art is the same in every set.
# Source = "SSSSqQ": outfit set SSSS (0001 = sprawl3d1 0001 1 MM; 1003 = the 1100 3 specials), quadrant Q (TL TR BL BR).
#   eyes: open, lines (closed, calm), arcs (^ ^), xx (> <), wink      mouths: smile (closed), open, o
FACE_SRC = {
    "Honoka": dict(open="0001q0", lines="0001q2", arcs="0002q1", xx="0001q3", wink="0001q1", smile="0007q0", openm="0001q0", o="0009q0"),
    "Kotori": dict(open="0001q0", lines="0001q2", arcs="0003q1", xx="0001q3", wink="0001q1", smile="0004q0", openm="0001q0", o="0006q3"),
    "Umi":    dict(open="0001q0", lines="0001q2", arcs="0001q1", xx="0004q3", wink="0003q0", smile="0001q0", openm="0002q1", o="0003q3"),
    "Maki":   dict(open="0002q0", lines="0001q2", arcs="0002q3", xx="0001q3", wink="0001q0", smile="0002q0", openm="0001q1", o="0007q0"),
    "Rin":    dict(open="0003q0", lines="0001q2", arcs="0002q3", xx="0001q1", wink="0002q1", smile="0003q0", openm="0004q0", o="0005q3"),
    "Hanayo": dict(open="0001q0", lines="0001q2", arcs="0007q1", xx="0001q3", wink="0001q1", smile="0003q0", openm="0001q0", o="0007q3"),
    "Nico":   dict(open="0001q0", lines="0001q2", arcs="0006q3", xx="0001q3", wink="0001q1", smile="0009q1", openm="0001q0", o="0002q3"),
    "Nozomi": dict(open="0001q0", lines="0001q2", arcs="0005q3", xx="0006q3", wink="0001q1", smile="0001q0", openm="0002q1", o="0004q3"),
    "Eli":    dict(open="0001q0", lines="0001q2", arcs="0003q1", xx="0001q3", wink="0001q1", smile="0002q3", openm="0001q0", o="1007q3"),
    # Aqours (picked from sheets of all their Puchiguru faces, 2026-12-20)
    "Chika":    dict(open="0001q0", lines="0001q2", arcs="0002q1", xx="0001q3", wink="0001q1", smile="0002q0", openm="0001q0", o="0006q3"),
    "You":      dict(open="0001q0", lines="0001q2", arcs="0003q1", xx="0001q3", wink="0001q1", smile="0001q0", openm="0003q0", o="0002q3"),
    "Riko":     dict(open="0001q0", lines="0001q2", arcs="0001q1", xx="0001q3", wink="0002q1", smile="0001q0", openm="0005q0", o="1002q3"),
    "Hanamaru": dict(open="0005q0", lines="0001q2", arcs="0005q1", xx="0001q3", wink="0004q0", smile="0005q0", openm="0008q0", o="0008q3"),
    "Ruby":     dict(open="0001q0", lines="0001q2", arcs="0003q1", xx="0001q3", wink="0001q1", smile="0001q1", openm="0001q0", o="0003q3"),
    "Yoshiko":  dict(open="0001q0", lines="0001q2", arcs="0004q1", xx="0001q3", wink="0001q1", smile="0001q1", openm="0006q3", o="0008q0"),
    "Dia":      dict(open="0001q0", lines="0001q2", arcs="0005q1", xx="0001q3", wink="0001q1", smile="0001q0", openm="0003q3", o="0008q3"),
    "Kanan":    dict(open="0001q0", lines="0001q2", arcs="0001q1", xx="0001q3", wink="0003q1", smile="0005q1", openm="0006q0", o="0006q3"),
    "Mari":     dict(open="0001q0", lines="0001q2", arcs="0005q1", xx="0001q3", wink="0003q1", smile="0001q0", openm="0003q0", o="0004q3"),
}
# atlas: 4 columns x 8 rows of 256 px cells (1024 x 2048), row-major from the top left. Pairs (closed mouth, open
# mouth) for talking. A face with open eyes has a BLINK pair right after it: the same face with only the eye pixels
# swapped for her closed eyes, so a blink never changes the brows, fringe or mouth (user, 2026-12-20).
# The plugin (PlushRig) picks cells by index; keep this order in step with it.
BLINK = "blink"
SWIRL = "swirl"   # knocked out: her > < face with the eye strokes erased and spirals drawn in (user, 2026-12-20)
CELLS = [
    ("open", "smile"), ("open", "openm"), (BLINK, 0), (BLINK, 1),                    # 0 neutral 1 talk 2-3 blink
    ("arcs", "smile"), ("arcs", "openm"), ("xx", "smile"), ("xx", "openm"),          # 4 happy 6 ecstatic/angry
    ("open", "o"), ("open", "openm"), (BLINK, 8), (BLINK, 9),                        # 8 surprised 10-11 blink
    ("wink", "smile"), ("wink", "openm"), (BLINK, 12), (BLINK, 13),                  # 12 wink (smug) 14-15 blink
    ("lines", "smile"), ("lines", "openm"),                                           # 16 sad (calm closed eyes)
    (SWIRL, "o"), (SWIRL, "o"),                                                       # 18 knocked out (dead head)
]
COLS, ROWS, CELL = 4, 8, 256
CELLS += [("open", "smile")] * (COLS * ROWS - len(CELLS))   # spare: neutral (also what a seam would bleed into)
GRID = COLS


def quad(img, q):
    w = img.width // 2
    x, y = (q % 2) * w, (q // 2) * w
    return img.crop((x, y, x + w, y + w))


def face_src(puchi, idx, name, src, cache={}):
    k = (name, src)
    if k not in cache:
        s, q = src.split("q")
        g = GROUP[name]
        mid = "sprawl3d%d%s%d%02d" % (g, s, g, MEMBER[name])
        t = [x.split()[0] for x in idx[mid]["textures"] if x.startswith("TextureFace%d" % g)][0]
        img = Image.open(os.path.join(puchi, "models", mid, t + ".png")).convert("RGBA")
        cache[k] = quad(img, int(q)).resize((CELL, CELL), Image.LANCZOS)
    return cache[k]


def combine(eyes, mouth):
    """eyes face with the mouth of the other one (mouth zone only: below the eyes, inside the cheeks)"""
    a = np.asarray(eyes, dtype=np.int32)[..., :3]
    b = np.asarray(mouth, dtype=np.int32)[..., :3]
    w = a.shape[0]
    y0, y1, x0, x1 = int(w * 0.54), int(w * 0.80), int(w * 0.36), int(w * 0.64)
    diff = np.abs(a - b).sum(-1)
    zone = np.zeros_like(diff, dtype=bool)
    zone[y0:y1, x0:x1] = True
    ys, xs = np.nonzero((diff > 60) & zone)
    if not len(ys):
        return eyes.copy()
    m = 4
    by0, by1, bx0, bx1 = ys.min() - m, ys.max() + m, xs.min() - m, xs.max() + m
    mask = Image.new("L", eyes.size, 0)
    mask.paste(255, (bx0, by0, bx1 + 1, by1 + 1))
    mask = mask.filter(ImageFilter.GaussianBlur(2))
    return Image.composite(mouth, eyes, mask)


def close_eyes(face, closed):
    """face with only its eye pixels taken from `closed` (her calm closed-eyes face): inside the two eye boxes, just
    the pixels that differ (the open eye and its lashes), grown a little and feathered; brows, fringe, cheeks and
    mouth stay the face's own"""
    a = np.asarray(face, dtype=np.int32)[..., :3]
    b = np.asarray(closed, dtype=np.int32)[..., :3]
    w = a.shape[0]
    zone = np.zeros(a.shape[:2], dtype=bool)
    y0, y1 = int(w * 0.31), int(w * 0.60)
    zone[y0:y1, int(w * 0.08):int(w * 0.47)] = True
    zone[y0:y1, int(w * 0.53):int(w * 0.92)] = True
    diff = (np.abs(a - b).sum(-1) > 45) & zone
    mask = Image.fromarray((diff * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(1.5))
    zm = Image.fromarray((zone * 255).astype(np.uint8))
    mask = Image.fromarray(np.minimum(np.asarray(mask), np.asarray(zm)))
    return Image.composite(closed, face, mask)


def eye_circles(open_face):
    """centre and radius of the two white eyes of her open-eyes face"""
    a = np.asarray(open_face.convert("RGB"), dtype=int)
    w = a.shape[0]
    out = []
    for x0, x1 in ((0.08, 0.47), (0.53, 0.92)):
        sub = a[int(w * .31):int(w * .62), int(w * x0):int(w * x1)]
        ys, xs = np.nonzero(sub.min(-1) > 225)
        out.append((xs.mean() + int(w * x0), ys.mean() + int(w * .31), max(np.ptp(xs), np.ptp(ys)) / 2 + 3))
    return out


def swirl_face(xx_face, open_face, mouth_face):
    """knocked-out face: her > < eyes face with her `o` mouth, the eye strokes erased (thin dark lines found by a grey
    closing, then filled smoothly from the skin around them; brows, blush and hair are left alone) and a spiral
    drawn over each eye in her own eye-line colour, the two spinning toward the nose"""
    base = combine(xx_face, mouth_face).convert("RGBA")
    a = np.asarray(base, dtype=int).copy()
    w = a.shape[0]
    rgb = a[..., :3]
    skin = np.median(rgb[int(w * .62):int(w * .68), int(w * .30):int(w * .40)].reshape(-1, 3), 0)
    xa = np.asarray(xx_face.convert("RGB"), dtype=int)
    z = xa[int(w * .33):int(w * .58), int(w * .1):int(w * .9)].reshape(-1, 3)
    col = tuple(int(v) for v in np.median(z[np.abs(z - skin).sum(-1) > 150], 0))
    eyes = eye_circles(open_face)
    r0 = min(min(r for _, _, r in eyes), w * 0.085)
    eyes = [(cx, cy, r0) for cx, cy, _ in eyes]
    yy, xx = np.mgrid[0:w, 0:w]
    zone = np.zeros((w, w), bool)
    for cx, cy, r in eyes:
        zone |= ((xx - cx) / (r + 16)) ** 2 + ((yy - cy) / (r * 0.62 + 5)) ** 2 < 1
    lum = (rgb * [0.3, 0.59, 0.11]).sum(-1)
    L = Image.fromarray(np.clip(lum, 0, 255).astype(np.uint8))
    clo = np.asarray(L.filter(ImageFilter.MaxFilter(13)).filter(ImageFilter.MinFilter(13)), dtype=float)
    line = ((clo - lum) > 10) | (np.abs(rgb - np.array(col)).sum(-1) < 170)
    msk = np.asarray(Image.fromarray(((line & zone) * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5))) > 0
    msk &= zone
    f = rgb.astype(float)
    for y in range(w):
        row = np.nonzero(msk[y])[0]
        if not len(row):
            continue
        for run in np.split(row, np.nonzero(np.diff(row) > 1)[0] + 1):
            l, rr = run[0] - 1, run[-1] + 1
            t = ((np.arange(l, rr + 1) - l) / float(rr - l))[:, None]
            f[y, l:rr + 1] = f[y, l] * (1 - t) + f[y, rr] * t
    ys, xs = np.nonzero(msk)
    for _ in range(600):
        f[ys, xs] = (f[ys - 1, xs] + f[ys + 1, xs] + f[ys, xs - 1] + f[ys, xs + 1]) / 4
    a[..., :3] = np.round(f)
    img = Image.fromarray(a.astype(np.uint8), "RGBA")
    S = 4
    big = Image.new("RGBA", (w * S, w * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    for k, (cx, cy, r) in enumerate(eyes):
        R, sgn, n = r * 0.95 * S, (-1 if k == 0 else 1), 900
        for i in range(n):
            t = i / (n - 1)
            th = t * 2.6 * 2 * math.pi + math.pi * 0.35
            rr = R * (0.06 + 0.94 * t)
            x, y = cx * S + sgn * rr * math.cos(th), cy * S + rr * math.sin(th)
            wid = S * (0.55 + 1.0 * min(1.0, t * 1.5))   # tapered: thin at the centre like a pen stroke
            d.ellipse((x - wid, y - wid, x + wid, y + wid), fill=col + (255,))
    img.alpha_composite(big.resize((w, w), Image.LANCZOS))
    return img


def build_face_atlas(puchi, idx, name, out_path):
    src = FACE_SRC[name]
    atlas = Image.new("RGBA", (COLS * CELL, ROWS * CELL))
    cells = []
    for i, (e, mo) in enumerate(CELLS):
        if e == BLINK:
            base_e, base_m = CELLS[mo]
            closed = combine(face_src(puchi, idx, name, src["lines"]), face_src(puchi, idx, name, src[base_m]))
            cell = close_eyes(cells[mo], closed)
        elif e == SWIRL:
            cell = swirl_face(face_src(puchi, idx, name, src["xx"]), face_src(puchi, idx, name, src["open"]),
                              face_src(puchi, idx, name, src[mo]))
        else:
            cell = combine(face_src(puchi, idx, name, src[e]), face_src(puchi, idx, name, src[mo]))
        cells.append(cell)
        atlas.paste(cell, ((i % COLS) * CELL, (i // COLS) * CELL))
    atlas.save(out_path)


def remap_face_uv(data):
    """face UVs pointed at the top-left quadrant of the 2x2 game atlas (u wrapped by -1); point them at cell 0"""
    face = set(i for m in data["materials"] if m["kind"] == "face" for i in m["tris"])
    uv = data["uv"]
    for i in face:
        u, v = uv[2 * i], uv[2 * i + 1]
        ul = (u - np.floor(u)) * 2.0          # 0..1 inside the quadrant
        vl = (v - 0.5) * 2.0
        uv[2 * i] = ul / COLS
        uv[2 * i + 1] = 1.0 - 1.0 / ROWS + vl / ROWS


# ------------------------------------------------------------------ rig (the plush has no skeleton in the game)
# All µ's set-1 plushes share one body: a torso piece with both arms (350 verts), two separate hand pieces, the legs
# (one piece, two straight tubes backwards) and the skirt; head, hair and bows are the other pieces. Unity space:
# +Z = where the face looks, +X = her right. Each vertex gets up to two bones.
# Bone names carry PL_ so they never clash with the idol's own (her "Body", "Head", "Spine" ...): a humanoid avatar
# binds bones by name under the model root.
# Joints that bend (user, 2026-12-20): shoulders, elbows, hips, knees only. HandR/L and FootR/L carry no weights (the
# hand piece rides the forearm, the foot end the shin): they are end markers (they give the forearm and shin their direction).
BONES = [  # name, parent, pivot; humanoid-complete (Hips Spine Head, arms Upper/Lower/Hand, legs Upper/Lower/Foot)
    ("PL_Root", -1, (0.0, 0.0, 0.0)),
    ("PL_Body", 0, (0.0, 0.35, -0.5)),          # 1 hips (skirt)
    ("PL_Spine", 1, (0.0, 0.35, -0.1)),         # 2 torso
    ("PL_Head", 2, (0.0, 0.5, 0.15)),           # 3
    ("PL_ArmR", 2, (0.55, 0.3, 0.4)),           # 4 shoulder
    ("PL_ForearmR", 4, (0.78, 0.25, 0.72)),     # 5 elbow
    ("PL_HandR", 5, (0.95, 0.2, 0.98)),         # 6 wrist
    ("PL_ArmL", 2, (-0.55, 0.3, 0.4)),          # 7
    ("PL_ForearmL", 7, (-0.78, 0.25, 0.72)),    # 8
    ("PL_HandL", 8, (-0.95, 0.2, 0.98)),        # 9
    ("PL_LegR", 1, (0.22, 0.32, -0.9)),         # 10 hip joint
    ("PL_ShinR", 10, (0.22, 0.27, -1.42)),      # 11 knee
    ("PL_FootR", 11, (0.22, 0.19, -1.78)),      # 12 ankle
    ("PL_LegL", 1, (-0.22, 0.32, -0.9)),        # 13
    ("PL_ShinL", 13, (-0.22, 0.27, -1.42)),     # 14
    ("PL_FootL", 14, (-0.22, 0.19, -1.78)),     # 15
]
BODY, SPINE, HEAD = 1, 2, 3
ARM = {1: (4, 5, 6), 0: (7, 8, 9)}           # side (1 = +X = right) -> upper, lower, hand
LEG = {1: (10, 11, 12), 0: (13, 14, 15)}


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def islands(v, materials):
    n = len(v)
    key, rep = {}, np.zeros(n, int)
    for i, p in enumerate(np.round(v, 4)):
        rep[i] = key.setdefault(tuple(p), i)
    par = list(range(n))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for m in materials:
        t = np.array(m["tris"]).reshape(-1, 3)
        for a, b, c in t:
            for x, y in ((a, b), (b, c)):
                ra, rb = f(rep[x]), f(rep[y])
                if ra != rb:
                    par[ra] = rb
    return np.array([f(rep[i]) for i in range(n)])


def chain(x, stages):
    """x = position along a limb; stages = [(x0, x1, boneA, boneB), ...] in order: before x0 boneA, between x0 and x1
    a blend boneA->boneB, after x1 boneB (then the next stage). Returns (b0, b1, w1) arrays (2 influences)."""
    b0 = np.full(len(x), stages[0][2]); b1 = b0.copy(); w1 = np.zeros(len(x))
    for x0, x1, A, B in stages:
        w = smooth(x0, x1, x)
        past = w >= 1.0
        mid = (w > 0) & ~past
        b0[past] = B; b1[past] = B; w1[past] = 0
        b0[mid] = A; b1[mid] = B; w1[mid] = w[mid]
    return b0, b1, w1


def rig(data):
    v = np.array(data["v"]).reshape(-1, 3)
    roots = islands(v, data["materials"])
    b0 = np.full(len(v), HEAD); b1 = np.full(len(v), HEAD); w1 = np.zeros(len(v))
    kinds = {}
    sh = np.array(BONES[4][2]); wr = np.array(BONES[6][2])
    for r in set(roots):
        sel = np.nonzero(roots == r)[0]
        p = v[sel]
        side = (p[:, 0] >= 0).astype(int)
        if len(p) < 80 and p[:, 1].max() < 0.45 and p[:, 2].min() > 0.7:                 # hand piece
            b0[sel] = b1[sel] = [ARM[s][1] for s in side]; kinds["hand"] = kinds.get("hand", 0) + 1   # hand rides the forearm
        elif np.ptp(p[:, 0]) > 2.4 and p[:, 1].max() < 0.9:                               # torso + arms
            # along the arm: shoulder (Spine->Upper by |x|), elbow (Upper->Lower) at the middle, wrist
            q = np.abs(p) * [1, 1, 1]; q[:, 1:] = p[:, 1:]
            t = ((q - sh) @ (wr - sh)) / np.dot(wr - sh, wr - sh)                          # 0 shoulder .. 1 wrist
            arm = p[:, 2] > 0.1
            for s in (0, 1):
                m = side == s
                u, l, h = ARM[s]
                cb0, cb1, cw = chain(np.where(arm, np.abs(p[:, 0]), 0.0)[m], [(0.48, 0.62, SPINE, u)])
                eb0, eb1, ew = chain(t[m], [(0.45, 0.65, u, l)])
                upper = (cb0 == u) & (cb1 == u)                                             # past the shoulder blend
                fb0 = np.where(upper, eb0, cb0); fb1 = np.where(upper, eb1, cb1); fw = np.where(upper, ew, cw)
                b0[sel[m]] = fb0; b1[sel[m]] = fb1; w1[sel[m]] = fw
            kinds["torso"] = 1
        elif p[:, 2].max() < -0.4 and p[:, 2].min() < -1.5:                               # legs (maybe with skirt)
            for s in (0, 1):
                m = side == s
                u, l, f = LEG[s]
                lb0, lb1, lw = chain(-p[m, 2], [(0.8, 1.0, BODY, u), (1.32, 1.52, u, l)])
                outside = np.abs(p[m, 0]) >= 0.55                                           # wide skirt: stays
                lb0[outside] = BODY; lb1[outside] = BODY; lw[outside] = 0
                b0[sel[m]] = lb0; b1[sel[m]] = lb1; w1[sel[m]] = lw
            kinds["legs"] = 1
        elif p[:, 2].max() < -0.4:                                                        # skirt
            b0[sel] = b1[sel] = BODY
        elif p[:, 1].max() < 0.3 and np.abs(p.mean(0)[0]) < 0.4:                          # collar under the head
            b0[sel] = b1[sel] = SPINE
        else:                                                                             # head, hair, bows
            b0[sel] = b1[sel] = HEAD
    data["bones"] = [{"name": nm, "parent": pa, "pos": list(pos)} for nm, pa, pos in BONES]
    data["bi"] = [int(x) for pair in zip(b0, b1) for x in pair]
    data["bw"] = [float(x) for pair in zip(1 - w1, w1) for x in pair]
    return kinds


def smooth_weights(data, iters=2, keep=0.5, pinned=None):
    """Neighbouring vertices of one piece of cloth (sleeve cuffs, frills, skirt edges) often got their weights
    from different bones (nearest-vertex transfer from the base body), so the piece split into thin blades when a
    limb moved (seen in game 2026-12-22: Snow Halation cuffs, Brightest Melody skirt edge). A few rounds of
    averaging each vertex's weights with its mesh neighbours (vertices sharing a position count as one) turn those
    jagged borders into short gradients. Then the two strongest bones are kept, as the skinning allows.
    `pinned` vertices keep their weights (they still pass them on to their neighbours)."""
    v = np.array(data["v"]).reshape(-1, 3)
    bi = np.array(data["bi"]).reshape(-1, 2)
    bw = np.array(data["bw"]).reshape(-1, 2)
    n, nb = len(v), len(BONES)
    W = np.zeros((n, nb))
    for k in range(2):
        np.add.at(W, (np.arange(n), bi[:, k]), bw[:, k])
    key = {}
    rep = np.array([key.setdefault(tuple(p), i) for i, p in enumerate(np.round(v, 4))])
    reps = np.unique(rep)
    idx = {r: j for j, r in enumerate(reps)}
    m = len(reps)
    edges = set()
    for mat in data["materials"]:
        t = np.array(mat["tris"]).reshape(-1, 3)
        for a, b, c in rep[t]:
            for x, y in ((a, b), (b, c), (c, a)):
                if x != y:
                    edges.add((idx[x], idx[y])); edges.add((idx[y], idx[x]))
    e = np.array(sorted(edges))
    Wr = np.zeros((m, nb))
    for r, j in idx.items():
        Wr[j] = W[r]
    deg = np.bincount(e[:, 0], minlength=m).astype(float)
    pin = np.zeros(m, bool)
    if pinned is not None and len(pinned):
        pin[[idx[r] for r in rep[np.asarray(pinned)]]] = True
    W0 = Wr[pin].copy()
    for _ in range(iters):
        acc = np.zeros_like(Wr)
        np.add.at(acc, e[:, 0], Wr[e[:, 1]])
        has = deg > 0
        Wr[has] = keep * Wr[has] + (1 - keep) * acc[has] / deg[has, None]
        Wr[pin] = W0
    W = Wr[np.array([idx[r] for r in rep])]
    top = np.argsort(-W, axis=1)[:, :2]
    tw = np.take_along_axis(W, top, 1)
    tw = tw / np.maximum(tw.sum(1, keepdims=True), 1e-9)
    one = tw[:, 1] < 0.02
    tw[one, 0] = 1.0; tw[one, 1] = 0.0; top[one, 1] = top[one, 0]
    data["bi"] = [int(x) for x in top.reshape(-1)]
    data["bw"] = [float(x) for x in tw.reshape(-1)]


def seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1), t


# limb lines (shoulder-elbow-wrist / hip-knee-ankle, extended past the end marker: paws and feet reach beyond it):
# (upper bone, lower bone, the non-limb bone a stripped piece falls back to, near, far) in plush units
LIMB_LINES = {(k, s): (u, l, SPINE if k == "arm" else BODY, near, far)
              for k, table, near, far in (("arm", ARM, 0.22, 0.30), ("leg", LEG, 0.36, 0.45))
              for s, (u, l, _e) in table.items()}


def limb_line(kind, side):
    u, l, e = (ARM if kind == "arm" else LEG)[side]
    a, b, c = (np.array(BONES[i][2]) for i in (u, l, e))
    return a, b, c, c + (c - b) * 0.6


def limb_owns_tube(data, radius=0.26):
    """Vertices inside an arm or leg tube (closer than `radius` to the shoulder-elbow-wrist / hip-knee-ankle
    line) that still carry Head weight (nearest-vertex transfer reached the head mesh, which hangs over the paws)
    give that share to the limb bone they sit on: the Brightest Melody wrist cuffs were half on the head and
    tore into rings when the paw moved. Run before smooth_weights."""
    v = np.array(data["v"]).reshape(-1, 3)
    bi = np.array(data["bi"]).reshape(-1, 2)
    bw = np.array(data["bw"]).reshape(-1, 2)
    moved = 0
    for kind, table in (("arm", ARM), ("leg", LEG)):
        for side, (u, l, e) in table.items():
            a, b, c, x = limb_line(kind, side)
            d1, _ = seg_dist(v, a, b); d2, _ = seg_dist(v, b, c); d3, _ = seg_dist(v, c, x)
            inside = np.minimum(np.minimum(d1, d2), d3) < radius
            bone = np.where(d1 <= np.minimum(d2, d3), u, l)
            for k in range(2):
                m = inside & (bi[:, k] == HEAD) & (bw[:, k] > 0)
                bi[m, k] = bone[m]
                moved += int(m.sum())
    same = bi[:, 0] == bi[:, 1]
    bw[same, 0] = bw[same].sum(1); bw[same, 1] = 0.0
    data["bi"] = [int(x) for x in bi.reshape(-1)]
    data["bw"] = [float(x) for x in bw.reshape(-1)]
    return moved


def _set_rigid(bi, bw, sel, bone):
    bi[sel] = bone; bw[sel, 0] = 1.0; bw[sel, 1] = 0.0


def _limb_to(bi, bw, sel, is_limb, bone):
    """the limb influences of `sel` go to `bone` (other influences stay), duplicates merged"""
    for k in range(2):
        m = is_limb[sel, k]
        bi[sel[m], k] = bone
    same = bi[sel, 0] == bi[sel, 1]
    bw[sel[same], 0] = bw[sel[same]].sum(1); bw[sel[same], 1] = 0.0


def strip_paws_from_body(data):
    """In nesoberis whose arms are separate mesh pieces, the hair/body piece still carried forearm and paw weight
    where hair hangs in front of the paws (nearest-vertex transfer; user 2026-12-22: Honoka Bokura no LIVE's hair
    squirmed with her hand). There the forearm/hand weight goes to the vertex's other bone, or the head.
    Upper-arm weight (the shoulder seam) stays. Run before smooth_weights, which would spread it further."""
    v = np.array(data["v"]).reshape(-1, 3)
    bi = np.array(data["bi"]).reshape(-1, 2)
    bw = np.array(data["bw"]).reshape(-1, 2)
    limb_bones = {b for t in (ARM, LEG) for s in t.values() for b in s}
    paw = {s: {ARM[s][1], ARM[s][2]} for s in ARM}
    is_limb = np.isin(bi, list(limb_bones))
    limbw = (bw * is_limb).sum(1)
    roots = islands(v, data["materials"])
    sizes = {r: int(np.sum(roots == r)) for r in set(roots)}
    arm_piece = {0: False, 1: False}
    for r, n in sizes.items():
        sel = roots == r
        if n >= 30 and limbw[sel].mean() >= 0.85:
            for s in (0, 1):
                if (np.isin(bi[sel], list(paw[s])) * bw[sel]).sum(1).mean() > 0.4:
                    arm_piece[s] = True
    moved = 0
    for r, n in sizes.items():
        sel = np.nonzero(roots == r)[0]
        if n < 300 or limbw[sel].mean() > 0.3:
            continue
        for s in (0, 1):
            if not arm_piece[s]:
                continue
            for k in range(2):
                m = np.isin(bi[sel, k], list(paw[s])) & (bw[sel, k] > 0)
                if not m.any():
                    continue
                idx = sel[m]
                other = bi[idx, 1 - k]
                ok = ~np.isin(other, list(limb_bones)) & (bw[idx, 1 - k] > 0)
                bi[idx, k] = np.where(ok, other, HEAD)
                moved += int(m.sum())
    same = bi[:, 0] == bi[:, 1]
    bw[same, 0] = bw[same].sum(1); bw[same, 1] = 0.0
    data["bi"] = [int(x) for x in bi.reshape(-1)]
    data["bw"] = [float(x) for x in bw.reshape(-1)]
    return moved


def separate_pieces(data):
    """Loose pieces (tails, back ribbons, hair ornaments, wristbands, pompoms, leg ornaments) move with ONE thing:
    rig()'s piece rules and transfer_rig()'s nearest-vertex weights left some of them half on a limb and half on the
    head or body, so they were dragged or stretched when she squirms (user 2026-12-22: Nico DSOM's tail moved with
    her left leg; Hanayo Snow Halation's paw pompoms stretched with her head).
    For every mesh island except the body piece, the legs piece and skirts (wide, both sides), with some but not
    all weight on arm/leg bones: it follows the surface it touches (the vertices of other pieces closest to it,
    by their main bone): touching a paw/sleeve -> rigid on that limb bone (if small); touching hair/head/body ->
    its limb weights go to that bone. Big mixed pieces (sleeves that bend at the elbow) are left alone.
    Returns a list of what changed."""
    v = np.array(data["v"]).reshape(-1, 3)
    bi = np.array(data["bi"]).reshape(-1, 2)
    bw = np.array(data["bw"]).reshape(-1, 2)
    limb_bones = {b for t in (ARM, LEG) for s in t.values() for b in s}
    is_limb = np.isin(bi, list(limb_bones))
    limbw = (bw * is_limb).sum(1)
    main = np.where(bw[:, 0] >= bw[:, 1], bi[:, 0], bi[:, 1])
    roots = islands(v, data["materials"])
    sizes = {r: int(np.sum(roots == r)) for r in set(roots)}
    biggest = max(sizes, key=sizes.get)
    changes = []
    for r in sorted(sizes, key=sizes.get):
        if r == biggest:
            continue
        sel = np.nonzero(roots == r)[0]
        share = limbw[sel].mean()
        if share <= 0.0 or share >= 0.999 or len(sel) < 4:
            continue
        p = v[sel]
        lo, hi = p.min(0), p.max(0)
        if lo[0] < -0.12 and hi[0] > 0.12 and abs(lo[0] + hi[0]) < 0.25 and hi[0] - lo[0] > 0.5:
            continue                                   # legs piece / skirt: spans both sides, meant to follow the legs
        diag = float(np.linalg.norm(hi - lo))
        if diag >= 0.6 and share >= 0.5:
            continue                                   # a sleeve or leg piece: bends at its joint
        c = p.mean(0)
        # centred on an arm/leg line (wristbands, leg ornaments): that limb, whatever hangs over it (You AJH's
        # wristband lies under her face: the contact count alone gave it to the head)
        online = None
        for (kind, side), (u, l, fall, near, far) in LIMB_LINES.items():
            a, b, e, x = limb_line(kind, side)
            dl = [seg_dist(c, a, b)[0], seg_dist(c, b, e)[0], seg_dist(c, e, x)[0]]
            if min(dl) < near and (online is None or min(dl) < online[0]):
                online = (min(dl), u if int(np.argmin(dl)) == 0 else l)
        if online is not None and diag < 0.8:
            _set_rigid(bi, bw, sel, online[1])
            changes.append("%d-vert piece at (%.2f %.2f %.2f) on the %s line (%.2f): limb share %.0f%% -> 100%%" % (
                len(sel), c[0], c[1], c[2], BONES[online[1]][0], online[0], 100 * share))
            is_limb[sel] = True; limbw[sel] = 1.0; main[sel] = online[1]
            continue
        others = np.nonzero(roots != r)[0]
        D = np.empty((len(sel), len(others)))
        for i in range(0, len(sel), 256):
            D[i:i + 256] = np.sqrt(((p[i:i + 256, None, :] - v[others][None, :, :]) ** 2).sum(-1))
        dmin = D.min()
        # contact area: how many of the piece's vertices lie close to surfaces of each bone (the nearest single
        # point misleads: Hanayo SH's paw pompoms are 0.04 from her face but rest on the cuff)
        bone, what = None, ""
        for lim in (0.06, 0.10, 0.15, 0.25):
            cnt = np.zeros(len(BONES), int)
            for j in range(len(sel)):
                near = main[others[D[j] < lim]]
                if len(near):
                    cnt[np.unique(near)] += 1
            if cnt.any():
                # ties: the bone the piece already leans on (Hanayo SH's right pompom: 2 verts by the cuff, 2 by
                # her face, 77% forearm)
                own = np.zeros(len(BONES))
                for k in range(2):
                    np.add.at(own, bi[sel, k], bw[sel, k])
                bone = int(np.argmax(cnt + own / (len(sel) + 1.0)))
                what = "rests on %s (%d of %d verts within %.2f)" % (BONES[bone][0], cnt[bone], len(sel), lim)
                break
        if bone is None:
            continue
        if bone in limb_bones:
            if diag >= 0.6:
                continue
            _set_rigid(bi, bw, sel, bone)
            changes.append("%d-vert piece at (%.2f %.2f %.2f) %s: limb share %.0f%% -> 100%% (%s)" % (
                len(sel), c[0], c[1], c[2], what, 100 * share, BONES[bone][0]))
        else:
            _limb_to(bi, bw, sel, is_limb, bone)
            changes.append("%d-vert piece at (%.2f %.2f %.2f) %s: limb share %.0f%% -> 0 (%s)" % (
                len(sel), c[0], c[1], c[2], what, 100 * share, BONES[bone][0]))
        is_limb[sel] = np.isin(bi[sel], list(limb_bones))
        limbw[sel] = (bw[sel] * is_limb[sel]).sum(1)
        main[sel] = np.where(bw[sel, 0] >= bw[sel, 1], bi[sel, 0], bi[sel, 1])
    data["bi"] = [int(x) for x in bi.reshape(-1)]
    data["bw"] = [float(x) for x in bw.reshape(-1)]
    return changes


def head_out_of_limbs(data):
    """Sleeves and leg pieces (islands mostly on arm/leg bones) that still carried head weight (the Aqours nesoberis
    borrow weights from a base body where the hair hangs over the paws): the sleeve stretched toward her face when
    the paw moved (You AJH, 2026-12-22). In those pieces the head share goes to the limb bone of that vertex (its
    other influence, or the nearest bone on the limb line)."""
    v = np.array(data["v"]).reshape(-1, 3)
    bi = np.array(data["bi"]).reshape(-1, 2)
    bw = np.array(data["bw"]).reshape(-1, 2)
    limb_bones = {b for t in (ARM, LEG) for s in t.values() for b in s}
    is_limb = np.isin(bi, list(limb_bones))
    limbw = (bw * is_limb).sum(1)
    roots = islands(v, data["materials"])
    moved = 0
    for r in set(roots):
        sel = np.nonzero(roots == r)[0]
        if len(sel) < 20 or limbw[sel].mean() < 0.5:
            continue
        for k in range(2):
            m = (bi[sel, k] == HEAD) & (bw[sel, k] > 0)
            if not m.any():
                continue
            idx = sel[m]
            other = bi[idx, 1 - k]
            ok = np.isin(other, list(limb_bones)) & (bw[idx, 1 - k] > 0)
            # no limb partner: the nearest limb-line bone
            best = np.full(len(idx), -1); bd = np.full(len(idx), np.inf)
            for (kind, side), (u, l, fall, near, far) in LIMB_LINES.items():
                a, b, e, x = limb_line(kind, side)
                d1 = seg_dist(v[idx], a, b)[0]; d2 = np.minimum(seg_dist(v[idx], b, e)[0], seg_dist(v[idx], e, x)[0])
                dd = np.minimum(d1, d2); bb = np.where(d1 <= d2, u, l)
                better = dd < bd
                best[better] = bb[better]; bd[better] = dd[better]
            bi[idx, k] = np.where(ok, other, best)
            moved += len(idx)
    same = bi[:, 0] == bi[:, 1]
    bw[same, 0] = bw[same].sum(1); bw[same, 1] = 0.0
    data["bi"] = [int(x) for x in bi.reshape(-1)]
    data["bw"] = [float(x) for x in bw.reshape(-1)]
    return moved


def _geodesic(v, materials, seeds):
    """distance along the mesh surface (edges, co-located vertices merged) from the `seeds` vertices; inf where
    another island"""
    import heapq
    key = {}
    rep = np.array([key.setdefault(tuple(p), i) for i, p in enumerate(np.round(v, 4))])
    adj = {}
    for m in materials:
        for a, b, c in rep[np.array(m["tris"]).reshape(-1, 3)]:
            for x, y in ((a, b), (b, c), (c, a)):
                if x != y:
                    L = float(np.linalg.norm(v[x] - v[y]))
                    adj.setdefault(x, []).append((y, L)); adj.setdefault(y, []).append((x, L))
    dist = {}
    h = [(0.0, int(s)) for s in set(rep[seeds])]
    while h:
        d, x = heapq.heappop(h)
        if x in dist:
            continue
        dist[x] = d
        for y, L in adj.get(x, ()):
            if y not in dist:
                heapq.heappush(h, (d + L, y))
    return np.array([dist.get(rep[i], np.inf) for i in range(len(v))])


def paws_by_geodesic(data, reach=0.45, ratio=None, weld=None, pin=None):
    """Welded nesoberis (arms, hair and head one mesh island: Yoshiko/Riko HAPPY PARTY TRAIN, Riko winter and
    other Aqours outfits): nearest-vertex transfer gave paw vertices the Head bone where hair hangs over the paw in
    the base body (and hair the forearm), so after smoothing the paw was half on the head and stretched into blades
    when she squirms. Island rules cannot split one island; distance ALONG THE SURFACE can: the paw is next to the
    forearm on the mesh even where hair touches it in space, and the hair is far from it.
    Per arm: forearm core = vertices fully on the forearm near the forearm line; head core = vertices fully on the
    head away from every arm line. Near the forearm line (closer to it than to the upper arm, within `reach`), a
    vertex nearer the forearm core along the surface gives its head share to the forearm; a vertex nearer the head
    core gives its forearm share to the head. Run before smooth_weights. Returns the number of influences moved."""
    v = np.array(data["v"]).reshape(-1, 3)
    bi = np.array(data["bi"]).reshape(-1, 2)
    bw = np.array(data["bw"]).reshape(-1, 2)
    n = len(v)
    W = np.zeros((n, len(BONES)))
    for k in range(2):
        np.add.at(W, (np.arange(n), bi[:, k]), bw[:, k])
    darm = np.full(n, np.inf)
    for s in ARM:
        a, b, c, x = limb_line("arm", s)
        darm = np.minimum.reduce([darm, seg_dist(v, a, b)[0], seg_dist(v, b, c)[0], seg_dist(v, c, x)[0]])
    hcore = np.nonzero((W[:, HEAD] >= 0.95) & (darm > 0.45))[0]
    if len(hcore) == 0:
        return 0
    ratio = float(os.environ.get("LL_GEO_RATIO", 0.7)) if ratio is None else ratio
    weld = float(os.environ.get("LL_GEO_WELD", 0.5)) if weld is None else weld
    tmin = float(os.environ.get("LL_GEO_TMIN", 0.3))
    roots = islands(v, data["materials"])
    dH = _geodesic(v, data["materials"], hcore)
    moved = 0
    for s, (u, l, _h) in ARM.items():
        a, b, c, x = limb_line("arm", s)
        dlow = np.minimum(seg_dist(v, b, c)[0], seg_dist(v, c, x)[0])
        dup = seg_dist(v, a, b)[0]
        core = np.nonzero((W[:, l] >= 0.95) & (dlow < 0.2))[0]
        if len(core) == 0:
            continue
        # a whole arm as its own piece that the transfer left mostly on the head (Riko HPT: shoulder to paw, 64
        # verts, 52% Head; head_out_of_limbs only takes pieces already mostly on a limb): a piece along this arm
        # line from the shoulder (dup < 0.2) to the forearm core, with no head core in it -> its head share goes
        # to the arm bone each vertex lies on
        for r in set(roots[core]) - set(roots[hcore]):
            sel = np.nonzero(roots == r)[0]
            if len(sel) < 20 or ((dlow[sel] < 0.45) | (dup[sel] < 0.45)).mean() < 0.8 or not (dup[sel] < 0.2).any():
                continue
            for k in range(2):
                hs = sel[(bi[sel, k] == HEAD) & (bw[sel, k] > 0)]
                bi[hs, k] = np.where(dup[hs] < dlow[hs], u, l)
                moved += len(hs)
        # only for a paw welded to the head island: when most of the forearm core is in its own piece (Hanamaru
        # TYF), the few core vertices inside the hair are themselves mis-weighted hair and would pull more hair
        # onto the arm (8 -> 64 blades)
        if np.isin(roots[core], roots[hcore]).mean() < weld:
            continue
        dF = _geodesic(v, data["materials"], core)
        zone = (dlow < reach) & (dlow <= dup) & np.isfinite(dF) & np.isfinite(dH)
        # the elbow ring (t along the forearm < tmin): the Aqours base body has a whole ring of Head-only vertices
        # there. All forearm: a coarse shoulder triangle became a blade (Dia AJH, Ruby TYF 0 -> 4); left on the head:
        # Yoshiko HPT's paw tore (25). A single-bone head vertex there is split between upper arm and forearm.
        dbc, tbc = seg_dist(v, b, c)
        elbow = (tbc < tmin) & (seg_dist(v, c, x)[0] >= dbc)
        for k in range(2):
            # a clear winner only (ratio): near-equal distances mean the surface doesn't tell paw from hair
            to_fore = zone & (dF < ratio * dH) & (bi[:, k] == HEAD) & (bw[:, k] > 0)
            to_head = zone & (dH < ratio * dF) & (bi[:, k] == l) & (bw[:, k] > 0)
            split = to_fore & elbow & (bw[:, k] >= 0.999)
            bi[to_fore, k] = l
            bi[to_head, k] = HEAD
            bi[split, 0] = u; bi[split, 1] = l
            bw[split, 0] = 0.5; bw[split, 1] = 0.5
            moved += int(to_fore.sum() + to_head.sum())
        if pin is not None:
            # the paw side past the elbow, now free of head weight: smoothing must not blend the welded hair's
            # head weight back in (Yoshiko HPT paws were still 10-30% Head after it: thin wrist slivers)
            pr = float(os.environ.get("LL_GEO_PINR", 0.1))
            if pr >= 1:   # every paw vertex the surface doesn't put on the hair
                paw = zone & ~(dH < ratio * dF) & ~elbow & ~((bi == HEAD) & (bw > 0)).any(1)
            else:
                paw = zone & (dF < pr * dH) & ~elbow & ~((bi == HEAD) & (bw > 0)).any(1)
            pin.extend(int(i) for i in np.nonzero(paw)[0])
    same = bi[:, 0] == bi[:, 1]
    bw[same, 0] = bw[same].sum(1); bw[same, 1] = 0.0
    data["bi"] = [int(x) for x in bi.reshape(-1)]
    data["bw"] = [float(x) for x in bw.reshape(-1)]
    return moved


def uv_parts(data):
    """texture-connected parts: triangles sharing vertex INDICES (UV seams split them, unlike islands())"""
    n = len(data["v"]) // 3
    par = list(range(n))

    def f(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for m in data["materials"]:
        for a, b, c in np.array(m["tris"]).reshape(-1, 3):
            for x, y in ((a, b), (b, c)):
                rx, ry = f(x), f(y)
                if rx != ry:
                    par[rx] = ry
    return np.array([f(i) for i in range(n)])


def arm_chain_weights(p, s):
    """rig()'s torso+arms chain for points p on side s: Spine->upper arm at the shoulder (by |x|), upper->forearm
    at the elbow, the paw rides the forearm. Returns (b0, b1, w1)."""
    sh = np.array(BONES[4][2]); wr = np.array(BONES[6][2])
    q = p.copy(); q[:, 0] = np.abs(q[:, 0])
    t = ((q - sh) @ (wr - sh)) / np.dot(wr - sh, wr - sh)
    u, l, h = ARM[s]
    cb0, cb1, cw = chain(np.where(p[:, 2] > 0.1, np.abs(p[:, 0]), 0.0), [(0.48, 0.62, SPINE, u)])
    eb0, eb1, ew = chain(t, [(0.45, 0.65, u, l)])
    upper = (cb0 == u) & (cb1 == u)
    return np.where(upper, eb0, cb0), np.where(upper, eb1, cb1), np.where(upper, ew, cw)


def arm_parts_by_uv(data, min_diff=0.2, min_head=0.3):
    """Welded Aqours outfits (Uranohoshi winter uniform, Mirai no Bokura, WATER BLUE NEW WORLD, Brightest Melody;
    user 2026-12-22: their paws were wrong): sleeve, cuff, glove and bare-arm texture parts inside the big welded
    piece were weighted to the head and spine (nearest-vertex transfer from a base body whose arms lie elsewhere),
    so the paw piece moved and the sleeve stayed, or the glove stayed on the head. A texture part (uv_parts) inside
    an island of >= 300 verts that lies along one arm (>= 95% of it on that side, mean distance to the arm line
    < 0.35, top below y 0.65, < 300 verts) gets rig()'s arm chain, if its weights differ from that chain by more
    than `min_diff` on average (parts already right stay untouched). Returns a list of what changed."""
    v = np.array(data["v"]).reshape(-1, 3)
    bi = np.array(data["bi"]).reshape(-1, 2)
    bw = np.array(data["bw"]).reshape(-1, 2)
    n = len(v)
    used = np.zeros(n, bool)
    for m in data["materials"]:
        used[np.array(m["tris"])] = True
    roots = islands(v, data["materials"])
    sizes = {r: int(np.sum(roots == r)) for r in set(roots)}
    parts = uv_parts(data)
    W = np.zeros((n, len(BONES)))
    for k in range(2):
        np.add.at(W, (np.arange(n), bi[:, k]), bw[:, k])
    out = []
    done = np.zeros(n, bool)
    for p in np.unique(parts):
        sel = np.nonzero((parts == p) & used)[0]
        if len(sel) < 4 or len(sel) >= 300 or sizes[roots[sel[0]]] < 300:
            continue
        P = v[sel]
        s = 1 if P[:, 0].mean() > 0 else 0
        if np.mean(np.sign(P[:, 0]) == (1 if s else -1)) < 0.95 or abs(P[:, 0].mean()) < 0.45 or P[:, 1].max() >= 0.65:
            continue
        a, b, c, x = limb_line("arm", s)
        D = np.minimum.reduce([seg_dist(P, a, b)[0], seg_dist(P, b, c)[0], seg_dist(P, c, x)[0]])
        if D.mean() >= 0.35:
            continue
        b0, b1, w1 = arm_chain_weights(P, s)
        T = np.zeros((len(sel), len(BONES)))
        np.add.at(T, (np.arange(len(sel)), b0), 1 - w1)
        np.add.at(T, (np.arange(len(sel)), b1), w1)
        diff = np.abs(T - W[sel]).sum(1).mean() / 2
        head = W[sel, HEAD].mean()
        if diff <= min_diff or head < min_head:
            continue
        before = np.argmax(np.bincount(np.argmax(W[sel], 1), minlength=len(BONES)))
        bi[sel, 0] = b0; bi[sel, 1] = b1; bw[sel, 0] = 1 - w1; bw[sel, 1] = w1
        done[sel] = True
        out.append("%d-vert arm part at (%.2f %.2f %.2f): %.0f%% head, %.0f%% off the arm chain -> arm chain" % (
            len(sel), *P.mean(0), 100 * head, 100 * diff))
    if done.any():
        # seams: a vertex at the same position as a re-weighted one (another texture part, often only a few verts
        # and below the size limit) takes the same weights, or the seam opens when the arm moves
        key = {}
        rep = np.array([key.setdefault(tuple(q), i) for i, q in enumerate(np.round(v, 4))])
        src = {}
        for i in np.nonzero(done)[0]:
            src.setdefault(rep[i], i)
        seam = 0
        for i in np.nonzero(~done & used)[0]:
            j = src.get(rep[i])
            if j is not None:
                bi[i] = bi[j]; bw[i] = bw[j]; seam += 1
        if seam:
            out.append("%d seam verts follow them" % seam)
    same = bi[:, 0] == bi[:, 1]
    bw[same, 0] = bw[same].sum(1); bw[same, 1] = 0.0
    data["bi"] = [int(x) for x in bi.reshape(-1)]
    data["bw"] = [float(x) for x in bw.reshape(-1)]
    return out


def hair_off_arms(data, min_head=0.6):
    """Hair hanging over the shoulders/paws (one texture part that is mostly head, e.g. Hanamaru WATER BLUE NEW
    WORLD) carried some upper-arm/forearm weight from the transfer, so strands stretched with the arm. In a texture
    part of a >= 300-vert island that is >= `min_head` head and reaches above the arms (top above y 0.65), the
    arm-chain weight goes to the head. Returns a list of what changed."""
    v = np.array(data["v"]).reshape(-1, 3)
    bi = np.array(data["bi"]).reshape(-1, 2)
    bw = np.array(data["bw"]).reshape(-1, 2)
    n = len(v)
    used = np.zeros(n, bool)
    for m in data["materials"]:
        used[np.array(m["tris"])] = True
    roots = islands(v, data["materials"])
    sizes = {r: int(np.sum(roots == r)) for r in set(roots)}
    parts = uv_parts(data)
    arm = [b for s in ARM.values() for b in s]
    out = []
    for p in np.unique(parts):
        sel = np.nonzero((parts == p) & used)[0]
        if len(sel) < 4 or sizes[roots[sel[0]]] < 300 or v[sel, 1].max() < 0.65:
            continue
        W = np.zeros((len(sel), len(BONES)))
        for k in range(2):
            np.add.at(W, (np.arange(len(sel)), bi[sel, k]), bw[sel, k])
        if W[:, HEAD].mean() < min_head:
            continue
        m = np.isin(bi[sel], arm) & (bw[sel] > 0)
        if not m.any():
            continue
        cnt = int(m.any(1).sum())
        for k in range(2):
            idx = sel[m[:, k]]
            bi[idx, k] = HEAD
        out.append("%d hair verts in a %d-vert head part at (%.2f %.2f %.2f): arm weight -> head" % (
            cnt, len(sel), *v[sel].mean(0)))
    same = bi[:, 0] == bi[:, 1]
    bw[same, 0] = bw[same].sum(1); bw[same, 1] = 0.0
    data["bi"] = [int(x) for x in bi.reshape(-1)]
    data["bw"] = [float(x) for x in bw.reshape(-1)]
    return out


def beads_to_head(data):
    """Earrings hang as a string of tiny beads beside the cheek (every It's our miraculous time outfit, Riko WATER
    BLUE NEW WORLD). The bottom bead lies on the arm line, so separate_pieces made it rigid on the forearm and it
    slid onto the armband when the paw moved (user 2026-12-22: Nico MT). A tiny loose piece (< 40 verts, diag
    < 0.15) with limb weight next to a twin piece (same vertex count, centre within 0.12) that is all head goes to
    the head. Returns a list of what changed."""
    v = np.array(data["v"]).reshape(-1, 3)
    bi = np.array(data["bi"]).reshape(-1, 2); bw = np.array(data["bw"]).reshape(-1, 2)
    roots = islands(v, data["materials"])
    limb = [b for t in (ARM, LEG) for s in t.values() for b in s]
    info = {}
    for r in np.unique(roots):
        sel = np.nonzero(roots == r)[0]
        W = np.zeros(len(BONES))
        for k in range(2):
            np.add.at(W, bi[sel, k], bw[sel, k])
        W /= len(sel)
        info[r] = (sel, v[sel].mean(0), float(np.linalg.norm(np.ptp(v[sel], 0))), W)
    out = []
    for r, (sel, c, diag, W) in info.items():
        if len(sel) >= 40 or diag >= 0.15 or W[limb].sum() < 0.05:
            continue
        twins = [q for q, (s2, c2, d2, W2) in info.items()
                 if q != r and len(s2) == len(sel) and np.linalg.norm(c2 - c) < 0.12 and W2[HEAD] > 0.99]
        if twins:
            bi[sel] = HEAD; bw[sel, 0] = 1.0; bw[sel, 1] = 0.0
            out.append("%d-vert bead at (%.2f %.2f %.2f) %.0f%% limb, next to a head bead -> head" % (
                len(sel), *c, 100 * W[limb].sum()))
    data["bi"] = [int(x) for x in bi.reshape(-1)]
    data["bw"] = [float(x) for x in bw.reshape(-1)]
    return out


def clean_rig(data):
    """the whole clean-up after rig()/transfer_rig(): paws out of the hair, head out of the sleeves and paws,
    smooth borders, loose pieces"""
    strip_paws_from_body(data)
    head_out_of_limbs(data)
    pin = [] if os.environ.get("LL_GEO_PIN", "1") == "1" else None
    if os.environ.get("LL_NO_GEO") != "1":
        paws_by_geodesic(data, pin=pin)
    smooth_weights(data, 4, 0.5, pinned=pin)
    return separate_pieces(data)


def separate_pieces_by_distance(data):
    """Loose pieces (tails, back ribbons, hair ornaments, wristbands, leg ornaments) move either with a limb or not
    at all: rig()'s piece rules and transfer_rig()'s nearest-vertex weights left some of them half on a limb, so
    they were dragged or torn when she squirms (user 2026-12-22: Nico DSOM's tail moved with her left leg).
    For every mesh island except the body piece, the legs piece and skirts (wide, both sides), with some but not
    all weight on arm/leg bones:
      - centre far from every limb line  -> the limb weights move to the piece's own non-limb bone (Head, Body...)
      - small piece with its centre on a limb (a wristband, a leg ornament) -> rigid on the nearest limb bone
      - anything else (sleeves, skirt panels) stays as it is.
    Returns a list of what changed."""
    v = np.array(data["v"]).reshape(-1, 3)
    bi = np.array(data["bi"]).reshape(-1, 2)
    bw = np.array(data["bw"]).reshape(-1, 2)
    limb_bones = {b for t in (ARM, LEG) for s in t.values() for b in s}
    is_limb = np.isin(bi, list(limb_bones))
    limbw = (bw * is_limb).sum(1)
    roots = islands(v, data["materials"])
    sizes = {r: int(np.sum(roots == r)) for r in set(roots)}
    biggest = max(sizes, key=sizes.get)
    changes = []
    for r in sizes:
        if r == biggest:
            continue
        sel = np.nonzero(roots == r)[0]
        share = limbw[sel].mean()
        if share <= 0.0 or share >= 0.999 or len(sel) < 4:
            continue
        p = v[sel]
        lo, hi = p.min(0), p.max(0)
        if lo[0] < -0.12 and hi[0] > 0.12 and abs(lo[0] + hi[0]) < 0.25 and hi[0] - lo[0] > 0.5:
            continue                                   # legs piece / skirt: spans both sides, meant to follow the legs
        c = p.mean(0)
        best = None
        for (kind, side), (u, l, fall, near, far) in LIMB_LINES.items():
            a, b, e, x = limb_line(kind, side)
            d = [seg_dist(c, a, b)[0], seg_dist(c, b, e)[0], seg_dist(c, e, x)[0]]
            dist = min(d)
            bone = u if int(np.argmin(d)) == 0 else l
            if best is None or dist / near < best[0] / best[3]:
                best = (dist, bone, fall, near, far, kind, side)
        dist, bone, fall, near, far, kind, side = best
        diag = float(np.linalg.norm(hi - lo))
        if dist > far:
            # off the limb: the limb share goes to the piece's own non-limb bone (its main one), or the fallback
            own = bi[sel][~is_limb[sel]]
            keep = int(np.bincount(own).argmax()) if len(own) else fall
            for k in range(2):
                m = is_limb[sel, k]
                bi[sel[m], k] = keep
            # merge duplicates (both influences the same bone)
            same = bi[sel, 0] == bi[sel, 1]
            bw[sel[same], 0] = 1.0; bw[sel[same], 1] = 0.0
            changes.append("%d-vert piece at (%.2f %.2f %.2f) off the %s %s line (%.2f): limb share %.0f%% -> 0 (%s)" % (
                len(sel), c[0], c[1], c[2], "right" if side else "left", kind, dist, 100 * share, BONES[keep][0]))
        elif dist < near and diag < 0.8:
            bi[sel] = bone; bw[sel, 0] = 1.0; bw[sel, 1] = 0.0
            changes.append("%d-vert piece at (%.2f %.2f %.2f) on the %s %s (%.2f): limb share %.0f%% -> 100%% (%s)" % (
                len(sel), c[0], c[1], c[2], "right" if side else "left", kind, dist, 100 * share, BONES[bone][0]))
    data["bi"] = [int(x) for x in bi.reshape(-1)]
    data["bw"] = [float(x) for x in bw.reshape(-1)]
    return changes


def transfer_rig(data, ref):
    """Bone weights from the nearest vertex of `ref` (the same girl's set-0001 plush, rigged by rig()). The outfit
    plushes share that base body; their costumes often weld the head to the torso, which rig()'s piece rules cannot
    split (2026-12-20). Sleeves then follow the arms, skirts the hips/legs, hats and bows the head."""
    v = np.array(data["v"]).reshape(-1, 3)
    rv = np.array(ref["v"]).reshape(-1, 3)
    rbi = np.array(ref["bi"]).reshape(-1, 2)
    rbw = np.array(ref["bw"]).reshape(-1, 2)
    near = np.empty(len(v), int)
    for i in range(0, len(v), 1024):
        near[i:i + 1024] = ((v[i:i + 1024, None, :] - rv[None, :, :]) ** 2).sum(-1).argmin(1)
    data["bones"] = ref["bones"]
    data["bi"] = [int(x) for x in rbi[near].reshape(-1)]
    data["bw"] = [float(x) for x in rbw[near].reshape(-1)]


def ref_plush(puchi, idx, name, cache={}):
    """the girl's set-0001 plush, rigged by rig() (verified on all 9 µ's winter plushes)"""
    if name not in cache:
        import tempfile
        g = GROUP[name]
        info = idx["sprawl3d%d0001%d%02d" % (g, g, MEMBER[name])]
        with tempfile.TemporaryDirectory() as tmp:
            data = extract(os.path.join(puchi, "sprawl3d", info["bundle"]), tmp)
        kinds = rig(data)
        if kinds.get("hand") != 2 or "torso" not in kinds or "legs" not in kinds:
            # her uniform welds head and torso too (the Aqours sailor uniforms): the base body's weights from Honoka's
            # winter plush (rigged by the piece rules), where her vertices lie on it; the rest (hair, head, uniform)
            # stays on the head, or on the body behind it (skirt)
            base = ref_plush(puchi, idx, "Honoka")
            bv = np.array(base["v"]).reshape(-1, 3)
            bbi = np.array(base["bi"]).reshape(-1, 2)
            bbw = np.array(base["bw"]).reshape(-1, 2)
            body = np.nonzero((bbi != HEAD).any(1))[0]
            v = np.array(data["v"]).reshape(-1, 3)
            bi = np.full((len(v), 2), HEAD)
            bw = np.tile([1.0, 0.0], (len(v), 1))
            for i in range(0, len(v), 1024):
                d = ((v[i:i + 1024, None, :] - bv[None, body, :]) ** 2).sum(-1)
                j = d.argmin(1)
                on = d[np.arange(len(j)), j] < 0.03 ** 2
                k = np.arange(i, i + len(j))
                bi[k[on]] = bbi[body[j[on]]]
                bw[k[on]] = bbw[body[j[on]]]
                back = ~on & (v[k, 2] < -0.4)
                bi[k[back]] = BODY
            data["bones"] = base["bones"]
            data["bi"] = [int(x) for x in bi.reshape(-1)]
            data["bw"] = [float(x) for x in bw.reshape(-1)]
            print("   %s: reference built on Honoka's base body (%d of %d vertices on it)" %
                  (name, int((bi != HEAD).any(1).sum()), len(v)))
        cache[name] = data
    return cache[name]


def load_index(puchi):
    return json.load(open(os.path.join(puchi, "models", "index.json")))


def extract(bundle_path, out_dir):
    env = UnityPy.load(bundle_path)
    mesh = renderer = None
    for o in env.objects:
        if o.type.name == "Mesh":
            mesh = o.read()
        elif o.type.name == "MeshRenderer":
            renderer = o.read()
    h = MeshHandler(mesh)
    h.process()
    tris = h.get_triangles()
    mats = []
    for i, pptr in enumerate(renderer.m_Materials):
        mat = pptr.read()
        texs = {}
        for k, v in mat.m_SavedProperties.m_TexEnvs:
            if v.m_Texture and v.m_Texture.m_PathID:
                t = v.m_Texture.read()
                fn = "plush_" + t.m_Name + ".png"
                t.image.save(os.path.join(out_dir, fn))
                texs[k] = fn
        main = texs.get("_MainTex") or texs.get("_FaceTex")
        kind = "face" if "_FaceTex" in texs else "body"
        cols = {k: [c.r, c.g, c.b, c.a] for k, c in mat.m_SavedProperties.m_Colors}
        # see-through pieces (tulle, sheer ribbons): Particles/Alpha Blended or NesoberiCharaAlpha, double-sided,
        # colour 2 x tint x texture, alpha 2 x tint alpha
        try:
            shader_name = mat.m_Shader.read().m_ParsedForm.m_Name
        except Exception:
            shader_name = ""
        extra = {}
        if "Alpha" in shader_name:
            kind = "alpha"
            extra["tint"] = cols.get("_TintColor") or [0.5, 0.5, 0.5, 0.35]
        mats.append({"name": mat.m_Name, "kind": kind, "tex": main, "shadow": cols.get("_ShadowColor") or [1, 1, 1, 1],
                     "rim": cols.get("_RimColor") or [1, 1, 1, 1], "tris": [int(x) for t in tris[i] for x in t], **extra})
    v = [list(map(float, p)) for p in h.m_Vertices]
    face = [m for m in mats if m["kind"] == "face"]
    fv = sorted({i for m in face for i in m["tris"]})
    ys = [v[i][1] for i in fv]
    zs = [v[i][2] for i in fv]
    data = {
        "source": os.path.basename(bundle_path),
        # flat arrays (Unity's JsonUtility reads no nested arrays): v/n = x,y,z,..., uv = u,v,...
        "v": [c for p in v for c in p],
        "n": [float(c) for p in h.m_Normals for c in p[:3]],
        "uv": [float(c) for p in h.m_UV0 for c in p[:2]],
        "materials": mats,
        # eye point: middle height of the face, at its front
        "eye": [0.0, (min(ys) + max(ys)) / 2 if ys else 1.0, max(zs) if zs else 1.5],
        "bmin": [min(p[k] for p in v) for k in range(3)],
        "bmax": [max(p[k] for p in v) for k in range(3)],
    }
    json.dump(data, open(os.path.join(out_dir, "plush.json"), "w"))
    return data


def main():
    imp = sys.argv[1]
    puchi = sys.argv[2] if len(sys.argv) > 2 else PUCHI
    idx = load_index(puchi)
    for key in sorted(os.listdir(imp)):
        d = os.path.join(imp, key)
        if not os.path.isdir(d):
            continue
        mid = model_id(key)
        info = idx.get("sprawl3d%s" % mid) if mid else None
        if not info:
            print("%-14s no plush" % key)
            continue
        for f in os.listdir(d):
            if f.startswith("plush_"):
                os.remove(os.path.join(d, f))
        data = extract(os.path.join(puchi, "sprawl3d", info["bundle"]), d)
        name = split_key(key)[0]
        face = [m for m in data["materials"] if m["kind"] == "face"][0]
        os.remove(os.path.join(d, face["tex"]))
        face["tex"] = "plush_faces.png"
        build_face_atlas(puchi, idx, name, os.path.join(d, face["tex"]))
        remap_face_uv(data)
        data["faceGrid"] = GRID
        kinds = rig(data)
        if kinds.get("hand") != 2 or "torso" not in kinds or "legs" not in kinds:
            transfer_rig(data, ref_plush(puchi, idx, name))   # the piece rules failed: weights from her set-0001 plush
        for c in clean_rig(data):
            print("   " + c)
        json.dump(data, open(os.path.join(d, "plush.json"), "w"))
        tri = sum(len(m["tris"]) for m in data["materials"]) // 3
        print("%-14s %s  %d verts %d tris  mats=%s" % (key, mid, len(data["v"]) // 3, tri,
                                                         [m["kind"] for m in data["materials"]]))


if __name__ == "__main__":
    main()
