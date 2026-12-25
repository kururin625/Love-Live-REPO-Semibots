#!/usr/bin/env python3
"""plush_skirt_off_legs.py IMPORT_DIR KEY... : rule G of the nesoberi rig (user 2026-12-22: "the Bokura wa Ima no
Naka de outfit's skirt moves with the legs"). The girl's winter nesoberi (<Girl>Winter) has plain legs on the same
base body; in KEY every leg-weighted vertex that is NOT on those legs (farther than TOL from the nearest leg vertex of
the winter doll) is skirt/frill cloth: its leg share (Leg/Shin/Foot) moves to PL_Body (the hips), so the skirt stays
with the hips while the legs kick, like on the winter uniform. Only the named outfits; plush.json is rewritten in
place, the old one kept once as plush.json.pre-skirtfix."""
import json, os, shutil, sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from puchi_plush import islands
from plush_limbcheck import LIMB_SEGS, limb_dist, IDX

TOL = 0.03
RING = 0.3           # small island (<100 verts) centred this close to a leg line = ring/bow on the leg: stays on it
REF = "HonokaWinter"
GIRLS = ("Honoka", "Eli", "Kotori", "Umi", "Rin", "Maki", "Nozomi", "Hanayo", "Nico", "Chika", "Riko", "Kanan", "Dia",
         "You", "Yoshiko", "Hanamaru", "Mari", "Ruby")


def load(p):
    d = json.load(open(p))
    names = [b["name"] if isinstance(b, dict) else b[0] for b in d["bones"]]
    return d, names


def leg_share(d, names):
    bi = np.array(d["bi"]).reshape(-1, 2); bw = np.array(d["bw"]).reshape(-1, 2)
    leg = np.array([any(s in n for s in ("Leg", "Shin", "Foot")) for n in names])
    return bi, bw, leg


def main():
    imp = sys.argv[1]
    for key in sys.argv[2:]:
        girl = max((g for g in GIRLS if key.startswith(g)), key=len)
        f = os.path.join(imp, key, "plush.json")
        keep = f + ".pre-skirtfix"
        if not os.path.exists(keep):
            shutil.copy2(f, keep)
        d, names = load(keep)                 # always from the pre-fix weights (re-runnable)
        # leg reference: Honoka's winter nesoberi (plain legs on the shared base body; Kotori/Umi/Nozomi Winter
        # carry skirt cloth on their legs themselves)
        r, rnames = load(os.path.join(imp, REF, "plush.json"))
        v = np.array(d["v"]).reshape(-1, 3)
        bi, bw, leg = leg_share(d, names)
        rv = np.array(r["v"]).reshape(-1, 3)
        rbi, rbw, rleg = leg_share(r, rnames)
        tree = cKDTree(rv[(rleg[rbi] * rbw).sum(1) > 0.04])
        lw = (leg[bi] * bw).sum(1)
        cand = np.nonzero(lw > 0)[0]
        dist, _ = tree.query(v[cand])
        cloth = cand[dist > TOL]
        # small rings around a leg (centre on the leg line: socks/garters) keep following it
        lab = islands(v, d["materials"])
        rings = set()
        for isl in np.unique(lab[cloth]):
            idx = np.nonzero(lab == isl)[0]
            c = v[idx].mean(0)[None]
            if len(idx) < 100 and min(limb_dist(c, LIMB_SEGS[IDX["PL_Leg" + s]][1])[0] for s in "LR") < RING:
                rings.update(idx.tolist())
        cloth = np.array([i for i in cloth if i not in rings], int)
        body = names.index("PL_Body")
        for i in cloth:
            w = {}
            for k in range(2):
                b = body if leg[bi[i, k]] else bi[i, k]
                w[b] = w.get(b, 0) + bw[i, k]
            top = sorted(w.items(), key=lambda x: -x[1])[:2]
            s = sum(x[1] for x in top)
            top = [(b, x / s) for b, x in top] + [(top[0][0], 0.0)] * (2 - len(top))
            bi[i] = [top[0][0], top[1][0]]
            bw[i] = [top[0][1], top[1][1]]
        d["bi"] = [int(x) for x in bi.reshape(-1)]
        d["bw"] = [float(x) for x in bw.reshape(-1)]
        json.dump(d, open(f, "w"))
        print("%-28s leg-weighted %d, leg rings kept %d, skirt cloth moved to PL_Body %d (leg weight %.1f)"
              % (key, len(cand), len(rings), len(cloth), lw[cloth].sum()))


if __name__ == "__main__":
    main()
