"""plush_merge.py RAW CLEAN NOGEO OUT [--report]: nesoberi weights = the 1.0.3 weights (RAW), with the 1.0.4 clean-up
(CLEAN = plush_reclean.py output, NOGEO = the same with LL_NO_GEO=1) taken ONLY where 1.0.3 had a problem that was
seen in game or reported (user 2026-12-22: "if there were no issues before, do not change it"; the full clean-up
moved Honoka DSOM's wrist band onto her hair and changed every outfit's paws):

  A. loose pieces (< 300 verts) split between a limb and the head/body (tails, back ribbons, pompoms, wristbands,
     leg ornaments, hair ornaments, whole arm pieces half on the head): the clean piece;
  B. limb pieces (sleeves, legs; limb share >= 50%) that carry head weight: the clean piece;
  C. welded paws (arms, hair and head one piece: Riko winter/HPT, Yoshiko HPT, Chika TYF ...): the vertices
     paws_by_geodesic changed (CLEAN vs NOGEO) and two rings around them;
  D. hair hanging over the paws (Honoka Bokura no LIVE, the Brightest Melody outfits): the paw-weighted clusters of
     the big piece that hang off the hair (>= 80% of their border on the head), plus one ring.
Everything else keeps its 1.0.3 weights exactly. Material kinds/tints come from CLEAN."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.expanduser("~/Games/REPO-LoveLive-Semibots/tools"))
from puchi_plush import ARM, LEG, BONES, HEAD, islands, arm_parts_by_uv, hair_off_arms, beads_to_head

AQOURS = ("Chika", "Riko", "Kanan", "Dia", "You", "Yoshiko", "Hanamaru", "Mari", "Ruby")
ARM_FIX_OUTFITS = ("Winter", "MiraiNoBokura", "WaterBlueNewWorld", "BrightestMelody")
E_EXTRA = ("NicoBokuraNoLive",)
# G (after the merge, tools/plush_skirt_off_legs.py, run on unity/Import): skirt cloth off the legs for
# <µ's girl>BokuraWaImaNoNakaDe, NozomiWinter, UmiWinter, KotoriWinter (user 2026-12-22)

HAIR_KEYS = lambda k: k == "HonokaBokuraNoLive"   # user report; on Brightest Melody the "hair" was the glove
LIMB = {b for t in (ARM, LEG) for s in t.values() for b in s}


def W_of(d, n):
    bi = np.array(d["bi"]).reshape(-1, 2); bw = np.array(d["bw"]).reshape(-1, 2)
    W = np.zeros((n, len(BONES)))
    for k in range(2):
        np.add.at(W, (np.arange(n), bi[:, k]), bw[:, k])
    return W


def merge(key, R, C, N):
    v = np.array(R["v"]).reshape(-1, 3)
    n = len(v)
    WR, WC, WN = W_of(R, n), W_of(C, n), W_of(N, n)
    kk = {}
    rep = np.array([kk.setdefault(tuple(p), i) for i, p in enumerate(np.round(v, 4))])
    adj = {}
    for m in R["materials"]:
        for a, b, c in rep[np.array(m["tris"]).reshape(-1, 3)]:
            for x, y in ((a, b), (b, c), (c, a)):
                if x != y:
                    adj.setdefault(x, set()).add(y); adj.setdefault(y, set()).add(x)
    groups = {}
    for i in range(n):
        groups.setdefault(rep[i], []).append(i)

    def grow(reps, rings):
        s = set(reps)
        front = set(reps)
        for _ in range(rings):
            front = {y for x in front for y in adj.get(x, ()) if y not in s}
            s |= front
        return s

    roots = islands(v, R["materials"])
    limbw = WR[:, list(LIMB)].sum(1)
    take = np.zeros(n, bool)
    why = []
    for r in np.unique(roots):
        sel = np.nonzero(roots == r)[0]
        share = limbw[sel].mean()
        headw = WR[sel, HEAD].mean()
        changed = np.abs(WC[sel] - WR[sel]).max() > 1e-4
        if not changed:
            continue
        c = v[sel].mean(0)
        p = v[sel]; lo, hi = p.min(0), p.max(0)
        both_sides = lo[0] < -0.12 and hi[0] > 0.12 and abs(lo[0] + hi[0]) < 0.25 and hi[0] - lo[0] > 0.5
        diag = float(np.linalg.norm(hi - lo))
        nonlimb = 1.0 - share
        if (len(sel) < 300 and not both_sides and not (diag >= 0.6 and share >= 0.5)
                and share >= 0.02 and nonlimb >= 0.02):
            take[sel] = True; why.append("A piece %d v at (%.2f %.2f %.2f) limb %.0f%%" % (len(sel), *c, 100 * share))
        elif share >= 0.5 and headw > 0.01:
            take[sel] = True; why.append("B limb piece %d v at (%.2f %.2f %.2f) head %.0f%%" % (len(sel), *c, 100 * headw))
    # C: paws_by_geodesic's own changes
    geo = np.nonzero(np.abs(WC - WN).max(1) > 0.05)[0]
    if len(geo):
        reg = grow(set(rep[geo]), 2)
        idx = [i for r_ in reg for i in groups[r_]]
        new = int((~take[idx]).sum())
        take[idx] = True
        if new:
            why.append("C welded paw: %d verts" % new)
    # D: hair over the paws
    if HAIR_KEYS(key):
        for r in np.unique(roots):
            sel = np.nonzero(roots == r)[0]
            if len(sel) < 300 or limbw[sel].mean() > 0.3:
                continue
            for s, (u, l, h) in ARM.items():
                pw = WR[:, [l, h]].sum(1)
                pawv = set(rep[sel[pw[sel] > 0]])
                seen = set()
                for st in sorted(pawv):
                    if st in seen:
                        continue
                    comp, stack = [], [st]; seen.add(st)
                    while stack:
                        x = stack.pop(); comp.append(x)
                        for y in adj.get(x, ()):
                            if y in pawv and y not in seen:
                                seen.add(y); stack.append(y)
                    nbr = {y for x in comp for y in adj.get(x, ()) if y not in pawv}
                    if not nbr:
                        continue
                    hs = np.mean([WR[y, HEAD] > 0.5 for y in nbr])
                    if hs >= 0.8:
                        reg = grow(set(comp), 1)
                        idx = [i for r_ in reg for i in groups[r_]]
                        take[idx] = True
                        why.append("D hair over paw: %d verts at (%.2f %.2f %.2f)" % (len(comp), *v[comp].mean(0)))
    bi = np.array(R["bi"]).reshape(-1, 2).copy(); bw = np.array(R["bw"]).reshape(-1, 2).copy()
    cbi = np.array(C["bi"]).reshape(-1, 2); cbw = np.array(C["bw"]).reshape(-1, 2)
    bi[take] = cbi[take]; bw[take] = cbw[take]
    out = dict(C)
    out["bi"] = [int(x) for x in bi.reshape(-1)]
    out["bw"] = [float(x) for x in bw.reshape(-1)]
    # E: Aqours outfits 1/4/5/7 (user 2026-12-22: their paws were wrong): sleeves, cuffs, gloves and bare arms in
    # the welded piece that ride the head get the arm chain. Nico Bokura no LIVE (user 2026-12-22: "armbands are
    # still connected to her hair"): her armband parts were 29-34% head, same rule
    if (key.startswith(AQOURS) and key.endswith(ARM_FIX_OUTFITS)) or key in E_EXTRA:
        for c in hair_off_arms(out):
            why.append("E " + c)
        for c in arm_parts_by_uv(out, min_diff=0.05, min_head=0.05):
            why.append("E " + c)
    # F: earring bead strings (user 2026-12-22: Nico MT's bottom bead sat on her armband)
    for c in beads_to_head(out):
        why.append("F " + c)
    return out, int(take.sum()), why


def main():
    raw, clean, nogeo, outdir = sys.argv[1:5]
    report = "--report" in sys.argv
    tot = 0
    for key in sorted(os.listdir(clean)):
        f = os.path.join(clean, key, "plush.json")
        if not os.path.isfile(f):
            continue
        R = json.load(open(os.path.join(raw, key, "plush.json")))
        C = json.load(open(f))
        N = json.load(open(os.path.join(nogeo, key, "plush.json")))
        out, nt, why = merge(key, R, C, N)
        os.makedirs(os.path.join(outdir, key), exist_ok=True)
        json.dump(out, open(os.path.join(outdir, key, "plush.json"), "w"))
        tot += nt
        if report and why:
            print("%s: %d of %d verts from the clean-up" % (key, nt, len(R["v"]) // 3))
            for w in why:
                print("   " + w)
    print("merged; verts taken from the clean-up:", tot)


if __name__ == "__main__":
    main()
