"""plush_stretch.py IMPORT_DIR OUT_DIR [KEY...]: simulate the whole nesoberi animation (PlushRig.Animate: crawl
stroke, flail, idle kicks, body roll, spine, head nod/turn) on every plush.json, and measure how much each triangle
stretches or squashes (posed edge length / rest edge length, worst over all poses). Parts that get pulled by a bone
they are not attached to stretch a lot (Nico DSOM's tail). Joints bend a little by design.

Prints per nesoberi the worst triangles grouped by area, and renders OUT_DIR/<Key>.png: rest | worst pose, from the
front-left and back-right, triangles coloured by stretch (yellow > 1.25, red > 1.5, purple squashed < 0.7)."""
import json, math, os, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.expanduser("~/Games/REPO-LoveLive-Semibots/tools"))
from puchi_plush import BONES


def euler(x, y, z):
    x, y, z = (math.radians(a) for a in (x, y, z))
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def mats(rots):
    world = []
    for i, (name, parent, pos) in enumerate(BONES):
        L = np.eye(4)
        L[:3, 3] = np.array(pos) - (np.zeros(3) if parent < 0 else np.array(BONES[parent][2]))
        L[:3, :3] = euler(*rots.get(name, (0, 0, 0)))
        world.append(L if parent < 0 else world[parent] @ L)
    out = []
    for i, (name, parent, pos) in enumerate(BONES):
        inv = np.eye(4); inv[:3, 3] = -np.array(pos)
        out.append(world[i] @ inv)
    return np.array(out)


def animate(s, fl, ph, time):
    """PlushRig.Animate (talk, look, map = 0)"""
    idle = (1 - s) * (1 - fl)
    r = {"PL_Body": (0, 0, 4 * s * math.sin(ph) + 6 * fl * math.sin(ph * 0.7)),
         "PL_Spine": (1.5 * idle * math.sin(time * 1.6), 3 * s * math.sin(ph), 0),
         "PL_Head": (-3 * s * math.sin(2 * ph) + 2 * idle * math.sin(time * 0.9) + 8 * fl * math.sin(ph * 1.3),
                     4 * s * math.sin(ph) + 3 * idle * math.sin(time * 0.5),
                     2.5 * idle * math.sin(time * 0.7 + 1) + 6 * fl * math.cos(ph * 0.9))}
    for i, side in ((0, "L"), (1, "R")):
        sg = 1.0 if i == 1 else -1.0
        a = ph + (0 if i == 1 else math.pi)
        l = a + math.pi
        armYaw = -sg * (25 * s * math.sin(a) + 35 * fl * math.sin(a * 1.1) + 4 * idle * math.sin(time * 1.1 + i))
        armLift = sg * (15 * s * max(0.0, math.cos(a)) + 30 * fl * (0.5 + 0.5 * math.sin(a * 0.8 + 1)))
        foreYaw = -sg * (30 * s * (0.5 + 0.5 * math.sin(a - 0.8)) + 25 * fl * (0.5 + 0.5 * math.sin(a * 1.3))
                         + 6 * idle * (0.5 + 0.5 * math.sin(time * 1.3 + i * 2)))
        lazy = 0.5 + 0.5 * math.sin(time * 1.4 + i * 2.2)
        r["PL_Arm" + side] = (0, armYaw, armLift)
        r["PL_Forearm" + side] = (0, foreYaw, 0)
        r["PL_Leg" + side] = (18 * s * math.sin(l) + 25 * fl * math.sin(l * 1.2) + 6 * idle * lazy, sg * 6 * fl * math.sin(l), 0)
        r["PL_Shin" + side] = (30 * s * max(0.0, math.sin(l - 0.7)) + 35 * fl * (0.5 + 0.5 * math.sin(l * 1.4)) + 35 * idle * lazy, 0, 0)
    return r


BLADE = float(os.environ.get("BLADE", "0.12"))   # plush units (~3.6 = 0.55 m): 0.12 = ~2 cm
POSES = []
for s, fl in ((1, 0), (0, 1), (0, 0), (0.5, 0.5)):
    for k in range(16):
        ph = k / 16 * 2 * math.pi
        POSES.append(animate(s, fl, ph * (1.0 if fl == 0 else 1.0), k * 0.7))
MATS = [mats(p) for p in POSES]


def skin(v, bi, bw, M):
    vh = np.c_[v, np.ones(len(v))]
    return sum(bw[:, k:k + 1] * np.einsum("nij,nj->ni", M[bi[:, k]], vh)[:, :3] for k in range(2))


def view(v, yawd, pitchd=-25):
    yaw, p = math.radians(yawd), math.radians(pitchd)
    c, s = math.cos(yaw), math.sin(yaw)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    Rx = np.array([[1, 0, 0], [0, math.cos(p), -math.sin(p)], [0, math.sin(p), math.cos(p)]])
    return v @ (Rx @ Ry).T


def render(path, key, v, posed, tris, stretch, squash):
    W, H, S = 520, 420, 115
    img = Image.new("RGB", (W * 2, H * 2), (255, 255, 255)); dr = ImageDraw.Draw(img)
    light = np.array([0.3, 0.6, 0.75]); light /= np.linalg.norm(light)
    for row, yawd in enumerate((150, -30)):
        for col, verts in enumerate((v, posed)):
            V = view(verts, yawd)
            P = np.c_[col * W + W / 2 + V[:, 0] * S, row * H + H / 2 - V[:, 1] * S + 40]
            for ti in np.argsort(V[tris].mean(1)[:, 2]):
                t = tris[ti]
                a, b, cc = V[t]
                n = np.cross(b - a, cc - a); nn = np.linalg.norm(n)
                shd = 0.55 + 0.45 * abs(n @ light / nn) if nn > 0 else 0.8
                if stretch[ti] > 1.5: base = (215, 30, 30)
                elif squash[ti] < 0.7: base = (150, 60, 200)
                elif stretch[ti] > 1.25: base = (240, 190, 40)
                else: base = (215, 215, 225)
                dr.polygon([tuple(P[i]) for i in t], fill=tuple(int(x * shd) for x in base))
    dr.text((6, 4), key + ": rest | worst pose   front, back   red stretch>1.5  yellow>1.25  purple squashed<0.7", fill=(0, 0, 0))
    img.save(path)


def main():
    imp, out = sys.argv[1], sys.argv[2]
    keys = sys.argv[3:] or sorted(k for k in os.listdir(imp) if os.path.isfile(os.path.join(imp, k, "plush.json")))
    os.makedirs(out, exist_ok=True)
    summary = []
    for key in keys:
        d = json.load(open(os.path.join(imp, key, "plush.json")))
        v = np.array(d["v"]).reshape(-1, 3)
        bi = np.array(d["bi"]).reshape(-1, 2); bw = np.array(d["bw"]).reshape(-1, 2)
        tris = np.array([i for m in d["materials"] for i in m["tris"]]).reshape(-1, 3)
        e = [(0, 1), (1, 2), (2, 0)]
        rest = np.stack([np.linalg.norm(v[tris[:, a]] - v[tris[:, b]], axis=1) for a, b in e], 1)
        ok = rest.min(1) > 1e-5
        stretch = np.ones(len(tris)); squash = np.ones(len(tris)); worst_pose, worst_val = 0, 0
        grow = np.zeros(len(tris))
        for pi, M in enumerate(MATS):
            p = skin(v, bi, bw, M)
            L = np.stack([np.linalg.norm(p[tris[:, a]] - p[tris[:, b]], axis=1) for a, b in e], 1)
            ratio = np.where(ok[:, None], L / np.maximum(rest, 1e-9), 1.0)
            mx, mn = ratio.max(1), ratio.min(1)
            grow = np.maximum(grow, (L - rest).max(1))
            score = np.sum(mx > 1.5) + np.sum(mn < 0.7)
            if score > worst_val:
                worst_val, worst_pose = score, pi
            stretch = np.maximum(stretch, mx); squash = np.minimum(squash, mn)
        bad = (stretch > 1.5) | (squash < 0.7)
        mid = (stretch > 1.25) & ~bad
        blade = (grow > BLADE) & (stretch > 1.5)       # an edge grows by > BLADE units: a visible blade/shard
        # where: the bones of the bad triangles' vertices
        where = {}
        for t in tris[blade]:
            for i in t:
                for k in range(2):
                    if bw[i, k] > 0.04:
                        where[BONES[bi[i, k]][0]] = where.get(BONES[bi[i, k]][0], 0) + 1
        top = ", ".join("%s %d" % kv for kv in sorted(where.items(), key=lambda kv: -kv[1])[:5])
        summary.append((int(blade.sum()), key, int(bad.sum()), float(grow.max()), float(squash.min()), top))
        render(os.path.join(out, key + ".png"), key, v, skin(v, bi, bw, MATS[worst_pose]), tris,
               np.where(blade, 9.0, np.minimum(stretch, 1.49)), np.ones(len(tris)))
    for n, key, m, gmax, smin, top in sorted(summary, reverse=True):
        print("%-28s blades %4d  stretched %4d  max growth %.2f  %s" % (key, n, m, gmax, top))


if __name__ == "__main__":
    main()
