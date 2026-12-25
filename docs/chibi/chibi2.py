"""Chibi by per-segment scales (no inheritance of scale, only of joint offsets).
usage: chibi2.py MODEL.pmx OUT.png PRESETS.json"""
import os, sys, json, math
sys.path.insert(0, os.path.expanduser("~/Games/REPO-LoveLive-Semibots/tools"))
import numpy as np, pmx, render
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chibi_view import load_tex

def axis_mat(d, s_len, s_thick):
    d = np.asarray(d, float); d /= np.linalg.norm(d)
    return s_thick*np.eye(3) + (s_len - s_thick)*np.outer(d, d)

def segment_mats(m, spec):
    n = len(m.bones); P = np.array([b.pos for b in m.bones], float)
    idx = {b.name: i for i, b in enumerate(m.bones)}
    child = {}
    for i, b in enumerate(m.bones):
        if b.parent >= 0 and b.parent not in child: child[b.parent] = i
    own = {}
    for name, s in spec.items():
        for side in (("左", "右") if name.startswith("*") else ("",)):
            bn = name.replace("*", side)
            if bn not in idx: print("no bone", bn); continue
            i = idx[bn]
            if isinstance(s, dict):   # {"len":..,"thick":..,"to":childname}
                c = idx[s["to"].replace("*", side)] if "to" in s else child[i]
                own[i] = axis_mat(P[c]-P[i], s["len"], s["thick"])
            elif isinstance(s, list): own[i] = np.diag(s)
            else: own[i] = s*np.eye(3)
    A = [None]*n; J = [None]*n
    def get(i, d=0):
        if A[i] is None:
            p = m.bones[i].parent
            if 0 <= p < n and d < 512:
                get(p, d+1); J[i] = J[p] + A[p] @ (P[i]-P[p]); A[i] = own.get(i, A[p])
            else:
                J[i] = P[i].copy(); A[i] = own.get(i, np.eye(3))
        return A[i]
    for i in range(n): get(i)
    return P, np.array(A), np.array(J)

def chibify(m, spec, arm_down=28.0, morphs=render.SMILE):
    P, A, J = segment_mats(m, spec)
    V = np.array([v.pos for v in m.vertices], float); N = np.array([v.normal for v in m.vertices], float)
    names = {mo.name: mo for mo in m.morphs}
    for mname, w in morphs:
        mo = names.get(mname)
        if mo is None or mo.kind != 1 or not w: continue
        for vi, dd in mo.offsets: V[vi] += np.asarray(dd)*w
    # bake: per bone affine x -> J + A (x - P); then the arm-down pose as rigid rotation about the shoulder (in the new rest)
    n = len(m.bones)
    M = np.zeros((n, 3, 4))
    for b in range(n): M[b, :, :3] = A[b]; M[b, :, 3] = J[b] - A[b] @ P[b]
    rot = np.tile(np.eye(4), (n, 1, 1))
    for nm, deg in (("左腕", -arm_down), ("右腕", arm_down)):
        if nm not in [b.name for b in m.bones]: continue
        i = [b.name for b in m.bones].index(nm); a = math.radians(deg)
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        T = np.eye(4); T[:3, :3] = R; T[:3, 3] = J[i] - R @ J[i]
        # apply to bone i and descendants
        for k in range(n):
            j = k
            while j >= 0 and j != i: j = m.bones[j].parent
            if j == i: rot[k] = T
    outP = np.zeros_like(V); outN = np.zeros_like(N)
    for k, v in enumerate(m.vertices):
        for b, w in zip(v.bones, v.weights):
            if w <= 0 or not (0 <= b < n): continue
            x = M[b, :, :3] @ V[k] + M[b, :, 3]
            x = rot[b, :3, :3] @ x + rot[b, :3, 3]
            nn = rot[b, :3, :3] @ (np.linalg.inv(A[b]).T @ N[k])
            outP[k] += w*x; outN[k] += w*nn
    outN /= np.linalg.norm(outN, axis=1, keepdims=True) + 1e-12
    return outP, outN, J

def tile(m, tex, pos, nrm, w, h, H, ground, yaw=15.0):
    xs = pos[:, 0]
    img = render.render(m, tex, w, h, ((xs.max()+xs.min())/2, ground + H, H*1.0), yaw=yaw, positions=pos.tolist(), normals=nrm.tolist())
    return Image.frombytes("RGBA", (w, h), bytes(img.px))

if __name__ == "__main__":
    path, out, presets = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3]))
    m = pmx.read_file(path); tex = load_tex(path, m)
    res = []
    for name, spec in presets.items():
        pos, nrm, J = chibify(m, spec)
        g = pos[:, 1].min(); top = pos[:, 1].max(); hd = J[[b.name for b in m.bones].index("首")][1]
        res.append((name, pos - [0, g, 0], nrm, top-g))
        print(f"{name}: height {top-g:.2f}, head (neck->top) {top-hd:.2f} = {100*(top-hd)/(top-g):.0f}% -> {(top-g)/(top-hd):.2f} heads")
    w, h = 220, 300
    c = Image.new("RGBA", (w*len(res), h), (235, 235, 240, 255))
    for i, (name, pos, nrm, hh) in enumerate(res):
        # every tile at its own scale (fit); chibi_compare will show real sizes
        c.alpha_composite(tile(m, tex, pos, nrm, w, h, hh*1.04, -hh*0.02), (i*w, 0))
    c.save(out)
