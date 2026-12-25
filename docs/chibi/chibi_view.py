"""Render a PMX as a chibi: per-bone scale about the bone (inherited by children), like the Unity chibi skeleton.
usage: chibi_view.py MODEL.pmx OUT.png [preset]"""
import os, sys, math, json
sys.path.insert(0, os.path.expanduser("~/Games/REPO-LoveLive-Semibots/tools"))
import pmx, render, mathx as mx
from PIL import Image

def deform_positions(m, scales, arm_down=28.0, morphs=render.SMILE):
    n = len(m.bones); local = [None]*n
    def S(s):
        sx, sy, sz = (s, s, s) if isinstance(s, (int, float)) else s
        return [[sx,0,0,0],[0,sy,0,0],[0,0,sz,0],[0,0,0,1]]
    for name, deg in (("左腕", -arm_down), ("右腕", arm_down)):
        try: b = m.bone_index(name)
        except (KeyError, ValueError): continue
        local[b] = render._about(m.bones[b].pos, render._rot_z(deg))
    for name, s in scales.items():
        try: b = m.bone_index(name)
        except (KeyError, ValueError): print("no bone", name); continue
        M = render._about(m.bones[b].pos, S(s))
        local[b] = mx.mul(local[b], M) if local[b] is not None else M
    deform = [None]*n
    def get(i, d=0):
        if deform[i] is None:
            p = m.bones[i].parent
            base = get(p, d+1) if 0 <= p < n and d < 512 else mx.identity()
            deform[i] = mx.mul(base, local[i]) if local[i] is not None else base
        return deform[i]
    for i in range(n): get(i)
    # reuse pose_vertices' skinning by temporarily swapping in our matrices
    pos = [list(v.pos) for v in m.vertices]
    names = {mo.name: mo for mo in m.morphs}
    for mname, w in morphs:
        mo = names.get(mname)
        if mo is None or mo.kind != 1 or not w: continue
        for v, dd in mo.offsets:
            for j in range(3): pos[v][j] += dd[j]*w
    P_, N_ = [], []
    for k, v in enumerate(m.vertices):
        P = [0.0]*3; N = [0.0]*3
        for b, w in zip(v.bones, v.weights):
            if w <= 0 or not (0 <= b < n): continue
            a = mx.apply(deform[b], pos[k]); c = mx.apply_dir(deform[b], v.normal)
            for j in range(3): P[j] += a[j]*w; N[j] += c[j]*w
        P_.append(P); N_.append(mx.normalize(N))
    return P_, N_

def load_tex(path, m):
    d = os.path.dirname(path); tex = {}
    for t in m.textures:
        f = os.path.join(d, t.replace("\\", "/"))
        if os.path.exists(f):
            im = Image.open(f).convert("RGBA"); tex[t] = (im.width, im.height, im.tobytes())
    return tex

def full(m, tex, pos, nrm, w=256, h=360, yaw=15.0):
    ys = [p[1] for p in pos]; xs = [p[0] for p in pos]
    top, bot = max(ys), min(ys); H = (top-bot)*1.06
    img = render.render(m, tex, w, h, ((max(xs)+min(xs))/2, top+H*0.03, H), yaw=yaw, positions=pos, normals=nrm)
    return Image.frombytes("RGBA", (w, h), bytes(img.px)), top-bot

if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]
    presets = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {"current": {"頭": 2.1}}
    m = pmx.read_file(path); tex = load_tex(path, m)
    tiles = []
    for name, sc in presets.items():
        pos, nrm = deform_positions(m, sc)
        im, hgt = full(m, tex, pos, nrm); tiles.append(im); print(name, "height", round(hgt, 3))
    c = Image.new("RGBA", (256*len(tiles), 360), (235, 235, 240, 255))
    for i, t in enumerate(tiles): c.alpha_composite(t, (i*256, 0))
    c.save(out)
