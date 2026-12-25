"""A small pure-Python renderer for card pictures of converted costumes.

Draws a PMX model with its own textures: z-buffered triangles, two-tone cel
shading and dark outlines where the depth jumps, on a transparent background.
The arms are lowered from the model's A pose and a gentle smile is applied.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import mathx as mx
import pmx

LIGHT = mx.normalize([-0.35, 0.55, -0.75])      # towards the light (the viewer is at -z)
SHADOW = (0.80, 0.76, 0.88)
OUTLINE = (0.32, 0.24, 0.26)
SMILE = (("にこり", 0.55), ("∧", 0.35), ("笑い", 0.0))


def _rot_z(deg: float) -> mx.Mat:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def _about(p, r: mx.Mat) -> mx.Mat:
    return mx.mul(mx.mul(mx.trs(p, (0, 0, 0), (1, 1, 1)), r), mx.trs([-p[0], -p[1], -p[2]], (0, 0, 0), (1, 1, 1)))


def pose_vertices(model: pmx.Model, arm_down: float = 28.0, elbow_in: float = 8.0,
                  morphs: Sequence[Tuple[str, float]] = SMILE) -> Tuple[List[list], List[list]]:
    """Vertex positions and normals with the arms lowered and *morphs* applied."""
    n = len(model.bones)
    local: List[Optional[mx.Mat]] = [None] * n
    for name, deg in (("左腕", -arm_down), ("右腕", arm_down), ("左ひじ", -elbow_in), ("右ひじ", elbow_in)):
        try:
            b = model.bone_index(name)
        except (KeyError, ValueError):
            continue
        if b >= 0:
            local[b] = _about(model.bones[b].pos, _rot_z(deg))
    deform: List[Optional[mx.Mat]] = [None] * n

    def get(i: int, depth: int = 0) -> mx.Mat:
        if deform[i] is None:
            p = model.bones[i].parent
            base = get(p, depth + 1) if 0 <= p < n and depth < 512 else mx.identity()
            deform[i] = mx.mul(base, local[i]) if local[i] is not None else base
        return deform[i]

    for i in range(n):
        get(i)
    pos = [list(v.pos) for v in model.vertices]
    names = {m.name: m for m in model.morphs}
    for mname, w in morphs:
        mo = names.get(mname)
        if mo is None or mo.kind != 1 or not w:
            continue
        for v, d in mo.offsets:
            p = pos[v]
            p[0] += d[0] * w
            p[1] += d[1] * w
            p[2] += d[2] * w
    out_p, out_n = [], []
    ident = [mx.identity()]
    for k, v in enumerate(model.vertices):
        mats = [(deform[b] if 0 <= b < n else ident[0], w) for b, w in zip(v.bones, v.weights) if w > 0]
        if all(m is ident[0] or m == ident[0] for m, _ in mats):
            out_p.append(pos[k])
            out_n.append(list(v.normal))
            continue
        P = [0.0, 0.0, 0.0]
        N = [0.0, 0.0, 0.0]
        for m, w in mats:
            a = mx.apply(m, pos[k])
            b = mx.apply_dir(m, v.normal)
            for j in range(3):
                P[j] += a[j] * w
                N[j] += b[j] * w
        out_p.append(P)
        out_n.append(mx.normalize(N))
    return out_p, out_n


class Image:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.px = bytearray(w * h * 4)


def render(model: pmx.Model, textures: Dict[str, Tuple[int, int, bytes]], w: int, h: int,
           frame: Tuple[float, float, float], yaw: float = 12.0, supersample: int = 2,
           positions=None, normals=None) -> Image:
    """Draw *model* into a w x h RGBA image. *frame* = (centre x, top y, height) of the
    model-space window shown (x across, y up); the width follows the image's aspect."""
    if positions is None:
        positions, normals = pose_vertices(model)
    ss = supersample
    W, H = w * ss, h * ss
    cx, top, height = frame
    k = H / height
    ca, sa = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    sx, sy, sz = [], [], []
    for p in positions:
        x = p[0] - cx
        z = p[2]
        rx, rz = x * ca + z * sa, -x * sa + z * ca
        sx.append(W / 2 + rx * k)
        sy.append((top - p[1]) * k)
        sz.append(rz)
    nrm = []
    for nv in normals:
        nx, nz = nv[0] * ca + nv[2] * sa, -nv[0] * sa + nv[2] * ca
        nrm.append((nx, nv[1], nz))
    lx, ly, lz = LIGHT
    zbuf = [1e30] * (W * H)
    col = bytearray(W * H * 4)
    verts = model.vertices
    for mat in model.materials:
        if mat.index_count <= 0 or mat.diffuse[3] <= 0.01:
            continue
        tname = model.texture_of(mat)
        tex = textures.get(tname) if tname else None
        if tex is None:
            tw = th = 1
            tpx = bytes(int(max(0.0, min(1.0, c)) * 255) for c in (mat.diffuse[0], mat.diffuse[1], mat.diffuse[2], 1.0))
        else:
            tw, th, tpx = tex
        idx = model.indices[mat.first_index:mat.first_index + mat.index_count]
        for t in range(0, len(idx) - 2, 3):
            a, b, c = idx[t], idx[t + 1], idx[t + 2]
            x0, y0, x1, y1, x2, y2 = sx[a], sy[a], sx[b], sy[b], sx[c], sy[c]
            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if area == 0:
                continue
            ymin = max(0, int(math.ceil(min(y0, y1, y2) - 0.5)))
            ymax = min(H - 1, int(math.floor(max(y0, y1, y2) - 0.5)))
            if ymin > ymax:
                continue
            xmin_t = min(x0, x1, x2)
            xmax_t = max(x0, x1, x2)
            if xmax_t < 0 or xmin_t >= W:
                continue
            inv = 1.0 / area
            z0, z1, z2 = sz[a], sz[b], sz[c]
            ua, va = verts[a].uv
            ub, vb = verts[b].uv
            uc, vc = verts[c].uv
            na, nb, nc = nrm[a], nrm[b], nrm[c]
            la = na[0] * lx + na[1] * ly + na[2] * lz
            lb = nb[0] * lx + nb[1] * ly + nb[2] * lz
            lc = nc[0] * lx + nc[1] * ly + nc[2] * lz
            # barycentric gradients along x and y
            dw0x, dw0y = (y1 - y2) * inv, (x2 - x1) * inv
            dw1x, dw1y = (y2 - y0) * inv, (x0 - x2) * inv
            edges = ((x0, y0, x1, y1), (x1, y1, x2, y2), (x2, y2, x0, y0))
            for py in range(ymin, ymax + 1):
                yc = py + 0.5
                xl, xr = 1e30, -1e30
                for ex0, ey0, ex1, ey1 in edges:
                    if (ey0 <= yc < ey1) or (ey1 <= yc < ey0):
                        xi = ex0 + (yc - ey0) * (ex1 - ex0) / (ey1 - ey0)
                        if xi < xl:
                            xl = xi
                        if xi > xr:
                            xr = xi
                if xl > xr:
                    continue
                pxl = max(0, int(math.ceil(xl - 0.5)))
                pxr = min(W - 1, int(math.floor(xr - 0.5)))
                if pxl > pxr:
                    continue
                xc = pxl + 0.5
                w0 = ((x1 - xc) * (y2 - yc) - (x2 - xc) * (y1 - yc)) * inv
                w1 = ((x2 - xc) * (y0 - yc) - (x0 - xc) * (y2 - yc)) * inv
                row = py * W
                for px in range(pxl, pxr + 1):
                    w2 = 1.0 - w0 - w1
                    z = w0 * z0 + w1 * z1 + w2 * z2
                    o = row + px
                    if z < zbuf[o]:
                        u = w0 * ua + w1 * ub + w2 * uc
                        v = w0 * va + w1 * vb + w2 * vc
                        tx = int((u - math.floor(u)) * tw)
                        ty = int((v - math.floor(v)) * th)
                        ti = (ty * tw + tx) * 4
                        if tpx[ti + 3] >= 128:
                            zbuf[o] = z
                            lit = w0 * la + w1 * lb + w2 * lc
                            f = (lit + 0.05) * 8.0
                            f = 0.0 if f < 0.0 else (1.0 if f > 1.0 else f)
                            o4 = o * 4
                            col[o4] = int(tpx[ti] * (SHADOW[0] + (1.0 - SHADOW[0]) * f))
                            col[o4 + 1] = int(tpx[ti + 1] * (SHADOW[1] + (1.0 - SHADOW[1]) * f))
                            col[o4 + 2] = int(tpx[ti + 2] * (SHADOW[2] + (1.0 - SHADOW[2]) * f))
                            col[o4 + 3] = 255
                    w0 += dw0x
                    w1 += dw1x
    # outlines: where the depth jumps (and along the silhouette)
    thr = 0.25
    edge = bytearray(W * H)
    for py in range(H):
        row = py * W
        for px in range(W):
            o = row + px
            z = zbuf[o]
            for q in ((o + 1) if px + 1 < W else -1, (o + W) if py + 1 < H else -1):
                if q < 0:
                    continue
                zq = zbuf[q]
                if z >= 1e29 and zq >= 1e29:
                    continue
                if abs(z - zq) > thr:
                    edge[o if z < zq else q] = 1
    for o in range(W * H):
        if edge[o]:
            o4 = o * 4
            col[o4] = int(col[o4] * OUTLINE[0])
            col[o4 + 1] = int(col[o4 + 1] * OUTLINE[1])
            col[o4 + 2] = int(col[o4 + 2] * OUTLINE[2])
    # downsample
    img = Image(w, h)
    out = img.px
    n = ss * ss
    for y in range(h):
        for x in range(w):
            r = g = b = al = 0
            for dy in range(ss):
                base = ((y * ss + dy) * W + x * ss) * 4
                for dx in range(ss):
                    i = base + dx * 4
                    a_ = col[i + 3]
                    if a_:
                        r += col[i]
                        g += col[i + 1]
                        b += col[i + 2]
                        al += 1
            o = (y * w + x) * 4
            if al:
                out[o] = r // al
                out[o + 1] = g // al
                out[o + 2] = b // al
                out[o + 3] = al * 255 // n
    return img


def model_frame(positions, head_bone_y: float, top_pad: float = 0.06, ratio: float = 0.62):
    """(centre x, top y, height): from just above the head down to *ratio* of the body."""
    ys = [p[1] for p in positions]
    xs = [p[0] for p in positions]
    top = max(ys)
    bottom = min(ys)
    height = top - bottom
    shown = height * ratio
    return ((max(xs) + min(xs)) / 2, top + height * top_pad, shown * (1 + top_pad))
