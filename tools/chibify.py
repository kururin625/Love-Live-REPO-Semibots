"""Nendoroid-style chibi of a PMX model, baked: own joint positions, vertices, normals and blend-shape deltas.

Every body segment (bone) gets its own linear map A (scale about its joint); a segment's scale is NOT passed on
to its children, only the joint offsets are: J[i] = J[parent] + A[parent] (P[i] - P[parent]). A vertex goes to
sum_b w_b (J_b + A_b (v - P_b)). The chibi skeleton therefore has plain positions and no scale, and animates
without shear. The scales are fitted per model to the proportions in chibi.json.

Hair: bones whose name contains "Hair" and that hang from the neck instead of the head (long back hair, low
twin tails) are placed as if they hung from the head, so they grow with it; their own scale is chibi.json's
"neckHair" (thickness relative to the head scale, length absolute) so long hair stays above the floor.

Head shape ("headShape", Nendoroid): after the scaling, everything of the head above the eye line is stretched
upwards ("upper"), the face below the eye line is shortened towards the eyes ("lower": short chin, eyes low in a
big round head) and the cheeks are widened ("cheeks"). The face changes apply to what is skinned to the Head bone
itself (face, bangs), not to hair chains. The head size is measured on the skull, not on hats or hair ornaments:
its top is taken "skullR" times the eye-to-neck distance above the eye line.

All of this works in PMX (MMD) space; convert.py turns the result into Unity space.
usage (numbers only): chibify.py MODEL.pmx
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pmx  # noqa: E402

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chibi.json")
NEXT = {"UpperArm": "LowerArm", "LowerArm": "Hand", "UpperLeg": "LowerLeg", "LowerLeg": "Foot"}


def load_config(path=CONFIG):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def human_index(m, human_map):
    """Unity human name -> PMX bone index (from convert.HUMAN), plus 'LowerBody' (下半身)."""
    out = {}
    for i, b in enumerate(m.bones):
        h = human_map.get(b.name)
        if h:
            out[h] = i
        if b.name == "下半身":
            out["LowerBody"] = i
    return out


def _axis(d, s_len, s_thick):
    d = np.asarray(d, float)
    d = d / (np.linalg.norm(d) or 1.0)
    return s_thick * np.eye(3) + (s_len - s_thick) * np.outer(d, d)


def _is_hair(b):
    return "Hair" in b.name or "Hair" in (b.name_en or "") or "髪" in b.name


def _under(m, i, anc):
    while i >= 0:
        if i == anc:
            return True
        i = m.bones[i].parent
    return False


def neck_hair(m, hi):
    """Hair bones that hang from the neck (not from the head)."""
    head, neck = hi.get("Head", -1), hi.get("Neck", -1)
    return {i for i, b in enumerate(m.bones)
            if _is_hair(b) and not _under(m, i, head) and _under(m, i, neck)}


def head_chain(m, hi):
    """The head and everything under it, plus the neck hair."""
    head = hi.get("Head", -1)
    return {i for i in range(len(m.bones)) if _under(m, i, head)} | neck_hair(m, hi)


def _value(x, params):
    if isinstance(x, str):
        name, _, f = x.partition("*")
        return params[name] * (float(f) if f else 1.0)
    return float(x)


def own_maps(m, cfg, params, hi):
    """bone index -> its own 3x3 map, for the segments chibi.json names."""
    P = np.array([b.pos for b in m.bones], float)
    own = {}
    for key, spec in cfg["segments"].items():
        keys = [key.replace("*", s) for s in ("Left", "Right")] if key.startswith("*") else [key]
        for k in keys:
            if k.startswith("mmd:"):
                i = next((n for n, b in enumerate(m.bones) if b.name == k[4:]), -1)
            else:
                i = hi.get(k, -1)
            if i < 0:
                continue
            if isinstance(spec, dict):
                side = "Left" if k.startswith("Left") else "Right"
                nxt = hi.get(side + NEXT[k[len(side):]])
                if nxt is None:
                    continue
                own[i] = _axis(P[nxt] - P[i], _value(spec["len"], params), _value(spec["thick"], params))
            elif isinstance(spec, list):
                own[i] = np.diag([_value(x, params) for x in spec])
            else:
                own[i] = _value(spec, params) * np.eye(3)
    nh = cfg.get("neckHair")
    if nh and "Head" in hi:
        hs = own.get(hi["Head"], np.eye(3))[1, 1]
        for i in neck_hair(m, hi):
            own[i] = np.diag([nh["thick"] * hs, nh["len"], nh["thick"] * hs])
    return own


def segment_maps(m, own, hi):
    n = len(m.bones)
    P = np.array([b.pos for b in m.bones], float)
    head = hi.get("Head", -1)
    nh = neck_hair(m, hi)
    A = [None] * n
    J = [None] * n

    def get(i, depth=0):
        if A[i] is None:
            p = m.bones[i].parent
            if i in nh and p not in nh and head >= 0:
                p = head                      # neck hair root: placed as if it hung from the head
            if 0 <= p < n and depth < 512:
                get(p, depth + 1)
                J[i] = J[p] + A[p] @ (P[i] - P[p])
                A[i] = own.get(i, A[p])
            else:
                J[i] = P[i].copy()
                A[i] = own.get(i, np.eye(3))
        return A[i]

    for i in range(n):
        get(i)
    return P, np.array(A), np.array(J)


def eye_line(hi, J):
    if "LeftEye" in hi and "RightEye" in hi:
        return 0.5 * (J[hi["LeftEye"]][1] + J[hi["RightEye"]][1])
    return J[hi["Head"]][1] + 0.4 * (J[hi["Head"]][1] - J[hi["Neck"]][1])


def _upper(y, eye, f, w=1.0):
    """Head-shape stretch above the eye line; w = how much the point belongs to the head."""
    k = 1.0 + (f - 1.0) * w
    return np.where(y > eye, eye + (y - eye) * k, y)


def _shape(cfg):
    h = dict(upper=1.0, lower=1.0, cheeks=1.0, skullR=1.2)
    h.update(cfg.get("headShape", {}))
    return h


def _measure(cfg, P, A, J, hi, top_v, ground_v):
    """Proportions from joints; head top and ground from the top/bottom vertices (moved by their own bone)."""
    t_b, t_p = top_v
    g_b, g_p = ground_v
    top = J[t_b][1] + (A[t_b] @ (t_p - P[t_b]))[1]
    top = float(_upper(np.array(top), eye_line(hi, J), _shape(cfg)["upper"]))
    g = J[g_b][1] + (A[g_b] @ (g_p - P[g_b]))[1]
    H = top - g
    j = lambda k: J[hi[k]]  # noqa: E731
    neck = j("Neck")[1]
    hip = j("LowerBody")[1] if "LowerBody" in hi else j("Hips")[1]
    return H, {"head": (top - neck) / H, "hip": (hip - g) / H, "leg": (j("LeftUpperLeg")[1] - j("LeftFoot")[1]) / H,
               "torso": (neck - hip) / H, "arm": float(np.linalg.norm(j("LeftHand") - j("LeftUpperArm"))) / H,
               "shoulderW": abs(j("LeftUpperArm")[0] - j("RightUpperArm")[0]) / H}


def fit(m, cfg, human_map):
    """Fit chibi.json's params so the model hits the target proportions. Returns (params, measures, height, loss)."""
    hi = human_index(m, human_map)
    need = ("Neck", "Head", "LeftUpperLeg", "LeftFoot", "LeftHand", "LeftUpperArm", "RightUpperArm")
    if any(k not in hi for k in need):
        raise ValueError("chibi: missing human bones " + str([k for k in need if k not in hi]))
    V = np.array([v.pos for v in m.vertices], float)
    dom = np.array([max(zip(v.weights, v.bones))[1] for v in m.vertices])
    P0 = np.array([b.pos for b in m.bones], float)
    # head top: the skull (a point on the Head bone skullR eye-to-neck distances above the eyes); ground: lowest vertex
    e0, n0 = eye_line(hi, P0), P0[hi["Neck"]][1]
    skull = P0[hi["Head"]].copy()
    skull[1] = e0 + _shape(cfg)["skullR"] * (e0 - n0)
    ig = int(V[:, 1].argmin())
    top_v, ground_v = (hi["Head"], skull), (dom[ig], V[ig])
    names = list(cfg["params"])
    p = np.array([cfg["params"][k][0] for k in names], float)
    lo = np.array([cfg["params"][k][1] for k in names], float)
    hi_ = np.array([cfg["params"][k][2] for k in names], float)
    target = cfg["target"]

    def evaluate(q):
        prm = dict(zip(names, q))
        P, A, J = segment_maps(m, own_maps(m, cfg, prm, hi), hi)
        H, r = _measure(cfg, P, A, J, hi, top_v, ground_v)
        return sum(((r[k] - t) / t) ** 2 for k, t in target.items()), r, H

    best, r, H = evaluate(p)
    step = 0.08
    for _ in range(600):
        improved = False
        for k in range(len(p)):
            for s in (1, -1):
                q = p.copy()
                q[k] = np.clip(q[k] + s * step * (hi_[k] - lo[k]), lo[k], hi_[k])
                l_, r_, H_ = evaluate(q)
                if l_ < best - 1e-10:
                    p, best, r, H, improved = q, l_, r_, H_, True
        if not improved:
            step /= 2
            if step < 1e-3:
                break
    return dict(zip(names, p.tolist())), r, H, best


def bake(m, cfg, params, human_map):
    """Chibi joints (n x 3), vertices, normals and per-vertex linear maps (for blend-shape deltas); PMX space."""
    hi = human_index(m, human_map)
    P, A, J = segment_maps(m, own_maps(m, cfg, params, hi), hi)
    nb, nv = len(m.bones), len(m.vertices)
    V = np.array([v.pos for v in m.vertices], float)
    N = np.array([v.normal for v in m.vertices], float)
    B = np.zeros((nv, 4), int)
    W = np.zeros((nv, 4), float)
    for k, v in enumerate(m.vertices):
        bw = sorted(((w, b) for b, w in zip(v.bones, v.weights) if w > 0 and 0 <= b < nb), reverse=True)[:4]
        for c, (w, b) in enumerate(bw):
            B[k, c], W[k, c] = b, w
    W /= W.sum(1, keepdims=True) + 1e-12
    off = J - np.einsum("bij,bj->bi", A, P)              # x -> A x + off
    L = np.einsum("kc,kcij->kij", W, A[B])                # blended linear part per vertex
    T = np.einsum("kc,kci->ki", W, off[B])
    Vc = np.einsum("kij,kj->ki", L, V) + T
    # head shape (Nendoroid). Per vertex: y' = g(y), x' = cx + (x - cx) * c(y), blended by how much the vertex
    # belongs to the head; L picks up the derivatives so blend-shape deltas and normals follow.
    sh = _shape(cfg)
    eye = eye_line(hi, J)
    hj = hi["Head"]
    chain = np.zeros(nb)
    chain[list(head_chain(m, hi))] = 1.0
    own_head = np.zeros(nb)
    own_head[hj] = 1.0
    for k_ in ("LeftEye", "RightEye"):
        if k_ in hi:
            own_head[hi[k_]] = 1.0
    w_chain = (W * chain[B]).sum(1)
    w_face = (W * own_head[B]).sum(1)
    face = np.array([max(zip(v.weights, v.bones))[1] == hj for v in m.vertices])
    chin = (J[hj][1] + A[hj][1, 1] * (V[face, 1].min() - P[hj][1])) if face.any() else J[hj][1]
    neck = J[hi["Neck"]][1]
    cx = J[hj][0]
    y = Vc[:, 1].copy()
    gy = np.ones(nv)                      # dy'/dy
    # above the eyes: stretch (hair chains too)
    up = y > eye
    ku = 1.0 + (sh["upper"] - 1.0) * w_chain
    Vc[up, 1] = eye + (y[up] - eye) * ku[up]
    gy[up] = ku[up]
    # below the eyes: face shortened towards the eyes; below the chin the shift fades out by the neck joint
    lo_ = (~up) & (w_face > 0)
    kl = 1.0 + (sh["lower"] - 1.0) * w_face
    span = max(eye - chin, 1e-6)
    in_face = lo_ & (y >= chin)
    Vc[in_face, 1] = eye - (eye - y[in_face]) * kl[in_face]
    gy[in_face] = kl[in_face]
    below = lo_ & (y < chin)
    shift = span * (1.0 - kl)                                  # how far the chin moved up
    fade = np.clip((y - neck) / max(chin - neck, 1e-6), 0.0, 1.0)
    Vc[below, 1] = y[below] + shift[below] * fade[below]
    gy[below] = 1.0 + shift[below] / max(chin - neck, 1e-6) * (y[below] > neck)
    # cheeks: wider between the eyes and the chin, most at the middle
    u = np.clip((eye - y) / span, 0.0, 1.0)
    kc = 1.0 + (sh["cheeks"] - 1.0) * w_face * np.sin(np.pi * u)
    Vc[:, 0] = cx + (Vc[:, 0] - cx) * kc
    L = L.copy()
    L[:, 1, :] *= gy[:, None]
    L[:, 0, :] *= kc[:, None]
    J = J.copy()
    hb = np.array(sorted(head_chain(m, hi)), int)
    J[hb, 1] = _upper(J[hb, 1], eye, sh["upper"])
    # material classes: face (head texture, no outline) and hair (head texture, outlined)
    is_face = np.zeros(nv, bool)
    is_hair = np.zeros(nv, bool)
    for mat in m.materials:
        tex = (m.texture_of(mat) or "").lower()
        if "_head" not in tex:
            continue
        idx = np.unique(m.indices[mat.first_index:mat.first_index + mat.index_count])
        (is_hair if (mat.flags & 0x10) else is_face)[idx] = True
    is_hair &= ~is_face
    # whole head wider/deeper ("width", "depth"): a rounder head
    kw = 1.0 + (sh.get("width", 1.0) - 1.0) * w_chain
    kd = 1.0 + (sh.get("depth", 1.0) - 1.0) * w_chain
    cz = J[hj][2]
    Vc[:, 0] = cx + (Vc[:, 0] - cx) * kw
    Vc[:, 2] = cz + (Vc[:, 2] - cz) * kd
    L[:, 0, :] *= kw[:, None]
    L[:, 2, :] *= kd[:, None]
    J[hb, 0] = cx + (J[hb, 0] - cx) * sh.get("width", 1.0)
    J[hb, 2] = cz + (J[hb, 2] - cz) * sh.get("depth", 1.0)
    # bigger eyes ("eyes": [x, y]): the face around each eye grows about the eye's centre, fading out with distance
    es = sh.get("eyes")
    if es and "LeftEye" in hi and "RightEye" in hi:
        cl, cr = J[hi["LeftEye"]].copy(), J[hi["RightEye"]].copy()
        rad = 0.5 * abs(cl[0] - cr[0])
        for c_ in (cl, cr):
            d = np.hypot(Vc[:, 0] - c_[0], Vc[:, 1] - c_[1]) / max(rad, 1e-6)
            f = np.clip((1.15 - d) / 0.5, 0.0, 1.0)
            f = f * f * (3 - 2 * f) * is_face
            kx, ky = 1.0 + (es[0] - 1.0) * f, 1.0 + (es[1] - 1.0) * f
            Vc[:, 0] = c_[0] + (Vc[:, 0] - c_[0]) * kx
            Vc[:, 1] = c_[1] + (Vc[:, 1] - c_[1]) * ky
            L[:, 0, :] *= kx[:, None]
            L[:, 1, :] *= ky[:, None]
    # hair below the chin is shortened ("hairLength"), so a big head does not mean waist-long hair
    hl = sh.get("hairLength", 1.0)
    if hl != 1.0:
        chin2 = eye - (eye - chin) * sh["lower"]
        q = is_hair & (Vc[:, 1] < chin2)
        Vc[q, 1] = chin2 - (chin2 - Vc[q, 1]) * hl
        L[q, 1, :] *= hl
        for i in hb:
            if _is_hair(m.bones[i]) and J[i][1] < chin2:
                J[i, 1] = chin2 - (chin2 - J[i][1]) * hl
    # leg shape: each leg becomes a smooth stubby cone. Around the hip-to-ankle axis the mean radius of the leg's
    # surface is measured per height and replaced by a straight taper ("top" x widest radius at the hip down to
    # "ankle" x the leg's narrowest radius), which removes knee and calf contours; the foot is scaled ("foot").
    ls = cfg.get("legShape")
    if ls:
        for side in ("Left", "Right"):
            if any(side + k not in hi for k in ("UpperLeg", "LowerLeg", "Foot")):
                continue
            iu, il, ift = hi[side + "UpperLeg"], hi[side + "LowerLeg"], hi[side + "Foot"]
            legb = np.zeros(nb)
            legb[[iu, il]] = 1.0
            footb = np.zeros(nb)
            for i in range(nb):
                if _under(m, i, ift):
                    footb[i] = 1.0
            wl = (W * legb[B]).sum(1)
            wf = (W * footb[B]).sum(1)
            top, ank = J[iu], J[ift]
            length = max(top[1] - ank[1], 1e-6)
            t = np.clip((top[1] - Vc[:, 1]) / length, 0.0, 1.0)          # 0 hip .. 1 ankle
            ax = top[None, :] + t[:, None] * (ank - top)[None, :]
            dx, dz = Vc[:, 0] - ax[:, 0], Vc[:, 2] - ax[:, 2]
            r = np.hypot(dx, dz)
            sel = wl > 0.5
            bins = 12
            prof = np.zeros(bins)
            for k in range(bins):
                q = sel & (t >= k / bins) & (t <= (k + 1) / bins)
                prof[k] = np.percentile(r[q], 80) if q.sum() > 3 else np.nan
            good = ~np.isnan(prof)
            if good.sum() < 3:
                continue
            prof = np.interp(np.arange(bins), np.arange(bins)[good], prof[good])
            r_top, r_ank = ls["top"] * prof[1:bins // 2].max(), ls["ankle"] * prof[bins // 2:].min()
            tc = (np.arange(bins) + 0.5) / bins
            kprof = (r_top + (r_ank - r_top) * tc) / np.maximum(prof, 1e-6)
            kv = np.interp(t, tc, kprof)
            k_end = kprof[-1]
            kv = 1.0 + (kv - 1.0) * wl * ls.get("amount", 1.0) + (k_end - 1.0) * wf * ls.get("footFollow", 0.0)
            # the foot keeps the ankle's factor around the axis, then its own scale about the ankle joint
            Vc[:, 0] = ax[:, 0] + dx * kv
            Vc[:, 2] = ax[:, 2] + dz * kv
            L = L.copy()
            L[:, 0, :] *= kv[:, None]
            L[:, 2, :] *= kv[:, None]
            fs = np.array(ls.get("foot", [1.0, 1.0, 1.0]), float)
            kf = 1.0 + (fs[None, :] - 1.0) * wf[:, None]
            Vc[:] = ank[None, :] + (Vc - ank[None, :]) * kf
            L *= kf[:, :, None]
            for i in range(nb):
                if footb[i] and i != ift:
                    J[i] = ank + (J[i] - ank) * fs
    Nc = np.einsum("kji,kj->ki", np.linalg.inv(L), N)    # inverse transpose
    Nc /= np.linalg.norm(Nc, axis=1, keepdims=True) + 1e-12
    return J, Vc, Nc, L


if __name__ == "__main__":
    import convert
    mdl = pmx.read_file(sys.argv[1])
    c = load_config()
    prm, r, H, loss = fit(mdl, c, convert.HUMAN)
    print("params", {k: round(v, 3) for k, v in prm.items()})
    print("measures", {k: round(v, 3) for k, v in r.items()}, "loss", round(loss, 6), "height", round(H * convert.SCALE, 3), "m")
