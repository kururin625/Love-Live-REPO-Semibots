"""Build the chibi (Smol) form of a model in Blender.

    blender -b --python blender_chibi.py -- MODEL.pmx OUTDIR [--config chibi_blender.json] [--no-render]

Reads the PMX, builds mesh + armature + shape keys in Blender, poses the armature into chibi proportions
(every body segment has its own scale; children only follow the joint positions), reshapes the head with a
lattice, smooths the joints, and writes to OUTDIR:
    chibi.npz    joints (bones x 3), verts, normals, shape_<i> deltas: PMX space, PMX vertex/bone order
    chibi.blend  the scene, to look at or edit by hand
    chibi_front.png / chibi_side.png / chibi_34.png   renders
Coordinates: PMX (x, y up, z back; left-handed) <-> Blender (x, -y front, z up): (x, y, z) -> (x, z, y).
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pmx  # noqa: E402

DEFAULTS = {
    # Nendoroid look (reference: the official Love Live! Nendoroids): the head is half the figure and wider than
    # tall, the eyes are large and sit low, there is hardly any chin; small body, narrow shoulders, short chunky
    # legs with small feet, short arms.
    "target": {"head": 0.58, "leg": 0.2, "arm": 0.15},     # shares of the height (ground -> top of the skull)
    "head_scale": 3.3,          # head size against the original; fixes how thick the body looks next to it
    "leg_thick": 1.25,          # legs are plain cylinders: see leg_radius / leg_taper
    "leg_radius": 0.95, "leg_taper": 0.12,
    "arm_thick": 1.8,
    "torso_wide": 1.05,
    "hand": 1.6, "finger_len": 0.2, "finger_thick": 2.3,
    "palm": [0.8, 0.72, 1.45],  # the palm against `hand`: length, width, thickness - a small round mitt   # short stubby hands
    "foot": [1.2, 0.9, 1.05],
    "shoulder_in": 0.75,        # shoulder width factor
    "neck": 0.08, "neck_thick": 0.6,
    "breast_depth": 0.55,
    "neck_hair": {"thick": 1.0, "len": 1.0},      # hanging hair keeps its thickness: it is shortened, not shrunk
    "hair_floor": 0.2,
    # a long lock keeps its size down to `keep` of its allowed length; the rest of it is gathered into a tip that
    # narrows to `tip` of its thickness: hair cut short, the way the figures have it, instead of hair squashed
    "hair_cut": {"keep": 0.55, "tip": 0.2, "out": 0.85, "back": 0.5},   # out/back: how far a lock may swing sideways / backwards
    # lattice over the head: wide = overall width, deep = depth, chin = height of the face from chin to below the
    # eyes, eyes = height of the band around the eyes (bigger eyes), crown = above, cheeks = extra width at mouth height
    # flat = depth of the front of the head (a flat face), round = how far the chin tip is lifted (a round jaw)
    # False: the model's own head, only scaled up (no lattice reshape, no base head, no painted face)
    "head_rebuild": False,
    "head_shape": {"wide": 1.22, "deep": 1.1, "chin": 0.55, "eyes": 1.38, "crown": 0.95, "cheeks": 1.16,
                   "flat": 0.72, "round": 0.16},
    # the face is rebuilt on a smooth rounded block (superellipsoid, exponent n: higher = flatter front, squarer
    # jaw): relief = how much of the original relief (nose, lips, eye sockets) is kept, eye_zoom = eye size,
    # eye_reach = radius of the zoom in eye-distances from the eye's centre
    # the painted face: eye_size = height of the iris, eye_z / mouth_z = heights above the chin (all as shares of
    # the head's height), eye_x = eye centres as a share of the head's half width, mouth = mouth size against the eyes
    "face": {"eye_size": 0.165, "eye_aspect": 1.35, "eye_x": 0.42, "eye_z": 0.28, "mouth": 0.75, "mouth_z": 0.115, "blush": 0.35, "texture": 1024,
             "fringe": 0.27},     # how far above (+) or below (-) the old brow line the fringe ends, share of the head
    # the base chibi head (jaeysart's Sitting Chibi example): scale against the face's width, offsets in base units
    # the base chibi head (see BASES): scale against the face's width, offsets in base units
    "base": {"model": "sitting", "levels": 2, "scale": 0.97, "wide": 1.0, "deep": 1.0, "tall": 1.14, "y": 0.0, "z": 0.0,
             "flat": 1.0, "hair_gap": 0.05, "sink": 0.05, "trim_gap": 0.03, "trim_min": 0.72},
    # the body is fitted to the base body (chibi.blend): limb radius and chest half-width as shares of the base head's
    # half-width (measured on the base: legs 0.16, arms 0.083, chest 0.37; a little more here for the clothes)
    "fit": {"leg_r": 0.18, "arm_r": 0.1, "chest_w": 0.42, "rounds": 0},
    "smooth": {"factor": 0.6, "iterations": 8},
    "height": 0.6,
}


def P(p):
    return Vector((p[0], p[2], p[1]))


def is_hair(b):
    return "髪" in b.name or "Hair" in b.name or "hair" in b.name


def cylinder_legs(model, cfg):
    """Rest positions (PMX space, n x 3) with the legs turned into plain, slightly tapered cylinders:
    around the hip-to-ankle axis every slice is scaled to the same radius."""
    names = [b.name for b in model.bones]
    V = np.array([v.pos for v in model.vertices], dtype=float)
    for side in "左右":
        if side + "足" not in names or side + "足首" not in names:
            continue
        hip, ank = np.array(model.bones[names.index(side + "足")].pos), np.array(model.bones[names.index(side + "足首")].pos)
        legb = {names.index(side + n) for n in ("足", "ひざ") if side + n in names}
        for i, b in enumerate(model.bones):           # twist/helper bones under the leg, but not the foot
            if b.parent in legb and "足首" not in b.name and "Skirt" not in b.name and "スカート" not in b.name:
                legb.add(i)
        w = np.array([sum(wt for bi, wt in zip(v.bones, v.weights) if bi in legb and wt > 0) for v in model.vertices])
        sel = np.nonzero(w > 0)[0]
        if len(sel) < 20:
            continue
        ax = ank - hip
        L = np.linalg.norm(ax)
        ax /= L
        rel = V[sel] - hip
        t = rel @ ax / L
        radial = rel - np.outer(rel @ ax, ax)
        r = np.linalg.norm(radial, axis=1)
        bins = np.clip((t * 24).astype(int), 0, 23)
        strong = w[sel] > 0.6
        prof = np.array([np.percentile(r[(bins == k) & strong], 80) if ((bins == k) & strong).sum() >= 6 else np.nan for k in range(24)])
        ok = ~np.isnan(prof)
        if ok.sum() < 6:
            continue
        prof = np.interp(np.arange(24), np.nonzero(ok)[0], prof[ok])
        prof = np.convolve(np.pad(prof, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        R0 = cfg["leg_radius"] * np.median(prof[3:12])
        tc = np.clip(t, 0, 1)
        target = R0 * (1 - cfg["leg_taper"] * tc)
        cur = np.interp(tc * 24 - 0.5, np.arange(24), prof)
        f = 1 + (target / np.maximum(cur, 1e-6) - 1) * w[sel]
        V[sel] = hip + np.outer(rel @ ax, ax) + radial * f[:, None]
    return V


def build(model, path, rest):
    """Mesh object + armature object (all bones point up, so bone space = world axes), textures, shape keys."""
    verts = [P(p) for p in rest]
    nb = len(model.bones)
    mesh = bpy.data.meshes.new("chibi")
    idx = model.indices
    faces = [(idx[i], idx[i + 2], idx[i + 1]) for i in range(0, len(idx) - 2, 3)]
    mesh.from_pydata(verts, [], faces)
    if len(mesh.vertices) != len(verts) or len(mesh.polygons) != len(faces):
        raise SystemExit("mesh build changed the topology")
    uv = mesh.uv_layers.new(name="uv")
    uvs = np.array([(v.uv[0], 1.0 - v.uv[1]) for v in model.vertices], dtype=np.float32)
    loops = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loops)
    uv.data.foreach_set("uv", uvs[loops].ravel())
    # materials (emission of the texture: flat anime look)
    d = os.path.dirname(path)
    face_mat = np.zeros(len(faces), dtype=np.int32)
    for mi, mat in enumerate(model.materials):
        face_mat[mat.first_index // 3:(mat.first_index + mat.index_count) // 3] = mi
        bm = bpy.data.materials.new(mat.name or "mat%d" % mi)
        bm.use_nodes = True
        nt = bm.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        tname = model.texture_of(mat)
        f = os.path.join(d, tname.replace("\\", "/")) if tname else None
        if f and os.path.exists(f):
            tex = nt.nodes.new("ShaderNodeTexImage")
            tex.image = bpy.data.images.load(f, check_existing=True)
            em = nt.nodes.new("ShaderNodeEmission")
            tr = nt.nodes.new("ShaderNodeBsdfTransparent")
            mix = nt.nodes.new("ShaderNodeMixShader")
            nt.links.new(tex.outputs["Color"], em.inputs["Color"])
            nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
            nt.links.new(tr.outputs[0], mix.inputs[1])
            nt.links.new(em.outputs[0], mix.inputs[2])
            nt.links.new(mix.outputs[0], out.inputs["Surface"])
            bm.blend_method = "CLIP"
        bm.use_backface_culling = False
        mesh.materials.append(bm)
    mesh.polygons.foreach_set("material_index", face_mat)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    ob = bpy.data.objects.new("Chibi", mesh)
    bpy.context.collection.objects.link(ob)

    arm = bpy.data.armatures.new("ChibiArmature")
    ao = bpy.data.objects.new("ChibiArmature", arm)
    bpy.context.collection.objects.link(ao)
    bpy.context.view_layer.objects.active = ao
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = []
    for i, b in enumerate(model.bones):
        eb = arm.edit_bones.new("b%03d" % i)
        eb.head = P(b.pos)
        eb.tail = P(b.pos) + Vector((0, 0, 0.5))
        eb.roll = 0
        ebs.append(eb)
    for i, b in enumerate(model.bones):
        if 0 <= b.parent < nb:
            ebs[i].parent = ebs[b.parent]
            ebs[i].use_connect = False
        ebs[i].inherit_scale = "NONE"
    bpy.ops.object.mode_set(mode="OBJECT")

    groups = [ob.vertex_groups.new(name="b%03d" % i) for i in range(nb)]
    per = {}
    for vi, v in enumerate(model.vertices):
        for bi, w in zip(v.bones, v.weights):
            if w > 0 and 0 <= bi < nb:
                per.setdefault((bi, round(w, 4)), []).append(vi)
    for (bi, w), vs in per.items():
        groups[bi].add(vs, w, "ADD")

    ob.shape_key_add(name="Basis")
    shape_names = []
    for mo in model.morphs:
        if mo.kind != 1:
            continue
        kb = ob.shape_key_add(name="s%03d" % len(shape_names))
        for vi, dlt in mo.offsets:
            kb.data[vi].co = kb.data[vi].co + P(dlt)
        shape_names.append(mo.name)
    return ob, ao, shape_names


def segment_maps(model, cfg):
    """Per bone: its own 3x3 map in Blender world axes (None = take the parent's), from the config."""
    idx = {b.name: i for i, b in enumerate(model.bones)}
    Pb = np.array([list(P(b.pos)) for b in model.bones])
    nb = len(model.bones)

    def has(n):
        return n in idx

    def top_of(i):   # highest vertex bound to bone i or below it
        return None

    # ---- measures of the original (Blender axes: z up)
    V = np.array([list(P(v.pos)) for v in model.vertices])
    ground, top = V[:, 2].min(), V[:, 2].max()
    neck = Pb[idx["首"]][2]
    head_j = Pb[idx["頭"]][2]
    hip = (Pb[idx["左足"]][2] + Pb[idx["右足"]][2]) / 2
    ankle = Pb[idx["左足首"]][2]
    knee = Pb[idx["左ひざ"]][2]
    # top of the skull, not of ornaments: from the eyes, 1.15 x the eye-to-neck distance up
    eye = Pb[idx["左目"]][2] if has("左目") else head_j + 0.6 * (top - head_j)
    skull = min(top, eye + 1.15 * (eye - neck))
    arm_len = np.linalg.norm(Pb[idx["左ひじ"]] - Pb[idx["左腕"]]) + np.linalg.norm(Pb[idx["左手首"]] - Pb[idx["左ひじ"]])

    t = cfg["target"]
    sh = cfg["head_scale"]
    hsz = cfg["head_shape"]
    e_ = 0.38 * (eye - head_j)
    head_z = (eye - head_j - e_) * hsz["chin"] + 2 * e_ * hsz["eyes"] + max(0.0, skull - eye - e_) * hsz["crown"]
    head_h = sh * head_z + cfg["neck"] * (head_j - neck)                  # neck joint -> skull top
    total = head_h / t["head"]
    leg_h = t["leg"] * total                                              # ground -> hip joint
    torso_h = total - head_h - leg_h                                      # hip joint -> neck joint
    foot = cfg["foot"]
    ankle_h = foot[1] * (ankle - ground)
    s_leg = (leg_h - ankle_h) / (hip - ankle)
    s_torso = torso_h / (neck - hip)
    s_arm = t["arm"] * total / arm_len
    info = {"skull_orig": skull, "head_scale": sh, "leg": s_leg, "torso": s_torso, "arm": s_arm, "total": total,
            "orig": {"height": top - ground, "head": skull - head_j, "leg": hip - ground, "torso": neck - hip, "arm": arm_len}}

    def along(i, j, s_len, s_thick):
        d = Pb[j] - Pb[i]
        d = d / np.linalg.norm(d)
        return s_thick * np.eye(3) + (s_len - s_thick) * np.outer(d, d)

    tw = cfg["torso_wide"]
    own = {}
    own[idx["頭"]] = sh * np.eye(3)
    own[idx["首"]] = np.diag([cfg["neck_thick"], cfg["neck_thick"], cfg["neck"]])
    for n in ("上半身", "上半身1", "上半身2", "上半身3", "下半身", "腰"):
        if has(n):
            own[idx[n]] = np.diag([tw, tw, s_torso])
    if has("BreastSize"):
        own[idx["BreastSize"]] = np.diag([tw, tw * cfg["breast_depth"], s_torso])
    for side in "左右":
        own[idx[side + "足"]] = np.diag([cfg["leg_thick"], cfg["leg_thick"], s_leg])
        own[idx[side + "ひざ"]] = np.diag([cfg["leg_thick"], cfg["leg_thick"], s_leg])
        own[idx[side + "足首"]] = np.diag([foot[0], foot[2], foot[1]])
        if has(side + "肩"):
            own[idx[side + "肩"]] = np.diag([cfg["shoulder_in"], 1.0, 1.0])
        own[idx[side + "腕"]] = along(idx[side + "腕"], idx[side + "ひじ"], s_arm, cfg["arm_thick"])
        own[idx[side + "ひじ"]] = along(idx[side + "ひじ"], idx[side + "手首"], s_arm, cfg["arm_thick"])
        own[idx[side + "手首"]] = cfg["hand"] * np.eye(3)
        mid, ind, lit = side + "中指１", side + "人指１", side + "小指１"
        if has(mid) and has(ind) and has(lit):
            dl = Pb[idx[mid]] - Pb[idx[side + "手首"]]
            dl /= np.linalg.norm(dl)
            dw = Pb[idx[ind]] - Pb[idx[lit]]
            dw -= dl * (dw @ dl)
            dw /= np.linalg.norm(dw)
            dn = np.cross(dl, dw)
            pm = cfg["palm"]
            own[idx[side + "手首"]] = cfg["hand"] * (pm[0] * np.outer(dl, dl) + pm[1] * np.outer(dw, dw) + pm[2] * np.outer(dn, dn))
        for i, b in enumerate(model.bones):
            if "指" in b.name and b.name.startswith(side):
                ch = [j for j, c in enumerate(model.bones) if c.parent == i]
                j, k = (i, ch[0]) if ch else (b.parent, i)
                if np.linalg.norm(Pb[k] - Pb[j]) > 1e-6:
                    own[i] = cfg["hand"] * along(j, k, cfg["finger_len"], cfg["finger_thick"])
    # hair hanging from the neck / torso instead of the head: sized with the head, a little slimmer and shorter
    nh = cfg["neck_hair"]
    head_i = idx["頭"]

    def under(i, anc):
        while i >= 0:
            if i == anc:
                return True
            i = model.bones[i].parent
        return False

    for i, b in enumerate(model.bones):
        if is_hair(b) and not under(i, head_i) and not (0 <= b.parent < nb and is_hair(model.bones[b.parent])):
            own[i] = np.diag([sh * nh["thick"], sh * nh["thick"], sh * nh["len"]])
    info["eye_z"], info["neck_z"], info["head_i"] = eye, neck, head_i
    info["ground_orig"] = ground
    shorten_hair(model, own, Pb, cfg, total, ground)
    return own, Pb, info


def solve(model, own, Pb):
    nb = len(model.bones)
    A = [None] * nb
    J = [None] * nb
    for i in sorted(range(nb), key=lambda i: _depth(model, i)):
        p = model.bones[i].parent
        if 0 <= p < nb:
            J[i] = J[p] + A[p] @ (Pb[i] - Pb[p])
            A[i] = own.get(i, A[p])
        else:
            J[i] = Pb[i].copy()
            A[i] = own.get(i, np.eye(3))
    return np.array(A), np.array(J)


def shorten_hair(model, own, Pb, cfg, total, ground):
    """Hair chains (a hair bone whose parent is not hair) that would hang below the hair floor get shorter."""
    nb = len(model.bones)
    A, J = solve(model, own, Pb)
    # the chibi's ground: the legs shrink towards the hips, so the feet end up well above the original ground
    zs = [(J[bi] + A[bi] @ (np.array(list(P(v.pos))) - Pb[bi]))[2] for v in model.vertices
          for w, bi in [max(zip(v.weights, v.bones))] if w > 0 and not is_hair(model.bones[bi]) and bi not in ()]
    ground = min(zs)
    floor = ground + cfg["hair_floor"] * total
    roots = [i for i, b in enumerate(model.bones) if is_hair(b) and not (0 <= b.parent < nb and is_hair(model.bones[b.parent]))]
    root_of = {}
    for i in range(nb):
        j = i
        while j >= 0 and j not in roots:
            j = model.bones[j].parent
        if j >= 0:
            root_of[i] = j
    low = {}
    for v in model.vertices:
        best = max(zip(v.weights, v.bones))
        bi = best[1]
        if best[0] <= 0 or bi not in root_of:
            continue
        q = J[bi] + A[bi] @ (np.array(list(P(v.pos))) - Pb[bi])
        r = root_of[bi]
        if r not in low or q[2] < low[r][2]:
            low[r] = q
    head_i = [b.name for b in model.bones].index("頭")

    def under_head(i):
        while i >= 0:
            if i == head_i:
                return True
            i = model.bones[i].parent
        return False

    for r, q in low.items():
        if not under_head(r):
            continue                  # locks that hang from the neck are cut to length afterwards: see trim_hair
        if q[2] < floor and J[r][2] > floor:
            # shorten ALONG the lock (root -> its lowest point), keeping its thickness: shorter hair, not smaller hair
            d = q - J[r]
            n = np.linalg.norm(d)
            d = d / n
            f = (J[r][2] - floor) / (J[r][2] - q[2])
            own[r] = (np.eye(3) + (f - 1.0) * np.outer(d, d)) @ A[r]


def trim_hair(model, base, J, cfg, ground, total):
    """Long locks that hang from the neck (twin tails, long back hair) are cut to length: down to `keep` of the
    allowed length a lock is left exactly as it is, at the head's scale, and the rest of it is gathered into a
    pointed tip that ends at the hair floor. Works on the finished vertices; returns (vertices, joints)."""
    hc = cfg["hair_cut"]
    nb = len(model.bones)
    names = [b.name for b in model.bones]
    head_i = names.index("頭")
    kids = {}
    for i, b in enumerate(model.bones):
        if is_hair(b) and 0 <= b.parent < nb:
            kids.setdefault(b.parent, []).append(i)

    def under_head(i):
        while i >= 0:
            if i == head_i:
                return True
            i = model.bones[i].parent
        return False

    floor = ground + cfg["hair_floor"] * total
    out, Jn = base.copy(), np.array(J, dtype=float).copy()
    dom = np.array([max(zip(v.weights, v.bones))[1] for v in model.vertices])
    done = 0
    for i, b in enumerate(model.bones):
        if not is_hair(b) or under_head(i):
            continue
        p = b.parent
        if 0 <= p < nb and is_hair(model.bones[p]) and len(kids.get(p, [])) == 1:
            continue                                  # not the start of a lock
        chain = [i]
        while len(kids.get(chain[-1], [])) == 1:
            chain.append(kids[chain[-1]][0])
        pts = np.array([J[c] for c in chain], dtype=float)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        keepseg = seg > 1e-6
        if keepseg.sum() < 2 or pts[-1][2] > pts[0][2]:
            continue
        old_pts, old_seg = pts, seg
        old_cum = np.concatenate([[0.0], np.cumsum(old_seg)])
        # the lock hangs closer to the body: its sideways and backwards swing is reduced (the arc lengths are kept)
        dirs = np.diff(pts, axis=0) * np.array([hc["out"], hc["back"], 1.0])
        dirs = dirs / np.maximum(np.linalg.norm(dirs, axis=1), 1e-9)[:, None] * seg[:, None]
        pts = np.concatenate([pts[:1], pts[:1] + np.cumsum(dirs, axis=0)])
        if pts[0][2] <= floor:
            continue
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        L = cum[-1]
        # arc length at which the lock reaches the floor
        cut = L
        for k in range(len(seg)):
            if pts[k + 1][2] < floor <= pts[k][2] and seg[k] > 1e-6:
                cut = cum[k] + seg[k] * (pts[k][2] - floor) / (pts[k][2] - pts[k + 1][2])
                break
        a = hc["keep"] * cut
        if pts[:, 2].min() >= floor:
            cut, a = L * 1.2, L * 1.2                 # short enough: only draped, not cut

        def point(sv):
            sv = np.clip(sv, 0, L)
            k = np.clip(np.searchsorted(cum, sv, side="right") - 1, 0, len(seg) - 1)
            t = np.where(seg[k] > 1e-6, (sv - cum[k]) / np.maximum(seg[k], 1e-6), 0.0)
            return pts[k] + (pts[k + 1] - pts[k]) * t[:, None]

        def remap(sv):
            return np.where(sv <= a, sv, a + (cut - a) * (1 - np.exp(-(sv - a) / (cut - a) * 1.6)) / (1 - np.exp(-(max(L * 1.15, cut) - a) / (cut - a) * 1.6)))

        cset = set(chain)
        sel = np.nonzero(np.isin(dom, chain))[0]
        if not len(sel):
            continue
        V = base[sel]
        # arc coordinate of every vertex: nearest point of the chain (the last piece goes on past the end bone)
        best_d, best_s = np.full(len(sel), 1e18), np.zeros(len(sel))
        for k in range(len(seg)):
            if seg[k] <= 1e-6:
                continue
            d = (old_pts[k + 1] - old_pts[k]) / seg[k]
            t = (V - old_pts[k]) @ d
            t = np.clip(t, 0, seg[k] * (3.0 if k == len(seg) - 1 else 1.0))
            dist = np.linalg.norm(V - (old_pts[k] + np.outer(t, d)), axis=1)
            better = dist < best_d
            best_d[better], best_s[better] = dist[better], cum[k] + t[better]
        s0 = best_s
        s1 = np.minimum(remap(s0), cut)

        def old_point(sv):
            sv = np.clip(sv, 0, L)
            k = np.clip(np.searchsorted(cum, sv, side="right") - 1, 0, len(seg) - 1)
            t = np.where(seg[k] > 1e-6, (sv - cum[k]) / np.maximum(seg[k], 1e-6), 0.0)
            return old_pts[k] + (old_pts[k + 1] - old_pts[k]) * t[:, None]
        anchor0 = old_point(np.minimum(s0, L)) + np.where((s0 > L)[:, None], (old_pts[-1] - old_pts[-2]) / seg[-1] * (s0 - L)[:, None], 0.0)
        u = np.clip((s1 - a) / max(cut - a, 1e-6), 0, 1)
        taper = 1 - (1 - hc["tip"]) * u ** 1.5
        wc = np.array([sum(w for bi, w in zip(model.vertices[vi].bones, model.vertices[vi].weights) if bi in cset and w > 0) for vi in sel])
        new = point(s1) + (V - anchor0) * taper[:, None]
        out[sel] = V + (new - V) * np.clip(wc, 0, 1)[:, None]
        Jn[chain] = point(np.minimum(remap(cum), cut))
        done += 1
    return out, Jn, done


def measure_fit(model, cfg, own, Pb):
    """Limb radii and chest half-width of the chibi (linear skinning on the dominant bone), as shares of the base
    head's half-width it will get."""
    A, J = solve(model, own, Pb)
    names = [b.name for b in model.bones]
    V = np.array([list(P(v.pos)) for v in model.vertices])
    dom = np.array([max(zip(v.weights, v.bones))[1] for v in model.vertices])
    dw = np.array([max(v.weights) for v in model.vertices])
    X = J[dom] + np.einsum("nij,nj->ni", A[dom], V - Pb[dom])
    fv, eyes, skin, _ = face_vertices(model)
    S = X[skin]
    y0, y1 = S[:, 1].min(), S[:, 1].max()
    wf = np.abs(S[S[:, 1] < y0 + 0.55 * (y1 - y0)][:, 0]).max()
    hw = wf * cfg["base"]["scale"] * cfg["base"]["wide"]

    def limb(bones, a, b):
        sel = np.isin(dom, [names.index(n) for n in bones if n in names]) & (dw > 0.6)
        if sel.sum() < 10:
            return None
        ax = J[names.index(b)] - J[names.index(a)]
        L = np.linalg.norm(ax)
        ax = ax / L
        rel = X[sel] - J[names.index(a)]
        t = rel @ ax
        r = np.linalg.norm(rel - np.outer(t, ax), axis=1)
        r = r[(t > 0.1 * L) & (t < 0.9 * L)]
        return float(np.percentile(r, 75)) if len(r) > 5 else None

    out = {}
    lr = [limb([sd + "足", sd + "ひざ"], sd + "足", sd + "足首") for sd in "左右"]
    ar = [limb([sd + "腕", sd + "ひじ"] + [n for n in names if n.startswith(sd) and "捩" in n], sd + "腕", sd + "手首") for sd in "左右"]
    lr, ar = [x for x in lr if x], [x for x in ar if x]
    if lr:
        out["leg_r"] = np.mean(lr) / hw
    if ar:
        out["arm_r"] = np.mean(ar) / hw
    ch = "上半身2" if "上半身2" in names else "上半身"
    sel = (dom == names.index(ch)) & (dw > 0.6)
    if sel.sum() > 10:
        out["chest_w"] = float(np.percentile(np.abs(X[sel][:, 0]), 90)) / hw
    return out


def pose(model, ao, own, Pb):
    """Give every bone its world matrix [A | J]: A = own map or the parent's, J = parent's J + A_parent (P - P_parent)."""
    nb = len(model.bones)
    A, J = solve(model, own, Pb)
    order = sorted(range(nb), key=lambda i: _depth(model, i))
    # rest matrix of every bone = bone-up frame at P; pose matrix = affine(A, J) * rest
    for i in order:
        pb = ao.pose.bones["b%03d" % i]
        rest = ao.data.bones["b%03d" % i].matrix_local
        M = Matrix.Identity(4)
        for r in range(3):
            for c in range(3):
                M[r][c] = A[i][r][c]
            M[r][3] = J[i][r] - sum(A[i][r][c] * Pb[i][c] for c in range(3))
        pb.matrix = M @ rest
        bpy.context.view_layer.update()
    return np.array(A), np.array(J)


def _depth(model, i):
    d = 0
    while 0 <= model.bones[i].parent < len(model.bones) and d < 512:
        i = model.bones[i].parent
        d += 1
    return d


def head_lattice(ob, model, A, J, info, cfg):
    """Lattice around the chibi head: wider, bigger eyes, hardly any chin. The head and its hair follow it."""
    hs = cfg["head_shape"]
    hi = info["head_i"]
    nb = len(model.bones)

    def in_head(i):
        while i >= 0:
            if i == hi:
                return True
            i = model.bones[i].parent
        return False

    hb = set(i for i in range(nb) if in_head(i))
    vg = ob.vertex_groups.new(name="head_shape")
    acc = {}
    for vi, v in enumerate(model.vertices):
        w = sum(wt for bi, wt in zip(v.bones, v.weights) if bi in hb and wt > 0)
        if w > 0:
            acc.setdefault(round(min(w, 1.0), 3), []).append(vi)
    for w, vs in acc.items():
        vg.add(vs, w, "REPLACE")
    if not cfg["head_rebuild"]:          # the group still keeps the face out of the corrective smooth
        info["skull_top"] = J[hi][2] + info["head_scale"] * (info["skull_orig"] - (P(model.bones[hi].pos))[2])
        return
    Pb = np.array([list(P(b.pos)) for b in model.bones])
    pts = []
    for vs in acc.values():
        for vi in vs:
            v = model.vertices[vi]
            bi = max(zip(v.weights, v.bones))[1]
            pts.append(J[bi] + A[bi] @ (np.array(list(P(v.pos))) - Pb[bi]))
    pts = np.array(pts)
    lo, hi_ = pts.min(0) - 0.5, pts.max(0) + 0.5
    sh = info["head_scale"]
    cy = J[hi][1]
    eye = J[hi][2] + sh * (info["eye_z"] - Pb[hi][2])
    bn = [b.name for b in model.bones]
    ex = abs(Pb[bn.index("左目")][0]) * sh if "左目" in bn else 0.3 * sh
    # the chin tip: lowest point of the face itself (skinned to the head bone alone), on the middle line, in front
    tip = [J[hi] + A[hi] @ (np.array(list(P(v.pos))) - Pb[hi]) for v in model.vertices
           if max(zip(v.weights, v.bones))[1] == hi and max(v.weights) > 0.95]
    tip = np.array([q for q in tip if abs(q[0]) < 0.5 * ex and q[1] < cy and q[2] < eye])
    chin = float(tip[:, 2].min()) if len(tip) else float(J[hi][2])
    e = 0.38 * (eye - chin)
    lat = bpy.data.lattices.new("HeadLattice")
    lat.points_u, lat.points_v, lat.points_w = 21, 9, 41
    lat.interpolation_type_u = lat.interpolation_type_v = lat.interpolation_type_w = "KEY_LINEAR"
    lo_ = bpy.data.objects.new("HeadLattice", lat)
    bpy.context.collection.objects.link(lo_)
    lo_.location = (lo + hi_) / 2
    lo_.scale = hi_ - lo
    bpy.context.view_layer.update()
    inv = lo_.matrix_world.inverted()
    fw = 3.2 * ex                                    # about half the width of the face

    def zmap(z):
        if z <= chin:
            return z
        if z <= eye - e:
            return chin + (z - chin) * hs["chin"]
        z0 = chin + (eye - e - chin) * hs["chin"]
        if z <= eye + e:
            return z0 + (z - (eye - e)) * hs["eyes"]
        return z0 + 2 * e * hs["eyes"] + (z - eye - e) * hs["crown"]

    for p in lat.points:
        w = lo_.matrix_world @ p.co
        z = w.z
        wide = hs["wide"]
        if chin < z < eye:                           # fullest low on the face: a round jaw line
            wide *= 1.0 + (hs["cheeks"] - 1.0) * math.sin(math.pi * ((z - chin) / (eye - chin)) ** 0.6)
        ny = cy + (w.y - cy) * hs["deep"]
        nz = zmap(z)
        if w.y < cy:                                 # the front of the head is flattened (fading out under the chin)
            k = 1.0 if z >= chin else max(0.0, 1.0 - (chin - z) / (0.5 * (eye - chin)))
            ny = cy + (w.y - cy) * hs["deep"] * (1.0 + (hs["flat"] - 1.0) * k)
            # round jaw: lift the chin tip on the middle line
            g = max(0.0, 1.0 - abs(z - chin) / (0.45 * (eye - chin)))
            xn = min(1.0, abs(w.x) / fw)
            nz += hs["round"] * (eye - chin) * g * (1.0 - xn * xn)
        p.co_deform = inv @ Vector((w.x * wide, ny, nz))
    m = ob.modifiers.new("HeadShape", "LATTICE")
    m.object = lo_
    m.vertex_group = "head_shape"
    info["skull_top"] = zmap(J[hi][2] + sh * ((info["skull_orig"]) - Pb[hi][2]))


def face_vertices(model):
    """Vertices of the face itself: the head-texture materials that stay in front of the head bone and inside the
    face's width (hair and ornaments reach further back or out). Returns (all, eyes, skin, skin material index):
    skin = the face skin with the ears, the rest are the features lying on it (eye area, eyes, mouth, lips)."""
    names = [b.name for b in model.bones]
    hb = model.bones[names.index("頭")].pos
    ex = abs(model.bones[names.index("左目")].pos[0]) if "左目" in names else 0.33
    V = np.array([v.pos for v in model.vertices])
    face, eyes, skin, skin_mat, widest = set(), [], [], -1, 0.0
    for mi, mat in enumerate(model.materials):
        idx = sorted(set(model.indices[mat.first_index:mat.first_index + mat.index_count]))
        if not idx:
            continue
        q = V[idx]
        # PMX axes here: z < 0 is the front
        if q[:, 2].max() < hb[2] + 0.3 and np.abs(q[:, 0]).max() < 4.2 * ex and q[:, 1].min() > hb[1] - 0.6:
            face.update(idx)
            if mat.index_count // 3 == 96:
                eyes = idx
            if np.abs(q[:, 0]).max() > widest:
                widest, skin, skin_mat = np.abs(q[:, 0]).max(), idx, mi
    return np.array(sorted(face)), np.array(eyes), np.array(skin), skin_mat


# base chibi heads, in their files' own coordinates (Z up, face along -Y). cut: only what lies above this height
# (the head of a whole-body base); cx: the model's middle on X
BASES = {
    # the second base the user gave (~/Games/chibis/base/chibi.blend): a Nendoroid-like head and body in one mesh
    "nendo": {"file": "~/.cache/repo-lovelive/base-body/chibi.blend", "objects": ("body.001",), "cut": 0.466, "cx": 0.8125,
              "half_width": 0.218, "front": -0.199, "chin": 0.477, "centre": (0.0, 0.03, 0.72), "subsurf": False},
    # jaeysart's Sitting Chibi example (~/Games/chibis/base/Sitting_Chibi_Example.zip): head and ears
    "sitting": {"file": "~/.cache/repo-lovelive/base-chibi/Example/Sitting_Chibi.blend", "objects": ("Step4_head", "Step4_ears"),
                "cut": None, "cx": 0.0, "half_width": 12.844, "front": -9.887, "chin": 20.452, "centre": (0.0, 2.6, 34.0), "subsurf": True},
    # an Umamusume chibi face piece (the skin under the hair; eyes and mouth are painted on), exported from the Uma
    # bundle with its measurements (base.json): see docs/chibi/NOTES
    "uma": {"obj": "~/.cache/repo-lovelive/base-uma/face.obj", "json": "~/.cache/repo-lovelive/base-uma/base.json",
            "cut": None, "cx": 0.0, "subsurf": True,
            "face": {"eye_size": 0.16, "eye_aspect": 1.3, "eye_x": 0.44, "eye_z": 0.3, "mouth_z": 0.115}},
}
for _b in BASES.values():
    if "json" in _b and os.path.exists(os.path.expanduser(_b["json"])):
        _m = json.load(open(os.path.expanduser(_b["json"])))
        _b.update({k: _m[k] for k in ("half_width", "front", "chin")}, centre=tuple(_m["centre"]))
        _b["file"] = _b["obj"]
BASE_HEAD = BASES["nendo"]


def load_base_head(path, levels, BASE_HEAD):
    """The base chibi head (head + ears of the Sitting Chibi example file) as (verts n x 3, polygons), in the file's
    own coordinates: Z up, the face looks along -Y, like our chibi space."""
    path = os.path.expanduser(path)
    if path.endswith(".obj"):                     # a plain mesh: subdivided here
        vs, ps = [], []
        for ln in open(path):
            if ln.startswith("v "):
                vs.append(tuple(float(x) for x in ln.split()[1:4]))
            elif ln.startswith("f "):
                ps.append(tuple(int(t.split("/")[0]) - 1 for t in ln.split()[1:]))
        me = bpy.data.meshes.new("BaseSrc")
        me.from_pydata(vs, [], ps)
        o = bpy.data.objects.new("BaseSrc", me)
        bpy.context.collection.objects.link(o)
        m = o.modifiers.new("s", "SUBSURF")
        m.levels = m.render_levels = levels
        bpy.context.view_layer.update()
        eo = o.evaluated_get(bpy.context.evaluated_depsgraph_get())
        em = eo.to_mesh()
        verts = np.array([tuple(v.co) for v in em.vertices], dtype=float)
        polys = [tuple(pl.vertices) for pl in em.polygons]
        cen = verts.mean(0)                        # normals must point outwards: flip the winding if they do not
        out_ = sum(float(np.dot(np.array(pl.normal), np.array(pl.center) - cen)) for pl in em.polygons)
        if out_ < 0:
            polys = [pl[::-1] for pl in polys]
        eo.to_mesh_clear()
        bpy.data.objects.remove(o)
        return verts, polys
    with bpy.data.libraries.load(path) as (src, dst):
        dst.objects = [n for n in src.objects if n in BASE_HEAD["objects"]]
    verts, polys = [], []
    dg = bpy.context.evaluated_depsgraph_get()
    for o in dst.objects:
        bpy.context.collection.objects.link(o)
        for m in o.modifiers:
            if m.type == "SUBSURF":
                m.levels = m.render_levels = levels
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    for o in dst.objects:
        eo = o.evaluated_get(dg)
        me = eo.to_mesh()
        n0 = len(verts)
        vs = [tuple(eo.matrix_world @ v.co) for v in me.vertices]
        ps = [tuple(pl.vertices) for pl in me.polygons]
        if BASE_HEAD["cut"] is not None:           # only the head of a whole-body base
            ps = [pl for pl in ps if min(vs[i][2] for i in pl) > BASE_HEAD["cut"]]
            used = sorted({i for pl in ps for i in pl})
            re_ = {o_: k for k, o_ in enumerate(used)}
            vs = [vs[i] for i in used]
            ps = [tuple(re_[i] for i in pl) for pl in ps]
        verts += [(x - BASE_HEAD["cx"], y, z) for x, y, z in vs]
        polys += [tuple(n0 + i for i in pl) for pl in ps]
        eo.to_mesh_clear()
    for o in dst.objects:
        bpy.data.objects.remove(o)
    return np.array(verts, dtype=float), polys


def face_render(model, ob, fv, outpath, frame, weights=None, size=1024):
    """Flat front picture (RGBA, rows bottom-up) of the ORIGINAL face alone (no hair), optionally with expression
    morphs applied. frame = (half width, centre z) in Blender axes at the model's rest pose."""
    pos = {int(i): np.array(list(P(model.vertices[int(i)].pos)), dtype=float) for i in fv}
    for mo in model.morphs:
        w = (weights or {}).get(mo.name, 0.0)
        if mo.kind == 1 and w:
            for vi, dlt in mo.offsets:
                if vi in pos:
                    pos[vi] = pos[vi] + w * np.array(list(P(dlt)))
    order = sorted(pos)
    remap = {vi: k for k, vi in enumerate(order)}
    idx = model.indices
    faces, fmat = [], []
    for mi, mat in enumerate(model.materials):
        for i in range(mat.first_index, mat.first_index + mat.index_count, 3):
            if idx[i] in remap and idx[i + 1] in remap and idx[i + 2] in remap:
                faces.append((remap[idx[i]], remap[idx[i + 2]], remap[idx[i + 1]]))
                fmat.append(mi)
    me = bpy.data.meshes.new("FaceSrc")
    me.from_pydata([tuple(pos[vi]) for vi in order], [], faces)
    uvl = me.uv_layers.new(name="uv")
    for l in me.loops:
        u = model.vertices[order[l.vertex_index]].uv
        uvl.data[l.index].uv = (u[0], 1.0 - u[1])
    for m in ob.data.materials:
        me.materials.append(m)
    me.polygons.foreach_set("material_index", np.array(fmat, dtype=np.int32))
    fo = bpy.data.objects.new("FaceSrc", me)
    scene = bpy.context.scene
    scene.collection.objects.link(fo)
    hidden = [o for o in scene.objects if o is not fo and not o.hide_render]
    for o in hidden:
        o.hide_render = True
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = 16
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    cam = bpy.data.cameras.new("facecam")
    cam.type = "ORTHO"
    cam.ortho_scale = 2 * frame[0]
    co = bpy.data.objects.new("facecam", cam)
    scene.collection.objects.link(co)
    old = scene.camera
    scene.camera = co
    co.location = (0, -60, frame[1])
    co.rotation_euler = (math.radians(90), 0, 0)
    scene.render.filepath = outpath
    bpy.ops.render.render(write_still=True)
    scene.camera = old
    bpy.data.objects.remove(co)
    bpy.data.objects.remove(fo)
    for o in hidden:
        o.hide_render = False
    img = bpy.data.images.load(outpath, check_existing=False)
    px = np.zeros(size * size * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(size, size, 4)


def _sample(src, fx, fy):
    """Bilinear sample of src (rows bottom-up) at float pixel coordinates; outside = transparent."""
    h, w = src.shape[:2]
    ok = (fx >= 0) & (fx <= w - 1) & (fy >= 0) & (fy <= h - 1)
    x0 = np.clip(np.floor(fx).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(fy).astype(int), 0, h - 2)
    tx, ty = (np.clip(fx, 0, w - 1) - x0)[..., None], (np.clip(fy, 0, h - 1) - y0)[..., None]
    out = (src[y0, x0] * (1 - tx) + src[y0, x0 + 1] * tx) * (1 - ty) + (src[y0 + 1, x0] * (1 - tx) + src[y0 + 1, x0 + 1] * tx) * ty
    out[~ok] = 0
    return out


def local_skin(src, tone, radius):
    """The face picture with its features removed: every pixel = the average of the nearby plain-skin pixels.
    Painting only what differs from it leaves the picture's soft shading (shadow of the bangs) behind."""
    f = 4
    small = src[::f, ::f]
    w = ((np.abs(small[..., :3] - tone).max(2) < 0.33) & (small[..., 3] > 0.9)).astype(np.float64)
    acc = np.concatenate([small[..., :3] * w[..., None], w[..., None]], axis=2)
    r = max(2, int(radius / f))
    for _ in range(2):
        for ax in (0, 1):
            c = np.cumsum(np.pad(acc, [(r + 1, r) if a == ax else (0, 0) for a in range(3)], mode="constant"), axis=ax)
            acc = (np.take(c, np.arange(2 * r + 1, c.shape[ax]), axis=ax) - np.take(c, np.arange(0, c.shape[ax] - 2 * r - 1), axis=ax)) / (2 * r + 1)
    out = np.where(acc[..., 3:] > 1e-4, acc[..., :3] / np.maximum(acc[..., 3:], 1e-4), tone)
    big = np.repeat(np.repeat(out, f, axis=0), f, axis=1)[:src.shape[0], :src.shape[1]]
    return np.concatenate([big, np.ones(big.shape[:2] + (1,))], axis=2).astype(np.float32)


def paint_face(tex, ext, src, frame, box, centre, k, feather=0.3, skin=None, tone=None, aspect=1.0):
    """Paint the part `box` (x0, x1, z0, z1 in the source's rest coordinates) of the face picture onto the face
    texture, `k` times its size, with the box's middle at `centre` (x, z in head coordinates). Soft edges."""
    th, tw = tex.shape[:2]
    X0, X1, Z0, Z1 = ext
    bx, bz = (box[0] + box[1]) / 2, (box[2] + box[3]) / 2
    kz = k * aspect
    hw, hh = (box[1] - box[0]) / 2 * k, (box[3] - box[2]) / 2 * kz
    c0 = max(0, int((centre[0] - hw - X0) / (X1 - X0) * tw)); c1 = min(tw, int((centre[0] + hw - X0) / (X1 - X0) * tw) + 1)
    r0 = max(0, int((centre[1] - hh - Z0) / (Z1 - Z0) * th)); r1 = min(th, int((centre[1] + hh - Z0) / (Z1 - Z0) * th) + 1)
    if c1 <= c0 or r1 <= r0:
        return
    gx = X0 + (np.arange(c0, c1) + 0.5) / tw * (X1 - X0)
    gz = Z0 + (np.arange(r0, r1) + 0.5) / th * (Z1 - Z0)
    GX, GZ = np.meshgrid(gx, gz)
    sx, sz = bx + (GX - centre[0]) / k, bz + (GZ - centre[1]) / kz          # source coordinates
    n = src.shape[0]
    col = _sample(src, (sx + frame[0]) / (2 * frame[0]) * n - 0.5, (sz - frame[1] + frame[0]) / (2 * frame[0]) * n - 0.5)
    u, v = np.abs(GX - centre[0]) / hw, np.abs(GZ - centre[1]) / hh
    m = np.clip((1 - np.maximum(u, v)) / feather, 0, 1)
    m = (m * m * (3 - 2 * m)) * col[..., 3]
    rgb = col[..., :3]
    if skin is not None:
        loc = _sample(skin, (sx + frame[0]) / (2 * frame[0]) * n - 0.5, (sz - frame[1] + frame[0]) / (2 * frame[0]) * n - 0.5)[..., :3]
        diff = np.abs(rgb - loc).max(2)
        fm = np.clip((diff - 0.05) / 0.08, 0, 1)
        m = m * fm * fm * (3 - 2 * fm)
        rgb = np.clip(rgb - loc + tone, 0, 1)
    tex[r0:r1, c0:c1, :3] = tex[r0:r1, c0:c1, :3] * (1 - m[..., None]) + rgb * m[..., None]


def rebuild_face(model, ob, base, deltas, cfg, outdir, J, A):
    """The head is rebuilt on the base chibi head, the way a Nendoroid is made: a smooth round head with the face
    PAINTED on it. The eyes (with lashes and brows) and the mouth are taken from a flat front picture of the
    original face and painted onto the head's texture at chibi size and position; the original face geometry is
    tucked away inside the head, and the hair is pushed out so that it wraps the new head.
    Returns (verts, normals, deltas, base head dict)."""
    from mathutils.bvhtree import BVHTree
    fc, bc = cfg["face"], cfg["base"]
    BASE_HEAD = BASES[bc["model"]]
    fc = dict(fc, **BASE_HEAD.get("face", {}))
    fv, eyes, skin, skin_mat = face_vertices(model)
    final = base.copy()
    head = None
    if len(fv) >= 50 and len(eyes) and os.path.exists(os.path.expanduser(BASE_HEAD["file"])):
        S = base[skin]
        y0, y1 = S[:, 1].min(), S[:, 1].max()
        frontpart = S[S[:, 1] < y0 + 0.55 * (y1 - y0)]            # without the ears
        wf = np.abs(frontpart[:, 0]).max()
        zc = S[np.abs(S[:, 0]) < 0.3 * wf][:, 2].min()
        sc = wf * bc["scale"] / BASE_HEAD["half_width"]
        bv, polys = load_base_head(BASE_HEAD["file"], bc["levels"], BASE_HEAD)
        bv = np.stack([bv[:, 0] * sc * bc["wide"],
                       y0 + bc["y"] * sc + (bv[:, 1] - BASE_HEAD["front"]) * sc * bc["deep"],
                       zc + bc["z"] * sc + (bv[:, 2] - BASE_HEAD["chin"]) * sc * bc["tall"]], axis=1)
        centre = np.array([0.0, y0 + (BASE_HEAD["centre"][1] - BASE_HEAD["front"]) * sc,
                           zc + (BASE_HEAD["centre"][2] - BASE_HEAD["chin"]) * sc])
        # a flat face plate, as on the figures: the front of the head is pressed back towards the middle, most in
        # the middle of the face, so that the painted eyes lie on a nearly flat surface
        fr = bv[:, 1] < centre[1]
        bv[fr, 1] = centre[1] + (bv[fr, 1] - centre[1]) * bc["flat"]
        y0 = bv[:, 1].min()
        tree = BVHTree.FromPolygons([tuple(v) for v in bv], polys)
        fset = set(fv.tolist())
        wb = sc * bc["wide"] * BASE_HEAD["half_width"]
        top = bv[:, 2].max()
        hb = top - zc

        # ---- the original face as a flat picture, and where its eyes and mouth are (rest coordinates)
        R = np.array([list(P(model.vertices[int(i)].pos)) for i in fv])
        E = np.array([list(P(model.vertices[int(i)].pos)) for i in eyes])
        frame = (1.15 * max(np.abs(R[:, 0]).max(), (R[:, 2].max() - R[:, 2].min()) / 2), (R[:, 2].max() + R[:, 2].min()) / 2)
        src = face_render(model, ob, fv, os.path.join(outdir, "face_src.png"), frame)
        he = E[:, 2].max() - E[:, 2].min()                          # height of the iris
        ez = (E[:, 2].max() + E[:, 2].min()) / 2
        exs = {sg: E[E[:, 0] * sg > 0][:, 0] for sg in (1, -1)}
        mz = None
        for mo in model.morphs:
            if mo.kind == 1 and mo.name == "あ" and mo.offsets:
                mg = np.array([np.linalg.norm(d) for _, d in mo.offsets])
                zz = np.array([model.vertices[vi].pos[1] for vi, _ in mo.offsets])
                mz = float(np.median(zz[mg > 0.3 * mg.max()]))
        if mz is None:
            mz = ez - 1.75 * he
        n = src.shape[0]

        def pix(x, z):
            return (int(np.clip((z - frame[1] + frame[0]) / (2 * frame[0]) * n, 0, n - 1)), int(np.clip((x + frame[0]) / (2 * frame[0]) * n, 0, n - 1)))
        # skin tone: the plain skin between the eyes and the mouth, beside the nose
        tone = np.array([src[pix(sg * 0.9 * he, ez - 1.25 * he)][:3] for sg in (1, -1)]).mean(0)

        plain = local_skin(src, tone, 0.3 * he / (2 * frame[0]) * n)

        # ---- the face texture: planar from the front, wide enough for the ears
        ext = (-1.3 * wb, 1.3 * wb, zc - 0.05 * hb, zc + 1.05 * hb)
        ts = fc["texture"]
        tex = np.ones((ts, ts, 4), dtype=np.float32)
        tex[..., :3] = tone
        k = fc["eye_size"] * hb / he
        for sg in (1, -1):
            cx = (exs[sg].max() + exs[sg].min()) / 2
            inner = max(0.0, abs(cx) - 1.5 * he)
            b0, b1 = sg * inner, cx + sg * 1.25 * he
            box = (min(b0, b1), max(b0, b1), ez - 0.95 * he, ez + 1.65 * he)
            bcx = (box[0] + box[1]) / 2
            tgt = (sg * fc["eye_x"] * wb + (bcx - cx) * k, zc + fc["eye_z"] * hb + ((box[2] + box[3]) / 2 - ez) * k * fc["eye_aspect"])
            paint_face(tex, ext, src, frame, box, tgt, k, feather=0.12, skin=plain, tone=tone, aspect=fc["eye_aspect"])
        km = k * fc["mouth"]
        paint_face(tex, ext, src, frame, (-1.0 * he, 1.0 * he, mz - 0.55 * he, mz + 0.4 * he), (0.0, zc + fc["mouth_z"] * hb), km, feather=0.25, skin=plain, tone=tone)
        if fc["blush"] > 0:                                          # soft blush under the outer half of each eye
            gx = ext[0] + (np.arange(ts) + 0.5) / ts * (ext[1] - ext[0])
            gz = ext[2] + (np.arange(ts) + 0.5) / ts * (ext[3] - ext[2])
            GX, GZ = np.meshgrid(gx, gz)
            for sg in (1, -1):
                d = ((GX - sg * (fc["eye_x"] + 0.12) * wb) / (0.2 * wb)) ** 2 + ((GZ - zc - (fc["eye_z"] - 0.6 * fc["eye_size"] - 0.035) * hb) / (0.045 * hb)) ** 2
                m = fc["blush"] * np.exp(-2.0 * d)
                tex[..., :3] = tex[..., :3] * (1 - m[..., None]) + np.array([1.0, 0.55, 0.55]) * m[..., None]
        img = bpy.data.images.new("ChibiFace", ts, ts, alpha=True)
        img.pixels.foreach_set(tex.ravel())
        img.filepath_raw = os.path.join(outdir, "chibi_face.png")
        img.file_format = "PNG"
        img.save()

        # ---- original face geometry goes inside the head
        final[fv] = centre + (base[fv] - centre) * 0.15
        nd = []
        for d in deltas:
            d2 = d.copy()
            d2[fv] = d[fv] * 0.15
            nd.append(d2)
        deltas = nd

        # ---- the hair (everything else on the head) is pushed out of the base head, so that no skin shows through
        names = [b.name for b in model.bones]
        hi_ = names.index("頭")
        chain = set()
        for i in range(len(model.bones)):
            j = i
            while j >= 0 and j != hi_:
                j = model.bones[j].parent
            if j == hi_:
                chain.add(i)
        bodyv = set()
        for mat in model.materials:
            if "_body" in (model.texture_of(mat) or ""):
                bodyv.update(model.indices[mat.first_index:mat.first_index + mat.index_count])
        # the top of the neck (body skin that follows the head) would stick out under the small jaw: into the head
        for vi in bodyv:
            v = model.vertices[vi]
            w = sum(w for bi, w in zip(v.bones, v.weights) if bi in chain and w > 0)
            if w > 0:
                ni = names.index("首")              # where the neck alone would put it, at the neck's own size
                tgt = J[ni] + A[ni] @ (np.array(list(P(v.pos))) - np.array(list(P(model.bones[ni].pos))))
                dv = (tgt - final[vi]) * min(1.0, w)
                final[vi] = final[vi] + dv
        # hair = what follows the head or a hair bone (the back hair hangs from the neck's hair bones)
        hairb = set(chain) | {i for i, b in enumerate(model.bones) if is_hair(b)}
        hv = np.array([vi for vi, v in enumerate(model.vertices) if vi not in fset and vi not in bodyv
                       and sum(w for bi, w in zip(v.bones, v.weights) if bi in hairb and w > 0) > 0.5], dtype=int)
        cv = Vector(centre)
        gap = bc["hair_gap"] * wb
        # hair that was hidden inside the original head (behind the face skin, seen from the front) stays inside
        sset = set(skin.tolist())
        idx = model.indices
        stris = [(idx[i], idx[i + 1], idx[i + 2]) for i in range(0, len(idx), 3)
                 if idx[i] in sset and idx[i + 1] in sset and idx[i + 2] in sset]
        stree = BVHTree.FromPolygons([tuple(v) for v in base], stris)
        # the fringe comes down with the eyes, as on the figures: the hair in front is stretched downwards from the
        # top of the head so that what ended at the old brow line ends at the new one
        ze_old = float(base[eyes][:, 2].mean())
        ze_new = zc + fc["eye_z"] * hb + fc["fringe"] * hb
        s1 = (top - ze_new) / max(top - ze_old, 1e-6)
        for vi in hv:
            q = base[vi]
            if s1 > 1.0 and zc < q[2] < top:
                wfr = min(1.0, max(0.0, (centre[1] - q[1]) / (0.6 * (centre[1] - y0))))
                wfr = wfr * wfr * (3 - 2 * wfr)
                if q[2] >= ze_old:
                    nz = top - (top - q[2]) * s1
                else:
                    nz = q[2] - (ze_old - ze_new) * (q[2] - zc) / (ze_old - zc)
                final[vi][2] = q[2] + (nz - q[2]) * wfr
        # ---- the base head is trimmed to sit just under the hair (where there is hair), so that the hair keeps
        # its own shape instead of being blown up over the head
        hset = set(hv.tolist())
        htris = [(idx[i], idx[i + 1], idx[i + 2]) for i in range(0, len(idx), 3)
                 if idx[i] in hset and idx[i + 1] in hset and idx[i + 2] in hset]
        if htris:
            htree = BVHTree.FromPolygons([tuple(v) for v in final], htris)
            gt = bc["trim_gap"] * wb
            ratio = np.full(len(bv), np.nan)
            wt = np.zeros(len(bv))
            brow = zc + (fc["eye_z"] + 0.5 * fc["eye_size"] * fc["eye_aspect"] + 0.06) * hb
            for i, q in enumerate(bv):
                if q[1] < centre[1]:                       # front: only above the brows (the fringe covers it)
                    w = min(1.0, max(0.0, (q[2] - brow) / (0.08 * hb)))
                else:                                      # back and sides: everything above the jaw
                    w = min(1.0, max(0.0, (q[2] - zc - 0.1 * hb) / (0.1 * hb)))
                wt[i] = w
                if w <= 0:
                    ratio[i] = 1.0
                    continue
                d = Vector(q) - cv
                r = d.length
                hit = htree.ray_cast(cv, d / r, r * 1.6)
                if hit[0] is not None:
                    ratio[i] = min(1.0, max(bc["trim_min"], (hit[3] - gt) / r))
            nb_ = [set() for _ in range(len(bv))]
            for pl in polys:
                for a_ in range(len(pl)):
                    u_, v_ = pl[a_], pl[(a_ + 1) % len(pl)]
                    nb_[u_].add(v_); nb_[v_].add(u_)
            for _ in range(60):                            # holes in the hair: from the neighbours
                miss = np.nonzero(np.isnan(ratio))[0]
                if not len(miss):
                    break
                for i in miss:
                    vals = [ratio[j] for j in nb_[i] if not np.isnan(ratio[j])]
                    if vals:
                        ratio[i] = np.mean(vals)
            ratio[np.isnan(ratio)] = 1.0
            for _ in range(6):
                ratio = np.array([0.5 * ratio[i] + 0.5 * np.mean([ratio[j] for j in nb_[i]]) if nb_[i] else ratio[i] for i in range(len(bv))])
            ratio = 1.0 + (np.minimum(ratio, 1.0) - 1.0) * wt
            bv = centre + (bv - centre) * ratio[:, None]
            tree = BVHTree.FromPolygons([tuple(v) for v in bv], polys)
            print("HEAD trimmed under the hair: %d of %d points, down to %.2f" % ((ratio < 0.999).sum(), len(bv), ratio.min()))
        for vi in hv:
            q = final[vi]
            t = min(1.0, max(0.0, (q[2] - zc) / (0.12 * hb)))
            d = Vector(q) - cv
            r = d.length
            if t <= 0 or r < 1e-6:
                continue
            hit = tree.ray_cast(cv, d / r)
            if hit[0] is None:
                continue
            Rr = hit[3] + gap
            if r < Rr:        # always ends up outside the head; what was further out stays further out
                final[vi] = final[vi] + np.array(d / r) * (hit[3] + gap * (0.3 + 0.7 * r / Rr) - r) * t
        # the head sits right on the shoulders: head, face and hair come down until the jaw overlaps the neck
        necks = [final[vi][2] for vi in bodyv
                 if sum(w for bi, w in zip(model.vertices[vi].bones, model.vertices[vi].weights) if bi in chain and w > 0) > 0]
        dz = (zc - max(necks)) + bc["sink"] * hb if necks else 0.0
        if dz > 0:
            for vi, v in enumerate(model.vertices):
                if vi in bodyv:
                    continue
                w = sum(w for bi, w in zip(v.bones, v.weights) if bi in hairb and w > 0)
                if w > 0:
                    final[vi][2] -= dz * min(1.0, w)
            bv[:, 2] -= dz
            centre[2] -= dz
            ext = (ext[0], ext[1], ext[2] - dz, ext[3] - dz)
            J[sorted(hairb), 2] -= dz
        print("HEAD lowered onto the shoulders by %.2f" % max(dz, 0.0))
        print("BASE HEAD scale %.3f  half-width %.2f  height %.2f  eye zoom %.2f  mouth zoom %.2f  old eye line %.2f new %.2f of the head" % (sc, wb, hb, k / cfg["head_scale"], km / cfg["head_scale"], (ze_old - zc) / hb, (ze_new - zc) / hb))
        head = {"verts": bv, "polys": polys, "ext": ext, "centre": centre, "image": img}
    for m in list(ob.modifiers):
        ob.modifiers.remove(m)
    ob.shape_key_clear()
    ob.data.vertices.foreach_set("co", final.astype(np.float32).ravel())
    ob.data.update()
    ob.shape_key_add(name="Basis")
    for i, d in enumerate(deltas):
        kb = ob.shape_key_add(name="s%03d" % i)
        kb.data.foreach_set("co", (final + d).astype(np.float32).ravel())
    nrm = np.zeros(len(final) * 3, dtype=np.float32)
    ob.data.vertices.foreach_get("normal", nrm)
    if head:
        me = bpy.data.meshes.new("BaseHead")
        me.from_pydata([tuple(v) for v in head["verts"]], [], head["polys"])
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
        uvl = me.uv_layers.new(name="UVMap")
        X0, X1, Z0, Z1 = head["ext"]
        plain = (0.5 / fc["texture"], 0.5 / fc["texture"])                 # a texel of plain skin
        for pl in me.polygons:
            front = pl.center.y < head["centre"][1] and pl.normal.y < -0.25 and abs(pl.center.x) < 0.93 * (X1 / 1.3)
            for li in pl.loop_indices:
                co = me.vertices[me.loops[li].vertex_index].co
                uvl.data[li].uv = ((co.x - X0) / (X1 - X0), (co.z - Z0) / (Z1 - Z0)) if front else plain
        bm = bpy.data.materials.new("ChibiFace")
        bm.use_nodes = True
        nt = bm.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        tx = nt.nodes.new("ShaderNodeTexImage")
        tx.image = head["image"]
        tx.extension = "EXTEND"
        em = nt.nodes.new("ShaderNodeEmission")
        nt.links.new(tx.outputs["Color"], em.inputs["Color"])
        nt.links.new(em.outputs[0], out.inputs["Surface"])
        me.materials.append(bm)
        ho = bpy.data.objects.new("BaseHead", me)
        bpy.context.collection.objects.link(ho)
        # as a triangle soup for the game: position, normal, uv per corner
        hv_, hn_, hu_ = [], [], []
        for pl in me.polygons:
            ls = list(pl.loop_indices)
            for a_ in range(1, len(ls) - 1):
                for li in (ls[0], ls[a_], ls[a_ + 1]):
                    v = me.vertices[me.loops[li].vertex_index]
                    hv_.append(tuple(v.co)); hn_.append(tuple(v.normal)); hu_.append(tuple(uvl.data[li].uv))
        head.update(soup=np.array(hv_), soup_n=np.array(hn_), soup_uv=np.array(hu_))
    return final, nrm.reshape(-1, 3), deltas, head


def evaluate(ob, n_shapes):
    """World positions and normals of the deformed mesh; then each shape key's delta."""
    dg = bpy.context.evaluated_depsgraph_get()
    keys = ob.data.shape_keys.key_blocks

    def grab():
        dg.update()
        e = ob.evaluated_get(dg)
        me = e.to_mesh()
        n = len(me.vertices)
        co = np.zeros(n * 3, dtype=np.float32)
        no = np.zeros(n * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        me.vertices.foreach_get("normal", no)
        e.to_mesh_clear()
        return co.reshape(-1, 3), no.reshape(-1, 3)

    for k in keys:
        k.value = 0.0
    base, nrm = grab()
    deltas = []
    for i in range(n_shapes):
        kb = keys["s%03d" % i]
        kb.value = 1.0
        bpy.context.view_layer.update()
        co, _ = grab()
        deltas.append(co - base)
        kb.value = 0.0
    bpy.context.view_layer.update()
    return base, nrm, deltas


def render(outdir, lo, hi, model, ob):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = 16
    scene.render.film_transparent = True
    scene.render.resolution_x, scene.render.resolution_y = 600, 720
    scene.view_settings.view_transform = "Standard"
    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    co = bpy.data.objects.new("cam", cam)
    scene.collection.objects.link(co)
    scene.camera = co
    c = (lo + hi) / 2
    h = hi[2] - lo[2]
    cam.ortho_scale = h * 1.12 * 720 / 600 if False else h * 1.12
    scene.render.resolution_x = 600
    cam.sensor_fit = "VERTICAL"
    for name, yaw in (("front", 0), ("34", 35), ("side", 90)):
        a = math.radians(yaw)
        d = Vector((math.sin(a), -math.cos(a), 0)) * (h * 4)
        co.location = Vector((0, c[1], c[2])) + d
        co.rotation_euler = (math.radians(90), 0, a)
        scene.render.filepath = os.path.join(outdir, "chibi_%s.png" % name)
        bpy.ops.render.render(write_still=True)


def pose_render(model, ob, J, outdir, lo, hi):
    """A posed picture for comparing with photos of the figures: fists up by the cheeks, seen from the front and a
    little above. The finished chibi is skinned to a new rig at the chibi's own joints."""
    names = [b.name for b in model.bones]
    nb = len(names)
    arm = bpy.data.armatures.new("PoseRig")
    ao = bpy.data.objects.new("PoseRig", arm)
    bpy.context.collection.objects.link(ao)
    bpy.context.view_layer.objects.active = ao
    bpy.ops.object.mode_set(mode="EDIT")
    ebs = []
    for i in range(nb):
        eb = arm.edit_bones.new("b%03d" % i)
        eb.head = Vector(J[i])
        eb.tail = Vector(J[i]) + Vector((0, 0, 0.5))
        ebs.append(eb)
    for i, b in enumerate(model.bones):
        if 0 <= b.parent < nb:
            ebs[i].parent = ebs[b.parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    am = ob.modifiers.new("PoseRig", "ARMATURE")
    am.object = ao
    ao.hide_render = True

    def aim(bone, child, target, extra=None):
        i, c = names.index(bone), names.index(child)
        pb = ao.pose.bones["b%03d" % i]
        bpy.context.view_layer.update()
        cur = pb.matrix.copy()                      # where its parents have carried it
        head = cur.translation.copy()
        world = cur @ ao.data.bones["b%03d" % i].matrix_local.inverted()
        d0 = (world.to_3x3() @ (Vector(J[c]) - Vector(J[i]))).normalized()
        R = d0.rotation_difference(Vector(target).normalized()).to_matrix().to_4x4()
        if extra is not None:
            R = Matrix.Rotation(extra, 4, Vector(target).normalized()) @ R
        pb.matrix = Matrix.Translation(head) @ R @ Matrix.Translation(-head) @ cur
        bpy.context.view_layer.update()

    for side, sg in (("左", 1), ("右", -1)):
        if side + "腕" in names and side + "ひじ" in names and side + "手首" in names:
            aim(side + "腕", side + "ひじ", (sg * 0.45, -0.5, -0.74))
            aim(side + "ひじ", side + "手首", (sg * -0.15, -0.8, 0.58))
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x, scene.render.resolution_y = 800, 960
    cam = bpy.data.cameras.new("posecam")
    cam.lens = 85
    co = bpy.data.objects.new("posecam", cam)
    scene.collection.objects.link(co)
    scene.camera = co
    c = (lo + hi) / 2
    h = hi[2] - lo[2]
    pitch = math.radians(12)
    dist = h * 2.9
    co.location = Vector((0, c[1] - dist * math.cos(pitch), c[2] + dist * math.sin(pitch)))
    co.rotation_euler = (math.radians(90) - pitch, 0, 0)
    scene.render.filepath = os.path.join(outdir, "chibi_pose.png")
    bpy.ops.render.render(write_still=True)
    ob.modifiers.remove(am)
    bpy.data.objects.remove(co)
    bpy.data.objects.remove(ao)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    path, outdir = argv[0], argv[1]
    cfg = json.loads(json.dumps(DEFAULTS))
    if "--config" in argv:
        user = json.load(open(argv[argv.index("--config") + 1]))
        for k, v in user.items():
            if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                cfg[k].update(v)
            else:
                cfg[k] = v
    os.makedirs(outdir, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    model = pmx.read_file(path)
    for i, b in enumerate(model.bones):     # a bone that is its own parent (Hanayo's Snow Halation rip) is a root
        if b.parent == i:
            b.parent = -1
    rest = cylinder_legs(model, cfg)
    for v, q in zip(model.vertices, rest):      # everything after this works on the reshaped rest mesh
        v.pos = tuple(float(x) for x in q)
    ob, ao, shape_names = build(model, path, rest)
    own, Pb, info = segment_maps(model, cfg)
    # fit the body to the base body: limb thickness and chest width
    keys = {"leg_r": "leg_thick", "arm_r": "arm_thick", "chest_w": "torso_wide"}
    for rnd in range(cfg["fit"]["rounds"]):
        got = measure_fit(model, cfg, own, Pb)
        for k, ck in keys.items():
            if k in got:
                cfg[ck] = float(np.clip(cfg[ck] * cfg["fit"][k] / got[k], 0.4, 3.0))
        print("FIT round %d: " % rnd + "  ".join("%s %.3f (want %.3f)" % (k, got[k], cfg["fit"][k]) for k in got)
              + "  -> leg_thick %.2f arm_thick %.2f torso_wide %.2f" % (cfg["leg_thick"], cfg["arm_thick"], cfg["torso_wide"]))
        own, Pb, info = segment_maps(model, cfg)
    A, J = pose(model, ao, own, Pb)
    am = ob.modifiers.new("Armature", "ARMATURE")
    am.object = ao
    head_lattice(ob, model, A, J, info, cfg)
    sm = cfg["smooth"]
    if sm["iterations"] > 0:
        cs = ob.modifiers.new("Joints", "CORRECTIVE_SMOOTH")
        cs.factor, cs.iterations, cs.use_only_smooth = sm["factor"], sm["iterations"], False
        cs.rest_source = "ORCO"
        cs.vertex_group, cs.invert_vertex_group = "head_shape", True     # the face's layers must not be smoothed apart
    bpy.context.view_layer.update()
    base, nrm, deltas = evaluate(ob, len(shape_names))
    if len(base) != len(model.vertices):
        raise SystemExit("vertex count changed: %d != %d" % (len(base), len(model.vertices)))
    feet = [i for i, b in enumerate(model.bones) if b.name in ("左足首", "右足首", "左足先EX", "右足先EX", "左つま先", "右つま先")]
    fv_ = [vi for vi, v in enumerate(model.vertices) if max(zip(v.weights, v.bones))[1] in feet]
    g0 = float(base[fv_, 2].min()) if fv_ else float(base[:, 2].min())
    base, J, ncut = trim_hair(model, base.astype(np.float64), J, cfg, g0, float(info["skull_top"] - g0))
    print("HAIR locks cut to length: %d" % ncut)
    head = None
    if cfg["head_rebuild"]:
        base, nrm, deltas, head = rebuild_face(model, ob, base.astype(np.float64), [d.astype(np.float64) for d in deltas], cfg, outdir, J, A)
    ao.hide_render = True
    lo, hi = base.min(0), base.max(0)
    # the figure's height: ground to the top of the skull (hair ornaments and hats do not count)
    feet = [i for i, b in enumerate(model.bones) if b.name in ("左足首", "右足首", "左足先EX", "右足先EX", "左つま先", "右つま先")]
    fv = [vi for vi, v in enumerate(model.vertices) if max(zip(v.weights, v.bones))[1] in feet]
    lo = lo.copy(); lo[2] = base[fv, 2].min() if fv else lo[2]
    height = float(info["skull_top"] - lo[2])
    hj = J[info["head_i"]][2]
    print("CHIBI height %.3f (orig %.3f)  head share %.2f  leg share %.2f  scales: leg %.2f torso %.2f arm %.2f" % (
        height, info["orig"]["height"], (info["skull_top"] - J[[b.name for b in model.bones].index("首")][2]) / height,
        ((J[[b.name for b in model.bones].index("左足")][2]) - lo[2]) / height, info["leg"], info["torso"], info["arm"]))

    def back(a):   # Blender -> PMX axes
        return np.stack([a[:, 0], a[:, 2], a[:, 1]], axis=1).astype(np.float32)

    out = {"joints": back(np.array(J)), "verts": back(base), "normals": back(nrm),
           "ground": np.float32(lo[2]), "height": np.float32(height), "game_height": np.float32(cfg["height"])}
    for i, d in enumerate(deltas):
        out["shape_%03d" % i] = back(d)
    if head:      # extra geometry of the chibi only: the base head (triangle soup, skinned to the head bone) with
        # its own texture chibi_face.png; the winding flips with the axis swap
        fl = np.arange(len(head["soup"])).reshape(-1, 3)[:, [0, 2, 1]].ravel()
        out.update(head_verts=back(head["soup"])[fl], head_normals=back(head["soup_n"])[fl],
                   head_uv=np.stack([head["soup_uv"][:, 0], 1.0 - head["soup_uv"][:, 1]], axis=1).astype(np.float32)[fl])
    np.savez_compressed(os.path.join(outdir, "chibi.npz"), **out)
    json.dump({"shapes": shape_names, "config": cfg, "scales": {k: info[k] for k in ("leg", "torso", "arm", "head_scale")}},
              open(os.path.join(outdir, "chibi.json"), "w"), ensure_ascii=False, indent=1)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(outdir, "chibi.blend"))
    if "--no-render" not in argv:
        render(outdir, lo, hi, model, ob)
        pose_render(model, ob, J, outdir, lo, hi)


if __name__ == "__main__":
    main()
