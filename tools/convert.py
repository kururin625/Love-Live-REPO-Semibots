"""PMX (SIFAS model) -> model.bin + info.json for the Unity importer (unity/Assets/Editor/LLImport.cs).

usage: convert.py MODEL.pmx OUTDIR

Coordinates: MMD (left-handed, Y up, faces -Z, ~8.5 cm units) -> Unity (left-handed, Y up, faces +Z, metres):
a half turn about Y and a scale, so triangle winding is unchanged. Bones are written at their rest (A-pose)
positions with identity rotation; the importer turns the arms into a T-pose for the humanoid avatar.
"""
import json
import os
import shutil
import struct
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pmx  # noqa: E402
import numpy as np  # noqa: E402

SCALE = 0.085

#: MMD bone -> Unity human bone
HUMAN = {
    "腰": "Hips", "上半身": "Spine", "上半身1": "Chest", "上半身2": "UpperChest", "首": "Neck", "頭": "Head",
    "左目": "LeftEye", "右目": "RightEye",
    "左肩": "LeftShoulder", "左腕": "LeftUpperArm", "左ひじ": "LeftLowerArm", "左手首": "LeftHand",
    "右肩": "RightShoulder", "右腕": "RightUpperArm", "右ひじ": "RightLowerArm", "右手首": "RightHand",
    "左足": "LeftUpperLeg", "左ひざ": "LeftLowerLeg", "左足首": "LeftFoot", "左足先EX": "LeftToes",
    "右足": "RightUpperLeg", "右ひざ": "RightLowerLeg", "右足首": "RightFoot", "右足先EX": "RightToes",
}
for _s, _S in (("左", "Left"), ("右", "Right")):
    for _f, _F in (("親指", "Thumb"), ("人指", "Index"), ("中指", "Middle"), ("薬指", "Ring"), ("小指", "Little")):
        _digits = "０１２" if _f == "親指" else "１２３"
        for _d, _D in zip(_digits, ("Proximal", "Intermediate", "Distal")):
            HUMAN[_s + _f + _d] = "%s %s %s" % (_S, _F, _D)

#: readable names for the bones whose English name is empty
BONE_EN = {"腰キャンセル左": "waist cancel_L", "腰キャンセル右": "waist cancel_R", "左肩C": "shoulderC_L",
           "右肩C": "shoulderC_R", "左腕捩1": "arm twist1_L", "左腕捩2": "arm twist2_L", "左腕捩3": "arm twist3_L",
           "右腕捩1": "arm twist1_R", "右腕捩2": "arm twist2_R", "右腕捩3": "arm twist3_R",
           "左手捩1": "wrist twist1_L", "左手捩2": "wrist twist2_L", "左手捩3": "wrist twist3_L",
           "右手捩1": "wrist twist1_R", "右手捩2": "wrist twist2_R", "右手捩3": "wrist twist3_R"}

MORPH_EN = {"まばたき": "Blink", "笑い": "EyeSmile", "ウィンク": "Wink_L", "ウィンク右": "Wink_R", "閑か": "Calm",
            "びっくり": "Surprised", "あ": "A", "い": "I", "う": "U", "え": "E", "お": "O", "ん": "N", "ワ": "Wa",
            "う2": "U2", "∧": "Hat", "お2": "O2", "□": "Box", "困る": "BrowSad", "真面目": "BrowSerious",
            "怒り": "BrowAngry", "にこり": "BrowHappy", "はぅ": "Hau", "ウィンク２": "Wink2_L", "ｳｨﾝｸ２右": "Wink2_R",
            "じと目": "Jito", "なごみ": "Nagomi", "上": "BrowUp", "下": "BrowDown", "にやり": "Grin", "ぺろっ": "Tongue",
            "口角上げ": "MouthUp", "口角下げ": "MouthDown",
            "▲": "Hat"}  # some models draw the "hat" mouth as a filled triangle


def _ascii(s):
    return bool(s) and all(32 <= ord(c) < 127 for c in s)


def bone_name(b, i):
    if b.name in BONE_EN:
        return BONE_EN[b.name]
    if _ascii(b.name_en):
        return b.name_en
    if _ascii(b.name):
        return b.name
    return "bone_%d" % i


def is_dyna(b):
    return "Dyna" in b.name


def is_face_part(m, mat):
    """Face skin, eyes, lashes, mouth and lips: everything on the head texture except the hair (the outlined
    material named after the texture)."""
    tex = os.path.basename((m.texture_of(mat) or "").replace("\\", "/"))
    if "_head" not in tex:
        return False
    return not ((mat.flags & 0x10) and mat.name == os.path.splitext(tex)[0])


#: how far the face normals lean towards straight ahead (0 = plain ellipsoid)
FACE_NORMAL_FORWARD = 0.5
#: how much of the ellipsoid's up/down curve the face normals keep: with all of it the chin pointed down, away
#: from the menu's main light above, and a bowed head (the menu's opening idle, cursor low) got a dark lower face
FACE_NORMAL_VERTICAL = 0.35


def face_normals(m):
    """Vertex index -> PMX-space normal for the face parts. The models' own normals follow the faceted nose and
    cheeks (a grey wedge down the middle of the face in a toon shader) and the irises' all point straight up
    (lit by ceiling lamps only, grey when lit from the front). Toon faces want one soft surface: the normals of
    an ellipsoid around the head, leaned a little forward. Vertices shared with the hair keep their own."""
    face, other = set(), set()
    for mat in m.materials:
        idx = m.indices[mat.first_index:mat.first_index + mat.index_count]
        (face if is_face_part(m, mat) else other).update(idx)
    face -= other
    if not face:
        return {}
    P = [m.vertices[i].pos for i in face]
    xs, ys, zs = [p[0] for p in P], [p[1] for p in P], [p[2] for p in P]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    rx, ry = max(max(xs) - cx, 1e-3), max((max(ys) - min(ys)) / 2, 1e-3)
    cz = min(zs) + rx          # PMX faces look down -z: the face front is the smallest z
    out = {}
    for i in face:
        x, y, z = m.vertices[i].pos
        n = ((x - cx) / (rx * rx), FACE_NORMAL_VERTICAL * (y - cy) / (ry * ry), (z - cz) / (rx * rx))
        l = max(sum(c * c for c in n) ** 0.5, 1e-9)
        n = (n[0] / l, n[1] / l, n[2] / l - FACE_NORMAL_FORWARD)
        l = max(sum(c * c for c in n) ** 0.5, 1e-9)
        out[i] = (n[0] / l, n[1] / l, n[2] / l)
    return out


def convert(path, outdir):
    m = pmx.read_file(path)
    for i, b in enumerate(m.bones):     # a bone that is its own parent (Hanayo's Snow Halation rip: 全ての親) is a root
        if b.parent == i:
            b.parent = -1
    nb = len(m.bones)
    weighted = set()
    for v in m.vertices:
        for bi, w in zip(v.bones, v.weights):
            if w > 0:
                weighted.add(bi)
    hips = m.bone_index("腰")
    if hips < 0:
        raise SystemExit("no 腰 bone in " + path)

    def under_hips(i):
        while i >= 0:
            if i == hips:
                return True
            i = m.bones[i].parent
        return False

    keep = set()
    for i, b in enumerate(m.bones):
        if i in weighted or b.name in HUMAN or (is_dyna(b) and under_hips(i)):
            j = i
            while j >= 0 and j not in keep:
                keep.add(j)
                j = m.bones[j].parent
    # bones above the hips (centre, groove, mother) are dropped: Hips hangs under "Armature"
    j, seen = m.bones[hips].parent, set()
    while j >= 0 and j not in seen:      # Hanayo's Snow Halation rip has a parent loop up there
        seen.add(j)
        keep.discard(j)
        j = m.bones[j].parent
    stray = [i for i in keep if not under_hips(i)]
    order = [i for i in range(nb) if i in keep]
    # parents first
    order.sort(key=lambda i: (_depth(m, i), i))
    remap = {old: new for new, old in enumerate(order)}
    names, used = [], set()
    for old in order:
        n = bone_name(m.bones[old], old)
        base, k = n, 2
        while n in used:
            n = "%s_%d" % (base, k)
            k += 1
        used.add(n)
        names.append(n)

    def tp(p):
        return (-p[0] * SCALE, p[1] * SCALE, -p[2] * SCALE)

    def tn(p):
        return (-p[0], p[1], -p[2])

    out = bytearray(b"LLM1")

    def s(x):
        d = x.encode("utf-8")
        out.extend(struct.pack("<i", len(d)))
        out.extend(d)

    # ---- bones
    out.extend(struct.pack("<i", len(order)))
    jiggle = []
    for new, old in enumerate(order):
        b = m.bones[old]
        par = b.parent
        while par >= 0 and par not in keep:
            par = m.bones[par].parent
        if old == hips or (par < 0):
            par_new = -1          # under Armature (strays as well)
        else:
            par_new = remap[par]
        s(names[new])
        out.extend(struct.pack("<i3f", par_new, *tp(b.pos)))
        s(HUMAN.get(b.name, ""))
        # chest bones stay static: the girls are high-school students (no chest jiggle, 2026-12-20)
        if is_dyna(b) and not (par >= 0 and is_dyna(m.bones[par])) and "Breast" not in b.name:
            n = b.name
            kind = "Hair" if ("Hair" in n or "HeadParts" in n) else "Skirt" if ("Skirt" in n or "Belt" in n) \
                else "Breast" if "Breast" in n else "Other"
            jiggle.append((new, kind))

    # ---- vertices
    nv = len(m.vertices)
    out.extend(struct.pack("<i", nv))
    for v in m.vertices:
        out.extend(struct.pack("<3f", *tp(v.pos)))
    fn = face_normals(m)
    for i, v in enumerate(m.vertices):
        out.extend(struct.pack("<3f", *tn(fn.get(i, v.normal))))
    for v in m.vertices:
        out.extend(struct.pack("<2f", v.uv[0], 1.0 - v.uv[1]))
    for v in m.vertices:
        bw = sorted(((w, remap[bi]) for bi, w in zip(v.bones, v.weights) if w > 0), reverse=True)[:4]
        tot = sum(w for w, _ in bw) or 1.0
        bw += [(0.0, 0)] * (4 - len(bw))
        out.extend(struct.pack("<4i4f", *[bi for _, bi in bw], *[w / tot for w, _ in bw]))

    # ---- submeshes: grouped by texture and outline flag, in draw order
    groups = []
    for mat in m.materials:
        tex = m.texture_of(mat) or ""
        tex = os.path.basename(tex.replace("\\", "/"))
        outline = 1 if (mat.flags & 0x10) else 0
        key = (tex, outline, is_face_part(m, mat))
        idx = m.indices[mat.first_index:mat.first_index + mat.index_count]
        for g in groups:
            if g[0] == key:
                g[1].extend(idx)
                break
        else:
            groups.append((key, list(idx)))
    out.extend(struct.pack("<i", len(groups)))
    subs = []
    for (tex, outline, face), idx in groups:
        kind = "Body" if "_body" in tex else ("FaceLine" if outline else "Face") if face else "Head"
        name = kind if kind not in [x["name"] for x in subs] else "%s%d" % (kind, len(subs))
        subs.append({"name": name, "texture": tex, "outline": outline, "triangles": len(idx) // 3})
        s(name)
        s(tex)
        out.extend(struct.pack("<ii", outline, len(idx)))
        out.extend(struct.pack("<%di" % len(idx), *idx))

    # ---- chibi (Smol): built in Blender by blender_chibi.py (Nendoroid look, head from the base chibi model with
    # the face painted on), written after everything else (see the end)
    chibi, cdir = build_chibi(path, outdir)
    cJ, cV, cN = chibi["joints"], chibi["verts"], chibi["normals"]
    cheight = float(chibi["height"])

    # ---- blendshapes
    shapes = []
    cshapes = []          # the same shapes on the chibi: deltas through each vertex's chibi map
    ck = -1               # index among the vertex morphs: the order of the shapes in chibi.npz
    for mo in m.morphs:
        if mo.kind == 1:
            ck += 1
        if mo.kind != 1 or not mo.offsets:
            continue
        cd = chibi["shape_%03d" % ck]
        en = MORPH_EN.get(mo.name) or (mo.name_en if _ascii(mo.name_en) else None) or ("Morph_%d" % len(shapes))
        if mo.name == "なごみ" and not any(o.name == "閑か" for o in m.morphs):
            en = "Calm"  # (Hanayo) her calm eyes go by another name
        if any(n == en for n, _ in shapes):  # (Maki) a morph listed twice: Unity wants unique names
            en = next(en + "_%d" % k for k in range(2, 99) if not any(n == en + "_%d" % k for n, _ in shapes))
        coffs = [(vi, tuple(float(c) * SCALE for c in tn(cd[vi]))) for vi, d in mo.offsets]
        offs = [(vi, tn(d)) for vi, d in mo.offsets]
        offs = [(vi, (d[0] * SCALE, d[1] * SCALE, d[2] * SCALE)) for vi, d in offs]
        shapes.append((en, offs))
        cshapes.append(coffs)
        if mo.name == "まばたき":
            # a blink per eye: the character's left is at -x in Unity
            left = [k for k, (vi, _) in enumerate(offs) if -m.vertices[vi].pos[0] < 0]
            right = [k for k, (vi, _) in enumerate(offs) if -m.vertices[vi].pos[0] >= 0]
            shapes.append(("Blink_L", [offs[k] for k in left]))
            shapes.append(("Blink_R", [offs[k] for k in right]))
            cshapes.append([coffs[k] for k in left])
            cshapes.append([coffs[k] for k in right])
    out.extend(struct.pack("<i", len(shapes)))
    for en, offs in shapes:
        s(en)
        out.extend(struct.pack("<i", len(offs)))
        for vi, d in offs:
            out.extend(struct.pack("<i3f", vi, *d))

    # ---- jiggle roots
    out.extend(struct.pack("<i", len(jiggle)))
    for bi, kind in jiggle:
        out.extend(struct.pack("<i", bi))
        s(kind)

    # ---- chibi block: "CHB1", smol scale, joints (same bone order), vertices, normals, shape deltas (same order)
    out.extend(b"CHB1")
    smol_scale = float(chibi["game_height"]) / (cheight * SCALE)
    out.extend(struct.pack("<f", smol_scale))
    out.extend(struct.pack("<i", len(order)))
    for old in order:
        out.extend(struct.pack("<3f", *tp(cJ[old])))
    out.extend(struct.pack("<i", nv))
    for k in range(nv):
        out.extend(struct.pack("<3f", *tp(cV[k])))
    for k in range(nv):
        out.extend(struct.pack("<3f", *tn(cN[k])))
    out.extend(struct.pack("<i", len(cshapes)))
    for coffs in cshapes:
        out.extend(struct.pack("<i", len(coffs)))
        for vi, d in coffs:
            out.extend(struct.pack("<3f", *d))

    # ---- chibi head block: "CHH1", triangle soup of the base head (all on the head bone), with its own texture
    has_head = "head_verts" in chibi
    if has_head:
        hv, hn, hu = chibi["head_verts"], chibi["head_normals"], chibi["head_uv"]
        out.extend(b"CHH1")
        out.extend(struct.pack("<ii", len(hv), order.index(m.bone_index("頭"))))
        for q in hv:
            out.extend(struct.pack("<3f", *tp(q)))
        for q in hn:
            out.extend(struct.pack("<3f", *tn(q)))
        for q in hu:
            out.extend(struct.pack("<2f", float(q[0]), 1.0 - float(q[1])))
    os.makedirs(outdir, exist_ok=True)
    if has_head:
        shutil.copyfile(os.path.join(cdir, "chibi_face.png"), os.path.join(outdir, "chibi_face.png"))
    with open(os.path.join(outdir, "model.bin"), "wb") as fh:
        fh.write(out)
    ys = [v.pos[1] for v in m.vertices]
    info = {"source": os.path.basename(path), "vertices": nv, "bones": len(order), "submeshes": subs,
            "shapes": [n for n, _ in shapes], "jiggle": [(names[b], k) for b, k in jiggle],
            "height": max(ys) * SCALE, "stray_bones": [names[remap[i]] for i in stray],
            "human": sorted(HUMAN[m.bones[o].name] for o in order if m.bones[o].name in HUMAN),
            "unknown_morphs": [mo.name for mo in m.morphs if mo.kind == 1 and mo.name not in MORPH_EN],
            "chibi": {"built_by": "blender_chibi.py", "head": has_head,
                      "baked_height_m": round(float(cheight * SCALE), 4), "smol_scale": round(smol_scale, 4),
                      "in_game_height_m": float(chibi["game_height"])}}
    info["motions"] = sifas_motions(path, outdir)
    with open(os.path.join(outdir, "info.json"), "w") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=1)
    return info


#: SIFAS home-screen motions (npz files you extracted yourself) -> controller slots. Only the home-screen
#: ("navi") motions are used, never the live/dance ones; SIFAS has no walk or run, so those stay the base mod's.
NAVI = os.path.expanduser("~/.cache/repo-lovelive/sifas-anim/out/navi/npz")
MOTION_SLOTS = {"Stand": "idle1_l", "SpecialIdle": "idle3_m"}
#: model folder id -> SIFAS character id where they differ (Rina's models are filed as ch9999)
CHARA_ALIAS = {"ch9999": "ch0209"}


def sifas_motions(path, outdir):
    """Writes OUTDIR/anim/<slot>.bin for the character's own home-screen motions; returns slot -> motion name."""
    import re
    import sifas_motion
    mt = re.search(r"(ch\d{4})_co\d+", path)
    if not mt or not os.path.isdir(NAVI):
        return {}
    ch = CHARA_ALIAS.get(mt.group(1), mt.group(1))
    adir = os.path.join(outdir, "anim")
    shutil.rmtree(adir, ignore_errors=True)
    done = {}
    for slot, kind in MOTION_SLOTS.items():
        hits = sorted(f for f in os.listdir(NAVI) if f.startswith(ch + "_") and f.endswith("_" + kind + ".npz"))
        if not hits:
            continue
        os.makedirs(adir, exist_ok=True)
        sifas_motion.main(os.path.join(NAVI, hits[0]), os.path.join(adir, slot + ".bin"))
        done[slot] = hits[0][:-4]
    return done


BLENDER = os.environ.get("BLENDER", os.path.expanduser("~/.local/opt/blender-4.2.23-linux-x64/blender"))


def build_chibi(path, outdir):
    """Run blender_chibi.py on the model (cached by the model's and the script's change times); returns (npz, dir)."""
    here = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(here, "blender_chibi.py")
    cdir = os.path.join(os.path.expanduser("~/.cache/repo-lovelive/chibi"), os.path.basename(os.path.normpath(outdir)))
    npz = os.path.join(cdir, "chibi.npz")
    if not (os.path.exists(npz) and os.path.getmtime(npz) > max(os.path.getmtime(path), os.path.getmtime(script))):
        os.makedirs(cdir, exist_ok=True)
        r = subprocess.run([BLENDER, "-b", "--python", script, "--", path, cdir, "--no-render"], capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(npz) or os.path.getmtime(npz) < os.path.getmtime(script):
            raise SystemExit("blender_chibi.py failed:\n" + (r.stdout + r.stderr)[-3000:])
    return np.load(npz), cdir


def _depth(m, i):
    d = 0
    while m.bones[i].parent >= 0:
        i = m.bones[i].parent
        d += 1
    return d


if __name__ == "__main__":
    print(json.dumps(convert(sys.argv[1], sys.argv[2]), ensure_ascii=False)[:1500])
