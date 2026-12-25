# blender -b -P build.py -- W tex.png out.blend out.fbx
# Builds the textured, rigged chibi Honoka (Unity humanoid bone names) from dec.npz.
import bpy, bmesh, sys, json, math, numpy as np
from mathutils import Vector, Matrix
a = sys.argv[sys.argv.index('--')+1:]
W, TEX, BLEND, FBX = a[0], a[1], a[2], a[3]
d = np.load(f'{W}/dec.npz'); V = d['v'].astype(float); T = d['t']; FP = d['fp']; UV = d['uv']; VP = d['vp']
PART = json.load(open(f'{W}/parts.json')); meta = json.load(open(f'{W}/honoka_meta.json'))
FLOOR = V[:, 2].min(); HEIGHT_M = 0.60
S = HEIGHT_M / (V[:, 2].max() - FLOOR)
def M(p): p = np.asarray(p, float); return Vector(((p[0])*S, (p[1])*S, (p[2]-FLOOR)*S))
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
me = bpy.data.meshes.new('HonokaChibi')
me.from_pydata([tuple(M(v)) for v in V], [], T.tolist())
uvl = me.uv_layers.new(name='UVMap'); uvl.data.foreach_set('uv', UV.reshape(-1).astype(np.float32))
me.update()
ob = bpy.data.objects.new('HonokaChibi', me); sc.collection.objects.link(ob)
bpy.context.view_layer.objects.active = ob; ob.select_set(True)
bpy.ops.object.shade_smooth_by_angle(angle=math.radians(50))
# material
mat = bpy.data.materials.new('HonokaChibi'); mat.use_nodes = True
nt = mat.node_tree; bsdf = nt.nodes['Principled BSDF']
img = bpy.data.images.load(TEX); img.colorspace_settings.name = 'sRGB'
tn = nt.nodes.new('ShaderNodeTexImage'); tn.image = img; tn.interpolation = 'Linear'
nt.links.new(tn.outputs['Color'], bsdf.inputs['Base Color'])
bsdf.inputs['Roughness'].default_value = 0.75
me.materials.append(mat)
# ---- the yellow hair bow: separate crisp mesh joined into the body ----
import bmesh
bw = meta['bow']; bcm = np.array(bw['center']); nb = np.array(bw['normal']); av = np.array(bw['a']); bv = np.array(bw['b'])
buv = json.load(open(f'{W}/bow_uv.json'))
bm = bmesh.new()
def blob(center, ax_u, ax_v, ax_w, ru, rv, rw, taper=0.0, segs=10, rings=7):
    r = bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=1.0)
    for v in r['verts']:
        p = np.array(v.co)
        t = (p[0] + 1)/2                                 # 0..1 along u
        sc = 1 - taper*(1 - t)
        q = center + ax_u*p[0]*ru + ax_v*p[1]*rv*sc + ax_w*p[2]*rw*sc
        v.co = tuple(q)
bcm = bcm + nb*0.1
for sg in (-1, 1):
    u = av*sg
    blob(bcm + u*2.55 + 0.25*bv, u, bv, nb, 2.7, 2.2, 0.55, taper=0.5)
blob(bcm + nb*0.25, av, bv, nb, 1.1, 1.2, 0.7)
for sg in (-1, 1):
    d = -bv*0.92 + av*sg*0.38; d /= np.linalg.norm(d); side = np.cross(nb, d)
    blob(bcm + d*2.0 - nb*0.1, d, side, nb, 1.8, 0.62, 0.32, taper=-0.6, segs=8, rings=5)
bmesh.ops.triangulate(bm, faces=bm.faces)
bme = bpy.data.meshes.new('bow'); bm.to_mesh(bme); bm.free()
for v in bme.vertices: v.co = M(np.array(v.co))
bo = bpy.data.objects.new('bow', bme); sc.collection.objects.link(bo)
bul = bme.uv_layers.new(name='UVMap')
for i, l in enumerate(bul.data): l.uv = (buv['u'] + (i % 3 - 1)*buv['du']*0.3, buv['v'] + ((i//3) % 3 - 1)*buv['du']*0.3)
bme.materials.append(mat)
NB_BOW = len(bme.vertices)
bpy.ops.object.select_all(action='DESELECT'); bo.select_set(True); ob.select_set(True); bpy.context.view_layer.objects.active = ob
bpy.ops.object.join()
bpy.ops.object.shade_smooth_by_angle(angle=math.radians(50))
me = ob.data
nv_body = len(V)
# ---- armature (Unity humanoid names) ----
J = meta['joints']
bones = {
 'Hips': ([0, -0.8, -13.0], [0, -0.8, -10.0], None),
 'Spine': ([0, -0.8, -10.0], [0, -0.8, -5.5], 'Hips'),
 'Chest': ([0, -0.8, -5.5], [0, -1.2, 1.2], 'Spine'),
 'Neck': ([0, -1.2, 1.2], [0, -1.2, 4.6], 'Chest'),
 'Head': ([0, -1.2, 4.6], [0, -1.2, 22.0], 'Neck'),
 'Ponytail1': ([-17.0, 4.2, 31.0], [-23.4, 4.6, 32.0], 'Head'),
 'Ponytail2': ([-23.4, 4.6, 32.0], [-25.0, 4.0, 21.0], 'Ponytail1'),
}
for side, sg in (('Left', 1), ('Right', -1)):
    j = J['L' if sg > 0 else 'R']
    bones[f'{side}Shoulder'] = ([sg*1.8, -0.6, -0.2], j['shoulder'], 'Chest')
    bones[f'{side}UpperArm'] = (j['shoulder'], j['elbow'], f'{side}Shoulder')
    bones[f'{side}LowerArm'] = (j['elbow'], j['wrist'], f'{side}UpperArm')
    bones[f'{side}Hand'] = (j['wrist'], j['hand'], f'{side}LowerArm')
    bones[f'{side}UpperLeg'] = ([sg*5.2, -1.0, -14.5], [sg*5.3, -1.6, -22.0], 'Hips')
    bones[f'{side}LowerLeg'] = ([sg*5.3, -1.6, -22.0], [sg*5.3, -0.8, -28.3], f'{side}UpperLeg')
    bones[f'{side}Foot'] = ([sg*5.3, -0.8, -28.3], [sg*5.3, -4.5, -31.0], f'{side}LowerLeg')
    bones[f'{side}Toes'] = ([sg*5.3, -4.5, -31.0], [sg*5.3, -7.2, -31.0], f'{side}Foot')
arm = bpy.data.armatures.new('HonokaChibiRig'); rig = bpy.data.objects.new('Armature', arm)
sc.collection.objects.link(rig); bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode='EDIT')
for name, (hd, tl, par) in bones.items():
    eb = arm.edit_bones.new(name); eb.head = M(hd); eb.tail = M(tl)
for name, (hd, tl, par) in bones.items():
    eb = arm.edit_bones[name]
    if par: eb.parent = arm.edit_bones[par]; eb.use_connect = False
    eb.roll = 0
bpy.ops.object.mode_set(mode='OBJECT')
# ---- skin weights (computed in model mm space) ----
P = VP; x, y, z = V.T
NBW = len(me.vertices) - len(V)
assert NBW >= 0
def sm(e0, e1, t): t = np.clip((t - e0)/(e1 - e0), 0, 1); return t*t*(3 - 2*t)
Wt = {b: np.zeros(len(V)) for b in bones}
isP = lambda *ks: np.isin(P, [PART[k] for k in ks])
head = isP('hair', 'face', 'ribbon')
# ponytail: vertices well outside the head on -X side, in the tail volume
pt = head & (x < -15.0) & (z > 18) & (y > -3)
t_p = np.clip(((-x) - 15.0)/4.0, 0, 1)
low = sm(29, 25, z) * (x < -22.0)
Wt['Ponytail2'] += pt * t_p * low
Wt['Ponytail1'] += pt * t_p * (1 - low)
Wt['Head'] += head * (1 - pt*t_p)
neck = isP('skin') & (np.abs(x) < 3.5) & (z > -1.5)
Wt['Neck'] += neck * sm(1.0, 3.5, z) * 0 + neck * (1 - sm(3.8, 5.0, z))
Wt['Head'] += neck * sm(3.8, 5.0, z)
tor = isP('torso') | (isP('skin') & ~neck & (np.abs(x) < 4.5) & (z > -3))
c = sm(-7.5, -4.0, z); s_ = sm(-11.5, -8.5, z)
Wt['Chest'] += tor * c; Wt['Spine'] += tor * (1 - c) * s_; Wt['Hips'] += tor * (1 - c) * (1 - s_)
# arms: project onto the segment chain
armv = isP('sleeve', 'hand') | (isP('skin') & ~neck & ~tor)
for side, sg in (('Left', 1), ('Right', -1)):
    j = J['L' if sg > 0 else 'R']; Sp, E, Wr = (np.array(j[k]) for k in ('shoulder', 'elbow', 'wrist'))
    m = armv & (np.sign(x) == sg)
    p = V - Sp; dd = (j['hand'] and (np.array(j['hand']) - Sp)); L = np.linalg.norm(dd); dd /= L
    t = (p @ dd)
    le, lw = np.linalg.norm(E - Sp), np.linalg.norm(Wr - Sp)
    ua = 1 - sm(le - 0.8, le + 0.8, t); la = sm(le - 0.8, le + 0.8, t) * (1 - sm(lw - 0.6, lw + 0.6, t)); hd = sm(lw - 0.6, lw + 0.6, t)
    ch = 1 - sm(-0.8, 1.2, t)          # blend into the chest at the shoulder
    Wt[f'{side}UpperArm'] += m * ua * (1 - ch); Wt['Chest'] += m * ch
    Wt[f'{side}LowerArm'] += m * la; Wt[f'{side}Hand'] += m * hd
    Wt[f'{side}Hand'] += isP('hand') * (np.sign(x) == sg) * 0   # (hands already covered by hd)
# skirt: hips, hem pulled a little by the thighs
sk = isP('skirt')
for side, sg in (('Left', 1), ('Right', -1)):
    f = sk * sm(-12.5, -16.5, z) * np.clip(0.5 + 0.5*sg*x/6.0, 0, 1) * 0.45
    Wt[f'{side}UpperLeg'] += f
legw = sk * (1 - sm(-12.5, -16.5, z)*0.45)
Wt['Hips'] += legw
# legs + shoes
lg = isP('leg', 'shoe')
for side, sg in (('Left', 1), ('Right', -1)):
    m = lg & (np.sign(x) == sg)
    kn = sm(-21.0, -23.0, z); an = sm(-27.6, -29.0, z); toe = sm(-3.0, -4.8, y) * (z < -29.0)
    hipb = 1 - sm(-13.5, -15.5, z)
    Wt['Hips'] += m * hipb
    Wt[f'{side}UpperLeg'] += m * (1 - hipb) * (1 - kn)
    Wt[f'{side}LowerLeg'] += m * kn * (1 - an)
    Wt[f'{side}Foot'] += m * an * (1 - toe)
    Wt[f'{side}Toes'] += m * an * toe
for b in Wt: Wt[b] = np.concatenate([Wt[b], np.zeros(NBW)])
Wt['Head'][len(V):] = 1.0
tot = sum(Wt.values()); orphan = tot < 1e-6
print('orphans', int(orphan.sum()))
Wt['Hips'] += orphan; tot = sum(Wt.values())
for b in Wt:
    w = Wt[b] / tot
    nz = np.nonzero(w > 1e-3)[0]
    if len(nz) == 0: continue
    g = ob.vertex_groups.new(name=b)
    for val in np.unique(np.round(w[nz], 3)):
        ids = nz[np.round(w[nz], 3) == val]; g.add(ids.tolist(), float(val), 'REPLACE')
ob.parent = rig
mod = ob.modifiers.new('Armature', 'ARMATURE'); mod.object = rig
bpy.ops.wm.save_as_mainfile(filepath=BLEND)
bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); rig.select_set(True)
bpy.context.view_layer.objects.active = rig
bpy.ops.export_scene.fbx(filepath=FBX, use_selection=True, object_types={'ARMATURE', 'MESH'}, add_leaf_bones=False,
                         path_mode='COPY', embed_textures=False, mesh_smooth_type='FACE', use_armature_deform_only=True,
                         bake_anim=False, apply_scale_options='FBX_SCALE_ALL')
print('BUILT tris', len(me.polygons), 'verts', len(me.vertices), 'height m', HEIGHT_M)
