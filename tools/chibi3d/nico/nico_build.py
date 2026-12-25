# blender -b -P nico_build.py -- W mode(nico|base) tex.png|none normal.png|none out.blend out.fbx|none
# Builds the rigged chibi (T-pose, Unity humanoid names; nico mode adds the twin-tail chains and the sculpt layers).
# The body's face polygons use their own material slot (<Name>_Face); its UVs are the fixed top-left quarter.
import bpy, sys, os, json, math, numpy as np
from mathutils import Vector, Matrix
a = sys.argv[sys.argv.index('--')+1:]
W, MODE, TEX, NRM, BLEND, FBX = a[0], a[1], a[2], a[3], a[4], a[5]
NAME = 'NicoChibi' if MODE == 'nico' else 'ChibiBase'
sfx = '' if MODE == 'nico' else '_base'
dec = np.load(f'{W}/data/dec{sfx}.npz'); names = [str(x) for x in dec['names']]
wts = np.load(f'{W}/data/weights{sfx}.npz'); bj = json.load(open(f'{W}/data/bones{sfx}.json')); BN = bj['order']; BONES = bj['bones']
CX = json.load(open(f'{W}/data/base_rig.json'))['XS']
# one shared scale for the base and Nico: Nico's full height (shoe sole to hair top) = 0.60 m
if MODE == 'nico':
    allV = np.concatenate([dec[f'{nm}_v'] for nm in names])
    FLOOR = allV[:, 2].min(); TOP = allV[:, 2].max(); HEIGHT = 0.60; S = HEIGHT/(TOP - FLOOR)
else:
    sj = json.load(open(f'{W}/data/scale.json')); S = sj['S']; FLOOR = sj['FLOOR']
    FLOOR = min(FLOOR, float(dec['Body_v'][:, 2].min()))
OFF = np.array([CX, 124.3, FLOOR])
def M(p): p = np.asarray(p, float); return (p - OFF)*S
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
def make_mat(mname, col):
  mat = bpy.data.materials.new(mname); mat.use_nodes = True
  nt = mat.node_tree; bsdf = nt.nodes['Principled BSDF']; bsdf.inputs['Roughness'].default_value = 0.8
  bsdf.inputs['Base Color'].default_value = col
  if TEX != 'none':
    img = bpy.data.images.get(os.path.basename(TEX)) or bpy.data.images.load(TEX); img.colorspace_settings.name = 'sRGB'
    tn = nt.nodes.new('ShaderNodeTexImage'); tn.image = img; tn.interpolation = 'Linear'
    nt.links.new(tn.outputs['Color'], bsdf.inputs['Base Color'])
  if NRM != 'none':
    ni = bpy.data.images.get(os.path.basename(NRM)) or bpy.data.images.load(NRM); ni.colorspace_settings.name = 'Non-Color'
    tn2 = nt.nodes.new('ShaderNodeTexImage'); tn2.image = ni
    nm_ = nt.nodes.new('ShaderNodeNormalMap'); nm_.inputs['Strength'].default_value = 0.6
    nt.links.new(tn2.outputs['Color'], nm_.inputs['Color']); nt.links.new(nm_.outputs['Normal'], bsdf.inputs['Normal'])
  return mat
SKIN = (0.93, 0.76, 0.66, 1)
mat = make_mat(NAME if MODE == 'nico' else NAME + '_Skin', SKIN if MODE == 'base' else (0.72, 0.72, 0.72, 1))
matF = make_mat(NAME + '_Face', SKIN if MODE == 'base' else (0.72, 0.72, 0.72, 1))
# armature
arm = bpy.data.armatures.new(NAME + 'Rig'); rigob = bpy.data.objects.new('Armature', arm)
sc.collection.objects.link(rigob); bpy.context.view_layer.objects.active = rigob
bpy.ops.object.mode_set(mode='EDIT')
for b in BN:
    hd, tl, par = BONES[b]; eb = arm.edit_bones.new(b); eb.head = Vector(M(hd)); eb.tail = Vector(M(tl))
for b in BN:
    eb = arm.edit_bones[b]; par = BONES[b][2]
    if par: eb.parent = arm.edit_bones[par]; eb.use_connect = False
    # rolls: limbs point along X / -Z; keep a consistent up axis
    eb.align_roll(Vector((0, 0, 1)) if abs(eb.vector.normalized().z) < 0.7 else Vector((0, -1, 0)))
bpy.ops.object.mode_set(mode='OBJECT')
objs = []
for nm in names:
    V = dec[f'{nm}_v']; idx = dec[f'{nm}_idx']; sz = dec[f'{nm}_sizes']; UV = dec[f'{nm}_uv']; REG = dec[f'{nm}_reg']
    F = [f.tolist() for f in np.split(idx, np.cumsum(sz)[:-1])]
    me = bpy.data.meshes.new(nm); me.from_pydata([tuple(M(v)) for v in V], [], F)
    uvl = me.uv_layers.new(name='UVMap'); uvl.data.foreach_set('uv', UV.reshape(-1).astype(np.float32))
    me.update(); me.materials.append(mat)
    if nm == 'Body':
        me.materials.append(matF)
        me.polygons.foreach_set('material_index', (REG == 0).astype(np.int32)); me.update()
    ob = bpy.data.objects.new(nm, me); sc.collection.objects.link(ob); objs.append(ob)
    me.shade_smooth()
    w = wts[f'{nm}_w']
    for bi, b in enumerate(BN):
        col = w[:, bi]; nz = np.nonzero(col > 1e-3)[0]
        if len(nz) == 0: continue
        g = ob.vertex_groups.new(name=b)
        for val in np.unique(np.round(col[nz], 3)):
            ids = nz[np.round(col[nz], 3) == val]; g.add(ids.tolist(), float(val), 'REPLACE')
    ob.parent = rigob
    mod = ob.modifiers.new('Armature', 'ARMATURE'); mod.object = rigob
# auto smooth by angle for crisp folds
for ob in objs:
    bpy.ops.object.select_all(action='DESELECT'); ob.select_set(True); bpy.context.view_layer.objects.active = ob
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(55 if ob.name != 'Body' else 80))
if MODE == 'nico': json.dump(dict(S=S, OFF=OFF.tolist(), FLOOR=float(FLOOR)), open(f'{W}/data/scale.json', 'w'))
else: json.dump(dict(S=S, OFF=OFF.tolist(), FLOOR=float(FLOOR)), open(f'{W}/data/scale_base.json', 'w'))
bpy.context.preferences.filepaths.save_version = 0      # no .blend1 backups next to the outputs
bpy.ops.wm.save_as_mainfile(filepath=BLEND)
if FBX != 'none':
    bpy.ops.object.select_all(action='DESELECT')
    for ob in objs: ob.select_set(True)
    rigob.select_set(True); bpy.context.view_layer.objects.active = rigob
    bpy.ops.export_scene.fbx(filepath=FBX, use_selection=True, object_types={'ARMATURE', 'MESH'}, add_leaf_bones=False,
                             path_mode='COPY', embed_textures=False, mesh_smooth_type='FACE', use_armature_deform_only=True,
                             bake_anim=False, apply_scale_options='FBX_SCALE_ALL')
print('BUILT', NAME, 'tris', sum(len(p.vertices) - 2 for o in objs for p in o.data.polygons), 'bones', len(BN), 'scale', S)
