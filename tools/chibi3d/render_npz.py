# blender -b -P render_npz.py -- in.npz outprefix [views...]; renders ortho views of a Z-up mesh (vertex colours if 'c')
import bpy, sys, numpy as np, math
argv = sys.argv[sys.argv.index('--')+1:]
src, out = argv[0], argv[1]
views = argv[2:] or ['front','side','back','q34']
d = np.load(src)
V = d['v'].astype(float); T = d['t']
bpy.ops.wm.read_factory_settings(use_empty=True)
me = bpy.data.meshes.new('m'); me.from_pydata(V.tolist(), [], T.tolist()); me.update()
ob = bpy.data.objects.new('m', me); bpy.context.collection.objects.link(ob)
for p in me.polygons: p.use_smooth = True
mat = bpy.data.materials.new('mat'); mat.use_nodes = True
bsdf = mat.node_tree.nodes['Principled BSDF']
if 'c' in d.files:
    C = d['c']
    ca = me.color_attributes.new('col', 'FLOAT_COLOR', 'POINT')
    for i, c in enumerate(C): ca.data[i].color = (c[0], c[1], c[2], 1)
    attr = mat.node_tree.nodes.new('ShaderNodeVertexColor'); attr.layer_name = 'col'
    mat.node_tree.links.new(attr.outputs['Color'], bsdf.inputs['Base Color'])
else:
    bsdf.inputs['Base Color'].default_value = (0.8, 0.8, 0.8, 1)
bsdf.inputs['Roughness'].default_value = 0.6
me.materials.append(mat)
sc = bpy.context.scene
sc.render.engine = 'BLENDER_EEVEE_NEXT'
sc.render.resolution_x = sc.render.resolution_y = 768
sc.render.film_transparent = False
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
w.node_tree.nodes['Background'].inputs[0].default_value = (0.35, 0.37, 0.42, 1)
w.node_tree.nodes['Background'].inputs[1].default_value = 0.6
lo, hi = V.min(0), V.max(0); ctr = (lo + hi) / 2; size = (hi - lo).max() * 1.1
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera = cam
cam.data.type = 'ORTHO'; cam.data.ortho_scale = size
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); sc.collection.objects.link(sun)
sun.data.energy = 3
# front = looking from -Y towards +Y (model faces -Y) unless FRONT env says otherwise
import os
fs = float(os.environ.get('FRONTSIGN', '-1'))
yaw = {'front': 0, 'q34': 35, 'side': 90, 'back': 180, 'lside': -90}
for v in views:
    a = math.radians(yaw.get(v, 0))
    dirv = np.array([math.sin(a), fs * math.cos(a), 0.0])  # camera position direction from centre
    pos = ctr + dirv * size * 2 + np.array([0, 0, 0])
    cam.location = pos.tolist()
    look = ctr - pos
    cam.rotation_euler = (math.pi/2, 0, math.atan2(look[0], -look[1]) if True else 0)
    # point camera: rotation so that -Z axis points along look
    import mathutils
    cam.rotation_euler = mathutils.Vector(look.tolist()).to_track_quat('-Z', 'Y').to_euler()
    sun.rotation_euler = mathutils.Vector((look + np.array([0.3*size, 0, -0.6*size])).tolist()).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = f'{out}_{v}.png'
    bpy.ops.render.render(write_still=True)
