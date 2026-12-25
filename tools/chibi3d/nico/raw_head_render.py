# blender -b -P raw_head_render.py -- W out_prefix views... : the raw sculpt (grey) with the same camera as nico_render HEAD=1
import bpy, sys, os, json, math, numpy as np
from mathutils import Vector, Euler
a = sys.argv[sys.argv.index('--')+1:]
W, out = a[0], a[1]; views = a[2:]
d = np.load(f'{W}/data/nico_raw.npz'); V = d['v'].astype(float); T = d['t']
sj = json.load(open(f'{W}/data/scale.json')); S = sj['S']; OFF = np.array(sj['OFF'])
FULL = os.environ.get('FULL')
C = V[T].mean(1); keep = C[:, 2] > (-1e9 if FULL else 30.0); T = T[keep]
used = np.unique(T); rm = -np.ones(len(V), int); rm[used] = np.arange(len(used)); V = (V[used] - OFF)*S; T = rm[T]
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
me = bpy.data.meshes.new('raw'); me.from_pydata(V.tolist(), [], T.tolist()); me.update(); me.shade_smooth()
ob = bpy.data.objects.new('raw', me); sc.collection.objects.link(ob)
g = bpy.data.materials.new('g'); g.use_nodes = True
g.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.42, 0.42, 0.43, 1)
g.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = 0.7; me.materials.append(g)
sc.render.engine = 'BLENDER_EEVEE_NEXT'; res = 700; sc.render.resolution_x = res; sc.render.resolution_y = int(res*1.2) if FULL else res
sc.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.80, 0.81, 0.86, 1); bg.inputs[1].default_value = 0.55
def light(name, rot, e):
    L = bpy.data.objects.new(name, bpy.data.lights.new(name, 'SUN')); sc.collection.objects.link(L)
    L.data.energy = e; L.rotation_euler = Euler([math.radians(r) for r in rot])
light('key', (50, 0, -30), 2.0); light('fill', (70, 0, 150), 0.5)
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera = cam
cam.data.type = 'ORTHO'; cam.data.ortho_scale = 0.74 if FULL else 0.38; ctr = Vector((0, 0, 0.30 if FULL else 0.445))
yaw = {'front': 0, 'q34': -35, 'side': -90, 'rside': 90, 'back': 180, 'photo': -6}
for v in views:
    an = math.radians(yaw[v]); dirv = Vector((math.sin(an), -math.cos(an), 0.30 if v == 'photo' else (0.10 if FULL else 0.04))).normalized()
    cam.location = ctr + dirv*3; cam.rotation_euler = (ctr - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = f'{out}_{v}.png'; bpy.ops.render.render(write_still=True)
