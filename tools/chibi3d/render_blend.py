# blender -b BLEND -P render_blend.py -- outprefix mode(views|wire|pose) [views...]
import bpy, sys, math
from mathutils import Vector, Euler
a = sys.argv[sys.argv.index('--')+1:]
out, mode = a[0], a[1]; views = a[2:] or ['front', 'q34', 'side', 'back']
sc = bpy.context.scene
ob = bpy.data.objects['HonokaChibi']; rig = bpy.data.objects['Armature']
sc.render.engine = 'BLENDER_EEVEE_NEXT'
sc.render.resolution_x = 700; sc.render.resolution_y = 900
sc.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.78, 0.8, 0.86, 1); bg.inputs[1].default_value = 0.9
def light(name, rot, e):
    L = bpy.data.objects.new(name, bpy.data.lights.new(name, 'SUN')); sc.collection.objects.link(L)
    L.data.energy = e; L.rotation_euler = Euler([math.radians(r) for r in rot]); return L
light('key', (50, 0, -30), 2.2); light('fill', (70, 0, 150), 0.6)
if mode == 'wire':
    w2 = ob.copy(); w2.data = ob.data.copy(); sc.collection.objects.link(w2)
    wm = w2.modifiers.new('wf', 'WIREFRAME'); wm.thickness = 0.0006; wm.use_replace = True
    m = bpy.data.materials.new('wire'); m.use_nodes = True
    m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.02, 0.02, 0.05, 1)
    w2.data.materials.clear(); w2.data.materials.append(m)
if mode == 'pose':
    pb = rig.pose.bones
    def rot(b, x=0, y=0, z=0):
        pb[b].rotation_mode = 'XYZ'; pb[b].rotation_euler = Euler((math.radians(x), math.radians(y), math.radians(z)))
    rot('LeftUpperArm', 0, 0, 55); rot('LeftLowerArm', 40, 0, 0); rot('RightUpperArm', -35, 0, 0)
    rot('LeftUpperLeg', 25, 0, 0); rot('LeftLowerLeg', -40, 0, 0); rot('RightUpperLeg', -20, 0, 0)
    rot('Head', 10, 0, 12); rot('Ponytail1', 0, 0, 20)
    bpy.context.view_layer.update()
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera = cam
import os
cam.data.type = 'ORTHO'; cam.data.ortho_scale = 0.34 if os.environ.get('HEAD') else 0.74
ctr = Vector((0, 0, 0.455)) if os.environ.get('HEAD') else Vector((0, 0, 0.30))
if os.environ.get('HEAD'): sc.render.resolution_y = 700
yaw = {'front': 0, 'q34': -35, 'side': -90, 'back': 180, 'rside': 90, 'q34r': 35}
for v in views:
    an = math.radians(yaw[v]); dirv = Vector((math.sin(an), -math.cos(an), 0.12)).normalized()
    cam.location = ctr + dirv*3
    cam.rotation_euler = (ctr - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = f'{out}_{v}.png'; bpy.ops.render.render(write_still=True)
