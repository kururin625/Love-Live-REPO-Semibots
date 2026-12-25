# blender -b BLEND -P nico_render.py -- W outprefix mode(views|wire) pose(rest|sculpt|walk) show(all|base) [views...]
# env: GREY=1 flat grey material, HEAD=1 head close-up, RES=px
import bpy, sys, os, json, math, numpy as np
from mathutils import Vector, Matrix, Euler
a = sys.argv[sys.argv.index('--')+1:]
W, out, mode, pose, show = a[0], a[1], a[2], a[3], a[4]; views = a[5:] or ['front', 'q34', 'side', 'back']
sc = bpy.context.scene; rig = bpy.data.objects['Armature']
meshes = [o for o in bpy.data.objects if o.type == 'MESH']
if show == 'base':
    for o in meshes: o.hide_render = o.name != 'Body'
elif show != 'all':
    for o in meshes: o.hide_render = o.name not in show.split(',')
if os.environ.get('GREY'):
    g = bpy.data.materials.new('grey'); g.use_nodes = True
    g.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.42, 0.42, 0.43, 1)
    g.node_tree.nodes['Principled BSDF'].inputs['Roughness'].default_value = 0.7
    for o in meshes: o.data.materials.clear(); o.data.materials.append(g)
    if os.environ.get('BODYRED'):
        r_ = bpy.data.materials.new('red'); r_.use_nodes = True
        r_.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.8, 0.05, 0.05, 1)
        bpy.data.objects['Body'].data.materials.clear(); bpy.data.objects['Body'].data.materials.append(r_)
else:
    for o in meshes:   # flat toon-ish: emission of the texture colour mixed with light
        pass
R = json.load(open(f'{W}/data/rig.json')); scl = json.load(open(f'{W}/data/scale.json')); S = scl['S']; OFF = np.array(scl['OFF'])
def to_m4(Rm, t):
    m = Matrix.Identity(4)
    for i in range(3):
        for j in range(3): m[i][j] = Rm[i][j]
        m[i][3] = t[i]
    return m
pb = rig.pose.bones
def set_world(bname, M4):
    b = rig.data.bones[bname]; pb[bname].matrix = M4 @ b.matrix_local; bpy.context.view_layer.update()
SEGB = {'UpperArm': 'UA', 'LowerArm': 'FA', 'Hand': 'HAND', 'UpperLeg': 'TH', 'LowerLeg': 'SH', 'Foot': 'FOOT', 'Toes': 'FOOT'}
ORDER = [b.name for b in rig.data.bones]   # parents come first
if pose == 'sculpt':
    for bn in ORDER:
        seg = None
        for side, s in (('Left', 'L'), ('Right', 'R')):
            for k, v in SEGB.items():
                if bn == side + k: seg = f'{s}_{v}'
        if seg:
            P = R['POSE'][seg]; Rm = np.array(P['R']); Ps = np.array(P['Ps']); Pd = np.array(P['Pd'])
            Rt = Rm.T; t = S*(Ps - OFF) - Rt @ (S*(Pd - OFF))
            set_world(bn, to_m4(Rt, t))
        elif bn.startswith('TailR') or bn.startswith('TailL'):
            key = str(R['MAT']['TAIL_R'] if bn.startswith('TailR') else R['MAT']['TAIL_L'])
            T = R['TAILROT'][key]; Rm = np.array(T['R']); piv = np.array(T['piv'])
            Rt = Rm.T; t = S*(piv - OFF) - Rt @ (S*(piv - OFF))
            set_world(bn, to_m4(Rt, t))
elif pose == 'walk':
    def rot_about(bn, axis, deg):
        if bn not in rig.data.bones: return
        b = rig.data.bones[bn]; cur = pb[bn].matrix.copy()
        head = cur.to_translation()
        Rr = Matrix.Rotation(math.radians(deg), 4, axis)
        M4 = Matrix.Translation(head) @ Rr @ Matrix.Translation(-head)
        pb[bn].matrix = M4 @ cur; bpy.context.view_layer.update()
    rot_about('LeftUpperArm', 'Y', 72); rot_about('RightUpperArm', 'Y', -72)
    rot_about('LeftUpperArm', 'X', 18); rot_about('RightUpperArm', 'X', -22)
    rot_about('LeftLowerArm', 'X', -25); rot_about('RightLowerArm', 'X', -15)
    rot_about('LeftUpperLeg', 'X', -28); rot_about('LeftLowerLeg', 'X', 30)
    rot_about('RightUpperLeg', 'X', 18); rot_about('RightLowerLeg', 'X', 32); rot_about('RightFoot', 'X', 10)
    rot_about('Spine', 'Z', 4); rot_about('Head', 'Z', -6); rot_about('Head', 'Y', 4)
    rot_about('TailL1', 'Y', 10); rot_about('TailR1', 'Y', -6); rot_about('TailL2', 'X', 12); rot_about('TailR2', 'X', 12)
sc.render.engine = 'BLENDER_EEVEE_NEXT'
res = int(os.environ.get('RES', '700'))
sc.render.resolution_x = res; sc.render.resolution_y = int(res*1.2)
sc.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.80, 0.81, 0.86, 1); bg.inputs[1].default_value = 0.55
def light(name, rot, e):
    L = bpy.data.objects.new(name, bpy.data.lights.new(name, 'SUN')); sc.collection.objects.link(L)
    L.data.energy = e; L.rotation_euler = Euler([math.radians(r) for r in rot]); return L
light('key', (50, 0, -30), 2.0); light('fill', (70, 0, 150), 0.5)
if mode == 'wire':
    for o in meshes:
        if o.hide_render: continue
        w2 = o.copy(); w2.data = o.data.copy(); sc.collection.objects.link(w2)
        wm = w2.modifiers.new('wf', 'WIREFRAME'); wm.thickness = 0.0005; wm.use_replace = True; wm.use_even_offset = False
        wm2 = w2.modifiers.new('arm', 'ARMATURE'); wm2.object = rig
        w2.modifiers.move(w2.modifiers.find('arm'), 0)
        m = bpy.data.materials.new('wire'); m.use_nodes = True
        m.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (0.02, 0.02, 0.06, 1)
        w2.data.materials.clear(); w2.data.materials.append(m)
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera = cam
cam.data.type = 'ORTHO'
HEAD = os.environ.get('HEAD')
if HEAD:
    cam.data.ortho_scale = 0.38; ctr = Vector((0, 0, 0.445)); sc.render.resolution_y = res
else:
    cam.data.ortho_scale = 0.80 if pose == 'rest' or pose == 'walk' else 0.74; ctr = Vector((0, 0, 0.30))
if os.environ.get('CTR'):
    cx_, cz_, os_ = map(float, os.environ['CTR'].split(',')); ctr = Vector((cx_, 0, cz_)); cam.data.ortho_scale = os_; sc.render.resolution_y = res
yaw = {'front': 0, 'q34': -35, 'side': -90, 'back': 180, 'rside': 90, 'q34r': 35, 'under': 180, 'backlow': 150, 'photo': -6}
for v in views:
    an = math.radians(yaw[v]); dirv = Vector((math.sin(an), -math.cos(an), -0.9 if v == 'under' else -0.35 if v == 'backlow' else 0.30 if v == 'photo' else (0.10 if not HEAD else 0.04))).normalized()
    cam.location = ctr + dirv*3
    cam.rotation_euler = (ctr - cam.location).to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = f'{out}_{v}.png'; bpy.ops.render.render(write_still=True)
