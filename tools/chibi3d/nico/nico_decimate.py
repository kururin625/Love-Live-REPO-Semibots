# blender -b -P nico_decimate.py -- W mode(nico|base) [budget_scale]
# Base body: the quad mesh from base_remesh.py (kept as is). nico mode: also decimates each sculpt layer, adds the
# sock layer (a shell offset from the base legs) and lays out one shared UV atlas.
# The face gets a fixed, flat front-projected UV square: u in [0, 0.5], v in [0.5, 1] (top-left quarter of the
# texture), covering x = XS-12..XS+12, z = 36..60 mm of the T-pose model. Everything else is packed around it.
import bpy, bmesh, sys, json, math, collections, numpy as np
from mathutils import Vector
a = sys.argv[sys.argv.index('--')+1:]
W = a[0]; MODE = a[1]; BS = float(a[2]) if len(a) > 2 else 1.0
brig = json.load(open(f'{W}/data/base_rig.json')); XS = brig['XS']; PARTS = brig['parts']; BJ = brig['J']
FACEBOX = (XS - 12.0, XS + 12.0, 36.0, 60.0)
SOCK_TOP = 13.2
BUDGET = {'HairFront': 2600, 'HairBack': 1300, 'TailL': 1400, 'TailR': 1600, 'Bows': 1300, 'Uniform': 3600, 'Skirt': 1500, 'Shoes': 500}
UVSCALE = {'Bows': 1.3, 'Shoes': 1.0, 'Uniform': 1.45, 'HairBack': 0.6, 'HairFront': 0.85, 'TailL': 0.7, 'TailR': 0.7, 'Socks': 0.65}
bpy.ops.wm.read_factory_settings(use_empty=True)
objs = {}
# ------------------------------------------------------------------ body
q = np.load(f'{W}/data/body_quads.npz')
V = q['v']; F = np.split(q['idx'], np.cumsum(q['sizes'])[:-1]); part = q['part']; hid = q['hidden']
me = bpy.data.meshes.new('Body'); me.from_pydata(V.tolist(), [], [f.tolist() for f in F]); me.update()
ob = bpy.data.objects.new('Body', me); bpy.context.collection.objects.link(ob); objs['Body'] = ob
for r in ('face', 'skin', 'hidden'): me.materials.append(bpy.data.materials.new('reg_' + r))
bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table(); bm.normal_update()
HEAD = PARTS.index('head')
isface = np.zeros(len(bm.faces), bool)
for f in bm.faces:
    c = f.calc_center_median(); vp = [part[v.index] for v in f.verts]
    if max(set(vp), key=vp.count) == HEAD and 37.0 < c.z < 61.0 and f.normal.y < -0.45 and c.y < 125.0 \
       and abs(c.x - XS) < 12.0:
        isface[f.index] = True
def comps(mask):
    seen = np.zeros(len(mask), bool); out = []
    for f in bm.faces:
        if not mask[f.index] or seen[f.index]: continue
        st = [f]; seen[f.index] = True; cc = []
        while st:
            g = st.pop(); cc.append(g.index)
            for e in g.edges:
                for g2 in e.link_faces:
                    if mask[g2.index] and not seen[g2.index]: seen[g2.index] = True; st.append(g2)
        out.append(cc)
    return out
cs = comps(isface); keep = max(cs, key=len); isface[:] = False; isface[keep] = True
for _ in range(2):
    add = [f.index for f in bm.faces if not isface[f.index] and
           sum(isface[g.index] for e in f.edges for g in e.link_faces if g != f) >= 3]
    isface[add] = True
cs = comps(~isface)
big = max(cs, key=len)
for c in cs:
    if c is not big and len(c) < 50: isface[c] = True
fhid = np.array([np.mean([hid[v.index] for v in f.verts]) > 0.5 for f in bm.faces])
reg = np.where(isface, 0, np.where(fhid & (MODE == 'nico'), 2, 1))
for f in bm.faces: f.material_index = int(reg[f.index])
bm.to_mesh(me); bm.free(); me.update()
print('face faces', int(isface.sum()), 'hidden faces', int((reg == 2).sum()))
def sel_only(o):
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
def tri_count(o): return sum(len(p.vertices) - 2 for p in o.data.polygons)
def edit_select(pred):
    """select faces in edit mode (all objects in multi-edit) with pred(obj, face) -> bool"""
    if bpy.context.view_layer.objects.active is None: bpy.context.view_layer.objects.active = objs['Body']
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs.values(): o.select_set(True)
    bpy.context.view_layer.objects.active = objs['Body']
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.context.tool_settings.mesh_select_mode = (False, False, True)
    for o in objs.values():
        bm_ = bmesh.from_edit_mesh(o.data)
        for v in bm_.verts: v.select_set(False)
        for f in bm_.faces: f.select_set(bool(pred(o, f)))
        bm_.select_flush_mode(); bmesh.update_edit_mesh(o.data)
    if all(o.data.uv_layers for o in objs.values()): bpy.ops.uv.select_all(action='SELECT')
# ------------------------------------------------------------------ nico layers + socks
if MODE == 'nico':
    d = np.load(f'{W}/data/meshes.npz')
    for nm in [str(x) for x in d['names']]:
        if nm == 'Body': continue
        V = d[f'{nm}_v'].astype(float); T = d[f'{nm}_t']
        me2 = bpy.data.meshes.new(nm); me2.from_pydata(V.tolist(), [], T.tolist()); me2.update()
        o2 = bpy.data.objects.new(nm, me2); bpy.context.collection.objects.link(o2); objs[nm] = o2
        sel_only(o2)
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.remove_doubles(threshold=1e-4); bpy.ops.object.mode_set(mode='OBJECT')
        tgt = int(BUDGET[nm]*BS)
        pre = max(tgt*10, 40000)
        if len(me2.polygons) > pre:
            m = o2.modifiers.new('dec', 'DECIMATE'); m.ratio = pre/len(me2.polygons); m.use_collapse_triangulate = True
            bpy.ops.object.modifier_apply(modifier='dec')
        m = o2.modifiers.new('dec', 'DECIMATE'); m.ratio = tgt/len(me2.polygons); m.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier='dec')
        b2 = bmesh.new(); b2.from_mesh(me2)
        bmesh.ops.dissolve_degenerate(b2, edges=b2.edges, dist=1e-4)
        bmesh.ops.triangulate(b2, faces=b2.faces)
        bmesh.ops.delete(b2, geom=[f for f in b2.faces if f.calc_area() < 1e-7], context='FACES')
        bmesh.ops.delete(b2, geom=[v for v in b2.verts if not v.link_faces], context='VERTS')
        b2.to_mesh(me2); b2.free(); me2.update()
        print('TRIS', nm, tri_count(o2))
    # socks: copy of the base leg surface from inside the shoe up to the sock top, pushed out a little
    legp = [PARTS.index(k) for k in ('R_leg', 'L_leg', 'R_foot', 'L_foot')]
    bm = bmesh.new(); bm.from_mesh(objs['Body'].data); bm.faces.ensure_lookup_table()
    dele = [f for f in bm.faces if not (all(part[v.index] in legp for v in f.verts) and 4.6 < f.calc_center_median().z < SOCK_TOP + 1.2)]
    bmesh.ops.delete(bm, geom=dele, context='FACES')
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, SOCK_TOP), plane_no=(0, 0, 1), clear_outer=True)
    bm.normal_update()
    for v in bm.verts: v.co += v.normal*0.10
    for f in bm.faces: f.material_index = 0
    meS = bpy.data.meshes.new('Socks'); bm.to_mesh(meS); bm.free()
    oS = bpy.data.objects.new('Socks', meS); bpy.context.collection.objects.link(oS); objs['Socks'] = oS
    print('TRIS Socks', tri_count(oS))
print('TRIS Body', tri_count(objs['Body']))
print('TOTAL TRIS', sum(tri_count(o) for o in objs.values()))
# ------------------------------------------------------------------ UVs
edit_select(lambda o, f: not (o.name == 'Body' and f.material_index == 0))
bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=0.002, area_weight=0.0, scale_to_bounds=False)
bpy.ops.object.mode_set(mode='OBJECT')
def islands(bm, uvl):
    parent = list(range(len(bm.faces)))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for e in bm.edges:
        if len(e.link_faces) != 2: continue
        f1, f2 = e.link_faces
        l1 = [l for l in f1.loops if l.edge == e][0]; l2 = [l for l in f2.loops if l.edge == e][0]
        if (l1[uvl].uv - l2.link_loop_next[uvl].uv).length < 1e-6 and (l1.link_loop_next[uvl].uv - l2[uvl].uv).length < 1e-6:
            parent[find(f1.index)] = find(f2.index)
    isl = collections.defaultdict(list)
    for f in bm.faces: isl[find(f.index)].append(f)
    return list(isl.values())
x0, x1, z0, z1 = FACEBOX
for nm, o in objs.items():
    me = o.data; bm = bmesh.new(); bm.from_mesh(me); uvl = bm.loops.layers.uv.active; bm.faces.ensure_lookup_table()
    if nm == 'Body':
        for f in bm.faces:
            if f.material_index == 0:
                for l in f.loops:
                    l[uvl].uv = Vector(((l.vert.co.x - x0)/(x1 - x0)*0.5, 0.5 + (l.vert.co.z - z0)/(z1 - z0)*0.5))
    for fs in islands(bm, uvl):
        if nm == 'Body':
            r = np.bincount([f.material_index for f in fs], minlength=3).argmax()
            if r == 0: continue
            sc = 0.45 if r == 2 else 1.0
        else:
            sc = UVSCALE.get(nm, 1.0)
        if sc == 1.0: continue
        pts = [l[uvl].uv.copy() for f in fs for l in f.loops]
        cx = sum(p.x for p in pts)/len(pts); cy = sum(p.y for p in pts)/len(pts)
        for f in fs:
            for l in f.loops:
                l[uvl].uv.x = cx + (l[uvl].uv.x - cx)*sc; l[uvl].uv.y = cy + (l[uvl].uv.y - cy)*sc
    bm.to_mesh(me); bm.free()
# pack the rest into the other three quarters: objects are split into three groups of similar surface area;
# each group is packed into the unit square, then scaled by 0.5 into its quarter
def area3d(o):
    return sum(p.area for p in o.data.polygons if not (o.name == 'Body' and p.material_index == 0))
def uvarea(o):
    uv = o.data.uv_layers.active.data; tot = 0.0
    for p in o.data.polygons:
        if o.name == 'Body' and p.material_index == 0: continue
        pts = [uv[li].uv for li in p.loop_indices]
        tot += 0.5*abs(sum(pts[i].x*pts[(i+1) % len(pts)].y - pts[(i+1) % len(pts)].x*pts[i].y for i in range(len(pts))))
    return tot
QUAD = [(0.5, 0.5), (0.5, 0.0), (0.0, 0.0)]
items = sorted(objs.values(), key=uvarea, reverse=True)
if MODE == 'base':
    groups = [[objs['Body']]]
else:
    groups = [[], [], []]; tot = [0.0, 0.0, 0.0]
    for o in items:
        k = int(np.argmin(tot)); groups[k].append(o); tot[k] += uvarea(o)
    print('groups', [[o.name for o in g] for g in groups], np.round(tot, 4))
for gi, g in enumerate(groups):
    edit_select(lambda o, f: (o in g) and not (o.name == 'Body' and f.material_index == 0))
    bpy.ops.uv.pack_islands(udim_source='CLOSEST_UDIM', rotate=True, scale=True, margin_method='FRACTION', margin=0.004,
                            shape_method='CONCAVE')
    bpy.ops.object.mode_set(mode='OBJECT')
    ox, oy = QUAD[gi] if MODE == 'nico' else (0.5, 0.0)
    for o in g:
        uv = o.data.uv_layers.active.data
        for p in o.data.polygons:
            if o.name == 'Body' and p.material_index == 0: continue
            for li in p.loop_indices:
                u, v = uv[li].uv; uv[li].uv = (ox + 0.5*u, oy + 0.5*v)
if MODE == 'base':   # base: body gets the right half (unit-square pack scaled into 0.5 x 1 would distort; use 0.5 squares x2)
    pass
out = {}
for nm, o in objs.items():
    me = o.data
    uv = np.zeros(len(me.loops)*2); me.uv_layers.active.data.foreach_get('uv', uv)
    co = np.zeros(len(me.vertices)*3); me.vertices.foreach_get('co', co)
    sizes = np.array([len(p.vertices) for p in me.polygons]); idx = np.array([i for p in me.polygons for i in p.vertices])
    mi = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', mi)
    out[f'{nm}_v'] = co.reshape(-1, 3); out[f'{nm}_idx'] = idx; out[f'{nm}_sizes'] = sizes; out[f'{nm}_uv'] = uv.reshape(-1, 2); out[f'{nm}_reg'] = mi
fn = 'dec.npz' if MODE == 'nico' else 'dec_base.npz'
np.savez_compressed(f'{W}/data/{fn}', names=np.array(list(objs.keys())), **out)
print('saved', fn)
