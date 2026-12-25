# blender -b -P decimate.py -- W mc.npz parts.npy target_tris invert(0/1) factor out.npz
import bpy, bmesh, sys, json, numpy as np
a = sys.argv[sys.argv.index('--')+1:]
W, mcf, pf, target, inv, fac, outf = a[0], a[1], a[2], int(a[3]), a[4] == '1', float(a[5]), a[6]
d = np.load(f'{W}/{mcf}'); V = d['v'].astype(float); T = d['t']; P = np.load(f'{W}/{pf}')
PART = json.load(open(f'{W}/parts.json')); names = {v: k for k, v in PART.items()}
WEIGHT = dict(hair=0.75, face=1.0, skin=0.25, hand=1.0, torso=0.15, sleeve=0.3, skirt=0.3, leg=0.12, shoe=0.45, ribbon=0.8)
bpy.ops.wm.read_factory_settings(use_empty=True)
me = bpy.data.meshes.new('honoka'); me.from_pydata(V.tolist(), [], T.tolist()); me.update()
ob = bpy.data.objects.new('honoka', me); bpy.context.collection.objects.link(ob)
bpy.context.view_layer.objects.active = ob; ob.select_set(True)
# face part = majority of vertex parts -> material index
fp = np.array([np.bincount(P[t], minlength=10).argmax() for t in T])
for k in sorted(names): me.materials.append(bpy.data.materials.new(names[k]))
me.polygons.foreach_set('material_index', fp.astype(np.int32)); me.update()
vg = ob.vertex_groups.new(name='detail')
w = np.array([WEIGHT[names[p]] for p in range(10)])[P]
for val in np.unique(w):
    vg.add(np.nonzero(w == val)[0].tolist(), float(val), 'REPLACE')
for k in sorted(names):
    g = ob.vertex_groups.new(name='part_' + names[k]); g.add(np.nonzero(P == k)[0].tolist(), 1.0, 'REPLACE')
# light pre-clean
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.remove_doubles(threshold=1e-4); bpy.ops.object.mode_set(mode='OBJECT')
m = ob.modifiers.new('dec', 'DECIMATE'); m.decimate_type = 'COLLAPSE'
m.ratio = 110000 / len(me.polygons); m.use_collapse_triangulate = True
bpy.ops.object.modifier_apply(modifier='dec')
# per-part budgets (triangles), decimated part by part with the part borders kept
BUDGET = json.loads(open(f'{W}/budget.json').read())
scale = target / sum(BUDGET.values())
for k in sorted(names):
    nm = names[k]
    mi = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', mi)
    cnt = int((mi == k).sum()); want = BUDGET[nm]*scale
    if cnt == 0 or want >= cnt: continue
    for it in range(40):
        mi = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', mi)
        cnt = int((mi == k).sum())
        if cnt <= want*1.04: break
        me.polygons.foreach_set('select', mi == k)
        bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_mode(type='FACE')
        bpy.ops.mesh.decimate(ratio=max(want/cnt, 0.85))
        bpy.ops.mesh.select_all(action='DESELECT'); bpy.ops.object.mode_set(mode='OBJECT')
    print('part', nm, 'want', int(want), 'got', cnt, 'iters', it)
# cleanup: loose bits, non-manifold slivers, normals
bm = bmesh.new(); bm.from_mesh(me)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-3)
bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=1e-4)
bm.verts.ensure_lookup_table()
# drop tiny loose islands
import collections
seen = set(); islands = []
for v in bm.verts:
    if v in seen: continue
    stack = [v]; comp = []; seen.add(v)
    while stack:
        u = stack.pop(); comp.append(u)
        for e in u.link_edges:
            o2 = e.other_vert(u)
            if o2 not in seen: seen.add(o2); stack.append(o2)
    islands.append(comp)
islands.sort(key=len)
for comp in islands[:-1]:
    if len(comp) < 200: bmesh.ops.delete(bm, geom=comp, context='VERTS')
bmesh.ops.triangulate(bm, faces=bm.faces)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
bm.to_mesh(me); bm.free(); me.update()
mi = np.zeros(len(me.polygons), np.int32); me.polygons.foreach_get('material_index', mi)
counts = {names[k]: int((mi == k).sum()) for k in sorted(names)}
print('TRIS', len(me.polygons), counts)
# UVs: smart project, enlarge face/hand islands, pack
import math
UVSCALE = dict(face=3.2, hand=1.6, ribbon=1.4, shoe=1.0)
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(angle_limit=math.radians(58), island_margin=0.002, area_weight=0.0, scale_to_bounds=False)
bpy.ops.object.mode_set(mode='OBJECT')
bm = bmesh.new(); bm.from_mesh(me); uvl = bm.loops.layers.uv.active; bm.faces.ensure_lookup_table()
parent = list(range(len(bm.faces)))
def find(i):
    while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
    return i
for e in bm.edges:
    if len(e.link_faces) != 2: continue
    f1, f2 = e.link_faces
    l1 = [l for l in f1.loops if l.edge == e][0]; l2 = [l for l in f2.loops if l.edge == e][0]
    # l1 goes v0->v1 in f1, l2 goes v1->v0 in f2
    if (l1[uvl].uv - l2.link_loop_next[uvl].uv).length < 1e-6 and (l1.link_loop_next[uvl].uv - l2[uvl].uv).length < 1e-6:
        parent[find(f1.index)] = find(f2.index)
isl = collections.defaultdict(list)
for f in bm.faces: isl[find(f.index)].append(f)
for fs in isl.values():
    part = names[np.bincount([f.material_index for f in fs]).argmax()]
    sc = UVSCALE.get(part, 1.0)
    if sc == 1.0: continue
    pts = [l[uvl].uv.copy() for f in fs for l in f.loops]
    cx = sum(p.x for p in pts)/len(pts); cy = sum(p.y for p in pts)/len(pts)
    for f in fs:
        for l in f.loops:
            l[uvl].uv.x = cx + (l[uvl].uv.x - cx)*sc; l[uvl].uv.y = cy + (l[uvl].uv.y - cy)*sc
bm.to_mesh(me); bm.free()
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.select_all(action='SELECT')
bpy.ops.uv.pack_islands(udim_source='CLOSEST_UDIM', rotate=True, scale=True, margin_method='FRACTION', margin=0.004)
bpy.ops.object.mode_set(mode='OBJECT')
uv = np.zeros(len(me.loops)*2); me.uv_layers.active.data.foreach_get('uv', uv)
nv = len(me.vertices); co = np.zeros(nv*3); me.vertices.foreach_get('co', co)
tri = np.zeros(len(me.polygons)*3, np.int32); me.polygons.foreach_get('vertices', tri)
# vertex part from groups
vp = np.zeros(nv, np.int32); best = np.zeros(nv)
gi = {g.index: g.name for g in ob.vertex_groups}
for v in me.vertices:
    for g in v.groups:
        nm = gi[g.group]
        if nm.startswith('part_') and g.weight > best[v.index]:
            best[v.index] = g.weight; vp[v.index] = PART[nm[5:]]
np.savez_compressed(f'{W}/{outf}', v=co.reshape(-1, 3), t=tri.reshape(-1, 3), fp=mi, vp=vp, uv=uv.reshape(-1, 3, 2))
