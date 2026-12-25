# blender -b -P base_remesh.py -- W target_quads
# Quad-remeshes the smooth base body (QuadriFlow, mirror-symmetric about x = XS), then snaps the new vertices
# back onto the dense smooth surface. Writes data/body_quads.npz (v mm, faces as flat index list + sizes).
import bpy, bmesh, sys, json, numpy as np
a = sys.argv[sys.argv.index('--')+1:]
W = a[0]; NQ = int(a[1]) if len(a) > 1 else 3000
d = np.load(f'{W}/data/meshes.npz'); XS = json.load(open(f'{W}/data/base_rig.json'))['XS']
V = d['Body_v'].astype(float).copy(); T = d['Body_t']
BJ = json.load(open(f'{W}/data/base_rig.json'))['J']
# density warps: QuadriFlow makes evenly sized quads, so small parts (hands, feet) are blown up before remeshing
# and shrunk back afterwards (radial warp r' = r*(1 + (k-1)*exp(-(r/R)^2)), monotonic for k < 3.2)
WARPS = []
for sg in (-1, 1):
    WARPS.append((np.array([XS + sg*(BJ['wrist'] + 2.8), BJ['arm_y'] - 0.6, BJ['arm_z']]), 4.4, 2.9))
    WARPS.append((np.array([XS + sg*BJ['hip_x'], 122.4, 5.0]), 4.0, 1.5))
WARPS.append((np.array([XS, 113.6, 44.8]), 2.4, 2.8))     # nose nub
WARPS.append((np.array([XS, 124.0, 44.0]), 9.0, 1.35))
def fwd(P):
    for c, R, k in WARPS:
        q = P - c; r = np.linalg.norm(q, axis=1, keepdims=True)
        P = c + q*(1 + (k - 1)*np.exp(-(r/R)**2))
    return P
def inv(P):
    for c, R, k in WARPS[::-1]:
        q = P - c; rp = np.linalg.norm(q, axis=1); lo = np.zeros_like(rp); hi = rp/min(1.0, k)*1.0 + 1e-9
        hi = np.maximum(hi, rp)
        for _ in range(60):
            mid = 0.5*(lo + hi); f = mid*(1 + (k - 1)*np.exp(-(mid/R)**2))
            big = f > rp; hi = np.where(big, mid, hi); lo = np.where(big, lo, mid)
        r = 0.5*(lo + hi); P = c + q*(r/np.maximum(rp, 1e-9))[:, None]
    return P
V = fwd(V); V[:, 0] -= XS
bpy.ops.wm.read_factory_settings(use_empty=True)
def mk(nm, V, F):
    me = bpy.data.meshes.new(nm); me.from_pydata(V.tolist(), [], F); me.update()
    ob = bpy.data.objects.new(nm, me); bpy.context.collection.objects.link(ob); return ob
src = mk('src', V, T.tolist())
ob = mk('body', V, T.tolist())
bpy.context.view_layer.objects.active = ob; ob.select_set(True)
m = ob.modifiers.new('vr', 'REMESH'); m.mode = 'VOXEL'; m.voxel_size = 0.3; m.use_smooth_shade = False
bpy.ops.object.modifier_apply(modifier='vr')
print('voxel remesh faces', len(ob.data.polygons))
bm = bmesh.new(); bm.from_mesh(ob.data)
nm_e = [e for e in bm.edges if not e.is_manifold]; nm_v = [v for v in bm.verts if not v.is_manifold]
print('non-manifold edges', len(nm_e), 'verts', len(nm_v), 'faces', len(bm.faces))
import collections
bm.verts.ensure_lookup_table()
seen = set(); comps = []
for v0 in bm.verts:
    if v0.index in seen: continue
    st = [v0]; seen.add(v0.index); c = 0
    while st:
        v = st.pop(); c += 1
        for e in v.link_edges:
            w = e.other_vert(v)
            if w.index not in seen: seen.add(w.index); st.append(w)
    comps.append(c)
print('components', sorted(comps)[-6:], len(comps))
bm.free()
src.select_set(False); src.hide_set(True)
with bpy.context.temp_override(object=ob, active_object=ob, selected_objects=[ob], selected_editable_objects=[ob]):
  r = bpy.ops.object.quadriflow_remesh(use_mesh_symmetry=True, use_preserve_sharp=False, use_preserve_boundary=False,
                                     preserve_attributes=False, smooth_normals=False, mode='FACES', target_faces=NQ, seed=0)
print('quadriflow', r, len(ob.data.polygons))
sw = ob.modifiers.new('sw', 'SHRINKWRAP'); sw.target = src; sw.wrap_method = 'NEAREST_SURFACEPOINT'
bpy.ops.object.modifier_apply(modifier='sw')
# light relax keeps quads even, then snap again
sm = ob.modifiers.new('sm', 'SMOOTH'); sm.factor = 0.5; sm.iterations = 3; bpy.ops.object.modifier_apply(modifier='sm')
sw = ob.modifiers.new('sw', 'SHRINKWRAP'); sw.target = src; sw.wrap_method = 'NEAREST_SURFACEPOINT'
bpy.ops.object.modifier_apply(modifier='sw')
me = ob.data
co = np.zeros(len(me.vertices)*3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3); co[:, 0] += XS; co = inv(co)
sizes = np.array([len(p.vertices) for p in me.polygons]); idx = np.array([i for p in me.polygons for i in p.vertices])
print('faces', len(sizes), 'quads', int((sizes == 4).sum()), 'tris', int((sizes == 3).sum()), 'other', int((sizes > 4).sum()),
      'tri-equivalent', int((sizes - 2).sum()))
np.savez_compressed(f'{W}/data/body_quads.npz', v=co, idx=idx, sizes=sizes)
