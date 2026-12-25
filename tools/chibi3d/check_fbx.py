import bpy, sys
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.fbx(filepath=sys.argv[sys.argv.index('--')+1])
for o in bpy.data.objects:
    if o.type == 'MESH': print('MESH', o.name, len(o.data.polygons), 'tris', 'groups', len(o.vertex_groups), 'uv', len(o.data.uv_layers), 'mats', [m.name for m in o.data.materials], 'dims', tuple(round(d,3) for d in o.dimensions))
    if o.type == 'ARMATURE': print('ARM', o.name, [b.name for b in o.data.bones])
