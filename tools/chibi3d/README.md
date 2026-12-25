# chibi3d — 3D chibi idols from the user's chibi figure sculpts

Built for Honoka (summer uniform). Inputs: the user's chibi Ruby 3MF and chibi Nico STL
(print sculpts, ~1.5–1.8M tris, no UVs/rig). Output: ~15k-tri textured, rigged chibi (.blend + .fbx + 1024² png).

Pipeline (all scripts take paths; run Python on the untrusted model files with `-I`):

1. `parse3mf.py` / `parsestl.py` — stream-parse the sculpts to npz (mm).
2. `voxelize.py` — winding-number voxelization at 0.2 mm (`ruby_vox.npz`, `nico_vox.npz`).
3. `compose.py` — voxel CSG:
   - Ruby: head, hair (twin tails cut, head shell patched), skirt (hem found per angle; back lengthened), legs, shoes; base removed.
   - Face: eyes/mouth/nose relief and hands removed; face front rebuilt from a heavily smoothed depth map (flat, rounded face, U-shaped jaw, cheeks curving back). Bang tips kept.
   - Nico: torso (blazer body, collar + bow), mapped by (0.84, 0.93, 0.84) onto Ruby's waist.
   - Procedural: neck, short shirt sleeves, stubby A-pose arms (32° from vertical), mitten hands.
   - Bob: back/side hair below the ears is compressed upward (×0.60) and slimmed (to ×0.73 at the bottom) by one continuous remap, so the strand tips survive. The side locks in front of the face stay long and are squeezed thinner.
   - Bangs are geometry: the old fringe is carved off the forehead, then 8 overlapping pointed locks are built from the crown (z 27) down. The long lock between the eyes ends at z 10.9.
   - Side ponytail: a procedural rounded tube tied at the root, rising up and out, then falling, with split tips. It sits on Honoka's RIGHT (−X), as in her SIFAS model (HairE chain) and the 2D chibi. The flat yellow bow is a separate mesh made in build.py.
   - Writes `honoka_src.npz` (per-voxel source label) and `honoka_meta.json` (arm joints, bow frame).
4. `mc.py` — Gaussian + marching cubes, with extra smoothing only at cuts and joins (`honoka_edit.npz`).
5. `parts.py` — part labels (hair, face, skin, hand, torso, sleeve, skirt, leg, shoe, ribbon).
6. `decimate.py` (Blender) — uniform pass to 110k tris, then per-part budgets (`budget.json`) with part borders kept. Then cleanup and smart-UV with face islands ×3.2.
7. `paint.py` — rasterizes every triangle in UV space and colours texels from 3D position + label:
   - Anime hair shading: cavity AO from the voxel field, darker undersides, crisp highlight arcs.
   - Real SIFAS iris sprite, colours sampled from ch0001_co0012 textures, plaid tile taken from the body texture.
   - Vest V-neck, bow tie, socks, shoes, blush, smile, painted bang tips.
8. `build.py` (Blender) — mesh + crisp yellow bow mesh, material, Unity-humanoid armature (+ 2 ponytail bones), procedural skin weights, `.blend` + `.fbx` (0.60 m tall, feet at 0, facing −Y).
9. `render_blend.py` — previews (`views` / `wire` / `pose`; `HEAD=1` for head close-ups).

`run_all.sh` runs everything (paths inside point at the scratch work dir; edit `W`).
Not integrated into the game (ChibiForm is off); FBX/blend are standalone.

---

# Nico + ChibiBase pipeline (`nico/`, `run_nico.sh`)

Builds two things from the chibi Nico print sculpt (STL):

- **ChibiBase**: a shared, smooth chibi body for any character. T-pose, Unity humanoid rig (25 bones), clean
  quad topology (about 4.6k tris), blank face with the sculpt's small nose, cheeks and jaw, simple ears. The face
  has its own material slot and a fixed flat UV (top-left quarter of the texture). Output: `docs/chibi/base/`.
- **NicoChibi**: Nico built on top of ChibiBase. The sculpt's front hair, back hair, twin tails, bows, blazer
  (with shirt, collar and bow tie), skirt and shoes become separate layer meshes skinned to the base rig. The
  socks are a copy of the base legs. About 18.8k tris, 31 bones (the base plus 3-bone chains for each twin tail),
  one 1024² painted texture. 0.60 m tall, feet at 0, facing −Y, T-pose. Output: `docs/chibi/nico3d/model/`.

```
PY=/path/to/venv/bin/python BLENDER=/path/to/blender-4.2/blender \
  tools/chibi3d/run_nico.sh "Chibi Nico.stl" /tmp/some-workdir      # [OUTDIR] [BASEDIR]; SHEETS=1 for renders
```

The STL is untrusted input. Every Python step that reads it, or data derived from it, runs with `python -I`,
and the work dir sits outside the scripts folder. The full run takes about 10 minutes.

| step | script | what it does |
|---|---|---|
| 1 | `parsestl.py`, `voxelize.py` | STL → npz (mm) → 0.2 mm winding-number voxels |
| 2 | `facedepth.py`, `facefit.py`, `facemask.py` | front depth map of the head; mask of the visible face skin |
| 3 | `nico_vox_build.py` (+ `joints.py`, `limbs.py`, `vox.py`) | labels the sculpt (hair, tails, bows, uniform, skirt, shoes…) and rotates its limbs into a T-pose; writes `rig.json` (joints and the sculpt pose) |
| 4 | `face_fit.py` | symmetric polynomial fit of the sculpt's face skin with eyes, brows, mouth and strands left out, plus the nose tip → `face_poly.json` |
| 5 | `base_sdf.py` | **the base body** as a signed distance field built from fitted shapes. Torso, legs and arm loft sections; a lofted cranium; the sculpt's face surface inside its jaw outline; the nose as a small pointed nub; ears; mitten hands with a thumb; feet with flat soles. All parameters are at the top of each block. |
| 6 | `nico_mesh.py` | marching cubes of the base and of each Nico layer. Layer faces buried inside the body or other layers are removed. Shoes are re-aimed and mirrored. Bow loops that were labelled as hair go back to the bows. |
| 7 | `base_remesh.py` (Blender) | QuadriFlow quad remesh of the base (mirror-symmetric). Density warps make the hands, feet, face and nose denser. The result is snapped back to the smooth surface. |
| 8 | `body_attrs.py`, `nico_decimate.py` (Blender), `dec_clean.py` | per-layer triangle budgets, face region and face UV, smart UV packed into three quarters (Uniform islands ×1.45, hair ×0.6–0.85), socks, removal of tiny loose pieces. Mode `nico` or `base`. |
| 9 | `nico_weights.py` | bone-index volume → blurred weights. Hair and bows go to Head; tails to Head plus their chain; the skirt blends Hips and UpperLeg; the skin under the blazer follows the blazer. |
| 10 | `nico_paint.py` | rasterizes every UV triangle with its T-pose position and normal. Flat anime colours, soft fold shading (occupancy AO plus a soft cel edge), hair sheen ring, striped bow tie, gold buttons, white cuffs and shirt front. Skin hidden under clothes takes the covering colour, so it reads as lining when posed. The face quarter is drawn as a 2D front image: wink, open crimson eye, blush, open smile. |
| 11 | `nico_build.py` (Blender) | meshes, materials (Body has a separate `<Name>_Face` slot), Unity-humanoid armature, weights → `.blend` and `.fbx` |
| — | `nico_render.py`, `raw_head_render.py`, `sheet.py`, `tile.py`, `face_template.py`, `uvplot.py`, `vox_front.py`, `nose_prof.py` | review renders (rest, sculpt pose from the rig, mid-walk; `HEAD=1`, `GREY=1`, `BODYRED=1`, `CTR=x,z,ortho`), sheet composer, base face template, UV plot, labelled voxel views with an mm grid, face profile check |

To build a new character on ChibiBase, see `docs/chibi/base/README.md`.
