# ChibiBase: shared chibi base model

`ChibiBase.blend` / `ChibiBase.fbx`: smooth chibi body, 0.60 m class (same scale as NicoChibi), feet at 0,
facing −Y, T-pose (arms straight out, flat mitten hands palms down, thumbs slightly forward).

- **Mesh:** one `Body` object, about 4.6k tris of clean quads, mirror-symmetric. The head has the print sculpt's
  small pointed nose, its cheek and jaw shape, and simple ears. There are no eyes, brows or mouth in the geometry:
  the face is painted.
- **Materials:** `ChibiBase_Skin` (body) and `ChibiBase_Face` (face polygons only).
- **Face UV:** a fixed flat front projection into the top-left quarter of the texture. x from centre−12 mm to
  centre+12 mm maps to u 0→0.5; z from 36 to 60 mm maps to v 0.5→1. Anything drawn on `face_template.png`'s
  top-left quarter lands on the face as seen from the front.
- **Rig:** Unity humanoid names: Hips, Spine, Chest, Neck, Head, and on each side Shoulder, UpperArm, LowerArm,
  Hand, ThumbProximal, ThumbIntermediate, UpperLeg, LowerLeg, Foot, Toes.
- **Sheets:** `base_sheet.png` (T-pose, rig test poses, head close-ups) and `head_compare.png` (the sculpt's head
  against the base head at the same cameras).

## Making a new character on the base

1. **Face:** paint over `face_template.png`. The face quarter is a front view with a 1 mm grid: eye boxes, eye
   line, nose tip, mouth and blush guides sit where they are on the head. Keep the eyes inside the boxes and the
   mouth below the nose mark. Use the same 1024² texture for the rest of the skin (the bottom-right islands).
2. **Hair, clothes and accessories** are separate meshes on top of the body. They can be modelled by hand in
   Blender, or cut from a sculpt as Nico's are (see `tools/chibi3d/README.md`, `nico_mesh.py`). Keep them about
   0.1–0.3 mm (model mm) off the skin, and delete the faces that end up inside the body.
3. **Weights:** parent the new meshes to `Armature` with an Armature modifier.
   - Hair and head accessories: 100 % `Head`.
   - Clothes: copy weights from the body (Data Transfer modifier, nearest face interpolated), then smooth.
   - Skirts: mostly `Hips`, blending toward the `UpperLeg` bones at the hem.
   - Ponytails and twin tails: add a bone chain under `Head`, as in NicoChibi's TailL1–3 and TailR1–3.
4. **Hidden skin:** paint skin that is covered by clothes in the colour of what covers it. Then any gap that
   opens when the character is posed reads as lining, not skin.
5. **Export:** FBX, Apply Scalings "FBX All", no leaf bones, deform bones only. In Unity, set Rig to Humanoid; the
   bone names map automatically.

`NicoChibi` (`docs/chibi/nico3d/model/`) is the worked example: every layer is skinned to this rig, and its face
is painted in the same quarter.
