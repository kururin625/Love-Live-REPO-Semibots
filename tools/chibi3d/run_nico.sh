#!/bin/bash
# run_nico.sh STL WORKDIR [OUTDIR] [BASEDIR]
# Builds the shared ChibiBase and NicoChibi from the chibi Nico print sculpt (STL).
#   STL     the sculpt (untrusted file: all Python that reads it or its derived data runs with -I)
#   WORKDIR scratch dir for data/ and out/ (keep it outside this scripts folder)
#   OUTDIR  where NicoChibi.{blend,fbx,png} go (default: docs/chibi/nico3d/model)
#   BASEDIR where ChibiBase.{blend,fbx} + face_template.png go (default: docs/chibi/base)
# Env: PY = python with numpy/scipy/scikit-image/Pillow (default: python3), BLENDER = Blender 4.2 binary,
#      SHEETS=1 also renders the review sheets into OUTDIR/.. (needs the photo at docs/chibi/nico3d/ref).
set -e
HERE=$(cd "$(dirname "$0")" && pwd); S=$HERE/nico; REPO=$(cd "$HERE/../.." && pwd)
STL=$1; W=$2; OUT=${3:-$REPO/docs/chibi/nico3d/model}; BASE=${4:-$REPO/docs/chibi/base}
PY=${PY:-python3}; B=${BLENDER:-blender}
[ -f "$STL" ] && [ -n "$W" ] || { echo "usage: run_nico.sh STL WORKDIR [OUTDIR] [BASEDIR]"; exit 1; }
mkdir -p "$W/data" "$W/out" "$OUT" "$BASE"
log() { echo "== $*"; }
log "parse + voxelize the sculpt (0.2 mm)"
$PY -I $S/parsestl.py "$STL" $W/data/nico_raw.npz
$PY -I $S/voxelize.py $W/data/nico_raw.npz $W/data/nico_vox.npz 0.2
log "face depth, skin fit and mask (for the base face)"
$PY -I $S/facedepth.py $W/data/nico_raw.npz $W/data/face_depth.npz
$PY -I $S/facefit.py $W/data/face_depth.npz $W/data/facefit.npz
$PY -I $S/facemask.py $W 0.12
log "labelled T-pose voxel model + rig"
$PY -I $S/nico_vox_build.py $W > $W/out/log_vox.txt 2>&1 || { tail $W/out/log_vox.txt; exit 1; }
$PY -I $S/face_fit.py $W
log "smooth base body (SDF), Nico layers, quad body"
$PY -I $S/base_sdf.py $W > $W/out/log_sdf.txt
$PY -I $S/nico_mesh.py $W > $W/out/log_mesh.txt
$B -b -P $S/base_remesh.py -- $W 2650 > $W/out/log_remesh.txt 2>&1; grep "^faces" $W/out/log_remesh.txt
$PY -I $S/body_attrs.py $W
log "NicoChibi: decimate + UV, weights, paint, build"
$B -b -P $S/nico_decimate.py -- $W nico > $W/out/log_dec.txt 2>&1; grep -E "TOTAL|Error|Trace" -A3 $W/out/log_dec.txt
$PY -I $S/dec_clean.py $W >> $W/out/log_dec.txt
$PY -I $S/nico_weights.py $W nico > $W/out/log_w.txt 2>&1 || { tail $W/out/log_w.txt; exit 1; }
$PY -I $S/nico_paint.py $W $OUT/NicoChibi.png
$B -b -P $S/nico_build.py -- $W nico $OUT/NicoChibi.png none $OUT/NicoChibi.blend $OUT/NicoChibi.fbx 2>&1 | grep -E "BUILT|Error|Trace" -A3
log "ChibiBase (same scale as Nico): decimate, weights, build, face template"
$B -b -P $S/nico_decimate.py -- $W base > $W/out/log_decb.txt 2>&1
$PY -I $S/dec_clean.py $W base >> $W/out/log_decb.txt
$PY -I $S/nico_weights.py $W base > $W/out/log_wb.txt
$B -b -P $S/nico_build.py -- $W base none none $BASE/ChibiBase.blend $BASE/ChibiBase.fbx 2>&1 | grep -E "BUILT|Error|Trace" -A3
$PY -I $S/face_template.py $W $BASE/face_template.png
if [ "$SHEETS" = 1 ]; then
  log "review renders -> $W/out/r (compose with sheet.py; see README)"
  R=$W/out/r; mkdir -p $R
  $B -b $OUT/NicoChibi.blend -P $S/nico_render.py -- $W $R/F views sculpt all photo front q34 side back > /dev/null 2>&1
  FULL=1 $B -b -P $S/raw_head_render.py -- $W $R/R photo front q34 side back > /dev/null 2>&1
  $B -b $OUT/NicoChibi.blend -P $S/nico_render.py -- $W $R/T views rest all front q34 side back > /dev/null 2>&1
  $B -b $OUT/NicoChibi.blend -P $S/nico_render.py -- $W $R/K views walk all front q34 side > /dev/null 2>&1
  GREY=1 $B -b $OUT/NicoChibi.blend -P $S/nico_render.py -- $W $R/W wire rest all front side back > /dev/null 2>&1
  GREY=1 $B -b $BASE/ChibiBase.blend -P $S/nico_render.py -- $W $R/B views rest all front side back q34 > /dev/null 2>&1
fi
log "done: $OUT  $BASE"
