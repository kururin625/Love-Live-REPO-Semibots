#!/bin/bash
# paint -> build -> previews
set -e
W=/tmp/claude-1000/s/696707710873/scratchpad/chibi_honoka; cd $W
B=~/.local/opt/blender-4.2.23-linux-x64/blender
D="$HOME/.cache/repo-lovelive/models/Model/1. Muse/Otonokizaka High Uniform (Summer)/ch0001_co0012 Honoka - Otonokizaka High Uniform (Summer)"
venv/bin/python -I scripts/paint.py $W "$D" $W/out/export/HonokaChibi.png 1024
$B -b -P scripts/build.py -- $W $W/out/export/HonokaChibi.png $W/out/export/HonokaChibi.blend $W/out/export/HonokaChibi.fbx 2>&1 | grep -E "BUILT|orphans|Error|Traceback" -A3
$B -b out/export/HonokaChibi.blend -P scripts/render_blend.py -- out/${1:-r1} views ${@:2} 2>&1 | grep -E "Error|Traceback" -A3 || true
