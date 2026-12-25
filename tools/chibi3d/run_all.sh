#!/bin/bash
set -e
W=/tmp/claude-1000/s/696707710873/scratchpad/chibi_honoka; cd $W
B=~/.local/opt/blender-4.2.23-linux-x64/blender
venv/bin/python -I scripts/compose.py $W/scripts $W
venv/bin/python -I scripts/mc.py $W/scripts honoka_vox.npz honoka_mc.npz 0.9 honoka_edit.npz 3.0
venv/bin/python -I scripts/parts.py $W honoka_mc.npz honoka_mc_parts.npy
$B -b -P scripts/decimate.py -- $W honoka_mc.npz honoka_mc_parts.npy 15000 0 1 dec.npz 2>&1 | grep -E "TRIS|Error|Traceback" -A3
scripts/run_tail.sh "$@"
