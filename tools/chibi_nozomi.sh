#!/bin/sh
# chibi_nozomi.sh OUT.png [config.json] : build chibi Nozomi and put her posed render next to the Nendoroid photo
B=$HOME/.local/opt/blender-4.2.23-linux-x64/blender; M=$HOME/.cache/repo-lovelive/models/Model; R=$HOME/Games/REPO-LoveLive-Semibots
O=$HOME/.cache/repo-lovelive/blender/Nozomi; mkdir -p $O
$B -b --python $R/tools/blender_chibi.py -- "$(ls "$M/1. Muse/Otonokizaka High Uniform (Summer)/ch0007"*/*.pmx | head -1)" $O ${2:+--config "$2"} 2>&1 | grep -i 'error\|CHIBI \|BASE HEAD\|HAIR \|FIT \|Traceback\|line [0-9]'
$HOME/.local/share/repo-lovelive-tools/venv/bin/python -I -c "
import sys
from PIL import Image
ref=Image.open(sys.argv[2]).convert('RGBA'); H=960
ref=ref.resize((int(ref.width*H/ref.height),H))
ims=[Image.open('$O/chibi_%s.png'%v).convert('RGBA') for v in ('pose','34','side')]
ims=[i.resize((int(i.width*H/i.height),H)) for i in ims]
c=Image.new('RGBA',(ref.width+sum(i.width for i in ims),H),(235,235,240,255)); c.alpha_composite(ref,(0,0)); x=ref.width
for i in ims: c.alpha_composite(i,(x,0)); x+=i.width
c.save(sys.argv[1])" "$1" "${NOZOMI_REF:-/tmp/claude-1000/s/696707710873/scratchpad/refs2/nozomi_ref.png}"
