#!/bin/sh
# chibi_batch.sh OUT.png : build the four test chibis in Blender and put front/34/side renders on one sheet
B=$HOME/.local/opt/blender-4.2.23-linux-x64/blender; M=$HOME/.cache/repo-lovelive/models/Model; R=$HOME/Games/REPO-LoveLive-Semibots
run(){ O=$HOME/.cache/repo-lovelive/blender/$1; mkdir -p $O; $B -b --python $R/tools/blender_chibi.py -- "$2" $O 2>&1 | grep -i 'error\|CHIBI \|BASE HEAD\|HAIR \|HEAD \|FIT \|Traceback\|SystemExit\|line [0-9]'; }
run Honoka "$M/1. Muse/Snow Halation/ch0001_co0005 Honoka - Snow Halation/Honoka, Snow Halation.pmx"
run Nozomi "$(ls "$M/1. Muse/Otonokizaka High Uniform (Summer)/ch0007"*/*.pmx | head -1)"
run Chika "$(ls "$M/2. Aqours/Mijuku DREAMER/ch0101"*/*.pmx | head -1)"
run Dia "$(ls "$M/2. Aqours/KOKORO Magic A to Z/ch0104"*/*.pmx | head -1)"
cd $HOME/.cache/repo-lovelive/blender && $HOME/.local/share/repo-lovelive-tools/venv/bin/python -I -c "
import sys
from PIL import Image
c=Image.new('RGBA',(1600,1440),(235,235,240,255))
for i,n in enumerate(['Honoka','Nozomi','Chika','Dia']):
    for k,v in enumerate(['front','34','side']): c.alpha_composite(Image.open('%s/chibi_%s.png'%(n,v)).convert('RGBA').resize((400,480)),(i*400,k*480))
c.save(sys.argv[1])" "$1"
