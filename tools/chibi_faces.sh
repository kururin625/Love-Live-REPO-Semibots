#!/bin/sh
# chibi_faces.sh OUT.png : head close-ups (front, 3/4, side) of the four test chibis built by chibi_batch.sh
cd $HOME/.cache/repo-lovelive/blender && $HOME/.local/share/repo-lovelive-tools/venv/bin/python -I -c "
import sys
from PIL import Image
c=Image.new('RGBA',(1760,1320),(235,235,240,255))
for i,n in enumerate(['Honoka','Nozomi','Chika','Dia']):
    for k,v in enumerate(['front','34','side']):
        im=Image.open('%s/chibi_%s.png'%(n,v)).convert('RGBA'); w,h=im.size
        c.alpha_composite(im.crop((int(w*0.1),0,int(w*0.9),int(h*0.6))).resize((440,440)),(i*440,k*440))
c.save(sys.argv[1])" "$1"
