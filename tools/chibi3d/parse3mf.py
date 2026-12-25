import re, sys, numpy as np
src, dst = sys.argv[1], sys.argv[2]
vre = re.compile(rb'<vertex x="([^"]+)" y="([^"]+)" z="([^"]+)"')
tre = re.compile(rb'<triangle v1="(\d+)" v2="(\d+)" v3="(\d+)"')
V=[]; T=[]
with open(src,'rb') as f:
    for line in f:
        m = vre.search(line)
        if m: V.append((float(m[1]),float(m[2]),float(m[3]))); continue
        m = tre.search(line)
        if m: T.append((int(m[1]),int(m[2]),int(m[3])))
V=np.array(V,np.float32); T=np.array(T,np.int32)
np.savez_compressed(dst, v=V, t=T)
print(V.shape, T.shape, V.min(0), V.max(0))
