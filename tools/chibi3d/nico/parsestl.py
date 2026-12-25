import sys, numpy as np
src, dst = sys.argv[1], sys.argv[2]
with open(src, 'rb') as f:
    f.read(80); n = int(np.frombuffer(f.read(4), np.uint32)[0])
    rec = np.frombuffer(f.read(n*50), dtype=np.dtype([('n','<f4',3),('v','<f4',(3,3)),('a','<u2')]))
P = rec['v'].reshape(-1, 3)
V, inv = np.unique(P, axis=0, return_inverse=True)
T = inv.reshape(-1, 3).astype(np.int32)
np.savez_compressed(dst, v=V.astype(np.float32), t=T)
print(n, V.shape, V.min(0), V.max(0))
