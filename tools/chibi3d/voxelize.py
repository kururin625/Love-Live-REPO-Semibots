# Winding-number scanline voxelization of a triangle mesh (z rays).
import sys, numpy as np
src, dst, h = sys.argv[1], sys.argv[2], float(sys.argv[3])
d = np.load(src); V = d['v'].astype(np.float64); T = d['t']
lo = V.min(0) - 3*h; hi = V.max(0) + 3*h
# irrational offset so column centres never sit exactly on edges
o = lo + np.array([0.123457, 0.271828, 0.0]) * h
n = np.ceil((hi - o) / h).astype(int) + 1
print('grid', n, 'origin', o)
A, B, C = V[T[:,0]], V[T[:,1]], V[T[:,2]]
nz = (B[:,0]-A[:,0])*(C[:,1]-A[:,1]) - (B[:,1]-A[:,1])*(C[:,0]-A[:,0])
keep = np.abs(nz) > 1e-14
A, B, C, nz = A[keep], B[keep], C[keep], nz[keep]
P = np.stack([A, B, C], 1)
imin = np.ceil((P[:,:,0].min(1) - o[0]) / h).astype(int)
imax = np.floor((P[:,:,0].max(1) - o[0]) / h).astype(int)
jmin = np.ceil((P[:,:,1].min(1) - o[1]) / h).astype(int)
jmax = np.floor((P[:,:,1].max(1) - o[1]) / h).astype(int)
W = np.zeros(n[0]*n[1]*n[2], np.int16)
span = max((imax-imin).max(), (jmax-jmin).max()) + 1
print('max span', span)
for di in range(span):
    for dj in range(span):
        sel = np.nonzero((imin + di <= imax) & (jmin + dj <= jmax))[0]
        if len(sel) == 0: continue
        i = imin[sel] + di; j = jmin[sel] + dj
        px = o[0] + i*h; py = o[1] + j*h
        a, b, c = A[sel], B[sel], C[sel]
        def cr(p, q):
            return (q[:,0]-p[:,0])*(py-p[:,1]) - (q[:,1]-p[:,1])*(px-p[:,0])
        w0 = cr(b, c); w1 = cr(c, a); w2 = cr(a, b)
        s = np.sign(nz[sel])
        ins = (w0*s >= 0) & (w1*s >= 0) & (w2*s >= 0)
        if not ins.any(): continue
        tot = (w0+w1+w2)[ins]
        z = (w0[ins]*a[ins,2] + w1[ins]*b[ins,2] + w2[ins]*c[ins,2]) / tot
        k = np.floor((z - o[2]) / h).astype(int) + 1
        # outward normal z sign = sign(nz) for CCW triangles; entering (nz<0) -> +1
        val = (-np.sign(nz[sel][ins])).astype(np.int16)
        idx = (i[ins]*n[1] + j[ins])*n[2] + k
        np.add.at(W, idx, val)
W = W.reshape(n).cumsum(axis=2, dtype=np.int16)
occ = W > 0
print('occupied voxels', occ.sum(), 'min/max winding', W.min(), W.max())
np.savez_compressed(dst, occ=np.packbits(occ), shape=n, origin=o, h=h)
