# ortho depth rasterizer
import numpy as np
def depth_map(V, T, u0, u1, v0, v1, px, ua=0, va=2, da=1, near_min=True):
    """pixel grid over [u0,u1]x[v0,v1] step px; returns D[nu, nv] (nan where empty) of min (or max) V[:,da]"""
    nu = int(np.ceil((u1-u0)/px)); nv = int(np.ceil((v1-v0)/px))
    P = V[T]
    U = (P[:,:,ua]-u0)/px - 0.5; W = (P[:,:,va]-v0)/px - 0.5; Dd = P[:,:,da]
    keep = (U.max(1) >= 0) & (U.min(1) < nu) & (W.max(1) >= 0) & (W.min(1) < nv)
    U, W, Dd = U[keep], W[keep], Dd[keep]
    area = (U[:,1]-U[:,0])*(W[:,2]-W[:,0]) - (W[:,1]-W[:,0])*(U[:,2]-U[:,0])
    ok = np.abs(area) > 1e-12; U, W, Dd, area = U[ok], W[ok], Dd[ok], area[ok]
    imin = np.ceil(U.min(1)).astype(int); imax = np.floor(U.max(1)).astype(int)
    jmin = np.ceil(W.min(1)).astype(int); jmax = np.floor(W.max(1)).astype(int)
    out = np.full(nu*nv, np.inf if near_min else -np.inf)
    span = int(max((imax-imin).max(), (jmax-jmin).max())) + 1
    for di in range(span):
        for dj in range(span):
            s = np.nonzero((imin+di <= imax) & (jmin+dj <= jmax))[0]
            if len(s) == 0: continue
            i = imin[s]+di; j = jmin[s]+dj
            u, w, ar = U[s], W[s], area[s]
            w0 = ((u[:,1]-i)*(w[:,2]-j) - (w[:,1]-j)*(u[:,2]-i))/ar
            w1 = ((u[:,2]-i)*(w[:,0]-j) - (w[:,2]-j)*(u[:,0]-i))/ar
            w2 = 1 - w0 - w1
            ins = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9) & (i >= 0) & (i < nu) & (j >= 0) & (j < nv)
            if not ins.any(): continue
            d = (w0*Dd[s,0] + w1*Dd[s,1] + w2*Dd[s,2])[ins]
            idx = i[ins]*nv + j[ins]
            if near_min: np.minimum.at(out, idx, d)
            else: np.maximum.at(out, idx, d)
    out = out.reshape(nu, nv); out[~np.isfinite(out)] = np.nan
    return out
