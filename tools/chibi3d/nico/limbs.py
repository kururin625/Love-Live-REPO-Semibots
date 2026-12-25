# limb tube geometry: radial maps around a segment axis (sculpt pose), inpainting, membership tests
import numpy as np
from scipy import ndimage
NTH = 72
def frame(P0, P1, ref=None):
    a = np.asarray(P1, float) - np.asarray(P0, float); L = np.linalg.norm(a); a /= L
    ref = np.array([0, 1.0, 0]) if ref is None else np.asarray(ref, float)
    if abs(a @ ref) > 0.9: ref = np.array([1.0, 0, 0])
    e1 = ref - (ref @ a)*a; e1 /= np.linalg.norm(e1); e2 = np.cross(a, e1)
    return a, e1, e2, L
def sample(F, o, h, P):
    idx = ((P - o)/h).T
    return ndimage.map_coordinates(F, idx, order=1, mode='constant', cval=0.0)
def radial_map(F, o, h, P0, P1, t0, t1, dt=0.2, rmax=8.0, rlim=4.5, gap=0.8, ref=None, block=None, rmin=0.0):
    """R[t,th] = first exit radius; valid where exit < rlim and no re-entry within gap.
    block(P)->bool: points that end a ray as invalid (e.g. claimed by other parts)"""
    a, e1, e2, L = frame(P0, P1, ref)
    ts = np.arange(t0, t1 + 1e-6, dt); th = np.arange(NTH)*2*np.pi/NTH; rs = np.arange(0, rmax, 0.1)
    T_, TH, RR = np.meshgrid(ts, th, rs, indexing='ij')
    dirs = np.cos(TH)[..., None]*e1 + np.sin(TH)[..., None]*e2
    P = np.asarray(P0, float) + T_[..., None]*a + RR[..., None]*dirs
    v = sample(F, o, h, P.reshape(-1, 3)).reshape(T_.shape) > 0.5
    if block is not None: bl = block(P.reshape(-1, 3)).reshape(T_.shape)
    R = np.zeros(T_.shape[:2]); valid = np.zeros(T_.shape[:2], bool)
    for i in range(len(ts)):
        for j in range(NTH):
            col = v[i, j]
            if not col[0]: continue          # axis outside the solid
            k = np.argmin(col) if not col.all() else len(rs)
            if k >= len(rs): continue
            R[i, j] = rs[k]
            ok = (rs[k] < rlim) and (rs[k] >= rmin)
            ng = int(gap/0.1)
            if ok and col[k:k+ng].any(): ok = False   # crease against another part
            if ok and block is not None and bl[i, j, max(0, k-2):k+3].any(): ok = False
            valid[i, j] = ok
    return ts, R, valid
def inpaint(R, valid, min_frac=0.15, smooth=(0.7, 0.7)):
    R = R.copy(); nt, nth = R.shape
    rowok = valid.sum(1) >= max(3, min_frac*nth)
    for i in range(nt):
        if not rowok[i]: continue
        j = np.nonzero(valid[i])[0]
        jj = np.concatenate([j - nth, j, j + nth]); rr = np.concatenate([R[i, j]]*3)
        R[i] = np.interp(np.arange(nth), jj, rr)
    good = np.nonzero(rowok)[0]
    if len(good) == 0: raise RuntimeError('no valid rows')
    for i in range(nt):
        if rowok[i]: continue
        if i < good[0]: R[i] = R[good[0]]
        elif i > good[-1]: R[i] = R[good[-1]]
        else:
            k = np.searchsorted(good, i); a, b = good[k-1], good[k]; f = (i-a)/(b-a)
            R[i] = R[a]*(1-f) + R[b]*f
    # smooth (wrap in theta)
    Rp = np.concatenate([R[:, -4:], R, R[:, :4]], 1)
    Rp = ndimage.gaussian_filter(Rp, smooth, mode='nearest')
    return Rp[:, 4:-4], rowok
def local(P, P0, P1, ref=None):
    a, e1, e2, L = frame(P0, P1, ref)
    d = P - np.asarray(P0, float)
    t = d @ a; u = d @ e1; w = d @ e2
    r = np.hypot(u, w); th = np.mod(np.arctan2(w, u), 2*np.pi)
    return t, r, th
def tube_R(ts, R, t, th):
    """bilinear lookup of R at (t, th); nan outside t range"""
    dt = ts[1]-ts[0]; fi = (t - ts[0])/dt; fj = th/(2*np.pi)*NTH
    i0 = np.floor(fi).astype(int); j0 = np.floor(fj).astype(int) % NTH
    a = fi - np.floor(fi); b = fj - np.floor(fj)
    ok = (fi >= 0) & (fi <= len(ts)-1)
    i0c = np.clip(i0, 0, len(ts)-1); i1c = np.clip(i0+1, 0, len(ts)-1); j1 = (j0+1) % NTH
    v = (R[i0c, j0]*(1-a)*(1-b) + R[i1c, j0]*a*(1-b) + R[i0c, j1]*(1-a)*b + R[i1c, j1]*a*b)
    return np.where(ok, v, np.nan)
