# python -I dec_clean.py W [base] : drops tiny loose pieces (< 15 vertices) left by decimation from data/dec(.npz|_base.npz)
import sys, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
W = sys.argv[1]; fn = f'{W}/data/dec_base.npz' if len(sys.argv) > 2 and sys.argv[2] == 'base' else f'{W}/data/dec.npz'
d = dict(np.load(fn)); names = [str(n) for n in d['names']]
for nm in names:
    V = d[f'{nm}_v']; idx = d[f'{nm}_idx']; sz = d[f'{nm}_sizes']; uv = d[f'{nm}_uv']; reg = d[f'{nm}_reg']
    st = np.concatenate([[0], np.cumsum(sz)[:-1]])
    r = np.concatenate([idx[s:s + n] for s, n in zip(st, sz)]); c = np.concatenate([np.roll(idx[s:s + n], 1) for s, n in zip(st, sz)])
    k, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(len(V), len(V))), directed=False)
    cnt = np.bincount(lab, minlength=k); keepv = cnt[lab] >= (40 if nm.startswith("Hair") else 15)
    keepf = np.array([keepv[idx[s]] for s in st])
    if keepf.all(): continue
    loops = np.concatenate([np.arange(s, s + n) for s, n, kf in zip(st, sz, keepf) if kf])
    used = np.unique(idx[loops]); rm = -np.ones(len(V), int); rm[used] = np.arange(len(used))
    d[f'{nm}_v'] = V[used]; d[f'{nm}_idx'] = rm[idx[loops]]; d[f'{nm}_sizes'] = sz[keepf]; d[f'{nm}_uv'] = uv[loops]; d[f'{nm}_reg'] = reg[keepf]
    print(nm, 'dropped faces', int((~keepf).sum()))
np.savez(fn, **d)
