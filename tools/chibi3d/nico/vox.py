import numpy as np
def load(p):
    d = np.load(p); n = tuple(d['shape']); o = d['origin']; h = float(d['h'])
    occ = np.unpackbits(d['occ'])[:np.prod(n)].reshape(n).astype(bool)
    return occ, o, h
def save(p, occ, o, h):
    np.savez_compressed(p, occ=np.packbits(occ), shape=np.array(occ.shape), origin=o, h=h)
def coords(occ, o, h):
    n = occ.shape
    return [o[i] + np.arange(n[i])*h for i in range(3)]
