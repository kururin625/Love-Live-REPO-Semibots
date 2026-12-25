# facedepth.py raw.npz out.npz : front depth map (min y) of the head at 0.05 mm
import sys, numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import raster
d = np.load(sys.argv[1]); V = d['v'].astype(float); T = d['t']
box = (80.0, 114.0, 34.0, 62.0); px = 0.05
D = raster.depth_map(V, T, box[0], box[1], box[2], box[3], px)
np.savez_compressed(sys.argv[2], D=D, box=np.array(box), px=px)
print(D.shape, np.nanmin(D), np.nanmax(D))
