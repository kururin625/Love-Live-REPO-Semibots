"""SIFAS home-screen motion (npz from the extraction tools) -> LLA1 file for the Unity importer (LLImport.cs).

usage: sifas_motion.py MOTION.npz OUT.bin

Per frame and per human bone it writes the bone's world rotation relative to its rest (A-pose) world rotation,
in Unity axes with the character facing +Z and her left at -X (as our converted models). Our skeletons have
identity rest rotations in A-pose, so the importer can set these as world rotations directly. Also written: the
hips' displacement from rest, in SIFAS units, with the rest hips height to scale it by.
"""
import struct
import sys

import numpy as np

HUMAN = {"Hips": "Hips", "Spine": "Spine", "Spine1": "Chest", "Spine2": "UpperChest", "Neck": "Neck", "Head": "Head"}
for s in ("Left", "Right"):
    HUMAN.update({s + "Shoulder": s + "Shoulder", s + "Arm": s + "UpperArm", s + "ForeArm": s + "LowerArm",
                  s + "Hand": s + "Hand", s + "UpLeg": s + "UpperLeg", s + "Leg": s + "LowerLeg",
                  s + "Foot": s + "Foot", s + "ToeBase": s + "Toes"})
    for f, F in (("Thumb", "Thumb"), ("Index", "Index"), ("Middle", "Middle"), ("Ring", "Ring"), ("Pinky", "Little")):
        for k, K in (("1", "Proximal"), ("2", "Intermediate"), ("3", "Distal")):
            HUMAN[s + "Hand" + f + k] = "%s %s %s" % (s, F, K)


def qmul(a, b):
    x1, y1, z1, w1 = np.moveaxis(a, -1, 0)
    x2, y2, z2, w2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2], -1)


def qinv(q):
    return q * np.array([-1, -1, -1, 1.0])


def qrot(q, v):
    p = np.concatenate([v, np.zeros(v.shape[:-1] + (1,))], -1)
    return qmul(qmul(q, p), qinv(q))[..., :3]


def world(par, lpos, lrot):
    """local (..., n, 3/4) -> world, parents come before children"""
    wp, wr = np.zeros_like(lpos), np.zeros_like(lrot)
    for i in range(lpos.shape[-2]):
        p = par[i]
        if p < 0:
            wp[..., i, :], wr[..., i, :] = lpos[..., i, :], lrot[..., i, :]
        else:
            wr[..., i, :] = qmul(wr[..., p, :], lrot[..., i, :])
            wp[..., i, :] = wp[..., p, :] + qrot(wr[..., p, :], lpos[..., i, :])
    return wp, wr


def main(src, dst):
    d = np.load(src)
    paths = [str(p) for p in d["paths"]]
    names = [p.split("/")[-1] for p in paths]
    par = d["parent"]
    assert all(par[i] < i for i in range(len(par))), "parents must come first"
    rp, rr = world(par, d["rest_pos"].astype(np.float64), d["rest_rot"].astype(np.float64))
    ap, ar = world(par, d["pos"].astype(np.float64), d["rot"].astype(np.float64))
    # facing: the toes are in front of the ankles; left side: LeftUpLeg's x
    fwd = rp[names.index("LeftToeBase")] - rp[names.index("LeftFoot")]
    side = rp[names.index("LeftUpLeg")][0] - rp[names.index("RightUpLeg")][0]
    flip = fwd[2] < 0                       # turn her half round about Y so that she faces +Z
    if flip:
        side = -side
    if side > 0:
        raise SystemExit("unexpected handedness: her left is +X after facing +Z")
    use = [(i, HUMAN[n]) for i, n in enumerate(names) if n in HUMAN]
    hi = names.index("Hips")
    ry = np.array([0, 1.0, 0, 0])           # 180 deg about Y
    out = []
    for f in range(ap.shape[0]):
        delta = [qmul(ar[f, i], qinv(rr[i])) for i, _ in use]
        dp = ap[f, hi] - rp[hi]
        if flip:
            delta = [qmul(qmul(ry, q), qinv(ry)) for q in delta]
            dp = dp * np.array([-1, 1, -1.0])
        out.append((dp, delta))
    with open(dst, "wb") as fh:
        fh.write(b"LLA1")
        fh.write(struct.pack("<iif", len(use), len(out), float(d["fps"])))
        for _, h in use:
            b = h.encode()
            fh.write(struct.pack("<i", len(b)) + b)
        fh.write(struct.pack("<f", float(rp[hi][1] - min(rp[names.index("LeftToeBase")][1], rp[names.index("LeftFoot")][1]))))
        for dp, delta in out:
            fh.write(struct.pack("<3f", *dp))
            for q in delta:
                q = q / np.linalg.norm(q)
                fh.write(struct.pack("<4f", *q))
    print("%s: %d bones, %d frames, flip %s" % (dst, len(use), len(out), flip))


if __name__ == "__main__":
    main(*sys.argv[1:])
