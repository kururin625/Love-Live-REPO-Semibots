"""Menu pictures of a model with the software renderer: preview.png (upper body) and previewChibi.png (face).
usage: preview.py MODEL.pmx OUTDIR"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from PIL import Image
import pmx, render


def make(path, outdir, size=256):
    m = pmx.read_file(path)
    d = os.path.dirname(path)
    tex = {}
    for t in m.textures:
        f = os.path.join(d, t.replace("\\", "/"))
        if os.path.exists(f):
            im = Image.open(f).convert("RGBA")
            tex[t] = (im.width, im.height, im.tobytes())
    pos, nrm = render.pose_vertices(m)
    head = m.bones[m.bone_index("頭")].pos[1]
    for name, ratio, pad in (("preview", 0.50, 0.04), ("previewChibi", 0.235, 0.03)):
        fr = render.model_frame(pos, head, top_pad=pad, ratio=ratio)
        img = render.render(m, tex, size, size, fr, positions=pos, normals=nrm)
        Image.frombytes("RGBA", (size, size), bytes(img.px)).save(os.path.join(outdir, name + ".png"))


if __name__ == "__main__":
    t = time.time(); make(sys.argv[1], sys.argv[2]); print("previews in %.1fs" % (time.time() - t))
